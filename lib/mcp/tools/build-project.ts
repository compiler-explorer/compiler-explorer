// Copyright (c) 2027, Compiler Explorer Authors
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     * Redistributions of source code must retain the above copyright notice,
//       this list of conditions and the following disclaimer.
//     * Redistributions in binary form must reproduce the above copyright
//       notice, this list of conditions and the following disclaimer in the
//       documentation and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

import type {McpServer} from '@modelcontextprotocol/sdk/server/mcp.js';
import {z} from 'zod';

import {type BuildSystemId, BuildSystems} from '../../../shared/build-systems.js';
import type {FiledataPair} from '../../../types/compilation/compilation.interfaces.js';
import type {LanguageKey} from '../../../types/languages.interfaces.js';
import {getBuildSystem} from '../../build-systems/index.js';
import type {ApiHandler} from '../../handlers/api.js';
import {CompileHandler} from '../../handlers/compile.js';
import {checkTools, toolsSchema} from '../tool-utils.js';
import {formatDisassemblyLine, truncateLines} from '../utils.js';
import {
    asmFilters,
    CAPPED_HINT,
    cappedStreams,
    DEFAULT_MAX_ASM_LINES,
    filesSchema,
    librariesSchema,
    libraryRequests,
    outputCaps,
    resolveCompiler,
    toolError,
    toolOutputs,
    withProgress,
} from './compile.js';

const buildSystemIds = Object.keys(BuildSystems) as [BuildSystemId, ...BuildSystemId[]];

const buildSystemSummary = Object.values(BuildSystems)
    .map(({id, manifestFilename, compatibleLanguageIds: languages}) => {
        const builds = languages === 'all' ? 'any language' : languages.join(', ');
        return `${id} (${manifestFilename}) for ${builds}`;
    })
    .join('; ');

/** What says which project to build. Short links use the same shape. */
export const projectSchema = {
    buildSystem: z.enum(buildSystemIds).describe('The build system to use.'),
    files: filesSchema.describe(
        "The whole project, including the build system's manifest (e.g. CMakeLists.txt) at the top level.",
    ),
    buildSystemArgs: z
        .string()
        .optional()
        .describe('Arguments for the build system itself (e.g. "-DCMAKE_BUILD_TYPE=Release")'),
    outputFilename: z
        .string()
        .optional()
        .describe(
            'The file the build produces, to disassemble and run, relative to the build directory for cmake (and ' +
                "without Windows' .exe) or the project directory for make. Either have the project build " +
                `${BuildSystems.cmake.defaultArtifactName}, the default, or give the name of the file here.`,
        ),
};

/** The project's manifest, or an error saying why this build system can't build it. */
export function findManifest(
    buildSystem: BuildSystemId,
    language: string,
    files: FiledataPair[],
): {ok: true; manifest: FiledataPair} | {ok: false; errorText: string} {
    const {name, manifestFilename, compatibleLanguageIds} = BuildSystems[buildSystem];
    if (compatibleLanguageIds !== 'all' && !compatibleLanguageIds.includes(language as LanguageKey)) {
        return {
            ok: false,
            errorText: `${name} can't build language "${language}". It builds ${compatibleLanguageIds}.`,
        };
    }
    const manifest = files.find(file => file.filename === manifestFilename);
    if (!manifest) return {ok: false, errorText: `A ${name} project needs a ${manifestFilename} in files.`};
    return {ok: true, manifest};
}

export function registerBuildProjectTool(
    server: McpServer,
    compileHandler: CompileHandler,
    apiHandler: ApiHandler,
): void {
    server.tool(
        'build_project',
        'Build a multi-file project with a build system, and return the output of each build step and the disassembly ' +
            `of what it built. Build systems: ${buildSystemSummary}. There is no network access, so nothing can be ` +
            'downloaded during the build: use `libraries` instead.',
        {
            ...projectSchema,
            language: z.string().describe('ID of the language the project is written in (e.g. "c++", "rust")'),
            compiler: z
                .string()
                .optional()
                .describe(
                    'Compiler ID from list_compilers (e.g. "g161"). If omitted, uses the language\'s ' +
                        '`defaultCompiler` from list_languages.',
                ),
            options: z
                .string()
                .optional()
                .describe('Compiler flags (e.g. "-O2 -std=c++20"), which CMake and make get as CXXFLAGS and the like.'),
            libraries: librariesSchema.optional().describe('Libraries to make available to the build.'),
            execute: z
                .boolean()
                .optional()
                .describe('Run what was built instead of disassembling it. Its output comes back in `execResult`.'),
            stdin: z.string().optional().describe('Standard input for execution (requires execute=true)'),
            executeArgs: z.string().optional().describe('Command-line arguments for the program when it runs.'),
            filters: z.object(asmFilters).optional().describe('Disassembly filters'),
            tools: toolsSchema
                .optional()
                .describe(
                    "Tools to run on what was built, such as readelf: list_tools gives the compiler's. Their output " +
                        'comes back in `tools`.',
                ),
            ...outputCaps,
        },
        {
            // As for compile: nothing the caller can see is changed.
            title: 'Build a multi-file project',
            readOnlyHint: true,
            destructiveHint: false,
            openWorldHint: false,
        },
        async (
            {
                buildSystem: buildSystemId,
                files,
                language,
                compiler: compilerId,
                options,
                buildSystemArgs,
                outputFilename,
                libraries,
                execute,
                stdin,
                executeArgs,
                filters,
                tools = [],
                maxAsmLines,
                ...caps
            },
            extra,
        ) => {
            if (executeArgs !== undefined && !execute) {
                return toolError('executeArgs needs execute: nothing runs without it.');
            }
            const project = findManifest(buildSystemId, language, files);
            if (!project.ok) return toolError(project.errorText);
            const {manifest} = project;

            const requestedLibraries = libraryRequests(apiHandler, language, libraries);
            if (!requestedLibraries.ok) return toolError(requestedLibraries.errorText);
            const resolved = resolveCompiler(compileHandler, apiHandler, language, compilerId);
            if (!resolved.ok) return toolError(resolved.errorText);
            const toolsError = checkTools(apiHandler, resolved.compiler, tools, true);
            if (toolsError) return toolError(toolsError);

            const body = {
                source: manifest.contents,
                options: {
                    userArguments: options || '',
                    compilerOptions: {
                        skipAsm: !!execute,
                        buildSystemArgs: buildSystemArgs || '',
                        customOutputFilename: outputFilename || '',
                    },
                    filters: {...filters, execute: !!execute},
                    tools,
                    libraries: requestedLibraries.libraries,
                    executeParameters: {args: executeArgs || '', stdin: stdin || '', runtimeTools: []},
                },
            };

            try {
                const result = await withProgress(extra, async onWaiting => {
                    const buildSystem = getBuildSystem(buildSystemId)!;
                    const parsed = CompileHandler.parseRequestReusable(true, {}, body, resolved.compiler, buildSystem);
                    return compileHandler.buildHere(
                        buildSystem,
                        resolved.compiler,
                        parsed,
                        files.filter(file => file !== manifest),
                        onWaiting,
                    );
                });

                const steps = (result.buildsteps ?? []).map(step => ({name: step.step, ...cappedStreams(step, caps)}));
                const exec = result.execResult && cappedStreams(result.execResult, caps);
                // Problems found before any step could run, such as a compiler the build system can't use.
                const overall = cappedStreams(result, caps);
                // A build with nothing to disassemble says why in a string.
                const built = result.result?.asm ?? [];
                const asm = truncateLines(
                    typeof built === 'string' ? [{text: built}] : built,
                    maxAsmLines ?? DEFAULT_MAX_ASM_LINES,
                    formatDisassemblyLine,
                );

                const ran = toolOutputs(result.result?.tools, caps);
                const truncated = [...steps, overall, asm, exec, ran].some(part => part?.truncated);
                const output = {
                    ...overall.output,
                    // A step that fails leaves its exit code on the inner result only.
                    code: result.code || (result.result?.code ?? 0),
                    steps: steps.map(step => ({step: step.name, ...step.output})),
                    asm: asm.text,
                    ...(asm.truncated && {asmTruncated: true, asmTotalLines: asm.totalLines}),
                    ...(exec && {execResult: {...exec.output, didExecute: !!result.didExecute}}),
                    ...(tools.length > 0 && {tools: ran.output}),
                    ...(truncated && {hint: CAPPED_HINT}),
                };
                return {content: [{type: 'text', text: JSON.stringify(output, null, 2)}]};
            } catch (e) {
                return toolError(`Build error: ${(e as Error).message}`);
            }
        },
    );
}
