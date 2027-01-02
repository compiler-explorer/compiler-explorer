// Copyright (C) 2026 Hudson River Trading LLC <opensource@hudson-trading.com>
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
import type express from 'express';
import {z} from 'zod';

import {DEFAULT_BENCHMARK_ARGS, DEFAULT_BENCHMARK_LIB} from '../../../shared/benchmark-results.js';
import type {LanguageKey} from '../../../types/languages.interfaces.js';
import type {StateLib} from '../../../types/libraries/libraries.interfaces.js';
import {ClientStateTree, type ClientStateTreeJson} from '../../clientstate.js';
import {ClientStateNormalizer} from '../../clientstate-normalizer.js';
import type {ApiHandler} from '../../handlers/api.js';
import {logger} from '../../logger.js';
import type {StorageBase} from '../../storage/base.js';
import {getSafeHash} from '../../storage/base.js';
import {extractShortId} from '../../url-utils.js';
import {normaliseRequestLibraries} from '../library-utils.js';
import {mainSourceFilename, projectFromTree, treeFromProject} from '../saved-projects.js';
import {type ToolRequest, toolsSchema} from '../tool-utils.js';
import {findManifest, projectSchema} from './build-project.js';
import {disassemblyFilters, filesSchema, noBenchmarkSupport, toolError} from './compile.js';

// CE shortlinks save the canonical "config" shape used by the web app, where each
// compiler entry uses {id, options, libs:[{id, ver}]}. The MCP `compile` tool accepts
// {compiler, options, libraries:[{id, version}]}. Translate between the two so a
// shortlink round-trip is friction-free for an LLM caller.
type CompileReadyCompiler = {
    compiler: string;
    options: string;
    libraries: Array<{id: string; version: string}>;
    tools?: ToolRequest[];
    filters?: {binary?: boolean; binaryObject?: boolean};
    /** The compilers compiling this one's hand-off: what `compile` takes as its `downstream`. */
    downstream?: CompileReadyCompiler[];
};
type SavedCompiler = {
    id?: string;
    options?: string;
    libs?: StateLib[];
    tools?: ToolRequest[];
    filters?: {binary?: boolean; binaryObject?: boolean};
    downstream?: SavedSession[];
};
type SavedExecutor = {compiler?: SavedCompiler; arguments?: string; stdin?: string; benchmark?: unknown};
type SavedSession = {
    id?: number | null;
    language?: string;
    source?: string;
    compilers?: SavedCompiler[];
    executors?: SavedExecutor[];
    upstreamOutput?: string;
    conformanceview?: unknown;
};

function toCompileReady(savedCompiler: SavedCompiler): CompileReadyCompiler {
    const {binary, binaryObject} = savedCompiler.filters ?? {};
    // A session analysing the displayed asm doesn't take the hand-off. One level, as `compile` takes.
    const downstream = (savedCompiler.downstream ?? [])
        .filter(session => !session.upstreamOutput)
        .flatMap(session => (session.compilers ?? []).map(({downstream, ...compiler}) => toCompileReady(compiler)));
    return {
        compiler: savedCompiler.id ?? '',
        options: savedCompiler.options ?? '',
        // The site saves libraries as {name, ver}, this endpoint as {id, ver}, and old links have {id, version}.
        libraries: (savedCompiler.libs ?? []).flatMap(lib => {
            const id = lib.name ?? lib.id;
            const version = lib.ver ?? lib.version;
            return id && version ? {id, version} : [];
        }),
        ...((binary || binaryObject) && {
            filters: {...(binary && {binary}), ...(binaryObject && {binaryObject})},
        }),
        ...(savedCompiler.tools?.length && {tools: savedCompiler.tools}),
        ...(downstream.length > 0 && {downstream}),
    };
}

function toBenchmarks(executors: SavedExecutor[]) {
    // Benchmark panes, in the shape compile takes with benchmark: true. A pane saved without arguments opens with the
    // defaults, so that is what it would run.
    const benchmarks = executors
        .filter(e => e.benchmark)
        .map(e => ({...toCompileReady(e.compiler ?? {}), executeArgs: e.arguments ?? DEFAULT_BENCHMARK_ARGS}));
    return benchmarks.length > 0 ? {benchmarks} : {};
}

/** A saved tree as a session for compile, if it has no build system, or as a project for build_project. */
function fromTree(languages: ApiHandler['languages'], tree: ClientStateTree) {
    const project = projectFromTree(tree);
    const language = tree.compilerLanguageId;
    const panes = {
        compilers: tree.compilers.map(toCompileReady),
        ...toBenchmarks(tree.executors),
    };
    if (!project.buildSystem) {
        // A tree pane nobody has put anything in.
        if (project.files.length === 0) return {};
        const main = project.files.find(file =>
            language === 'pascal'
                ? file.filename.endsWith('.dpr')
                : file.filename === mainSourceFilename(languages, language),
        );
        const files = project.files.filter(file => file !== main);
        return {session: {language, source: main?.contents, files, ...panes}};
    }
    const executors = tree.executors
        .filter(e => !e.benchmark)
        .map(e => ({...toCompileReady(e.compiler), executeArgs: e.arguments ?? '', stdin: e.stdin ?? ''}));
    return {project: {language, ...project, ...panes, ...(executors.length > 0 && {executors})}};
}

export function registerShortlinkTools(
    server: McpServer,
    storageHandler: StorageBase,
    apiHandler: ApiHandler,
    baseUrl: string,
    req: express.Request,
): void {
    server.tool(
        'generate_short_url',
        'Create a Compiler Explorer short URL for sharing code with compiler settings. With benchmark, the link ' +
            'opens a Benchmark pane rather than a compiler, to share a benchmark run with the compile tool. To share ' +
            "a project, give it as build_project takes it, with buildSystem and all the project's files and no source.",
        {
            source: z.string().optional().describe('Source code. Needed unless there is a buildSystem.'),
            files: filesSchema
                .optional()
                .describe('With a buildSystem, the whole project. Otherwise other files to put beside the source.'),
            buildSystem: projectSchema.buildSystem.optional().describe('The build system of a project to share.'),
            buildSystemArgs: projectSchema.buildSystemArgs,
            outputFilename: projectSchema.outputFilename,
            language: z.string().describe('Language ID (e.g. "c++", "c", "rust")'),
            compiler: z.string().describe('Compiler ID from list_compilers (e.g. "g161", "clang_trunk")'),
            options: z.string().optional().describe('Compiler flags (e.g. "-O2 -std=c++20")'),
            libraries: z
                .array(
                    z.object({
                        id: z.string().describe('Library ID from list_libraries.'),
                        version: z.string().describe('Version id ("188") OR human form ("1.88.0").'),
                    }),
                )
                .optional()
                .describe('Libraries to include.'),
            filters: z
                .object(disassemblyFilters)
                .optional()
                .describe('Filters to open the compiler with, which tools such as readelf need. Not with benchmark.'),
            tools: toolsSchema
                .optional()
                .describe('Tools to open beside the compiler, as compile takes them. Not with benchmark.'),
            benchmark: z
                .boolean()
                .optional()
                .describe('Open the code in a Benchmark pane, which links Google Benchmark for you, as compile does.'),
            executeArgs: z
                .string()
                .optional()
                .describe(`The Benchmark pane's program arguments (default "${DEFAULT_BENCHMARK_ARGS}").`),
        },
        {
            // Persists a shortlink record to S3, hence not readOnly. It's additive only
            // (never deletes / overwrites prior shortlinks) and dedupes by config hash,
            // so repeat calls with the same input return the same URL — idempotent.
            title: 'Generate Compiler Explorer short URL',
            readOnlyHint: false,
            destructiveHint: false,
            idempotentHint: true,
            openWorldHint: false,
        },
        async ({
            source,
            files,
            buildSystem,
            buildSystemArgs,
            outputFilename,
            language,
            compiler,
            options,
            libraries,
            filters,
            tools = [],
            benchmark,
            executeArgs,
        }) => {
            if (buildSystem) {
                if (source !== undefined) {
                    return toolError('With a buildSystem, put every source file in files and leave out source.');
                }
                const project = findManifest(buildSystem, language, files ?? []);
                if (!project.ok) return toolError(project.errorText);
            } else if (source === undefined) {
                return toolError('Give either source, or a buildSystem and files.');
            } else if (buildSystemArgs !== undefined || outputFilename !== undefined) {
                return toolError('buildSystemArgs and outputFilename need a buildSystem.');
            } else if (files?.some(file => file.filename === mainSourceFilename(apiHandler.languages, language))) {
                return toolError(
                    `${mainSourceFilename(apiHandler.languages, language)} is the source itself: leave it out of files.`,
                );
            }
            if (benchmark && !apiHandler.languages[language as LanguageKey]?.supportsBenchmark) {
                return {content: [{type: 'text', text: noBenchmarkSupport(language)}], isError: true};
            }
            if (executeArgs !== undefined && !benchmark) {
                return {
                    content: [
                        {
                            type: 'text',
                            text: 'executeArgs needs benchmark: a link without it has no program arguments.',
                        },
                    ],
                    isError: true,
                };
            }
            if (benchmark && (filters || tools.length > 0)) {
                return toolError('A Benchmark pane has no filters or tools.');
            }
            try {
                // Normalise library versions before saving so the resulting shortlink
                // always carries the canonical version id regardless of input form.
                let storedLibs: Array<{id: string; ver: string}> = [];
                if (libraries && libraries.length > 0) {
                    let knownLibraries: ReturnType<ApiHandler['getLibrariesAsArray']>;
                    try {
                        knownLibraries = apiHandler.getLibrariesAsArray(language as LanguageKey);
                    } catch {
                        knownLibraries = [];
                    }
                    const result = normaliseRequestLibraries(knownLibraries, language, libraries);
                    if (!result.ok) {
                        return {content: [{type: 'text', text: result.errorText}], isError: true};
                    }
                    storedLibs = result.libraries.map(l => ({id: l.id, ver: l.version}));
                }
                if (benchmark && !storedLibs.some(l => l.id === DEFAULT_BENCHMARK_LIB.name)) {
                    storedLibs.push({id: DEFAULT_BENCHMARK_LIB.name, ver: DEFAULT_BENCHMARK_LIB.ver});
                }
                const savedCompiler = {id: compiler, options: options || '', libs: storedLibs};
                const panes = benchmark
                    ? {
                          executors: [
                              {
                                  compiler: savedCompiler,
                                  // Shown, as in every other benchmark pane, so a failed build explains itself.
                                  compilerVisible: true,
                                  compilerOutputVisible: true,
                                  arguments: executeArgs ?? DEFAULT_BENCHMARK_ARGS,
                                  benchmark: {},
                              },
                          ],
                      }
                    : {compilers: [{...savedCompiler, ...(filters && {filters}), ...(tools.length > 0 && {tools})}]};
                let config: object;
                if (files?.length) {
                    const {languages} = apiHandler;
                    const main = {filename: mainSourceFilename(languages, language), contents: source ?? ''};
                    const project = {
                        buildSystem,
                        files: buildSystem ? files : [main, ...files],
                        buildSystemArgs,
                        outputFilename,
                    };
                    const {tree, sessions} = treeFromProject(languages, language, project);
                    config = {sessions, trees: [{...tree, ...panes}]};
                } else {
                    config = {sessions: [{id: 1, language, source, ...panes}]};
                }

                const {config: configStr, configHash} = getSafeHash(config);
                const result = await storageHandler.findUniqueSubhash(configHash);
                if (!result.alreadyPresent) {
                    await storageHandler.storeItem(
                        {
                            prefix: result.prefix,
                            uniqueSubHash: result.uniqueSubHash,
                            fullHash: configHash,
                            config: configStr,
                        },
                        req,
                    );
                }
                const url = `${baseUrl}${storageHandler.httpRootDir}z/${result.uniqueSubHash}`;
                return {content: [{type: 'text', text: JSON.stringify({url}, null, 2)}]};
            } catch (e) {
                return {
                    content: [{type: 'text', text: `Failed to create short URL: ${(e as Error).message}`}],
                    isError: true,
                };
            }
        },
    );

    server.tool(
        'get_shortlink_info',
        'Retrieve source and compiler config from a CE short URL. Compiler entries are returned in the ' +
            "`compile` tool's shape ({compiler, options, libraries:[{id, version}], filters, tools}); a compiler whose output other " +
            "compilers compile lists them as its `downstream`, each in the shape of `compile`'s `downstream`, except that " +
            "its filters and tools go in compile's own filters and tools. Benchmark " +
            'panes come back in `benchmarks`, each with its executeArgs, to compile with benchmark: true (but those in a project only run on the site). Projects ' +
            'with a build system come back in `projects`, in the shape build_project takes, and a multi-file ' +
            'session without one has its other `files` for compile. Anything else (executors outside projects, ' +
            'conformance views, other filters) is left out.',
        {
            id: z
                .string()
                .describe('Short link ID or full URL (e.g. "G38YP7eW4" or "https://godbolt.org/z/G38YP7eW4")'),
        },
        {
            title: 'Get Compiler Explorer short URL info',
            readOnlyHint: true,
            destructiveHint: false,
            openWorldHint: false,
        },
        async ({id}) => {
            // Extract the short id whether a full URL or a bare id was provided.
            const shortId = extractShortId(id);

            try {
                const result = await storageHandler.expandId(shortId);
                const config = JSON.parse(result.config);

                // Normalise old golden-layout format to modern sessions format.
                const normalizer = new ClientStateNormalizer();
                if (config.content) {
                    normalizer.fromGoldenLayout(config);
                } else {
                    const {normalized} = normalizer;
                    normalized.sessions = config.sessions ?? [];
                    normalized.trees = (config.trees ?? []).map((t: ClientStateTreeJson) => new ClientStateTree(t));
                    normalizer.fixFilesInTrees();
                }
                const {sessions, trees} = normalizer.normalized as {sessions: SavedSession[]; trees: ClientStateTree[]};

                // A tree's open files are sessions too, but are only repeats unless something else compiles them.
                const openInTree = new Set(
                    trees.flatMap(tree => tree.files.map(file => file.editorId).filter(id => id > 0)),
                );
                const isRepeat = (s: SavedSession) =>
                    openInTree.has(s.id ?? 0) && !s.compilers?.length && !s.executors?.length && !s.conformanceview;
                const fromTrees = trees.map(tree => fromTree(apiHandler.languages, tree));
                const projects = fromTrees.flatMap(({project}) => project ?? []);

                // Translate the saved-config compiler shape ({id, options, libs:[{id, ver}]})
                // into the same shape `compile` accepts ({compiler, options, libraries:[{id, version}]}).
                const friendly = {
                    sessions: [
                        ...sessions
                            .filter(s => !isRepeat(s))
                            .map(s => ({
                                language: s.language,
                                source: s.source,
                                compilers: (s.compilers ?? []).map(toCompileReady),
                                ...toBenchmarks(s.executors ?? []),
                            })),
                        ...fromTrees.flatMap(({session}) => session ?? []),
                    ],
                    ...(projects.length > 0 && {projects}),
                };
                return {content: [{type: 'text', text: JSON.stringify(friendly, null, 2)}]};
            } catch (e) {
                logger.warn(`MCP shortlink expand failed for ${shortId}:`, e);
                return {
                    content: [{type: 'text', text: `Short link "${shortId}" not found`}],
                    isError: true,
                };
            }
        },
    );
}
