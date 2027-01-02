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
import type {RequestHandlerExtra} from '@modelcontextprotocol/sdk/shared/protocol.js';
import type {ServerNotification, ServerRequest} from '@modelcontextprotocol/sdk/types.js';
import {z} from 'zod';

import {
    DEFAULT_BENCHMARK_ARGS,
    DEFAULT_BENCHMARK_LIB,
    findNoop,
    hardwareNote,
    linkedDebugLibrary,
    looksOptimised,
    looksOptimisedAway,
    parseBenchmarkJson,
    resultsNotice,
} from '../../../shared/benchmark-results.js';
import {splitArguments} from '../../../shared/common-utils.js';
import type {
    CompilationResult,
    CompilerBackendOptions,
    RequestStatus,
    UpstreamRequest,
} from '../../../types/compilation/compilation.interfaces.js';
import {canHandOn} from '../../../types/compiler.interfaces.js';
import {RuntimeToolType} from '../../../types/execution/execution.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../../types/features/filters.interfaces.js';
import type {LanguageKey} from '../../../types/languages.interfaces.js';
import {libraryBuildTypes} from '../../../types/libraries/libraries.interfaces.js';
import {ArtifactType, type ToolResult} from '../../../types/tool.interfaces.js';
import type {BaseCompiler, OnWaiting} from '../../base-compiler.js';
import {parseUserArguments} from '../../compilation/compilation-request-parser.js';
import type {ApiHandler} from '../../handlers/api.js';
import {CompileHandler, parseCompilerOptions} from '../../handlers/compile.js';
import {type LibraryRequest, normaliseRequestLibraries} from '../library-utils.js';
import {checkTools, toolsSchema} from '../tool-utils.js';
import {formatDisassemblyLine, truncateLines} from '../utils.js';

export const DEFAULT_MAX_ASM_LINES = 500;
const DEFAULT_MAX_STDOUT_LINES = 100;
const DEFAULT_MAX_STDERR_LINES = 100;

// Often enough that a client which resets its request timeout on progress waits for a long run, such as a benchmark,
// even with the TypeScript SDK's default timeout of a minute.
const PROGRESS_INTERVAL_MS = 10_000;

function describeStatus(status: RequestStatus): string {
    const queued = status.queueDepth ? `, ${status.queueDepth} queued` : '';
    switch (status.state) {
        case 'queued':
            return `Waiting for a compiler${queued}`;
        case 'compiling':
            return 'Compiling';
        case 'waiting-for-host':
            return `Waiting for a host to run on${queued}`;
        case 'running':
            return 'Running';
    }
}

/**
 * Run `work`, telling a client that asked for progress (by sending a progress token) how it is getting on every
 * PROGRESS_INTERVAL_MS. The progress is the seconds so far, and the message what the request is waiting for, which
 * `work` learns of by handing the `OnWaiting` it is given to the compile.
 */
export async function withProgress<T>(
    extra: RequestHandlerExtra<ServerRequest, ServerNotification>,
    work: (onWaiting?: OnWaiting) => Promise<T>,
): Promise<T> {
    const progressToken = extra._meta?.progressToken;
    if (progressToken === undefined) return work();
    const start = Date.now();
    let status: RequestStatus = {state: 'compiling'};
    const timer = setInterval(() => {
        const progress = Math.round((Date.now() - start) / 1000);
        extra
            .sendNotification({
                method: 'notifications/progress',
                params: {progressToken, progress, message: describeStatus(status)},
            })
            // Only fails once the server has disconnected, and then nobody is listening.
            .catch(() => clearInterval(timer));
    }, PROGRESS_INTERVAL_MS);
    try {
        return await work(watch =>
            watch?.(newStatus => {
                status = newStatus;
            }),
        );
    } finally {
        clearInterval(timer);
    }
}

type BinaryFilter = 'binary' | 'binaryObject';

/**
 * Work out which binary filters will really be applied, by running the compiler's own filter fixup on
 * a copy of the request's filters. The pipeline quietly drops a binary filter the compiler can't
 * honour and returns ordinary assembly, which an agent can't tell apart from what it asked for; and
 * the config flags aren't the whole story, as some compiler classes (llvm-mos) turn binary off
 * regardless, while others (TinyGo) always produce a binary. A filter the compiler keeps without the user's arguments
 * but not with them (`-E`, say) is dropped by the arguments, not the compiler.
 */
export function effectiveBinaryFilters(
    compiler: Pick<BaseCompiler, 'fixFiltersForCompiler'>,
    filters: Partial<Record<BinaryFilter, boolean>> | undefined,
    options: string[],
    backendOptions: CompilerBackendOptions,
): {applied: Record<BinaryFilter, boolean>; dropped: BinaryFilter | undefined; droppedByOptions: boolean} {
    const applyTo = (args: string[]) => {
        const probe: ParseFiltersAndOutputOptions = {...filters};
        compiler.fixFiltersForCompiler(probe, args, [], backendOptions);
        return {binary: !!probe.binary, binaryObject: !!probe.binaryObject};
    };
    const applied = applyTo(options);
    const dropped = (['binary', 'binaryObject'] as const).find(f => filters?.[f] && !applied[f]);
    const droppedByOptions = dropped !== undefined && options.length > 0 && applyTo([])[dropped];
    return {applied, dropped, droppedByOptions};
}

export function noBenchmarkSupport(language: string): string {
    return `Language "${language}" has no benchmark mode: it needs Google Benchmark, which only some languages (such as C++) have.`;
}

// Four significant figures is plenty for a timing, and keeps the JSON short.
function sig(value: number): number {
    return Number(value.toPrecision(4));
}

/**
 * What a benchmark run found, in the shape the tool returns: Google Benchmark's results (decoded from the artifact the
 * benchmark pane reads) and the warnings the pane would show beside them. Times are nanoseconds per iteration; with
 * repetitions they are medians, and the stddevs are over the repetitions.
 */
export function summariseBenchmark(
    result: CompilationResult,
    userArguments: string,
): {benchmark?: Record<string, unknown>; warnings: string[]} {
    // A project build nests the execution under execResult; an execution-only compile returns it directly. Neither is
    // there if the build failed, and then buildResult says why.
    const exec = result.execResult ?? (result.didExecute ? result : undefined);
    if (!exec) return {warnings: []};
    const artifact = exec.artifacts?.find(a => a.type === ArtifactType.googlebenchmarkjson);
    // A sub-server's JSON is only as well formed as it chooses to be.
    const parsed =
        typeof artifact?.content === 'string'
            ? parseBenchmarkJson(Buffer.from(artifact.content, 'base64').toString('utf8'))
            : undefined;
    const rows = parsed?.rows ?? [];

    const warnings: string[] = [];
    const notice = resultsNotice(exec, !!artifact, rows.length);
    if (notice) warnings.push(notice);
    if (!looksOptimised(userArguments)) {
        warnings.push('The options have no optimisation flag such as -O2, so this times an unoptimised build.');
    }
    if (parsed && rows.length > 0 && linkedDebugLibrary(parsed.context)) {
        warnings.push(
            'This ran with a Debug build of Google Benchmark, usually because the compiler has no Release one. ' +
                'Most timings are unaffected, but calls into the library, such as PauseTiming, are slower.',
        );
    }
    const noop = findNoop(rows);
    const optimisedAway = rows.filter(row => looksOptimisedAway(row, noop)).map(row => row.name);
    if (optimisedAway.length > 0) {
        warnings.push(
            `Within 1.5x of the Noop benchmark, so probably optimised away: ${optimisedAway.join(', ')}. ` +
                'benchmark::DoNotOptimize on the result would keep it.',
        );
    }
    const hardware = hardwareNote(parsed?.hardware);
    if (hardware) warnings.push(hardware);
    if (!parsed) return {warnings};

    const results = rows.map(row => {
        const hw = row.hardware;
        let hardwarePerIteration: Record<string, number> | undefined;
        if (hw?.kind === 'counts') {
            hardwarePerIteration = {};
            for (const [id, count] of hw.counts) hardwarePerIteration[id] = sig((count / hw.cpuNs) * row.cpuTime);
        }
        return {
            name: row.name,
            cpuTimeNs: sig(row.cpuTime),
            realTimeNs: sig(row.realTime),
            ...(row.cpuStddev !== undefined && {cpuStddevNs: sig(row.cpuStddev)}),
            ...(row.realStddev !== undefined && {realStddevNs: sig(row.realStddev)}),
            ...(row.iterations !== undefined && {iterations: row.iterations}),
            ...(Object.keys(row.counters).length > 0 && {counters: {...row.counters}}),
            ...(hardwarePerIteration && {hardwarePerIteration}),
            ...(hw?.kind === 'counts' && hw.approximate && {hardwareApproximate: true}),
            ...(hw?.kind === 'unavailable' && {hardwareUnavailable: hw.reason}),
        };
    });
    const {cpuModel, numCpus, libraryBuildType} = parsed.context;
    return {benchmark: {cpuModel, numCpus, libraryBuildType, results}, warnings};
}

export const librariesSchema = z.array(
    z.object({
        id: z.string().describe('Library ID from list_libraries (e.g. "boost").'),
        version: z.string().describe('Version id ("188") OR human form ("1.88.0") — both accepted.'),
        buildType: z
            .enum(libraryBuildTypes)
            .optional()
            .describe(
                'Prebuilt package to link (default Debug). Release is optimised, keeps -g, and the library is reported as unavailable if it has no Release package for the compiler (MSVC uses Debug instead).',
            ),
    }),
);

/** The output filters every kind of build takes. */
export const asmFilters = {
    intel: z.boolean().optional().describe('Use Intel assembly syntax (default: true)'),
    demangle: z.boolean().optional().describe('Demangle symbol names (default: true)'),
    directives: z.boolean().optional().describe('Filter assembler directives (default: true)'),
    commentOnly: z.boolean().optional().describe('Filter comment-only lines (default: true)'),
    labels: z.boolean().optional().describe('Filter unused labels (default: true)'),
    libraryCode: z.boolean().optional().describe('Filter library code (default: false)'),
    trim: z.boolean().optional().describe('Trim whitespace (default: false)'),
};

/** The filters for disassembling what was compiled, which a project build always does. */
export const disassemblyFilters = {
    binary: z
        .boolean()
        .optional()
        .describe(
            'Link to an executable and disassemble it; asm lines become `address: opcode bytes  ' +
                'instruction` (default: false). Needs `supportsBinary` from list_compilers.',
        ),
    binaryObject: z
        .boolean()
        .optional()
        .describe(
            'Compile to an object file (no link) and disassemble it; same line format as `binary` ' +
                '(default: false). Needs `supportsBinaryObject` from list_compilers.',
        ),
};

export const outputCaps = {
    maxAsmLines: z
        .number()
        .int()
        .positive()
        .optional()
        .describe(`Cap asm output (default ${DEFAULT_MAX_ASM_LINES} lines).`),
    maxStdoutLines: z
        .number()
        .int()
        .positive()
        .optional()
        .describe(`Cap each stdout stream — compile and execute separately (default ${DEFAULT_MAX_STDOUT_LINES}).`),
    maxStderrLines: z
        .number()
        .int()
        .positive()
        .optional()
        .describe(`Cap each stderr stream — compile and execute separately (default ${DEFAULT_MAX_STDERR_LINES}).`),
};

export const filesSchema = z
    .array(
        z.object({
            filename: z.string().describe('File name, or a path relative to the project directory (e.g. "src/util.h")'),
            contents: z.string(),
        }),
    )
    .refine(files => new Set(files.map(file => file.filename)).size === files.length, 'Each file needs its own name');

export function toolError(text: string) {
    return {content: [{type: 'text' as const, text}], isError: true};
}

/** The libraries, with their versions as ids, or an error saying which one isn't known. */
export function libraryRequests(apiHandler: ApiHandler, language: string, libraries: LibraryRequest[] | undefined) {
    if (!libraries || libraries.length === 0) return {ok: true as const, libraries: []};
    let knownLibraries: ReturnType<ApiHandler['getLibrariesAsArray']>;
    try {
        knownLibraries = apiHandler.getLibrariesAsArray(language as LanguageKey);
    } catch {
        knownLibraries = [];
    }
    return normaliseRequestLibraries(knownLibraries, language, libraries);
}

type OutputCaps = {maxAsmLines?: number; maxStdoutLines?: number; maxStderrLines?: number};

/** The exit code and capped output of one part of a result, such as its execution or a build step. */
export function cappedStreams(
    part: Pick<CompilationResult, 'code' | 'stdout' | 'stderr'>,
    {maxStdoutLines = DEFAULT_MAX_STDOUT_LINES, maxStderrLines = DEFAULT_MAX_STDERR_LINES}: OutputCaps,
) {
    const stdout = truncateLines(part.stdout, maxStdoutLines);
    const stderr = truncateLines(part.stderr, maxStderrLines);
    return {
        truncated: stdout.truncated || stderr.truncated,
        output: {
            code: part.code,
            stdout: stdout.text,
            stderr: stderr.text,
            ...(stdout.truncated && {stdoutTruncated: true, stdoutTotalLines: stdout.totalLines}),
            ...(stderr.truncated && {stderrTruncated: true, stderrTotalLines: stderr.totalLines}),
        },
    };
}

/** What each tool printed, capped like the other output, and the source it suggests if it changed any. */
export function toolOutputs(results: ToolResult[] | undefined, caps: OutputCaps) {
    const tools = (results ?? []).map(result => ({result, ...cappedStreams(result, caps)}));
    return {
        truncated: tools.some(tool => tool.truncated),
        output: tools.map(({result: {id, sourcechanged, newsource}, output}) => ({
            id,
            ...output,
            ...(sourcechanged && {newSource: newsource}),
        })),
    };
}

export const CAPPED_HINT =
    'Some output was capped. Raise maxAsmLines / maxStdoutLines / maxStderrLines to retrieve more.';

/** The compiler asked for, or the language's default, or an error saying why there isn't one. */
export function resolveCompiler(
    compileHandler: CompileHandler,
    apiHandler: ApiHandler,
    language: string,
    compilerId: string | undefined,
): {ok: true; id: string; compiler: BaseCompiler} | {ok: false; errorText: string} {
    const id = compilerId ?? apiHandler.getDefaultCompilerFor(language as LanguageKey);
    if (!id) {
        return {
            ok: false,
            errorText: `No compiler specified and no default compiler available for language "${language}". Call list_languages to see available languages, or list_compilers to find a valid compiler id.`,
        };
    }
    const compiler = compileHandler.findCompiler(language as LanguageKey, id);
    if (!compiler) {
        return {
            ok: false,
            errorText: `Compiler "${id}" not found for language "${language}". Call list_compilers with this language to find a valid id.`,
        };
    }
    return {ok: true, id, compiler};
}

/** Like the benchmark pane, link Google Benchmark optimised (#9673), keeping a version the caller chose. */
function withBenchmarkLibrary(requested: LibraryRequest[]): LibraryRequest[] {
    const own = requested.find(lib => lib.id === DEFAULT_BENCHMARK_LIB.name);
    return own
        ? requested.map(lib => (lib === own ? {...lib, buildType: 'Release' as const} : lib))
        : [...requested, {id: DEFAULT_BENCHMARK_LIB.name, version: DEFAULT_BENCHMARK_LIB.ver, buildType: 'Release'}];
}

export function registerCompileTool(server: McpServer, compileHandler: CompileHandler, apiHandler: ApiHandler): void {
    server.tool(
        'compile',
        'Compile source code and return assembly output, stdout, and stderr. Set filters.binary or ' +
            'filters.binaryObject to get the disassembled binary (with addresses and opcode bytes) instead ' +
            "of the compiler's assembly output. To time code, set benchmark rather than execute: it runs a " +
            'Google Benchmark program on dedicated benchmark hosts and returns its parsed results.',
        {
            source: z.string().describe('Source code to compile'),
            language: z.string().describe('Language ID (e.g. "c++", "c", "rust", "python")'),
            files: filesSchema
                .optional()
                .describe(
                    'Other files to put beside the source, such as headers it includes. To build several source ' +
                        'files together, use build_project.',
                ),
            compiler: z
                .string()
                .optional()
                .describe(
                    'Compiler ID from list_compilers (e.g. "g161"). If omitted, uses the language\'s ' +
                        '`defaultCompiler` from list_languages.',
                ),
            options: z.string().optional().describe('Compiler flags (e.g. "-O2 -std=c++20 -Wall")'),
            execute: z
                .boolean()
                .optional()
                .describe(
                    'Run the program instead of returning assembly. `asm` becomes empty; runtime output goes to ' +
                        'top-level `stdout`/`stderr`; compile diagnostics move to `buildResult.stdout`/`stderr`.',
                ),
            stdin: z.string().optional().describe('Standard input for execution (requires execute=true)'),
            executeArgs: z
                .string()
                .optional()
                .describe(
                    'Command-line arguments for the program when it runs (e.g. "--benchmark_filter=BM_sort"). With ' +
                        `benchmark, these replace the default "${DEFAULT_BENCHMARK_ARGS}".`,
                ),
            benchmark: z
                .boolean()
                .optional()
                .describe(
                    'Run the program under Google Benchmark on the dedicated benchmark hosts, as the Benchmark pane ' +
                        'does; implies execute. The source must be a Google Benchmark program (BENCHMARK(...) and ' +
                        'BENCHMARK_MAIN(); the library is linked for you, as a Release build). Results come back in ' +
                        '`benchmark` (times in ns per iteration, medians over repetitions) with any `warnings`, such ' +
                        'as a missing -O flag or a benchmark that was optimised away. A run can take a few minutes with ' +
                        'queueing; send a progress token to hear how it is getting on.',
                ),
            filters: z
                .object({
                    ...asmFilters,
                    ...disassemblyFilters,
                })
                .optional()
                .describe('Output filters'),
            libraries: librariesSchema.optional().describe('Libraries to link.'),
            downstream: z
                .object({
                    compiler: z
                        .string()
                        .optional()
                        .describe("Compiler ID (default: the hand-off language's `defaultCompiler`)."),
                    options: z
                        .string()
                        .optional()
                        .describe("Compiler flags (default: the first compiler's `handoffOptions`)."),
                    libraries: librariesSchema
                        .optional()
                        .describe("Libraries to link (default: the first compiler's `handoffLibraries`)."),
                })
                .optional()
                .describe(
                    "Compile the output of the first compiler (e.g. cppfront's C++) with a second one, in the " +
                        "first compiler's `handoffLanguage` from list_compilers (or, for one with `handoffFromOptions`, " +
                        "the language its options pick: -E's source language, -emit-llvm's LLVM IR, or a WASI SDK clang's WebAssembly otherwise). execute, benchmark, stdin, " +
                        'executeArgs, filters and the caps then apply to the second compile, and its result is ' +
                        'returned; if the first compile fails, its errors are returned instead.',
                ),
            tools: toolsSchema
                .optional()
                .describe(
                    "Tools to run too, such as clang-tidy or llvm-mca: list_tools gives the compiler's. Their output " +
                        'comes back in `tools`. With a downstream, they run on the second compile. Not with execute ' +
                        'or benchmark.',
                ),
            ...outputCaps,
        },
        {
            // The CE compile service is stateless from the connector's point of view: no
            // user-visible data is mutated, and `execute=true` runs the program in an
            // ephemeral sandbox whose effects don't escape the call. Hence readOnlyHint.
            title: 'Compile (and optionally execute) source code',
            readOnlyHint: true,
            destructiveHint: false,
            openWorldHint: false,
        },
        async (
            {
                source,
                language,
                files = [],
                compiler: compilerId,
                options,
                execute,
                stdin,
                executeArgs,
                benchmark,
                filters,
                libraries,
                downstream,
                tools = [],
                maxAsmLines,
                maxStdoutLines,
                maxStderrLines,
            },
            extra,
        ) => {
            // Normalise library versions: accept either the version id ("188") or the
            // human form ("1.88.0"). Surface unknown-library / unknown-version errors
            // here, rather than letting the compile pipeline fail opaquely.
            if (executeArgs !== undefined && !execute && !benchmark) {
                return {
                    content: [
                        {type: 'text', text: 'executeArgs needs execute or benchmark: nothing runs without them.'},
                    ],
                    isError: true,
                };
            }
            if (tools.length > 0 && (execute || benchmark)) {
                return toolError("Tools don't run with execute or benchmark. Make a separate call for them.");
            }
            // With a downstream, benchmarking is the second compile's business.
            if (benchmark && !downstream) {
                if (!apiHandler.languages[language as LanguageKey]?.supportsBenchmark) {
                    return toolError(noBenchmarkSupport(language));
                }
                libraries = withBenchmarkLibrary(libraries ?? []);
            }
            const normalisedLibraries = libraryRequests(apiHandler, language, libraries);
            if (!normalisedLibraries.ok) return toolError(normalisedLibraries.errorText);

            const resolved = resolveCompiler(compileHandler, apiHandler, language, compilerId);
            if (!resolved.ok) return toolError(resolved.errorText);
            const {id: resolvedCompilerId, compiler: baseCompiler} = resolved;

            // What gets compiled: the source with the first compiler, or with a downstream, its hand-off with the second.
            let target: {
                compiler: BaseCompiler;
                id: string;
                options: string;
                libraries: LibraryRequest[];
                upstream?: UpstreamRequest;
            } = {
                compiler: baseCompiler,
                id: resolvedCompilerId,
                options: options || '',
                libraries: normalisedLibraries.libraries,
            };
            if (downstream) {
                const info = baseCompiler.getInfo();
                if (!canHandOn(info))
                    return toolError(
                        `Compiler "${resolvedCompilerId}" doesn't hand on its output. \`handoffLanguage\` and \`handoffFromOptions\` in list_compilers show which compilers do.`,
                    );
                // The compiler's configured options come first, as in the compilation.
                const lang = baseCompiler.getHandoffLanguage([
                    ...splitArguments(info.options),
                    ...splitArguments(options || ''),
                ]);
                if (typeof lang !== 'string') return toolError(`Compiler "${resolvedCompilerId}": ${lang.error}.`);
                if (baseCompiler.getRemote())
                    return toolError(
                        `Compiler "${resolvedCompilerId}" runs on another server, so its output can't be handed on.`,
                    );
                const nextId = downstream.compiler ?? apiHandler.getDefaultCompilerFor(lang as LanguageKey);
                // findCompiler falls back to other languages, which the hand-off can't be.
                const found = nextId ? compileHandler.findCompiler(lang as LanguageKey, nextId) : undefined;
                const next = found?.lang.id === lang ? found : undefined;
                if (!nextId || !next)
                    return toolError(
                        `${nextId ? `Compiler "${nextId}" not found` : 'No downstream compiler given and no default'} for language "${lang}", which "${resolvedCompilerId}" hands on. Call list_compilers with this language to find a valid id.`,
                    );
                if (benchmark && !apiHandler.languages[lang as LanguageKey]?.supportsBenchmark)
                    return toolError(noBenchmarkSupport(lang));
                const requested = downstream.libraries ?? info.handoffLibraries ?? [];
                const nextLibraries = libraryRequests(
                    apiHandler,
                    lang,
                    benchmark ? withBenchmarkLibrary(requested) : requested,
                );
                if (!nextLibraries.ok) return toolError(nextLibraries.errorText);
                target = {
                    compiler: next,
                    id: nextId,
                    options: downstream.options ?? info.handoffOptions ?? '',
                    libraries: nextLibraries.libraries,
                    upstream: {
                        compiler: resolvedCompilerId,
                        lang: language,
                        source,
                        files,
                        options: {
                            userArguments: options || '',
                            compilerOptions: {},
                            filters: {},
                            tools: [],
                            libraries: normalisedLibraries.libraries,
                            executeParameters: {args: [], stdin: '', runtimeTools: []},
                        },
                    },
                };
            }

            const toolsError = checkTools(apiHandler, target.compiler, tools, false);
            if (toolsError) return toolError(toolsError);

            const body = {
                source: target.upstream ? '' : source,
                options: {
                    userArguments: target.options,
                    compilerOptions: {
                        executorRequest: !!(execute || benchmark),
                        ...(target.upstream && {upstream: target.upstream}),
                    },
                    filters: filters || {},
                    tools,
                    libraries: target.libraries,
                    executeParameters: {
                        args: executeArgs ?? (benchmark ? DEFAULT_BENCHMARK_ARGS : ''),
                        stdin: stdin || '',
                        runtimeTools: benchmark ? [{name: RuntimeToolType.googlebenchmark, options: []}] : [],
                    },
                },
            };

            const binaryFilters = effectiveBinaryFilters(
                target.compiler,
                filters,
                parseUserArguments(body.options.userArguments),
                parseCompilerOptions(body.options.compilerOptions),
            );
            if (binaryFilters.droppedByOptions) {
                return {
                    content: [
                        {
                            type: 'text',
                            text: `The options turn filters.${binaryFilters.dropped} off for compiler "${target.id}", as -E does, so the compile would not produce that output. Remove the option or the filter.`,
                        },
                    ],
                    isError: true,
                };
            }
            if (binaryFilters.dropped) {
                const flag = binaryFilters.dropped === 'binary' ? 'supportsBinary' : 'supportsBinaryObject';
                return {
                    content: [
                        {
                            type: 'text',
                            text: `Compiler "${target.id}" cannot produce filters.${binaryFilters.dropped} output. Pick another compiler; \`${flag}\` in list_compilers shows which ones should.`,
                        },
                    ],
                    isError: true,
                };
            }

            try {
                // A remote-hosted compiler (on a Windows box, say) is sent the request by compileHere. `CompilationResult`
                // describes the wire shape, which is wider than what a local compile() hands back (`asm` may be a
                // string there); the JSON a sub-server returns is the narrow one too, so line up with that.
                const result: Awaited<ReturnType<typeof baseCompiler.compile>> = await withProgress(
                    extra,
                    async onWaiting => {
                        const parsed = CompileHandler.parseRequestReusable(true, {}, body, target.compiler);
                        // With a downstream, the files belong to the first compile.
                        return compileHandler.compileHere(
                            target.compiler,
                            parsed,
                            target.upstream ? [] : files,
                            onWaiting,
                        );
                    },
                );

                const caps = {maxStdoutLines, maxStderrLines};
                const disassembled = binaryFilters.applied.binary || binaryFilters.applied.binaryObject;
                const asm = truncateLines(
                    result.asm,
                    maxAsmLines ?? DEFAULT_MAX_ASM_LINES,
                    disassembled ? formatDisassemblyLine : undefined,
                );
                const streams = cappedStreams(result, caps);
                let truncated = asm.truncated || streams.truncated;

                const {code, ...topLevel} = streams.output;
                const output: Record<string, unknown> = {
                    code,
                    asm: asm.text,
                    ...topLevel,
                    ...(asm.truncated && {asmTruncated: true, asmTotalLines: asm.totalLines}),
                };

                // In execute mode, the top-level stdout/stderr is the program's runtime output (or a
                // generic "Build failed" wrapper). The actual compile diagnostics live on buildResult.
                // Surface them whenever present so an agent can debug execute-mode build failures —
                // the silent "Build failed" with empty stderr was the worst friction point reported.
                if (result.buildResult) {
                    const build = cappedStreams(result.buildResult, caps);
                    truncated ||= build.truncated;
                    output.buildResult = build.output;
                }

                if (result.execResult) {
                    const exec = cappedStreams(result.execResult, caps);
                    truncated ||= exec.truncated;
                    output.execResult = {...exec.output, didExecute: result.execResult.didExecute};
                }

                if (tools.length > 0) {
                    const ran = toolOutputs(result.tools, caps);
                    truncated ||= ran.truncated;
                    output.tools = ran.output;
                }

                if (benchmark) {
                    const summary = summariseBenchmark(result, body.options.userArguments);
                    if (summary.benchmark) output.benchmark = summary.benchmark;
                    if (summary.warnings.length > 0) output.warnings = summary.warnings;
                }

                if (truncated) output.hint = CAPPED_HINT;

                return {content: [{type: 'text', text: JSON.stringify(output, null, 2)}]};
            } catch (e) {
                return {
                    content: [{type: 'text', text: `Compilation error: ${(e as Error).message}`}],
                    isError: true,
                };
            }
        },
    );
}
