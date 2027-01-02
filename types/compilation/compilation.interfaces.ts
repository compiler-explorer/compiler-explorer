// Copyright (c) 2022, Compiler Explorer Authors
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

import {BuildEnvDownloadInfo} from '../../lib/buildenvsetup/buildenv.interfaces.js';
import {IAsmParser} from '../../lib/parsers/asm-parser.interfaces.js';
import type {GccDumpViewSelectedPass} from '../../static/panes/gccdump-view.interfaces.js';
import {OptRemark} from '../../static/panes/opt-view.interfaces.js';
import type {PPOptions} from '../../static/panes/pp-view.interfaces.js';
import {suCodeEntry} from '../../static/panes/stack-usage-view.interfaces.js';
import {ParsedAsmResultLine} from '../asmresult/asmresult.interfaces.js';
import {CompilerInfo} from '../compiler.interfaces.js';
import {PossibleArguments} from '../compiler-arguments.interfaces.js';
import {Diagnostic} from '../diagnostics/diagnostics.interfaces.js';
import {BasicExecutionResult, ConfiguredRuntimeTools} from '../execution/execution.interfaces.js';
import {ParseFiltersAndOutputOptions} from '../features/filters.interfaces.js';
import {InstructionSet} from '../instructionsets.js';
import {SelectedLibraryVersion} from '../libraries/libraries.interfaces.js';
import {AstResultLine, ResultLine} from '../resultline/resultline.interfaces.js';
import {Artifact, ToolResult} from '../tool.interfaces.js';
import {CFGResult} from './cfg.interfaces.js';
import {ClangirBackendOptions} from './clangir.interfaces.js';
import {ConfiguredOverrides} from './compiler-overrides.interfaces.js';
import {LLVMIrBackendOptions} from './ir.interfaces.js';
import type {LeanCOptions} from './lean-c.interfaces.js';
import {OptPipelineBackendOptions, OptPipelineOutput} from './opt-pipeline-output.interfaces.js';
import {YulBackendOptions} from './yul.interfaces.js';

export type ActiveTool = {
    id: string;
    args: string[];
    stdin: string;
};

// A tool as a request gives it: args may be a single string, and args and stdin may be left out.
export type LegacyCompatibleActiveTool = {
    id: string;
    args?: string | string[];
    stdin?: string;
};

export type UnparsedExecutionParams = {
    args?: string | string[];
    stdin?: string;
    runtimeTools?: ConfiguredRuntimeTools;
};

export type ExecutionParams = {
    args?: string[];
    stdin?: string;
    runtimeTools?: ConfiguredRuntimeTools;
};

export type LibsAndOptions = {
    libraries: SelectedLibraryVersion[];
    options: string[];
};

export type GccDumpFlags = {
    gimpleFe: boolean;
    address: boolean;
    alias: boolean;
    slim: boolean;
    raw: boolean;
    details: boolean;
    stats: boolean;
    blocks: boolean;
    vops: boolean;
    lineno: boolean;
    uid: boolean;
    all: boolean;
};

export type GccDumpOptions = {
    opened: boolean;
    pass?: GccDumpViewSelectedPass;
    treeDump?: boolean;
    rtlDump?: boolean;
    ipaDump?: boolean;
    dumpFlags?: GccDumpFlags;
    libraryFunctions?: boolean;
};

export type GccDumpOutput = {
    all: GccDumpViewSelectedPass[];
    selectedPass: GccDumpViewSelectedPass | null;
    currentPassOutput: string;
    syntaxHighlight: boolean;
    // Maps a pass's filename_suffix to its (header-trimmed) dump content. Populated when all
    // passes are dumped and read at once (removeEmptyGccDump compilers). For libgccjit-based
    // compilers this will be an empty object (they still recompile per pass selection).
    passDumps: Record<string, string>;
};

export type CompilerBackendOptions = {
    executorRequest?: boolean;
    skipAsm?: boolean;
    producePp?: PPOptions | null;
    produceAst?: boolean;
    produceGccDump?: GccDumpOptions;
    produceStackUsageInfo?: boolean;
    produceOptInfo?: boolean;
    produceCfg?: {asm: boolean; ir: boolean} | false;
    produceGnatDebugTree?: boolean;
    produceGnatDebug?: boolean;
    produceIr?: LLVMIrBackendOptions | null;
    produceClangir?: ClangirBackendOptions | null;
    produceOptPipeline?: OptPipelineBackendOptions | null;
    produceRustMirOptPipeline?: boolean;
    produceDevice?: boolean;
    produceRustMir?: boolean;
    produceRustMacroExp?: boolean;
    produceRustHir?: boolean;
    produceHaskellCore?: boolean;
    produceHaskellStg?: boolean;
    produceHaskellCmm?: boolean;
    produceMachIr?: boolean;
    produceLeanC?: LeanCOptions | null;
    produceClojureMacroExp?: boolean;
    produceYul?: YulBackendOptions | null;
    produceHandoff?: boolean;
    // Files of the request to compile as translation units of their own, and link with the source.
    extraUnits?: string[];
    // The compile whose hand-off is this compile's source and files, as that compile's own request.
    upstream?: UpstreamRequest;
    cmakeArgs?: string;
    customOutputFilename?: string;
    overrides?: ConfiguredOverrides;
    // Whether output is shown on a dark background, so colours made for one suit it better. Only sent to compilers
    // with `supportsDarkBackgroundColours`, and ignored by any other.
    darkBackgroundColours?: boolean;
    // JSON requests may set these directly; the text and query-string forms spell them as flags instead.
    filterAnsi?: boolean;
    skipPopArgs?: boolean;
    // The current name for cmakeArgs, which works for any build system.
    buildSystemArgs?: string;
};

export type CompilationRequestOptions = {
    userArguments: string;
    compilerOptions: CompilerBackendOptions;
    executeParameters: UnparsedExecutionParams;
    filters: ParseFiltersAndOutputOptions;
    tools: ActiveTool[];
    libraries: SelectedLibraryVersion[];
};

// Carefully chosen for backwards compatibility
// Compilation will imply exec (this is important for backward compatibility, though there is a world in which it could
// be desirable to only bypass a compilation cache and not the execution pass)
export enum BypassCache {
    None = 0,
    Compilation = 1,
    Execution = 2,
}

export function bypassCompilationCache(value: BypassCache) {
    return value === BypassCache.Compilation;
}

export function bypassExecutionCache(value: BypassCache) {
    return value === BypassCache.Compilation || value === BypassCache.Execution;
}

export type CompilationRequest = {
    source: string;
    compiler: string;
    options: CompilationRequestOptions;
    lang: string | null;
    files: FiledataPair[];
    bypassCache?: BypassCache;
};

/**
 * A compile request, with what finds its compiler, whose output another compile takes as its input: its hand-off, or
 * with `output: 'displayed'` its asm as shown, for consumers that analyse rather than recompile it.
 */
export type UpstreamRequest = Pick<CompilationRequest, 'source' | 'compiler' | 'options'> &
    Partial<Pick<CompilationRequest, 'lang' | 'files'>> & {output?: UpstreamOutput};

/** Which output of an upstream compile a downstream takes. */
export type UpstreamOutput = 'handoff' | 'displayed';

export type PPOutput = {
    numberOfLinesFiltered: number;
    output: string;
};

/** A compiler's intermediate output, for another compiler to take as its input. */
export type Handoff =
    | {
          /** The CE language id of the files. */
          lang: string;
          files: FiledataPair[];
          mainFile: string;
          /**
           * Files to compile as translation units of their own, and link with the main file. Requesters don't get
           * their contents: the server adds them to a compile that names this one as its upstream.
           */
          extraUnits?: string[];
          /** Changes when the extra units, or the support files kept with them (e.g. a runtime's headers), do. */
          extraUnitsDigest?: string;
          /**
           * Where the main file's lines came from: for each line, the line of the compiled source `file` (as the
           * hand-off names it, e.g. in #line directives), or null.
           */
          lineSources?: {file: string; lines: (number | null)[]};
      }
    | {error: string};

export type CompilationResult = {
    code: number;
    timedOut: boolean;
    okToCache?: boolean;
    buildResult?: BuildResult;
    buildsteps?: BuildStep[];
    inputFilename?: string;
    // Temp hack until we get all code to agree on type of asm
    asm?: ParsedAsmResultLine[] | string;
    asmSize?: number;
    devices?: Record<string, CompilationResult>;
    stdout: ResultLine[];
    stderr: ResultLine[];
    diagnostics?: Diagnostic[];
    truncated?: boolean;
    didExecute?: boolean;
    validatorTool?: boolean;
    executableFilename?: string;
    // Set while post-processing a project build, whose artifact is already the binary to disassemble.
    objdumpInputFilename?: string;
    execResult?: CompilationResult;
    gnatDebugOutput?: ResultLine[];
    gnatDebugTreeOutput?: ResultLine[];
    tools?: ToolResult[];
    dirPath?: string;
    compilationOptions?: string[];
    downloads?: BuildEnvDownloadInfo[];
    gccDumpOutput?: GccDumpOutput;
    languageId?: string;
    handoff?: Handoff;
    asmKeywordTypes?: string[];
    result?: CompilationResult; // cmake inner result

    ppOutput?: PPOutput;

    optOutput?: OptRemark[];
    optPath?: string;

    stackUsageOutput?: suCodeEntry[];
    stackUsagePath?: string;

    astOutput?: AstResultLine[];

    irOutput?: {
        asm: ParsedAsmResultLine[];
        cfg?: CFGResult;
    } & Pick<CompilationResult, 'code' | 'compilationOptions'>;
    clangirOutput?: ResultLine[];

    optPipelineOutput?: OptPipelineOutput;
    rustMirOptPipelineOutput?: OptPipelineOutput;

    cfg?: CFGResult;

    rustMirOutput?: ResultLine[];
    rustMacroExpOutput?: WithOptions<ResultLine[]>;
    rustHirOutput?: WithOptions<ResultLine[]>;

    haskellCoreOutput?: ResultLine[];
    haskellStgOutput?: ResultLine[];
    haskellCmmOutput?: ResultLine[];
    machIrOutput?: ParsedAsmResultLine[];
    leanCOutput?: ResultLine[];
    jvmBytecodeOutput?: ParsedAsmResultLine[];

    clojureMacroExpOutput?: ResultLine[];

    yulOutput?: ResultLine[];

    forceBinaryView?: boolean;

    artifacts?: Artifact[];

    hints?: string[];

    retreivedFromCache?: boolean;
    retreivedFromCacheTime?: number;
    buildEnvSetupTime?: number;
    packageDownloadAndUnzipTime?: number;
    packageStoreTime?: number;
    packageStoreFailed?: boolean;
    execTime?: number;
    processExecutionResultTime?: number;
    objdumpTime?: number;
    parsingTime?: number;
    queueTime?: number;

    instructionSet?: InstructionSet;

    popularArguments?: PossibleArguments;

    s3Key?: string; // Cache key hash for S3 storage reference

    networkError?: boolean; // True when the result was produced by a network/transport failure (not a compiler error)
};

export type ExecutionOptions = {
    timeoutMs?: number;
    // What is running under `timeoutMs`, so that the message on timing out can say so.
    timeoutSubject?: 'compilation' | 'execution';
    maxErrorOutput?: number;
    env?: Record<string, string>;
    wrapper?: any;
    // Arguments for the wrapper, before the command it wraps.
    wrapperArgs?: string[];
    maxOutput?: number;
    ldPath?: string[];
    appHome?: string;
    customCwd?: string;
    createAndUseTempDir?: boolean;
    // Stdin
    input?: any;
    killChild?: () => void;
    /** Optional live streaming callbacks invoked as UTF-8 chunks arrive from the child process. */
    onStdoutChunk?: (chunk: string) => void;
    onStderrChunk?: (chunk: string) => void;
};

export type ExecutionOptionsWithEnv = ExecutionOptions & {env: Record<string, string>};

export type DemanglerExecutionOptions = ExecutionOptions & {
    // List of symbols to demangle - don't scan the input.
    overrideSymbols?: string[];
    // Don't apply translations to the input - return it as-is.
    skipTranslation?: boolean;
    // Characters that can continue an identifier: a symbol directly followed by one is left untranslated.
    identifierChar?: RegExp;
};

export type BuildResult = CompilationResult & {
    downloads: BuildEnvDownloadInfo[];
    executableFilename: string;
    compilationOptions: string[];
    preparedLdPaths?: string[];
    defaultExecOptions?: ExecutionOptions;
    stdout: ResultLine[];
    stderr: ResultLine[];
    code: number;
};

export type Arch = 'x86' | 'x86_64' | null;

export type BuildStep = BasicExecutionResult & {
    compilationOptions: string[];
    step: string;
};

// The compiler settings a tool may read. Add a field here when a tool needs it.
export type ToolCompilerInfo = Pick<
    CompilerInfo,
    | 'id'
    | 'exe'
    | 'options'
    | 'lang'
    | 'instructionSet'
    | 'includePath'
    | 'libPath'
    | 'envVars'
    | 'group'
    | 'compilerType'
>;

export type CompilationInfo = Omit<CacheKey, 'compiler'> &
    CompilationResult & {
        mtime: Date | null;
        compiler: ToolCompilerInfo;
        args: string[];
        options: string[];
        outputFilename: string;
        executableFilename: string;
        asmParser: IAsmParser;
        inputFilename?: string;
        dirPath?: string;
        preparedLdPaths?: string[];
        execOptions?: ExecutionOptions;
    };

export type CompilationCacheKey = {
    mtime: any;
    compiler: any;
    args: string[];
    options: ExecutionOptions;
};

export type CacheKeyCompiler = {id: string};

export type SingleFileCacheKey = {
    compiler: CacheKeyCompiler;
    source: string;
    options: string[];
    backendOptions: CompilerBackendOptions;
    filters?: any;
    tools: any[];
    libraries: SelectedLibraryVersion[];
    files: FiledataPair[];
};

export type CmakeCacheKey = Omit<SingleFileCacheKey, 'tools'> & {
    compiler: CacheKeyCompiler;
    files: FiledataPair[];
    api: string;
};

export type CacheKey = SingleFileCacheKey | CmakeCacheKey;

export type FiledataPair = {
    filename: string;
    contents: string;
};

export type BufferOkFunc = (buffer: Buffer) => boolean;

// Maximum safe WebSocket message size for AWS API Gateway and ALB
// AWS API Gateway has a 32 KiB frame size limit for WebSocket messages
// We use 31 KiB as a conservative threshold to account for protocol overhead
export const WEBSOCKET_SIZE_THRESHOLD = 31 * 1024;

// TTL for temporary S3 storage of large compilation results in worker mode
// Set to 1 day to provide sufficient time for retrieval while ensuring
// temporary data doesn't persist indefinitely
export const TEMP_STORAGE_TTL_DAYS = 1;

/**
 * How far a long request has got, reported while it is still under way so that the user can see what it is waiting
 * for: queued for a compiler, compiling, then for a run on another machine, waiting for a host and running.
 */
export type RequestStatus = {
    state: 'queued' | 'compiling' | 'waiting-for-host' | 'running';
    /** How many others were already waiting when this one joined its queue, where that is known. */
    queueDepth?: number;
};

export type WithOptions<T> = {output: T} & Pick<CompilationResult, 'code' | 'compilationOptions'>;
