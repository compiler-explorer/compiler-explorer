// Copyright (c) 2015, Compiler Explorer Authors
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

import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import type {Readable} from 'node:stream';

import * as PromClient from '@prometheus-io/client';
import {default as PQueue} from 'p-queue';
import _ from 'underscore';
import {parseAllDocuments} from 'yaml';

import {splitArguments, unique} from '../shared/common-utils.js';
import {OptRemark} from '../static/panes/opt-view.interfaces.js';
import {PPOptions} from '../static/panes/pp-view.interfaces.js';
import {AsmResultSource, ParsedAsmResult, ParsedAsmResultLine} from '../types/asmresult/asmresult.interfaces.js';
import {CacheableValue} from '../types/cache.interfaces.js';
import {ClangirBackendOptions} from '../types/compilation/clangir.interfaces.js';
import {
    ActiveTool,
    BuildResult,
    BuildStep,
    BypassCache,
    bypassCompilationCache,
    bypassExecutionCache,
    CacheKey,
    CmakeCacheKey,
    CompilationCacheKey,
    CompilationInfo,
    CompilationResult,
    CompilerBackendOptions,
    ExecutionOptions,
    ExecutionOptionsWithEnv,
    ExecutionParams,
    FiledataPair,
    GccDumpOptions,
    Handoff,
    LibsAndOptions,
    TEMP_STORAGE_TTL_DAYS,
    WEBSOCKET_SIZE_THRESHOLD,
    WithOptions,
} from '../types/compilation/compilation.interfaces.js';
import {
    CompilerOverrideOption,
    CompilerOverrideOptions,
    CompilerOverrideType,
    ConfiguredOverrides,
} from '../types/compilation/compiler-overrides.interfaces.js';
import {LLVMIrBackendOptions} from '../types/compilation/ir.interfaces.js';
import type {
    OptPipelineBackendOptions,
    OptPipelineOutput,
    OptPipelineResults,
} from '../types/compilation/opt-pipeline-output.interfaces.js';
import type {YulBackendOptions} from '../types/compilation/yul.interfaces.js';
import {type CompilerInfo, canHandOn, type PreliminaryCompilerInfo} from '../types/compiler.interfaces.js';
import type {Diagnostic, ProblemMatcher} from '../types/diagnostics/diagnostics.interfaces.js';
import {
    BasicExecutionResult,
    ExecutableExecutionOptions,
    RuntimeToolType,
    UnprocessedExecResult,
} from '../types/execution/execution.interfaces.js';
import type {CompilerOutputOptions, ParseFiltersAndOutputOptions} from '../types/features/filters.interfaces.js';
import {InstructionSet} from '../types/instructionsets.js';
import type {Language} from '../types/languages.interfaces.js';
import type {SelectedLibraryVersion} from '../types/libraries/libraries.interfaces.js';
import type {AstResultLine, ResultLine} from '../types/resultline/resultline.interfaces.js';
import {type ToolResult, type ToolTypeKey} from '../types/tool.interfaces.js';
import {moveArtifactsIntoResult} from './artifact-utils.js';
import {assert, unwrap} from './assert.js';
import {copyCopperSpicePlugins} from './binaries/copperspice-utils.js';
import type {BuildContext, BuildPlan, BuildSystemDriver} from './build-systems/index.js';
import {cmakeBuildSystem, getBuildSystemArgs} from './build-systems/index.js';
import {BuildEnvSetupError} from './buildenvsetup/base.js';
import type {
    BuildEnvDownloadInfo,
    BuildEnvSetupResult,
    UnavailableLibrary,
} from './buildenvsetup/buildenv.interfaces.js';
import {BuildEnvSetupBase, getBuildEnvTypeByKey} from './buildenvsetup/index.js';
import {BaseCache} from './cache/base.js';
import * as cfg from './cfg/cfg.js';
import {CompilationEnvironment} from './compilation-env.js';
import {CompilerArguments} from './compiler-arguments.js';
import {
    BaseParser,
    ClangCParser,
    ClangirParser,
    ClangParser,
    GCCCParser,
    GCCParser,
    ICCParser,
} from './compilers/argument-parsers.js';
import {BaseDemangler, getDemanglerTypeByKey} from './demangler/index.js';
import {LLVMIRDemangler} from './demangler/llvm.js';
import {
    CE_DEFAULT_PROBLEM_MATCHERS,
    type DiagnosticExtractorSpec,
    DiagnosticStream,
    enrichResultLinesWithDiagnostics,
    remapDiagnosticFiles,
    resolveProblemMatcherConfig,
} from './diagnostics/index.js';
import * as exec from './exec.js';
import {BaseExecutionTriple} from './execution/base-execution-triple.js';
import {frameBytes} from './execution/events-websocket.js';
import {IExecutionEnvironment} from './execution/execution-env.interfaces.js';
import {RemoteExecutionQuery} from './execution/execution-query.js';
import {matchesCurrentHost} from './execution/execution-triple.js';
import {getExecutionEnvironmentByKey, LocalExecutionEnvironment} from './execution/index.js';
import {RemoteExecution, RemoteExecutionEnvironment, WatchStatus} from './execution/remote-execution-env.js';
import {IExternalParser} from './external-parsers/external-parser.interface.js';
import {getExternalParserByKey} from './external-parsers/index.js';
import {ParsedRequest} from './handlers/compile.js';
import {InstructionSets} from './instructionsets.js';
import {languages} from './languages.js';
import {LlvmAstParser} from './llvm-ast.js';
import {LlvmIrParser} from './llvm-ir.js';
import {logger, quoteRequestId} from './logger.js';
import {BaseObjdumper, getObjdumperTypeByKey} from './objdumper/index.js';
import {LlvmObjdumper} from './objdumper/llvm.js';
import {ClientOptionsType, OptionsHandlerLibrary, VersionInfo} from './options-handler.js';
import {Packager} from './packager.js';
import type {IAsmParser} from './parsers/asm-parser.interfaces.js';
import {AsmParser} from './parsers/asm-parser.js';
import {AsmParserCpp} from './parsers/asm-parser-cpp.js';
import {LlvmPassDumpParser} from './parsers/llvm-pass-dump-parser.js';
import {MirDumpTooLargeError, parseMirPassDump} from './parsers/rust-mir-pass-dump-parser.js';
import type {PropertyGetter} from './properties.interfaces.js';
import {noteBenchmarkRun} from './runtime-tools/google-benchmark.js';
import {HeaptrackWrapper} from './runtime-tools/heaptrack-wrapper.js';
import {LibSegFaultHelper} from './runtime-tools/libsegfault-helper.js';
import * as StackUsage from './stack-usage-transformer.js';
import * as temp from './temp.js';
import {
    clang_style_sysroot_flag,
    getSpecificTargetBasedOnToolchainPath,
    getSysrootByToolchainPath,
    getSysrootDynamicLinker,
    getToolchainFlagFromOptions,
    getToolchainPath,
    getToolchainPathWithOptionsArr,
    hasSysrootArg,
    hasToolchainArg,
    removeToolchainArg,
    replaceSysrootArg,
    replaceToolchainArg,
} from './toolchain-utils.js';
import type {ITool} from './tooling/base-tool.interface.js';
import * as utils from './utils.js';

// Removes every occurrence of the option and its value, so that a user-supplied copy cannot survive CE's own.
export function removeOption(options: string[], option: string): void {
    let index = options.indexOf(option);
    while (index !== -1) {
        options.splice(index, 2);
        index = options.indexOf(option);
    }
}

const compilationTimeHistogram = new PromClient.Histogram({
    name: 'ce_base_compiler_compilation_duration_seconds',
    help: 'Time taken to compile code',
    buckets: [0.1, 0.5, 1, 5, 10, 20, 30],
});

const compilationQueueTimeHistogram = new PromClient.Histogram({
    name: 'ce_base_compiler_compilation_queue_seconds',
    help: 'Time requests spent in queue pending compilation',
    buckets: [0.1, 0.5, 1, 5, 10, 20, 30],
});

const executionTimeHistogram = new PromClient.Histogram({
    name: 'ce_base_compiler_execution_duration_seconds',
    help: 'Time taken to execute code',
    buckets: [0.1, 0.5, 1, 5, 10, 20, 30],
});

const executionQueueTimeHistogram = new PromClient.Histogram({
    name: 'ce_base_compiler_execution_queue_seconds',
    help: 'Time requests spent in the queue pending execution',
    buckets: [0.1, 0.5, 1, 5, 10, 20, 30],
});

export const UNREADABLE_HANDOFF = "The compiler's output couldn't be read";

// The hand-off API is experimental: this counts the compilations that make one, for a chain's upstream or for the API.
const handoffRequestCounter = new PromClient.Counter({
    name: 'ce_base_compiler_handoff_requests_total',
    help: 'Compilation requests asking for a hand-off',
    labelNames: ['compiler'],
});

// Bytecode and intermediate languages whose jumps and labels no CFG parser understands
const instructionSetsWithoutCfg = new Set<InstructionSet | null>([
    'beam',
    'dex',
    'hook',
    'java',
    'mpy',
    'perl',
    'ptx',
    'spirv',
]);

export const c_default_target_description =
    'Change the target architecture of the compiler. ' +
    'Be aware that the architecture might not be fully supported by the compiler ' +
    'even though the option is available. ' +
    'The compiler might also require additional arguments to be fully functional.';

export const c_default_toolchain_description =
    'Change the default GCC toolchain for this compiler. ' +
    'This may or may not affect header usage (e.g. libstdc++ version) and linking to GCCs pre-built binaries.';

export const c_value_placeholder = '<value>';

/**
 * An execution that has been started inside the compile slot and still has to be waited for. A run on another machine
 * is waited for after the slot is given back; a run here has already finished by the time this exists.
 */
export type StartedExecution = {
    /** Whether the run is on another machine, so that waiting for it uses neither a slot nor a directory. */
    remote: boolean;
    /** Waits for the run and does everything that follows it. Needs no slot. */
    finish: () => Promise<CompilationResult>;
    /** Gives up on a run that nobody will wait for. */
    cancel: () => void;
    /** Follows how a run on another machine is getting on. */
    watch?: WatchStatus;
};

/**
 * Called once a request is only waiting on a run on another machine, and so needs no worker thread for that. `watch`
 * follows how that run is getting on.
 */
export type OnWaiting = (watch?: WatchStatus) => void;

/** Where a hand-off's extra units are cached, for a compile that finds its hand-off in the cache. */
export function extraUnitsCacheKey(digest: string) {
    return {handoffExtraUnits: digest};
}

/**
 * Given to compile() for an upstream of a chain. It isn't run, as the chain has no use for its run, and a hand-off it
 * makes puts its extra units here, as they're in no result.
 */
export type UpstreamCompile = {extraUnits?: FiledataPair[]};

// The machine that runs it fetches the build from the executable cache, so without it there is nothing to send.
function packageNotStoredMessage(execTriple: BaseExecutionTriple): string {
    return quoteRequestId(`Could not prepare the program to run on ${execTriple.toString()}.`);
}

export function completedExecution(result: CompilationResult): StartedExecution {
    return {remote: false, finish: async () => result, cancel: () => {}};
}

export interface SimpleOutputFilenameCompiler {
    getOutputFilename(dirPath: string): string;
}

/**
 * One project build: where it happens, what it is building, and where that lands. Worked out once and then referred
 * to by each step of it, which would otherwise pass a dozen arguments between them.
 */
type ProjectBuild = {
    buildSystem: BuildSystemDriver;
    buildContext: BuildContext;
    dirPath: string;
    cacheKey: CmakeCacheKey;
    executablePackageHash: string;
    /** The artifact the rest of the compilation was told to expect, whatever the build system called it. */
    outputFilename: string;
    executeOptions: ExecutableExecutionOptions;
};

// Options that make a second compiler run write files the main run also writes, see bugs #5854 / #6745. Clang's
// -foptimization-record-file= implies -fsave-optimization-record, so it needs to go too. -foptimization-record-passes=
// only narrows an existing record and does not enable one, so it is left alone.
const optionsDroppedForExtraPasses = ['-fcolor-diagnostics', '-E', '-fsave-optimization-record'];
const optionPrefixesDroppedForExtraPasses = ['-fsave-optimization-record=', '-foptimization-record-file='];

function removeOptionsThatClashWithMainOutput(options: string[]): string[] {
    return options.filter(
        option =>
            !optionsDroppedForExtraPasses.includes(option) &&
            !optionPrefixesDroppedForExtraPasses.some(prefix => option.startsWith(prefix)),
    );
}

const flattenedClangirHeader = '// -----// IR Dump After CIRFlattenCFG';

// Pulls the module printed by --mlir-print-ir-after=cir-flatten-cfg out of stderr, which also holds the compiler's
// diagnostics. The module ends at the first closing brace in column zero.
export function extractFlattenedClangir(stderr: string): string[] | null {
    const lines = stderr.split(/\r?\n/);
    const header = lines.findIndex(line => line.includes(flattenedClangirHeader));
    if (header < 0) return null;
    const body = lines.slice(header + 1);
    // No closing brace means the dump was cut off, e.g. by a timeout.
    const end = body.indexOf('}');
    return end < 0 ? null : body.slice(0, end + 1);
}

export class BaseCompiler {
    public compiler: CompilerInfo;
    public lang: Language;
    protected compileFilename: string;
    protected env: CompilationEnvironment;
    protected compilerProps: PropertyGetter;
    protected alwaysResetLdPath: boolean;
    protected delayCleanupTemp: boolean;
    protected stubRe: RegExp;
    protected stubText: string;
    protected compilerWrapper: string | undefined;
    protected asm: IAsmParser;
    protected llvmIrDemanglerClass: typeof BaseDemangler;
    protected llvmIr: LlvmIrParser;
    protected llvmPassDumpParser: LlvmPassDumpParser;
    protected llvmAst: LlvmAstParser;
    protected toolchainPath: string | undefined;
    public possibleArguments: CompilerArguments;
    protected possibleTools: ITool[];
    protected demanglerClass: typeof BaseDemangler | null = null;
    protected objdumperClass!: new () => BaseObjdumper;
    public outputFilebase: string;
    protected mtime: Date | null = null;
    protected cmakeBaseEnv: Record<string, string>;
    protected buildenvsetup: null | any;
    protected externalparser: null | IExternalParser;
    protected supportedLibraries?: Record<string, OptionsHandlerLibrary>;
    protected packager: Packager;
    protected defaultRpathFlag = '-Wl,-rpath,';
    private static readonly objdumpAndParseCounter = new PromClient.Counter({
        name: 'ce_objdumpandparsetime_total',
        help: 'Time spent on objdump and parsing of objdumps',
        labelNames: [],
    });
    protected executionEnvironmentClass: typeof LocalExecutionEnvironment;
    protected readonly argParser: BaseParser;
    protected readonly isCompilationWorker: boolean;
    protected readonly toolConcurrencyPerRequest: number;

    constructor(compilerInfo: PreliminaryCompilerInfo & {disabledFilters?: string[]}, env: CompilationEnvironment) {
        // Information about our compiler
        // By the end of construction / initialise() everything will be populated for CompilerInfo
        this.compiler = compilerInfo as CompilerInfo;
        this.lang = languages[compilerInfo.lang];
        if (!this.lang) {
            throw new Error(`Missing language info for ${compilerInfo.lang}`);
        }
        this.compileFilename = `example${this.lang.extensions[0]}`;
        this.env = env;
        // Partial application of compilerProps with the proper language id applied to it
        this.compilerProps = this.env.getCompilerPropsForLanguage(this.lang.id);
        this.compiler.supportsIntel = !!this.compiler.intelAsm;

        this.alwaysResetLdPath = this.env.ceProps('alwaysResetLdPath', false);
        this.delayCleanupTemp = this.env.ceProps('delayCleanupTemp', false);
        this.isCompilationWorker = this.env.ceProps('compilequeue.is_worker', false);
        const toolConcurrency = this.env.ceProps('toolConcurrencyPerRequest', 2);
        if (Number.isInteger(toolConcurrency) && toolConcurrency > 0) {
            this.toolConcurrencyPerRequest = toolConcurrency;
        } else {
            logger.warn(`Ignoring toolConcurrencyPerRequest=${toolConcurrency}: not a positive integer, using 2`);
            this.toolConcurrencyPerRequest = 2;
        }
        this.stubRe = new RegExp(this.compilerProps('stubRe', ''));
        this.stubText = this.compilerProps('stubText', '');
        this.compilerWrapper = this.compilerProps<string>('compiler-wrapper');

        const executionEnvironmentClassStr = this.compilerProps<string>('executionEnvironmentClass', 'local');
        this.executionEnvironmentClass = getExecutionEnvironmentByKey(executionEnvironmentClassStr);

        if (!this.compiler.options) this.compiler.options = '';
        if (!this.compiler.optArg) this.compiler.optArg = '';
        if (!this.compiler.supportsOptOutput) this.compiler.supportsOptOutput = false;
        if (!this.compiler.supportsVerboseAsm) this.compiler.supportsVerboseAsm = false;
        if (!this.compiler.supportsSarif) this.compiler.supportsSarif = false;

        if (!compilerInfo.disabledFilters) this.compiler.disabledFilters = [];
        else if (typeof (this.compiler.disabledFilters as any) === 'string') {
            // When first loaded from props it may be a string so we split it here
            // I'd like a better way to do this that doesn't involve type hacks
            // TODO(jeremy-rifkin): branch may now be obsolete?
            this.compiler.disabledFilters = (this.compiler.disabledFilters as any).split(',');
        }

        const demanglerExe = this.compiler.demangler;
        if (demanglerExe && this.compiler.demanglerType) {
            this.demanglerClass = getDemanglerTypeByKey(this.compiler.demanglerType);
        }
        const objdumperExe = this.compiler.objdumper;
        if (objdumperExe && this.compiler.objdumperType) {
            this.objdumperClass = getObjdumperTypeByKey(this.compiler.objdumperType);
        }

        this.asm = new AsmParser(this.compilerProps);
        this.llvmIrDemanglerClass = this.demanglerClass ?? BaseDemangler;
        this.llvmIr = new LlvmIrParser(this.compilerProps, () => this.createLlvmIrDemangler());
        this.llvmPassDumpParser = new LlvmPassDumpParser();
        this.llvmAst = new LlvmAstParser(this.compilerProps);

        this.toolchainPath = getToolchainPath(this.compiler.exe, this.compiler.options);

        this.possibleArguments = new CompilerArguments(this.compiler.id);
        this.possibleTools = _.values(compilerInfo.tools) as ITool[];

        this.outputFilebase = 'output';

        this.cmakeBaseEnv = {};

        this.buildenvsetup = null;
        if (!this.getRemote() && this.compiler.buildenvsetup && this.compiler.buildenvsetup.id) {
            const buildenvsetupclass = getBuildEnvTypeByKey(this.compiler.buildenvsetup.id);
            this.buildenvsetup = new buildenvsetupclass(this.compiler, this.env);
        }

        this.externalparser = null;
        if (!this.getRemote() && this.compiler.externalparser && this.compiler.externalparser.id) {
            const externalparserclass = getExternalParserByKey(this.compiler.externalparser.id);
            this.externalparser = new externalparserclass(this.compiler, this.env, this.exec);
        }

        if (!this.compiler.instructionSet) {
            const isets = new InstructionSets();
            if (this.buildenvsetup) {
                this.compiler.instructionSet = isets.getCompilerInstructionSetHint(this.buildenvsetup.compilerArch);
            } else {
                const temp = new BuildEnvSetupBase(this.compiler, this.env);
                this.compiler.instructionSet = isets.getCompilerInstructionSetHint(temp.compilerArch);
            }
        }

        this.packager = new Packager();
        this.argParser = new (this.getArgumentParserClass())(this);
    }

    copyAndFilterLibraries(allLibraries: Record<string, OptionsHandlerLibrary>, filter: string[]) {
        const filterLibAndVersion = filter.map(lib => {
            const match = lib.match(/([\w-]*)\.([\w-]*)/i);
            if (match) {
                return {
                    id: match[1],
                    version: match[2],
                };
            }
            return {
                id: lib,
                version: false,
            };
        });

        const filterLibIds = new Set();
        _.each(filterLibAndVersion, lib => {
            filterLibIds.add(lib.id);
        });

        const copiedLibraries: Record<string, any> = {};
        _.each(allLibraries, (lib, libid) => {
            if (!filterLibIds.has(libid)) return;

            const libcopy = Object.assign({}, lib);
            libcopy.versions = _.omit(lib.versions, (version, versionid) => {
                for (const filter of filterLibAndVersion) {
                    if (filter.id === libid) {
                        if (!filter.version) return false;
                        if (filter.version === versionid) return false;
                    }
                }

                return true;
            }) as Record<string, VersionInfo>;

            copiedLibraries[libid] = libcopy;
        });

        return copiedLibraries;
    }

    getSupportedLibraries(supportedLibrariesArr: string[], allLibs: Record<string, OptionsHandlerLibrary>) {
        if (supportedLibrariesArr.length > 0) {
            return this.copyAndFilterLibraries(allLibs, supportedLibrariesArr);
        }
        return allLibs;
    }

    async getCmakeBaseEnv() {
        if (!this.compiler.exe) return {};

        const env: Record<string, string> = {};

        if (this.lang.id === 'c++') {
            env.CXX = this.compiler.exe;

            if (this.compiler.exe.endsWith('clang++.exe')) {
                env.CC = this.compiler.exe.substring(0, this.compiler.exe.length - 6) + '.exe';
            } else if (this.compiler.exe.endsWith('g++.exe')) {
                env.CC = this.compiler.exe.substring(0, this.compiler.exe.length - 6) + 'cc.exe';
            } else if (this.compiler.exe.endsWith('clang++')) {
                env.CC = this.compiler.exe.substring(0, this.compiler.exe.length - 2);
            } else if (this.compiler.exe.endsWith('g++')) {
                env.CC = this.compiler.exe.substring(0, this.compiler.exe.length - 2) + 'cc';
            }
        } else if (this.lang.id === 'fortran') {
            env.FC = this.compiler.exe;
        } else if (this.lang.id === 'cuda') {
            env.CUDACXX = this.compiler.exe;
        } else if (this.lang.id === 'assembly') {
            env.AS = this.compiler.exe;
        } else if (this.lang.id === 'rust') {
            env.RUSTC = this.compiler.exe;
        } else {
            env.CC = this.compiler.exe;
        }

        // TODO(#5051): support changing of toolchainPath per compile
        if (this.toolchainPath) {
            if (process.platform === 'win32') {
                const ldPath = `${this.toolchainPath}/bin/ld.exe`;
                const arPath = `${this.toolchainPath}/bin/ar.exe`;
                const asPath = `${this.toolchainPath}/bin/as.exe`;

                if (await utils.fileExists(ldPath)) env.LD = ldPath;
                if (await utils.fileExists(arPath)) env.AR = arPath;
                if (await utils.fileExists(asPath)) env.AS = asPath;
            } else {
                const ldPath = `${this.toolchainPath}/bin/ld`;
                const arPath = `${this.toolchainPath}/bin/ar`;
                const asPath = `${this.toolchainPath}/bin/as`;

                if (await utils.fileExists(ldPath)) env.LD = ldPath;
                if (await utils.fileExists(arPath)) env.AR = arPath;
                if (await utils.fileExists(asPath)) env.AS = asPath;
            }
        }

        return env;
    }

    /**
     * A temporary directory, removed by the sweep once nothing is using it. Pass `hold` when the directory outlives no
     * queue slot of its own -- the sweep only stays away while the compilation queue reports itself busy, so anything
     * using a directory outside a slot has to say so, and has to say so as the directory is made.
     */
    async newTempDir(options?: {hold?: boolean}): Promise<string> {
        return await temp.mkdir(utils.ce_temp_prefix, options);
    }

    /**
     * Remove a temporary directory this compiler is finished with, rather than leaving it for the sweep: that only
     * runs when the queue is idle, which a busy server seldom is. Safe to call more than once, and on a directory
     * that is already gone. Compilers that delay cleanup keep everything for the sweep.
     */
    async removeTempDir(dirPath: string) {
        if (this.delayCleanupTemp) return;
        await fs.rm(dirPath, {recursive: true, force: true}).catch(() => {});
    }

    /**
     * Run `fn` in a fresh temporary directory that is removed once it returns or throws. For work that is done with
     * its directory by the time it answers; anything that hands the directory on (see getOrBuildExecutable) cannot
     * use this.
     */
    async withTempDir<T>(fn: (dirPath: string) => Promise<T>): Promise<T> {
        const dirPath = await this.newTempDir();
        try {
            return await fn(dirPath);
        } finally {
            await this.removeTempDir(dirPath);
        }
    }

    optOutputRequested(options: string[]) {
        return options.includes('-fsave-optimization-record');
    }

    getRemote() {
        if (this.compiler.remote) return this.compiler.remote;
        return false;
    }

    async exec(filepath: string, args: string[], execOptions: ExecutionOptions) {
        // Here only so can be overridden by compiler implementations.
        return await exec.execute(filepath, args, execOptions);
    }

    protected getCompilerCacheKey(
        compiler: string,
        args: string[],
        options: ExecutionOptionsWithEnv,
    ): CompilationCacheKey {
        // timeoutSubject only changes the wording of the timeout message, and a run that timed out is never cached.
        const {timeoutSubject, ...optionsForKey} = options;
        return {mtime: this.mtime, compiler, args, options: optionsForKey};
    }

    public async execCompilerCached(
        compiler: string,
        args: string[],
        options?: ExecutionOptionsWithEnv,
    ): Promise<UnprocessedExecResult> {
        if (this.mtime === null) {
            throw new Error('Attempt to access cached compiler before initialise() called');
        }

        if (!options) {
            options = this.getDefaultExecOptions();
            options.timeoutMs = 0;
            options.ldPath = this.getSharedLibraryPathsAsLdLibraryPaths([]);
        }

        // Take a (shallow) copy of the options before we add a random customCwd: The fact we have createAndUseTempDir
        // set is enough to make us different from an otherwise identical run without createAndUseTempDir. However, the
        // actual random path is unimportant for caching; and its presence prevents cache hits.
        const key = this.getCompilerCacheKey(compiler, args, {...options});
        // Identical probes often run at the same time, for instance when several compilers share one executable. The
        // later callers share the first caller's result instead of running the compiler again.
        return this.env.execCompilerOnce(BaseCache.hash(key), () =>
            this.execCompilerAndCache(key, compiler, args, options),
        );
    }

    private async execCompilerAndCache(
        key: CompilationCacheKey,
        compiler: string,
        args: string[],
        options: ExecutionOptionsWithEnv,
    ): Promise<UnprocessedExecResult> {
        if (options.createAndUseTempDir) {
            // Held: the exec below runs in a queue slot, but this directory is made before joining the queue and the
            // cache lookup in between is awaited. An idle queue -- which is what compiler probing runs against --
            // leaves the temp sweep free to delete the directory before the exec that was given it as its cwd.
            options.customCwd = await this.newTempDir({hold: true});
        }

        try {
            const cached = await this.env.compilerCacheGet(key);
            if (cached) {
                if (!exec.hasNsjailPermissionsIssue(cached)) return cached;
                logger.info(`Throwing out faulty cached result with nsjail permissions issue for ${compiler}`);
            }

            return unwrap(
                await this.env.enqueue(async () => {
                    const res = await this.exec(compiler, args, options);
                    if (res.okToCache) {
                        try {
                            await this.env.compilerCachePut(key, res, undefined);
                        } catch (e) {
                            logger.info('Uncaught exception caching compilation results', e);
                        }
                    }
                    return res;
                }),
            );
        } finally {
            if (options.createAndUseTempDir) {
                temp.release(options.customCwd!);
                fs.rm(options.customCwd!, {recursive: true, force: true}).catch(() => {});
            }
        }
    }

    protected getExtraPaths(): string[] {
        const ninjaPath = this.env.ceProps('ninjaPath', '');
        if (this.compiler.extraPath && this.compiler.extraPath.length > 0) {
            return [ninjaPath, ...this.compiler.extraPath];
        }
        return [ninjaPath];
    }

    getDefaultExecOptions(): ExecutionOptionsWithEnv {
        const env = {...this.env.getEnv(this.compiler.needsMulti), ...Object.fromEntries(this.compiler.envVars)};
        if (!env.PATH) env.PATH = '';
        env.PATH = [...this.getExtraPaths(), env.PATH].filter(Boolean).join(path.delimiter);

        return {
            timeoutMs: this.env.ceProps('compileTimeoutMs', 7500),
            timeoutSubject: 'compilation',
            maxErrorOutput: this.env.ceProps('max-error-output', 5000),
            env,
            wrapper: this.compilerWrapper,
        };
    }

    getCompilerResultLanguageId(filters?: ParseFiltersAndOutputOptions): string | undefined {
        return undefined;
    }

    getTargetHintFromCompilerArgs(args: string[]): string | undefined {
        const allFlags = this.getAllPossibleTargetFlags();

        if (allFlags.length > 0) {
            for (const possibleFlag of allFlags) {
                // possible.flags contains either something like ['--target', '<value>'] or ['--target=<value>'], we want the flags without <value>
                const filteredFlags: string[] = [];
                let targetFlagOffset = -1;
                for (const [i, flag] of possibleFlag.entries()) {
                    if (flag.includes(c_value_placeholder)) {
                        filteredFlags.push(flag.replace(c_value_placeholder, ''));
                        targetFlagOffset = i;
                    } else {
                        filteredFlags.push(flag);
                    }
                }

                if (targetFlagOffset === -1) continue;

                // try to find matching flags in args
                let foundFlag = -1;
                for (const arg of args) {
                    if (arg.startsWith(filteredFlags[foundFlag + 1])) {
                        foundFlag = foundFlag + 1;
                    }

                    if (foundFlag === targetFlagOffset) {
                        if (arg.length > filteredFlags[foundFlag].length) {
                            return arg.substring(filteredFlags[foundFlag].length);
                        }
                        return arg;
                    }
                }
            }
        }

        return undefined;
    }

    getInstructionSetFromCompilerArgs(args: string[]): InstructionSet {
        try {
            const archHint = this.getTargetHintFromCompilerArgs(args);
            if (archHint) {
                const isets = new InstructionSets();
                return isets.getCompilerInstructionSetHint(archHint);
            }
        } catch (e) {
            logger.debug('Unexpected error in getInstructionSetFromCompilerArgs(): ', e);
        }

        if (this.compiler.instructionSet) {
            return this.compiler.instructionSet;
        }
        return 'amd64';
    }

    async runCompiler(
        compiler: string,
        options: string[],
        inputFilename: string,
        execOptions: ExecutionOptionsWithEnv,
        filters?: ParseFiltersAndOutputOptions,
    ): Promise<CompilationResult> {
        if (!execOptions.customCwd) {
            execOptions.customCwd = path.dirname(inputFilename);
        }

        const spec = this.getDiagnosticExtractor();
        if (!spec) {
            const result = await this.exec(compiler, options, execOptions);
            return {
                ...this.transformToCompilationResult(result, inputFilename),
                languageId: this.getCompilerResultLanguageId(filters),
                instructionSet: this.getInstructionSetFromCompilerArgs(options),
            };
        }

        const streamContext = {inputFilename, sourceName: this.compiler.name};
        const stderrExtractor = new DiagnosticStream(spec, streamContext).createExtractor();
        const stdoutExtractor = new DiagnosticStream(spec, streamContext).createExtractor();
        const streamedStderr: Diagnostic[] = [];
        const streamedStdout: Diagnostic[] = [];

        const prevOnStderr = execOptions.onStderrChunk;
        const prevOnStdout = execOptions.onStdoutChunk;
        const streamingExecOptions: ExecutionOptionsWithEnv = {
            ...execOptions,
            onStderrChunk: chunk => {
                streamedStderr.push(...stderrExtractor.push(chunk));
                prevOnStderr?.(chunk);
            },
            onStdoutChunk: chunk => {
                streamedStdout.push(...stdoutExtractor.push(chunk));
                prevOnStdout?.(chunk);
            },
        };

        const result = await this.exec(compiler, options, streamingExecOptions);
        streamedStderr.push(...stderrExtractor.flush());
        streamedStdout.push(...stdoutExtractor.flush());

        if (streamedStderr.length > 0 || streamedStdout.length > 0) {
            result.streamedDiagnostics = {
                stderr: streamedStderr,
                stdout: streamedStdout,
            };
        }

        return {
            ...this.transformToCompilationResult(result, inputFilename),
            languageId: this.getCompilerResultLanguageId(filters),
            instructionSet: this.getInstructionSetFromCompilerArgs(options),
        };
    }

    /** Streams typed diagnostics directly from a Node `Readable` (e.g. pipe or SARIF file stream). */
    public async *streamDiagnosticsFromReadable(
        readable: Readable,
        inputFilename?: string,
    ): AsyncGenerator<Diagnostic> {
        const spec = this.getDiagnosticExtractor();
        if (!spec) return;
        const stream = new DiagnosticStream(spec, {inputFilename, sourceName: this.compiler.name});
        yield* stream.fromReadable(readable);
    }

    async runCompilerRawOutput(
        compiler: string,
        options: string[],
        inputFilename: string,
        execOptions: ExecutionOptionsWithEnv,
    ) {
        if (!execOptions.customCwd) {
            execOptions.customCwd = path.dirname(inputFilename);
        }

        const result = await this.exec(compiler, options, execOptions);
        return {
            ...result,
            inputFilename: inputFilename,
        };
    }

    supportsObjdump() {
        return !!this.objdumperClass;
    }

    getObjdumpInputFilename(defaultOutputFilename: string, filters?: ParseFiltersAndOutputOptions): string {
        return defaultOutputFilename;
    }

    /**
     * Every object the asm view disassembles, for a compilation that produces more than one. `dirPath` is the
     * directory the compilation ran in, when the result names one.
     */
    async getObjdumpInputFilenames(
        defaultOutputFilename: string,
        filters?: ParseFiltersAndOutputOptions,
        dirPath?: string,
    ): Promise<string[]> {
        return [this.getObjdumpInputFilename(defaultOutputFilename, filters)];
    }

    postProcessObjdumpOutput(output: string) {
        return output;
    }

    protected getObjdumperForResult(result: CompilationResult): {exe: string; cls: new () => BaseObjdumper} | null {
        if (!this.compiler.objdumper || !this.objdumperClass) return null;

        if (this.compiler.llvmObjdumper && result.instructionSet) {
            const hostArchitectures = new Set(['amd64', 'x86']);
            if (!hostArchitectures.has(result.instructionSet)) {
                return {exe: this.compiler.llvmObjdumper, cls: LlvmObjdumper};
            }
        }

        return {exe: this.compiler.objdumper, cls: this.objdumperClass};
    }

    async objdump(
        outputFilename: string,
        result: any,
        maxSize: number,
        intelAsm: boolean,
        demangle: boolean,
        staticReloc: boolean | undefined,
        dynamicReloc: boolean,
        filters: ParseFiltersAndOutputOptions,
    ) {
        const objectFiles = result.objdumpInputFilename
            ? [result.objdumpInputFilename]
            : await this.getObjdumpInputFilenames(outputFilename, filters, result.dirPath);

        for (const objectFile of objectFiles) {
            if (!(await utils.fileExists(objectFile))) {
                result.asm = '<No output file ' + objectFile + '>';
                return result;
            }
        }

        const objdumperInfo = this.getObjdumperForResult(result);
        if (!objdumperInfo) {
            result.asm = '<No objdumper configured>';
            return result;
        }

        const objdumper = new objdumperInfo.cls();
        const args = objdumper.getArgs(
            objectFiles,
            demangle,
            intelAsm,
            staticReloc,
            dynamicReloc,
            this.compiler.objdumperArgs,
            filters,
        );

        if (this.externalparser) {
            const objResult = await this.externalparser.objdumpAndParseAssembly(
                result.dirPath,
                objdumperInfo.exe,
                args,
                filters,
            );
            if (objResult.parsingTime !== undefined) {
                objResult.objdumpTime = (objResult.execTime ?? 0) - (objResult.parsingTime ?? 0);
                delete objResult.execTime;
            }

            result = {...result, ...objResult};
        } else {
            const execOptions: ExecutionOptions = {
                maxOutput: maxSize,
                customCwd: (result.dirPath as string) || path.dirname(objectFiles[0]),
            };

            const objResult = await objdumper.executeObjdump(
                objdumperInfo.exe,
                args,
                execOptions,
                this.exec.bind(this),
            );

            if (objResult.code === 0) {
                result.objdumpTime = objResult.objdumpTime;
                result.asm = this.postProcessObjdumpOutput(objResult.asm ?? '');
            } else {
                logger.error(`Error executing objdump ${objdumperInfo.exe}`, objResult);
                result.asm = `<No output: objdump returned ${objResult.code}>`;
            }
        }

        return result;
    }

    transformToCompilationResult(input: UnprocessedExecResult, inputFilename: string): CompilationResult {
        const transformedInput = input.filenameTransform(inputFilename);

        return {
            inputFilename: inputFilename,
            languageId: input.languageId,
            ...this.processExecutionResult(input, transformedInput),
        };
    }

    protected filename(fn: string) {
        return fn;
    }

    /**
     * Index of the source file in a compiler's argument list, for compilers that treat the arguments before it as the
     * user's own options. Matching on the file itself, not its extension, keeps a user option such as
     * `-Dnotes=Notes.java` from being taken for the source.
     */
    protected sourceFileIndex(options: string[], inputFilename: string): number {
        const index = options.lastIndexOf(this.filename(inputFilename));
        if (index < 0) throw new Error(`Source file ${inputFilename} is missing from the compiler arguments`);
        return index;
    }

    getGccDumpFileName(outputFilename: string) {
        return utils.changeExtension(outputFilename, '.dump');
    }

    getGccDumpOptions(gccDumpOptions: Record<string, any>, outputFilename: string) {
        const addOpts: string[] = [];

        // Build dump options to append to the end of the -fdump command-line flag.
        // GCC accepts these options as a list of '-' separated names that may
        // appear in any order. A flag is only added when explicitly enabled: API callers can
        // omit dumpFlags, or any of its members.
        const dumpFlags = gccDumpOptions.dumpFlags ?? {};
        let flags = '';
        if (dumpFlags.gimpleFe === true) {
            flags += '-gimple';
        }
        if (dumpFlags.address === true) {
            flags += '-address';
        }
        if (dumpFlags.alias === true) {
            flags += '-alias';
        }
        if (dumpFlags.slim === true) {
            flags += '-slim';
        }
        if (dumpFlags.raw === true) {
            flags += '-raw';
        }
        if (dumpFlags.details === true) {
            flags += '-details';
        }
        if (dumpFlags.stats === true) {
            flags += '-stats';
        }
        if (dumpFlags.blocks === true) {
            flags += '-blocks';
        }
        if (dumpFlags.vops === true) {
            flags += '-vops';
        }
        if (dumpFlags.lineno === true) {
            flags += '-lineno';
        }
        if (dumpFlags.uid === true) {
            flags += '-uid';
        }
        if (dumpFlags.all === true) {
            flags += '-all';
        }

        // If we want to remove the passes that won't produce anything from the
        // drop down menu, we dump every invoked pass to its own file and then
        // enumerate what was actually produced (see processGccDumpOutput). This is
        // only possible with regular GCC, not for compilers that use libgccjit. The
        // latter can't easily move dump files outside of the tempdir created on the
        // fly, so they keep relying on the -fdump-passes listing parsed from stderr.
        if (this.compiler.removeEmptyGccDump) {
            // Force '-lineno' on: processGccDumpOutput uses the per-statement
            // [file:line] annotations to keep only functions defined in the user's
            // source (header/library functions are trimmed out). If the user turned
            // lineno off, the annotations are stripped again before the dump is shown.
            const allFlags = flags.includes('-lineno') ? flags : flags + '-lineno';
            if (gccDumpOptions.treeDump !== false) {
                addOpts.push('-fdump-tree-all' + allFlags);
            }
            if (gccDumpOptions.rtlDump !== false) {
                addOpts.push('-fdump-rtl-all' + allFlags);
            }
            if (gccDumpOptions.ipaDump !== false) {
                addOpts.push('-fdump-ipa-all' + allFlags);
            }
        } else {
            addOpts.push('-fdump-passes');
            // If not dumping everything, create a specific command like
            // -fdump-tree-fixup_cfg1-some-flags=somefilename
            if (gccDumpOptions.pass) {
                const dumpFile = this.getGccDumpFileName(outputFilename);
                const dumpCmd = gccDumpOptions.pass.command_prefix + flags + `=${dumpFile}`;
                addOpts.push(dumpCmd);
            }
        }
        return addOpts;
    }

    // Returns a list of additional options that may be required by some backend options.
    // Meant to be overloaded by compiler classes.
    // Default handles the GCC compiler with some debug dump enabled.
    optionsForBackend(backendOptions: CompilerBackendOptions, outputFilename: string): string[] {
        let addOpts: string[] = [];

        if (backendOptions.produceGccDump?.opened && this.compiler.supportsGccDump) {
            addOpts = addOpts.concat(this.getGccDumpOptions(backendOptions.produceGccDump, outputFilename));
        }

        return addOpts;
    }

    protected optionsForFilter(
        filters: ParseFiltersAndOutputOptions,
        outputFilename: string,
        userOptions?: string[],
    ): string[] {
        let options = ['-g', '-o', this.filename(outputFilename)];
        if (this.compiler.intelAsm && filters.intel && !filters.binary && !filters.binaryObject) {
            options = options.concat(this.compiler.intelAsm.split(' '));
        }
        if (this.compiler.supportsVerboseAsm) {
            options = options.concat(filters.commentOnly ? '-fno-verbose-asm' : '-fverbose-asm');
        }
        if (!filters.binary && !filters.binaryObject) options = options.concat('-S');
        else if (filters.binaryObject) options = options.concat('-c');

        return options;
    }

    findLibVersion(selectedLib: SelectedLibraryVersion): null | VersionInfo {
        if (!this.supportedLibraries) return null;

        const foundLib = _.find(this.supportedLibraries, (o, libId) => libId === selectedLib.id);
        if (!foundLib) return null;

        const result: VersionInfo | undefined = _.find(
            foundLib.versions,
            (o: VersionInfo, versionId: string): boolean => {
                if (versionId === selectedLib.version) return true;
                return !!o.alias?.includes(selectedLib.version);
            },
        );

        if (!result) return null;

        const copiedResult = structuredClone(result);
        copiedResult.name = foundLib.name;
        return copiedResult;
    }

    /** Whether any of these library versions is unknown to this compiler, and so was left out of the compilation. */
    private hasUnresolvedLibraries(libraries: SelectedLibraryVersion[] | undefined): boolean {
        return !!libraries?.some(library => this.findLibVersion(library) === null);
    }

    /**
     * Where an executable built for this key is packaged. A library version this compiler does not have is left out
     * of the build, so it is left out of the hash too: the package is then exactly what was built, and a later
     * request for that version, once it resolves, does not find an executable built without it.
     */
    protected getExecutablePackageHash(key: CacheKey): string {
        const libraries = key.libraries?.filter(library => this.findLibVersion(library) !== null);
        return this.env.getExecutableHash(libraries ? {...key, libraries} : key);
    }

    protected optionsForDemangler(filters?: ParseFiltersAndOutputOptions): string[] {
        return [...this.compiler.demanglerArgs];
    }

    protected createLlvmIrDemangler() {
        return new LLVMIRDemangler(new this.llvmIrDemanglerClass(this.compiler.demangler, this));
    }

    findAutodetectStaticLibLink(linkname: string): SelectedLibraryVersion | false {
        const foundLib = _.findKey(this.supportedLibraries!, lib => {
            return lib.versions.autodetect?.staticliblink?.includes(linkname);
        });
        if (!foundLib) return false;

        return {
            id: foundLib,
            version: 'autodetect',
        };
    }

    getSortedStaticLibraries(libraries: SelectedLibraryVersion[]) {
        const dictionary: Record<string, VersionInfo> = {};
        const links = unique(
            libraries
                .map(selectedLib => {
                    const foundVersion = this.findLibVersion(selectedLib);
                    if (!foundVersion) return false;

                    return foundVersion.staticliblink.map(lib => {
                        if (lib) {
                            dictionary[lib] = foundVersion;
                            return [lib, foundVersion.dependencies];
                        }
                        return false;
                    });
                })
                .flat(3),
        );

        const sortedlinks: string[] = [];

        for (const libToInsertName of links) {
            if (libToInsertName) {
                const libToInsertObj = dictionary[libToInsertName];

                let idxToInsert = sortedlinks.length;
                for (const [idx, libCompareName] of sortedlinks.entries()) {
                    const libCompareObj: VersionInfo = dictionary[libCompareName];

                    if (
                        libToInsertObj &&
                        libCompareObj &&
                        _.intersection(libToInsertObj.dependencies, libCompareObj.staticliblink).length > 0
                    ) {
                        idxToInsert = idx;
                        break;
                    }
                    if (libToInsertObj?.dependencies.includes(libCompareName)) {
                        idxToInsert = idx;
                        break;
                    }
                    if (libCompareObj?.dependencies.includes(libToInsertName)) {
                    } else if (
                        libToInsertObj?.staticliblink.includes(libToInsertName) &&
                        libToInsertObj.staticliblink.includes(libCompareName)
                    ) {
                        if (
                            libToInsertObj.staticliblink.indexOf(libToInsertName) >
                            libToInsertObj.staticliblink.indexOf(libCompareName)
                        ) {
                            continue;
                        }
                        idxToInsert = idx;
                        break;
                    } else if (
                        libCompareObj?.staticliblink.includes(libToInsertName) &&
                        libCompareObj.staticliblink.includes(libCompareName)
                    ) {
                        if (
                            libCompareObj.staticliblink.indexOf(libToInsertName) >
                            libCompareObj.staticliblink.indexOf(libCompareName)
                        ) {
                            continue;
                        }
                        idxToInsert = idx;
                        break;
                    }
                }

                if (idxToInsert < sortedlinks.length) {
                    sortedlinks.splice(idxToInsert, 0, libToInsertName);
                } else {
                    sortedlinks.push(libToInsertName);
                }
            }
        }

        return sortedlinks;
    }

    getStaticLibraryLinks(libraries: SelectedLibraryVersion[], libPaths: string[] = []): string[] {
        const linkFlag = this.compiler.linkFlag || '-l';

        return this.getSortedStaticLibraries(libraries)
            .filter(Boolean)
            .map(lib => linkFlag + lib);
    }

    getSharedLibraryLinks(libraries: SelectedLibraryVersion[]): string[] {
        const linkFlag = this.compiler.linkFlag || '-l';

        return libraries
            .flatMap(selectedLib => {
                const foundVersion = this.findLibVersion(selectedLib);
                if (!foundVersion) return false;

                return foundVersion.liblink.map(lib => {
                    if (lib) {
                        return linkFlag + lib;
                    }
                    return false;
                });
            })
            .filter(Boolean) as string[];
    }

    getSharedLibraryPaths(libraries: SelectedLibraryVersion[], dirPath?: string): string[] {
        return libraries.flatMap(selectedLib => {
            const foundVersion = this.findLibVersion(selectedLib);
            if (!foundVersion) return [];

            const paths = [...foundVersion.libpath];
            if (this.buildenvsetup && !this.buildenvsetup.extractAllToRoot && dirPath) {
                paths.push(path.join(dirPath, selectedLib.id, 'lib'));
            }
            return paths;
        });
    }

    getSharedLibraryDynamicLinker(libraries: SelectedLibraryVersion[], dirPath?: string): string[] {
        return libraries.flatMap(selectedLib => {
            const foundVersion = this.findLibVersion(selectedLib);
            if (!foundVersion || foundVersion.dynamicLinker === undefined) return [];
            return [foundVersion.dynamicLinker];
        });
    }

    // A library that brings its own dynamic linker (e.g. glibc) finds its libraries through that loader. Putting them
    // on LD_LIBRARY_PATH would make the host-built compiler and tools load a foreign libc.
    private withoutOwnDynamicLinker(libraries: SelectedLibraryVersion[]): SelectedLibraryVersion[] {
        return libraries.filter(selectedLib => this.findLibVersion(selectedLib)?.dynamicLinker === undefined);
    }

    private usesLibrarySysroot(libraries: SelectedLibraryVersion[]): boolean {
        return libraries.some(selectedLib => !!this.findLibVersion(selectedLib)?.sysroot);
    }

    getSharedLibraryBinPaths(libraries: SelectedLibraryVersion[], dirPath?: string): string[] {
        return libraries.flatMap(selectedLib => {
            const foundVersion = this.findLibVersion(selectedLib);
            if (!foundVersion) return [];

            const paths: string[] = [];
            if (this.buildenvsetup && !this.buildenvsetup.extractAllToRoot && dirPath) {
                paths.push(path.join(dirPath, selectedLib.id, 'bin'));
            }
            return paths;
        });
    }

    protected getSharedLibraryPathsAsArguments(
        libraries: SelectedLibraryVersion[],
        libDownloadPath: string | undefined,
        toolchainPath: string | undefined,
        dirPath: string,
    ): string[] {
        const pathFlag = this.compiler.rpathFlag || this.defaultRpathFlag;
        const libPathFlag = this.compiler.libpathFlag || '-L';
        // TODO: make configurable
        const dynamicLinkerFlag = '-Wl,--dynamic-linker=';

        let toolchainLibraryPaths: string[] = [];
        if (toolchainPath) {
            toolchainLibraryPaths = [path.join(toolchainPath, '/lib64'), path.join(toolchainPath, '/lib32')];
        }

        if (!libDownloadPath) {
            libDownloadPath = './lib';
        }

        const libraryDynamicLinkers = this.getSharedLibraryDynamicLinker(libraries, dirPath);

        return _.union(
            [libPathFlag + libDownloadPath],
            [pathFlag + libDownloadPath],
            this.compiler.libPath.map(path => pathFlag + path),
            toolchainLibraryPaths.map(path => pathFlag + path),
            // --sysroot stops clang looking outside the sysroot for the GCC runtime (libgcc_s, libstdc++)
            this.usesLibrarySysroot(libraries) ? toolchainLibraryPaths.map(path => libPathFlag + path) : [],
            this.getSharedLibraryPaths(libraries, dirPath).map(path => pathFlag + path),
            this.getSharedLibraryPaths(libraries, dirPath).map(path => libPathFlag + path),
            libraryDynamicLinkers.length > 0
                ? libraryDynamicLinkers.map(linker => dynamicLinkerFlag + linker)
                : this.getToolchainSysrootLinkArguments(toolchainPath, pathFlag, dynamicLinkerFlag),
        );
    }

    // Execution puts the toolchain sysroot's lib on LD_LIBRARY_PATH (see getExtraLdPaths), so a program gets the
    // sysroot's libc, and a libc only works under the dynamic linker from its own glibc build, not the host's.
    private getToolchainSysrootLinkArguments(
        toolchainPath: string | undefined,
        rpathFlag: string,
        dynamicLinkerFlag: string,
    ): string[] {
        if (!toolchainPath) return [];
        const sysrootPath = getSysrootByToolchainPath(toolchainPath);
        if (!sysrootPath) return [];
        const dynamicLinker = getSysrootDynamicLinker(sysrootPath);
        if (!dynamicLinker) return [];
        return [rpathFlag + path.dirname(dynamicLinker), dynamicLinkerFlag + dynamicLinker];
    }

    protected getSharedLibraryPathsAsLdLibraryPaths(libraries: SelectedLibraryVersion[], dirPath?: string): string[] {
        let paths = '';
        if (!this.alwaysResetLdPath) {
            paths = process.env.LD_LIBRARY_PATH || '';
        }
        return _.union(
            paths.split(path.delimiter).filter(p => !!p),
            this.compiler.ldPath,
            this.getSharedLibraryPaths(this.withoutOwnDynamicLinker(libraries), dirPath),
        );
    }

    getSharedLibraryPathsAsLdLibraryPathsForExecution(key: CacheKey, dirPath: string): string[] {
        let paths = '';
        if (!this.alwaysResetLdPath) {
            paths = process.env.LD_LIBRARY_PATH || '';
        }
        return _.union(
            paths.split(path.delimiter).filter(p => !!p),
            this.compiler.ldPath,
            this.getExtraLdPaths(key),
            this.compiler.libPath,
            this.getSharedLibraryPaths(this.withoutOwnDynamicLinker(key.libraries), dirPath),
        );
    }

    getExtraLdPaths(key: CacheKey): string[] {
        let toolchainPath: any;
        if (key.options) {
            toolchainPath = getToolchainPathWithOptionsArr(this.compiler.exe, key.options) || this.toolchainPath;
        }

        if (toolchainPath) {
            const sysrootPath = getSysrootByToolchainPath(toolchainPath);
            if (sysrootPath) {
                return [path.join(sysrootPath, 'lib')];
            }
        }

        return [];
    }

    getIncludeArguments(libraries: SelectedLibraryVersion[], dirPath: string): string[] {
        const includeFlag = this.compiler.includeFlag || '-I';
        // TODO: make configurable
        const sysrootFlag = '--sysroot=';

        return libraries.flatMap(selectedLib => {
            const foundVersion = this.findLibVersion(selectedLib);
            if (!foundVersion) return [];

            const paths = foundVersion.path.map(path => includeFlag + path);
            if (foundVersion.packagedheaders) {
                const includePath = path.join(dirPath, selectedLib.id, 'include');
                paths.push(includeFlag + includePath);
            }
            if (foundVersion.sysroot) {
                paths.push(sysrootFlag + foundVersion.sysroot);
            }
            return paths;
        });
    }

    getLibraryOptions(libraries: SelectedLibraryVersion[]): string[] {
        return libraries.flatMap(selectedLib => {
            const foundVersion = this.findLibVersion(selectedLib);
            if (!foundVersion) return [];
            return foundVersion.options;
        });
    }

    orderArguments(
        options: string[],
        inputFilename: string,
        libIncludes: string[],
        libOptions: string[],
        libPaths: string[],
        libLinks: string[],
        userOptions: string[],
        staticLibLinks: string[],
    ) {
        return options.concat(
            userOptions,
            [this.filename(inputFilename)],
            libIncludes,
            libOptions,
            libPaths,
            libLinks,
            staticLibLinks,
        );
    }

    getDefaultOrOverridenToolchainPath(overrides: ConfiguredOverrides): string | undefined {
        for (const override of overrides) {
            if (override.name !== CompilerOverrideType.env && override.value) {
                const possible = this.compiler.possibleOverrides?.find(ov => ov.name === override.name);
                if (possible && possible.name === CompilerOverrideType.toolchain) {
                    return override.value;
                }
            }
        }

        return this.toolchainPath;
    }

    getOverridenToolchainPath(overrides: ConfiguredOverrides): string | undefined {
        for (const override of overrides) {
            if (override.name !== CompilerOverrideType.env && override.value) {
                const possible = this.compiler.possibleOverrides?.find(ov => ov.name === override.name);
                if (possible && possible.name === CompilerOverrideType.toolchain) {
                    return override.value;
                }
            }
        }

        return undefined;
    }

    changeOptionsBasedOnOverrides(options: string[], overrides: ConfiguredOverrides): string[] {
        const overriddenToolchainPath = this.getOverridenToolchainPath(overrides);
        const sysrootPath = overriddenToolchainPath
            ? getSysrootByToolchainPath(overriddenToolchainPath)
            : this.toolchainPath
              ? getSysrootByToolchainPath(this.toolchainPath)
              : undefined;
        const targetOverride = overrides.find(ov => ov.name === CompilerOverrideType.arch);
        const hasNeedForSysRoot =
            targetOverride && targetOverride.name !== CompilerOverrideType.env && !targetOverride.value.includes('x86');

        for (const override of overrides) {
            if (override.name !== CompilerOverrideType.env && override.value) {
                const possible = this.compiler.possibleOverrides?.find(ov => ov.name === override.name);
                if (!possible) continue;

                switch (possible.name) {
                    case CompilerOverrideType.toolchain: {
                        if (hasToolchainArg(options)) {
                            options = replaceToolchainArg(options, override.value);
                        } else {
                            for (const flag of possible.flags) {
                                options.push(flag.replace(c_value_placeholder, override.value));
                            }
                        }

                        if (sysrootPath) {
                            if (hasSysrootArg(options)) {
                                options = replaceSysrootArg(options, sysrootPath);
                            } else if (hasNeedForSysRoot) {
                                options.push(clang_style_sysroot_flag + sysrootPath);
                            }
                        }
                        break;
                    }
                    case CompilerOverrideType.arch: {
                        let betterTarget = override.value;
                        if (overriddenToolchainPath) {
                            betterTarget = getSpecificTargetBasedOnToolchainPath(
                                override.value,
                                overriddenToolchainPath,
                            );
                        }

                        for (const flag of possible.flags) {
                            options.push(flag.replace(c_value_placeholder, betterTarget));
                        }
                        break;
                    }
                    default: {
                        for (const flag of possible.flags) {
                            options.push(flag.replace(c_value_placeholder, override.value));
                        }
                        break;
                    }
                }
            }
        }

        return options;
    }

    prepareOptRemarksArgs(options: string[], outputFilename: string): string[] {
        return options.concat(unwrap(this.compiler.optArg));
    }

    prepareArguments(
        userOptions: string[],
        filters: ParseFiltersAndOutputOptions,
        backendOptions: CompilerBackendOptions,
        inputFilename: string,
        outputFilename: string,
        libraries: SelectedLibraryVersion[],
        overrides: ConfiguredOverrides,
    ) {
        let options = this.optionsForFilter(filters, outputFilename, userOptions);
        backendOptions = backendOptions || {};

        options = options.concat(this.optionsForBackend(backendOptions, outputFilename));

        if (this.compiler.options) {
            options = options.concat(splitArguments(this.compiler.options));
        }

        if (this.compiler.supportsOptOutput && backendOptions.produceOptInfo) {
            options = this.prepareOptRemarksArgs(options, outputFilename);
        }
        if (this.compiler.supportsStackUsageOutput && backendOptions.produceStackUsageInfo) {
            options = options.concat(unwrap(this.compiler.stackUsageArg));
        }

        const toolchainPath = this.getDefaultOrOverridenToolchainPath(backendOptions.overrides || []);

        const dirPath = path.dirname(inputFilename);

        const libIncludes = this.getIncludeArguments(libraries, dirPath);
        const libOptions = this.getLibraryOptions(libraries);
        const {libLinks, libPathsAsFlags, staticLibLinks} = this.getLibLinkInfo(
            filters,
            libraries,
            toolchainPath,
            dirPath,
        );

        userOptions = this.filterUserOptions(userOptions) || [];
        [options, overrides] = this.fixIncompatibleOptions(options, userOptions, overrides);
        options = this.changeOptionsBasedOnOverrides(options, overrides);

        return this.orderArguments(
            options,
            inputFilename,
            libIncludes,
            libOptions,
            libPathsAsFlags,
            libLinks,
            userOptions,
            staticLibLinks,
        );
    }

    /**
     * The compiler's arguments with the request's extra translation units after its source, for a run that links. Only
     * for that run: the other views of the source, and a run that stops at assembly or an object, take it alone.
     */
    protected withExtraUnits(
        args: string[],
        inputFilename: string,
        backendOptions: CompilerBackendOptions,
        filters: ParseFiltersAndOutputOptions,
    ): string[] {
        const units: string[] = backendOptions.extraUnits ?? [];
        if (units.length === 0 || !filters.binary || filters.binaryObject) return args;
        const source = this.sourceFileIndex(args, inputFilename);
        const dirPath = path.dirname(inputFilename);
        const unitArgs = units.map(unit => this.filename(utils.resolveWithinDir(dirPath, unit)));
        return [...args.slice(0, source + 1), ...unitArgs, ...args.slice(source + 1)];
    }

    protected getLibLinkInfo(
        filters: ParseFiltersAndOutputOptions,
        libraries: SelectedLibraryVersion[],
        toolchainPath: string | undefined,
        dirPath: string,
    ) {
        let libLinks: string[] = [];
        let libPathsAsFlags: string[] = [];
        let staticLibLinks: string[] = [];

        if (filters.binary) {
            libLinks = (this.getSharedLibraryLinks(libraries).filter(Boolean) as string[]) || [];
            libPathsAsFlags = this.getSharedLibraryPathsAsArguments(libraries, undefined, toolchainPath, dirPath);
            const libPaths = this.getSharedLibraryPaths(libraries, dirPath);
            staticLibLinks = (this.getStaticLibraryLinks(libraries, libPaths).filter(Boolean) as string[]) || [];
        }
        return {libLinks, libPathsAsFlags, staticLibLinks};
    }

    protected fixIncompatibleOptions(
        options: string[],
        userOptions: string[],
        overrides: ConfiguredOverrides,
    ): [string[], ConfiguredOverrides] {
        return [options, overrides];
    }

    filterUserOptions(userOptions: string[]): string[] {
        return userOptions;
    }

    async generateAST(inputFilename: string, options: string[]): Promise<AstResultLine[]> {
        // These options make Clang produce an AST dump
        const newOptions = options
            .filter(option => option !== '-fcolor-diagnostics')
            .concat(['-Xclang', '-ast-dump', '-fsyntax-only']);

        const execOptions = this.getDefaultExecOptions();
        // A higher max output is needed for when the user includes headers
        execOptions.maxOutput = 1024 * 1024 * 1024;

        return this.llvmAst.processAst(
            await this.runCompiler(this.compiler.exe, newOptions, this.filename(inputFilename), execOptions),
        );
    }

    async generatePP(
        inputFilename: string,
        compilerOptions: string[],
        rawPpOptions: PPOptions,
    ): Promise<{numberOfLinesFiltered: number; output: string}> {
        // -E to dump preprocessor output, remove -o so it is dumped to stdout
        compilerOptions = compilerOptions.concat(['-E']);
        removeOption(compilerOptions, '-o');

        // Avoid the warning/error "argument unused during compilation: '-S'"
        compilerOptions = compilerOptions.filter(option => option !== '-S');

        const ppOptions = _.extend(
            {
                'filter-headers': false,
                'clang-format': false,
            },
            rawPpOptions,
        );

        const execOptions = this.getDefaultExecOptions();
        // A higher max output is needed for when the user includes headers
        execOptions.maxOutput = 1024 * 1024 * 1024;
        const result = await this.runCompilerRawOutput(
            this.compiler.exe,
            compilerOptions,
            this.filename(inputFilename),
            execOptions,
        );
        let output = result.stdout;

        let numberOfLinesFiltered = 0;
        if (ppOptions['filter-headers']) {
            [numberOfLinesFiltered, output] = this.filterPP(output);
        }
        if (ppOptions['clang-format']) {
            output = await this.applyClangFormat(output);
        }

        return {
            numberOfLinesFiltered,
            output: output,
        };
    }

    filterPP(stdout: string): any[] {
        // Every compiler except Chibicc, as far as I've tested, outputs these line annotations
        // Compiler test: https://godbolt.org/z/K7Pncjs4o
        // Matching things like:
        // # 4 "/app/example.cpp"
        // # 11 "/usr/include/x86_64-linux-gnu/gnu/stubs.h" 2 3 4
        // #line 1816 "C:/WinSdk/Include/10.0.18362.0/ucrt\\corecrt.h"
        // # 13 "" 3
        // regex test cases: https://regex101.com/r/9dOsUI/1
        const lines = stdout.split('\n');
        const ppLineRe = /^\s*#\s*(?:line)?\s*\d+\s*"((?:\\"|[^"])*)"/i;
        let isInSourceRegion = true;
        let numberOfLinesFiltered = 0;
        const filteredLines: string[] = [];
        for (const line of lines) {
            const match = line.match(ppLineRe);
            if (match === null) {
                if (isInSourceRegion) {
                    filteredLines.push(line);
                } else {
                    numberOfLinesFiltered++;
                }
            } else {
                const path = match[1];
                if (
                    path.trim() === '' ||
                    path === '<source>' ||
                    path === '<stdin>' ||
                    path.endsWith('.c') ||
                    path.endsWith('.cpp')
                ) {
                    isInSourceRegion = true;
                } else {
                    isInSourceRegion = false;
                }
                numberOfLinesFiltered++;
            }
        }
        return [numberOfLinesFiltered, filteredLines.join('\n')];
    }

    async applyClangFormat(output: string): Promise<string> {
        try {
            // Currently hard-coding llvm style
            const {stdout, stderr} = await this.env.formattingService.format('clangformat', output, {
                baseStyle: 'LLVM',
                tabWidth: 4,
                useSpaces: true,
            });
            if (stderr) {
                return stdout + '\n/* clang-format stderr:\n' + stderr.trim() + '\n*/';
            }
            return stdout;
        } catch (err) {
            logger.error('Internal formatter error', {err});
            return '/* <Error while running clang-format> */\n\n' + output;
        }
    }

    async generateIR(
        inputFilename: string,
        options: string[],
        irOptions: LLVMIrBackendOptions,
        produceCfg: boolean,
        filters: ParseFiltersAndOutputOptions,
    ) {
        const newOptions: string[] = [];

        if (irOptions.noDiscardValueNames && this.compiler.optPipeline?.noDiscardValueNamesArg) {
            newOptions.push(...this.compiler.optPipeline.noDiscardValueNamesArg);
        }

        newOptions.push(
            // `-E` /`-fsave-optimization-record` switches caused simultaneus writes into some output files,
            // see bugs #5854 / #6745
            ...removeOptionsThatClashWithMainOutput(options),
            // produce IR
            ...unwrap(this.compiler.irArg),
        );

        const execOptions = this.getDefaultExecOptions();
        // A higher max output is needed for when the user includes headers
        execOptions.maxOutput = 1024 * 1024 * 1024;

        const output = await this.runCompiler(this.compiler.exe, newOptions, this.filename(inputFilename), execOptions);
        if (output.code !== 0) {
            return {
                code: output.code,
                compilationOptions: newOptions,
                asm: [{text: 'Failed to run compiler to get IR code'}],
            };
        }
        const ir = await this.processIrOutput(output, irOptions, filters, newOptions);

        const result: {
            code: number;
            compilationOptions?: string[];
            asm: ParsedAsmResultLine[];
            cfg?: Record<string, cfg.CFG>;
        } = {
            code: output.code,
            compilationOptions: newOptions,
            asm: ir.asm,
        };

        if (result.asm.length > 0 && result.asm[result.asm.length - 1].text === '[truncated; too many lines]') {
            return result;
        }

        if (produceCfg) {
            result.cfg = await cfg.generateStructure(
                this.compiler,
                ir.asm.map(line => ({text: line.text})),
                true,
            );
        }

        return result;
    }

    async processIrOutput(
        output: CompilationResult,
        irOptions: LLVMIrBackendOptions,
        filters: ParseFiltersAndOutputOptions,
        options?: string[],
    ): Promise<{
        asm: ParsedAsmResultLine[];
        languageId: string;
    }> {
        const irPath = this.getIrOutputFilename(output.inputFilename!, filters, irOptions, options);
        if (await utils.isRegularFile(irPath)) {
            const output = await this.readOutputText(irPath, 'LLVM IR');
            return await this.llvmIr.process(output, irOptions);
        }
        return {
            asm: [{text: 'Internal error; unable to open output path'}],
            languageId: 'llvm-ir',
        };
    }

    getClangirOutputFilename(inputFilename: string) {
        return utils.changeExtension(inputFilename, '.cir');
    }

    async generateClangir(
        inputFilename: string,
        options: string[],
        clangirOptions: ClangirBackendOptions,
    ): Promise<ResultLine[]> {
        if (clangirOptions.flatCFG) return this.generateFlatClangir(inputFilename, options);

        const outputFilename = this.getClangirOutputFilename(inputFilename);

        const newOptions = [...options];
        newOptions.push('-Xclang', '-emit-cir');

        // Replace `-o <name>.s` with `-o <name>.cir`
        removeOption(newOptions, '-o');
        newOptions.push('-o', outputFilename);

        const execOptions = this.getDefaultExecOptions();
        const output = await this.runCompiler(this.compiler.exe, newOptions, this.filename(inputFilename), execOptions);
        if (output.code !== 0) {
            return [{text: 'Failed to run compiler to get ClangIR code'}];
        }
        return this.readOutputLines(outputFilename);
    }

    // Upstream clang has no -emit-cir-flat (that was only in the ClangIR incubator), so flattened CIR comes from
    // dumping the module after the cir-flatten-cfg pass. That pass only runs on the -fclangir codegen path, and
    // MLIR writes the dump to stderr.
    async generateFlatClangir(inputFilename: string, options: string[]): Promise<ResultLine[]> {
        // As in generateIR, these make the two runs write the same files at once (#5854 / #6745)
        const newOptions = removeOptionsThatClashWithMainOutput(options)
            // -S -emit-llvm stops after lowering to LLVM IR: the pass we want has run by then, and the backend hasn't.
            // In binary mode that leaves any linker flags unused, which -Werror would otherwise turn into an error.
            .concat([
                '-Xclang',
                '-fclangir',
                '-S',
                '-emit-llvm',
                '-Wno-unused-command-line-argument',
                '-mmlir',
                '--mlir-print-ir-after=cir-flatten-cfg',
            ]);
        // Keep this run's assembly away from the main compilation's output file, which is written concurrently.
        const outputIndex = newOptions.indexOf('-o');
        if (outputIndex >= 0) newOptions.splice(outputIndex, 2);
        newOptions.push('-o', this.getClangirOutputFilename(inputFilename));

        const execOptions = this.getDefaultExecOptions();
        execOptions.maxOutput = 1024 * 1024 * 1024;
        const output = await this.runCompilerRawOutput(
            this.compiler.exe,
            newOptions,
            this.filename(inputFilename),
            execOptions,
        );
        if (output.truncated) {
            return [{text: 'Exceeded max output limit'}];
        }
        // The dump is printed as soon as the pass has run, so it is still worth showing if a later stage failed.
        const lines = extractFlattenedClangir(output.stderr);
        if (lines) return lines.map(line => ({text: line}));
        // ClangIR codegen is incomplete, so show why it failed (often "not yet implemented") rather than just that.
        const reason = output.stderr
            .split(/\r?\n/)
            .filter(line => line.trim() !== '')
            .slice(0, 1000)
            .map(line => ({text: utils.maskRootdir(utils.filterEscapeSequences(line))}));
        const summary =
            output.code === 0
                ? 'No flattened ClangIR found in the compiler output'
                : 'Failed to run compiler to get ClangIR code';
        return [{text: summary}, ...reason];
    }

    async generateOptPipeline(
        inputFilename: string,
        options: string[],
        filters: ParseFiltersAndOutputOptions,
        optPipelineOptions: OptPipelineBackendOptions,
    ): Promise<OptPipelineOutput | undefined> {
        // These options make Clang produce the pass dumps
        const compilationOptions = options
            .filter(option => option !== '-fcolor-diagnostics')
            .concat(unwrap(this.compiler.optPipeline?.arg))
            .concat(optPipelineOptions.fullModule ? unwrap(this.compiler.optPipeline?.moduleScopeArg) : [])
            .concat(
                optPipelineOptions.noDiscardValueNames ? unwrap(this.compiler.optPipeline?.noDiscardValueNamesArg) : [],
            )
            .concat(this.compiler.debugPatched ? ['-mllvm', '--debug-to-stdout'] : []);

        const execOptions = this.getDefaultExecOptions();
        execOptions.maxOutput = this.maxOptPipelineSize;

        const compileStart = performance.now();
        const output = await this.runCompiler(
            this.compiler.exe,
            compilationOptions,
            this.filename(inputFilename),
            execOptions,
        );
        const compileEnd = performance.now();

        const result = {code: output.code, compilationOptions};

        if (output.truncated) {
            return {
                error: 'Exceeded max output limit',
                results: {},
                compileTime: output.execTime || compileEnd - compileStart,
                ...result,
            };
        }

        if (output.timedOut) {
            return {
                error: 'Invocation timed out',
                results: {},
                compileTime: output.execTime || compileEnd - compileStart,
                ...result,
            };
        }

        if (output.code) {
            return {
                error: `Invocation failed.\n\n${utils.resultLinesToText(output.stderr)}\n${utils.resultLinesToText(output.stdout)}`,
                results: {},
                compileTime: output.execTime || compileEnd - compileStart,
                ...result,
            };
        }

        try {
            const parseStart = performance.now();
            const optPipeline = await this.processOptPipeline(
                output,
                filters,
                optPipelineOptions,
                this.compiler.debugPatched,
            );

            if (optPipelineOptions.demangle) {
                // apply demangles after parsing, would otherwise greatly complicate the parsing of the passes
                const demangler = this.createLlvmIrDemangler();
                // collect labels off the raw input
                if (this.compiler.debugPatched) {
                    demangler.collect({asm: output.stdout});
                } else {
                    demangler.collect({asm: output.stderr});
                }
                return {
                    results: await demangler.demangleLLVMPasses(optPipeline),
                    compileTime: compileEnd - compileStart,
                    parseTime: performance.now() - parseStart,
                    ...result,
                };
            }
            return {
                results: optPipeline,
                compileTime: compileEnd - compileStart,
                parseTime: performance.now() - parseStart,
                ...result,
            };
        } catch (e: any) {
            return {
                error: e.toString(),
                results: {},
                compileTime: compileEnd - compileStart,
                ...result,
            };
        }
    }

    async processOptPipeline(
        output: CompilationResult,
        filters: ParseFiltersAndOutputOptions,
        optPipelineOptions: OptPipelineBackendOptions,
        debugPatched?: boolean,
    ) {
        return this.llvmPassDumpParser.process(
            debugPatched ? output.stdout : output.stderr,
            filters,
            optPipelineOptions,
        );
    }

    async generateRustMirOptPipeline(inputFilename: string, options: string[]): Promise<OptPipelineOutput> {
        const mirDumpDir = await fs.mkdtemp(path.join(path.dirname(this.filename(inputFilename)), 'mir_dump'));
        const newOptions = [
            ...options,
            '-Zdump-mir=all',
            `-Zdump-mir-dir=${mirDumpDir}`,
            `-Cextra-filename=${path.basename(mirDumpDir)}`,
        ];
        const execOptions = this.getDefaultExecOptions();

        const compileStart = performance.now();
        try {
            const output = await this.runCompiler(
                this.compiler.exe,
                newOptions,
                this.filename(inputFilename),
                execOptions,
            );
            const compileEnd = performance.now();

            const result = {code: output.code, compilationOptions: newOptions};

            // ignore `output.truncated` because we are not interested in `stdout`/`stderr`

            if (output.timedOut) {
                return {
                    error: 'Invocation timed out',
                    results: {},
                    compileTime: output.execTime || compileEnd - compileStart,
                    ...result,
                };
            }

            if (output.code) {
                return {
                    error: `Invocation failed.\n\n${utils.resultLinesToText(output.stderr)}\n${utils.resultLinesToText(output.stdout)}`,
                    results: {},
                    compileTime: output.execTime || compileEnd - compileStart,
                    ...result,
                };
            }

            try {
                const maxSize = this.env.ceProps('max-asm-size', 64 * 1024 * 1024);
                const parseStart = performance.now();
                const results = await this.processRustMirOptPipeline(mirDumpDir, maxSize);
                return {
                    results,
                    compileTime: compileEnd - compileStart,
                    parseTime: performance.now() - parseStart,
                    ...result,
                };
            } catch (e: any) {
                if (e instanceof MirDumpTooLargeError) {
                    return {
                        error: 'Exceeded max output limit',
                        results: {},
                        compileTime: compileEnd - compileStart,
                        ...result,
                    };
                }
                return {
                    error: e.toString(),
                    results: {},
                    compileTime: compileEnd - compileStart,
                    ...result,
                };
            }
        } finally {
            await fs.rm(mirDumpDir, {recursive: true, force: true}).catch(() => {});
        }
    }

    async processRustMirOptPipeline(mirDumpDir: string, maxBytes?: number): Promise<OptPipelineResults> {
        return await parseMirPassDump(mirDumpDir, maxBytes);
    }

    getRustMacroExpansionOutputFilename(inputFilename: string) {
        return utils.changeExtension(inputFilename, '.expanded.rs');
    }

    getRustHirOutputFilename(inputFilename: string) {
        return utils.changeExtension(inputFilename, '.hir');
    }

    getRustMirOutputFilename(outputFilename: string) {
        return utils.changeExtension(outputFilename, '.mir');
    }

    getHaskellCoreOutputFilename(inputFilename: string) {
        return utils.changeExtension(inputFilename, '.dump-simpl');
    }

    getHaskellStgOutputFilename(inputFilename: string) {
        return utils.changeExtension(inputFilename, '.dump-stg-final');
    }

    getHaskellCmmOutputFilename(inputFilename: string) {
        return utils.changeExtension(inputFilename, '.dump-cmm');
    }

    getLeanCOutputFilename(outputFilename: string) {
        return utils.changeExtension(outputFilename, '.c');
    }

    getYulOutputFilename(defaultOutputFilename: string) {
        return utils.changeExtension(defaultOutputFilename, '.yul');
    }

    // Currently called for getting macro expansion and HIR.
    // It returns the content of the output file created after using -Z unpretty=<unprettyOpt>.
    // The outputFriendlyName is a free form string used in case of error.
    async generateRustUnprettyOutput(
        inputFilename: string,
        options: string[],
        unprettyOpt: string,
        outputFilename: string,
        outputFriendlyName: string,
    ): Promise<WithOptions<ResultLine[]>> {
        const execOptions = this.getDefaultExecOptions();

        const rustcOptions = [...options];
        removeOption(rustcOptions, '-o');
        rustcOptions.push('-o', outputFilename, `-Zunpretty=${unprettyOpt}`);

        const {code} = await this.runCompiler(this.compiler.exe, rustcOptions, inputFilename, execOptions);
        const output =
            code === 0
                ? await this.readOutputLines(outputFilename)
                : [{text: `Failed to run compiler to get Rust ${outputFriendlyName}`}];
        return {output, code, compilationOptions: rustcOptions};
    }

    async generateRustMacroExpansion(inputFilename: string, options: string[]): Promise<WithOptions<ResultLine[]>> {
        const macroExpPath = this.getRustMacroExpansionOutputFilename(inputFilename);
        return this.generateRustUnprettyOutput(inputFilename, options, 'expanded', macroExpPath, 'Macro Expansion');
    }

    async generateRustHir(inputFilename: string, options: string[]): Promise<WithOptions<ResultLine[]>> {
        const hirPath = this.getRustHirOutputFilename(inputFilename);
        return this.generateRustUnprettyOutput(inputFilename, options, 'hir-tree', hirPath, 'HIR');
    }

    async processRustMirOutput(outputFilename: string, output: CompilationResult): Promise<ResultLine[]> {
        const mirPath = this.getRustMirOutputFilename(outputFilename);
        if (output.code !== 0) {
            return [{text: 'Failed to run compiler to get Rust MIR'}];
        }
        return this.readOutputLines(mirPath, 'MIR');
    }

    async generateClojureMacroExpansion(inputFilename: string, options: string[]): Promise<ResultLine[]> {
        return [{text: 'Clojure Macro Expansion not applicable to current compiler.'}];
    }

    async processMachIrOutput(inputFilename: string, output: CompilationResult): Promise<ParsedAsmResultLine[]> {
        return [{text: 'Mach IR not applicable to current compiler.'}];
    }

    async processHaskellExtraOutput(outpath: string, output: CompilationResult): Promise<ResultLine[]> {
        if (output.code !== 0) {
            return [{text: 'Failed to run compiler to get Haskell Core'}];
        }
        if (await utils.isRegularFile(outpath)) {
            let content: string;
            try {
                content = await utils.readOutputFile(outpath, this.maxOutputSize(), 'utf8');
            } catch (e) {
                if (!(e instanceof utils.OutputFileTooLargeError)) throw e;
                return [{text: this.outputTooLargeText('Haskell output', e)}];
            }
            // output file starts with
            //
            // ==================== <HEADER> ====================
            //
            // we want to drop this to make the output nicer
            return content
                .split('\n')
                .slice(3)
                .map(line => ({
                    text: line,
                }));
        }
        return [{text: 'Internal error; unable to open output path'}];
    }

    async processLeanCOutput(
        outputFilename: string,
        output: CompilationResult,
        options?: {['clang-format']: boolean} | null,
    ): Promise<ResultLine[]> {
        if (output.code !== 0) {
            return [{text: 'Failed to run compiler to get Lean C output'}];
        }
        const outpath = this.getLeanCOutputFilename(outputFilename);
        if (await utils.isRegularFile(outpath)) {
            let content: string;
            try {
                content = await utils.readOutputFile(outpath, this.maxOutputSize(), 'utf8');
            } catch (e) {
                if (!(e instanceof utils.OutputFileTooLargeError)) throw e;
                return [{text: this.outputTooLargeText('C', e)}];
            }
            if (options?.['clang-format']) {
                content = await this.applyClangFormat(content);
            }
            return content.split('\n').map(line => ({text: line}));
        }
        return [{text: 'Internal error; unable to open output path'}];
    }

    async processYulOutput(
        defaultOutputFilename: string,
        result: CompilationResult,
        yulOptions: YulBackendOptions,
    ): Promise<ResultLine[]> {
        if (result.code !== 0) {
            return [{text: 'Failed to run compiler to get Yul intermediary output'}];
        }

        const outputFilename = this.getYulOutputFilename(defaultOutputFilename);
        if (await utils.isRegularFile(outputFilename)) {
            const content = await this.readOutputText(outputFilename, 'Yul');
            const result: ResultLine[] = content.split('\n').map(line => ({text: line}));
            const filters: RegExp[] = [];

            if (yulOptions.filterDebugInfo) {
                const debugInfoRe = /^\s*\/\/\/ @(use-src|src|ast-id)/;
                filters.push(debugInfoRe);
            }

            return result.filter(line => filters.every(re => !line.text.match(re)));
        }

        return [{text: 'Internal error: Unable to open output path'}];
    }

    /**
     * Get the LLVM IR output filename.
     *
     * @param inputFilename Input filename.
     * @param filters Can be used if this base method is overridden. E.g. in order to know whether a binary is being produced (used by Rust).
     * @param irOptions Can be used if this base method is overridden. E.g. in order return an output file based on `irOptions` (used by Resolc).
     * @param options The options the IR was generated with, when known. E.g. Spice names its IR file after the optimisation level.
     */
    getIrOutputFilename(
        inputFilename: string,
        filters?: ParseFiltersAndOutputOptions,
        irOptions?: LLVMIrBackendOptions,
        options?: string[],
    ): string {
        return utils.changeExtension(inputFilename, '.ll');
    }

    isCacheKey(key: CacheKey | CompilationCacheKey | undefined): key is CacheKey {
        return key !== undefined && (key as CacheKey).backendOptions !== undefined;
    }

    getOutputFilename(dirPath: string, outputFilebase: string, key?: CacheKey | CompilationCacheKey): string {
        let filename: string;

        if (this.isCacheKey(key) && key.backendOptions.customOutputFilename) {
            filename = key.backendOptions.customOutputFilename;
        } else {
            filename = `${outputFilebase}.s`;
        }

        if (dirPath) {
            return path.join(dirPath, filename);
        }
        return filename;
    }

    getExecutableFilename(dirPath: string, outputFilebase: string, key?: CacheKey | CompilationCacheKey) {
        return this.getOutputFilename(dirPath, outputFilebase, key);
    }

    async processGnatDebugOutput(inputFilename: string, result: CompilationResult) {
        const contentDebugExpanded: ResultLine[] = [];
        const contentDebugTree: ResultLine[] = [];
        const keep_stdout: ResultLine[] = [];

        // stdout layout:
        //
        // ----- start
        // everything here stays
        // ... in stdout
        // ... until :
        // Source recreated from tree... <-\
        // everything here is              |
        // ... sent in expanded            | this is optionnal
        // ... pane... until :           <-/
        // Tree created for ...          <-\
        // everything after is             | this is optionnal
        // ... sent in Tree pane         <-/
        // ----- EOF
        const startOfExpandedCode = /^Source recreated from tree/;
        const startOfTree = /^Tree created for/;

        let isInExpandedCode = false;
        let isInTree = false;

        for (const obj of Object.values(result.stdout) as ResultLine[]) {
            if (!isInExpandedCode && startOfExpandedCode.test(obj.text)) {
                isInExpandedCode = true;
                isInTree = false;
            } else if (!isInTree && startOfTree.test(obj.text)) {
                isInExpandedCode = false;
                isInTree = true;
            }

            if (isInExpandedCode) {
                contentDebugExpanded.push(obj);
            } else if (isInTree) {
                contentDebugTree.push(obj);
            } else {
                keep_stdout.push(obj);
            }
        }

        // Do not check compiler result before looking for expanded code. The
        // compiler may exit with an error after the emission. This dump is also
        // very usefull to debug error message.

        if (contentDebugExpanded.length === 0)
            if (result.code === 0) {
                contentDebugExpanded.push({
                    text: 'GNAT exited successfully but the expanded code is missing, something is wrong',
                });
            } else {
                contentDebugExpanded.push({text: 'GNAT exited with an error and did not create the expanded code'});
            }

        if (contentDebugTree.length === 0)
            if (result.code === 0) {
                contentDebugTree.push({text: 'GNAT exited successfully but the Tree is missing, something is wrong'});
            } else {
                contentDebugTree.push({text: 'GNAT exited with an error and did not create the Tree'});
            }

        return {
            stdout: keep_stdout,
            tree: contentDebugTree,
            expandedcode: contentDebugExpanded,
        };
    }

    /**
     * @returns {{filename_suffix: string, name: string, command_prefix: string}}
     * `filename_suffix`: dump file name suffix if GCC default dump name is used
     *
     * `name`: the name to be displayed in the UI
     *
     * `command_prefix`: command prefix to be used in case this dump is to be
     *  created using a targeted option (eg. -fdump-rtl-expand)
     */
    fromInternalGccDumpName(internalDumpName: string, selectedPasses: string[]) {
        if (!selectedPasses) selectedPasses = ['ipa', 'tree', 'rtl'];

        // #6744: the pass name (group 2) can contain a single space, for 'rtl pre'
        const internalNameRe = new RegExp('^\\s*(' + selectedPasses.join('|') + ')-([\\w_-]+(?: [\\w_-]+)?).*ON$');
        const match = internalDumpName.match(internalNameRe);
        if (match) {
            // for 'rtl pre', file_ext should be just 'pre'
            const file_ext = match[2].includes(' ') ? match[2].split(' ')[1] : match[2];
            return {
                filename_suffix: `${match[1][0]}.${file_ext}`,
                name: match[2] + ' (' + match[1] + ')',
                command_prefix: `-fdump-${match[1]}-${file_ext}`,
            };
        }
        return null;
    }

    /**
     * Parse a GCC dump file name (`<inputbase>.<NNN><letter>.<passname>`, e.g.
     * `example.cpp.255r.expand`) into the same descriptor shape as fromInternalGccDumpName.
     * Returns null for files that aren't pass dumps (the .s output, .o, the source, ...).
     * `nnn` is GCC's global pass-execution counter, used to order the drop-down.
     */
    passObjectFromDumpFilename(filename: string) {
        // letter: t=tree, r=rtl, i=ipa. passname has hyphens/digits/underscores but no dots.
        const match = filename.match(/\.(\d+)([tri])\.([\w-]+)$/);
        if (!match) return null;

        const category = {t: 'tree', r: 'rtl', i: 'ipa'}[match[2] as 't' | 'r' | 'i'];
        const passName = match[3];
        return {
            nnn: Number.parseInt(match[1], 10),
            // Keep these three fields byte-identical to fromInternalGccDumpName: the frontend
            // keys TomSelect items by `name` and rebuilds the others from the stored suffix.
            filename_suffix: `${match[2]}.${passName}`,
            name: `${passName} (${category})`,
            command_prefix: `-fdump-${category}-${passName}`,
        };
    }

    /**
     * Trim a GCC dump so it only contains functions defined in the user's source file,
     * dropping functions that originate from included headers (#7870-era behaviour: this is
     * the "defined in the actual source, not included headers" filter).
     *
     * Functions are delimited by `;; Function <sym> (...)` headers. We classify a block by
     * substring rather than by parsing location syntax: tree/GIMPLE dumps annotate with
     * `[file:line]`, but RTL dumps use `"file":line` plus unrelated brackets such as `[orig:N]`,
     * so a syntax-based "first location" match is fragile and was wrongly emptying RTL passes.
     * A block is treated as a header function (and dropped) only when it references a system
     * include path but never the user's source file; everything else — including blocks with no
     * recognisable location at all — is kept. Dumps without any `;; Function` markers (IPA
     * summaries such as cgraph) are returned whole.
     *
     * `isRtlDump` selects the lineno-strip regex. `-lineno` adds `[file:line]` prefixes to every
     * GIMPLE statement; these show up in tree dumps, in IPA passes that print GIMPLE bodies (icf,
     * inline, sra, ...), and in the GIMPLE section of RTL expand dumps (which print each gimple
     * statement before the RTL it expands to). When the user disabled lineno but we forced it on
     * for origin detection, those prefixes are stripped so the dump reads as it would without
     * -lineno. RTL dumps carry extra brackets that are NOT lineno noise -- `[orig:N]`, hex operands
     * like `[0x..]`, branch probabilities like `[5.50%]` -- so the RTL strip only removes brackets
     * that contain a path ('/'), leaving those intact. The `"file":line:col` that each insn prints
     * is NOT a -lineno annotation (GCC emits it either way), so it is left alone.
     */
    trimGccDumpHeaderFunctions(
        content: string,
        sourceBasename: string,
        keepLineno: boolean,
        isRtlDump: boolean,
        keepLibraryFunctions = false,
    ): string {
        // Splitting on a lookahead keeps each `;; Function` header with its block and leaves the
        // preamble (text before the first function) as the first piece, so join('') is lossless.
        const pieces = content.split(/(?=^;; Function )/m);

        const isHeaderFunction = (piece: string) =>
            !piece.includes(sourceBasename) && /\/usr\/|\/opt\/|\/include\//.test(piece);

        const kept =
            pieces.length <= 1 || keepLibraryFunctions
                ? pieces // no function markers (e.g. IPA summary dump), or library functions wanted: keep whole
                : pieces.filter((piece, index) => index === 0 || !isHeaderFunction(piece));

        let trimmed = kept.join('');
        if (!keepLineno) {
            // Approximate the no-lineno output by removing the [file:line(:col)] prefixes that
            // -lineno forces onto GIMPLE statements (tree/IPA dumps, and the GIMPLE section of RTL
            // expand dumps).
            if (isRtlDump) {
                // RTL dumps also contain brackets that must survive: [orig:N], hex operands like
                // [0x..], branch probabilities like [5.50%], and the insn's own quoted "file":line
                // locations (bracket-free). The forced -lineno prefixes always carry a path, so
                // restrict the strip to brackets holding a path separator -- that keeps [orig:N] et al. while
                // reproducing the readable no-lineno RTL dump.
                trimmed = trimmed.replace(/\[[^[\]\n]*[/\\\\][^[\]\n]*:\d+(?::\d+)?(?: discrim \d+)?\] ?/g, '');
            } else {
                trimmed = trimmed.replace(/\[[^[\]\n]*?:\d+(?::\d+)?(?: discrim \d+)?\] ?/g, '');
            }
        }
        return trimmed;
    }

    async checkOutputFileAndDoPostProcess(
        asmResult: CompilationResult,
        outputFilename: string,
        filters: ParseFiltersAndOutputOptions,
        produceOptRemarks = false,
    ) {
        try {
            const stat = await fs.lstat(outputFilename);
            if (stat.isFile()) asmResult.asmSize = stat.size;
        } catch {
            // Ignore errors
        }
        return await this.postProcess(asmResult, outputFilename, filters, produceOptRemarks);
    }

    // The returned promises are in the order the tools were requested, but only `toolConcurrencyPerRequest` of the
    // tools run at once; the rest wait their turn. The independent and postcompilation calls don't overlap, so this
    // bounds the tool processes a request has running at any moment.
    runToolsOfType(tools: ActiveTool[], type: ToolTypeKey, compilationInfo: CompilationInfo): Promise<ToolResult>[] {
        const tooling: Promise<ToolResult>[] = [];
        if (tools) {
            const queue = new PQueue({concurrency: this.toolConcurrencyPerRequest});
            // The caller fails the request on the first failure, so once a tool has failed, don't go on to start
            // tools whose results nobody will read.
            let firstFailure: {error: unknown} | undefined;
            for (const tool of tools) {
                const matches = this.possibleTools.find(possibleTool => {
                    return possibleTool.id === tool.id && possibleTool.type === type;
                });

                if (matches) {
                    const toolPromise: Promise<ToolResult> = queue.add(async () => {
                        if (firstFailure) throw firstFailure.error;
                        try {
                            return await matches.runTool(
                                compilationInfo,
                                compilationInfo.inputFilename,
                                tool.args,
                                tool.stdin,
                                this.supportedLibraries,
                                false,
                            );
                        } catch (error) {
                            firstFailure ??= {error};
                            throw error;
                        }
                    });
                    tooling.push(toolPromise);
                }
            }
        }

        return tooling;
    }

    buildExecutable(compiler: string, options: string[], inputFilename: string, execOptions: ExecutionOptionsWithEnv) {
        // default implementation, but should be overridden by compilers
        return this.runCompiler(compiler, options, inputFilename, execOptions, {execute: true, binary: true});
    }

    protected maskPathsInArgumentsForUser(args: string[]): string[] {
        const maskedArgs: string[] = [];
        for (const arg of args) {
            // Keep the `/app/` prefix: these are shown as the command line the compiler
            // ran, and dropping it made the source file look relative while the compiler
            // was given an absolute path.
            maskedArgs.push(utils.maskRootdirKeepingAppPrefix(arg));
        }
        return maskedArgs;
    }

    async getRequiredLibraryVersions(libraries: SelectedLibraryVersion[]): Promise<Record<string, VersionInfo>> {
        const libraryDetails: Record<string, VersionInfo> = {};
        _.each(libraries, selectedLib => {
            const foundVersion = this.findLibVersion(selectedLib);
            if (foundVersion) {
                if (selectedLib.buildType) foundVersion.buildType = selectedLib.buildType;
                libraryDetails[selectedLib.id] = foundVersion;
            }
        });
        return libraryDetails;
    }

    async setupBuildEnvironment(key: CacheKey, dirPath: string, binary: boolean): Promise<BuildEnvSetupResult> {
        if (this.buildenvsetup) {
            const libraryDetails = await this.getRequiredLibraryVersions(key.libraries);
            return this.buildenvsetup.setup(key, dirPath, libraryDetails, binary);
        }
        return {downloads: [], unavailableLibraries: []};
    }

    // Otherwise the user sees only what the missing package causes, such as a header not found, with no hint that
    // the library they selected is the reason.
    protected noteUnavailableLibraries(result: {stderr: ResultLine[]}, libraries: UnavailableLibrary[]) {
        if (libraries.length === 0) return;
        result.stderr = [
            ...libraries.map(lib => ({
                text: `Library ${lib.id} version ${lib.version} is not available for this compiler and options`,
            })),
            ...result.stderr,
        ];
    }

    protected async writeMultipleFiles(files: FiledataPair[], dirPath: string) {
        // Every name is checked before any write starts, and every write settles before this rejects: the caller
        // removes the directory as soon as it does, which must not race a write still making its subdirectory.
        const fullpaths = files.map(file => {
            if (!file.filename) throw new Error('One of more files do not have a filename');
            return utils.resolveWithinDir(dirPath, file.filename);
        });
        return utils.allSettledOrThrow(files.map((file, i) => utils.outputTextFile(fullpaths[i], file.contents)));
    }

    protected async writeAllFiles(dirPath: string, source: string, files: FiledataPair[]) {
        if (!source) throw new Error(`File ${this.compileFilename} has no content or file is missing`);

        const inputFilename = path.join(dirPath, this.compileFilename);
        await fs.writeFile(inputFilename, source);

        if (files && files.length > 0) {
            await this.writeMultipleFiles(files, dirPath);
        }

        return {
            inputFilename,
        };
    }

    /** Write out a build system project: its manifest (as the main source), plus all the other files. */
    async writeProjectFiles(dirPath: string, manifestFilename: string, source: string, files: FiledataPair[]) {
        if (!source) throw new Error(`File ${manifestFilename} has no content or file is missing`);

        const inputFilename = path.join(dirPath, manifestFilename);
        await fs.writeFile(inputFilename, source);

        if (files && files.length > 0) {
            await this.writeMultipleFiles(files, dirPath);
        }

        return {
            inputFilename,
        };
    }

    async buildExecutableInFolder(key: CacheKey, dirPath: string): Promise<BuildResult> {
        const writeSummary = await this.writeAllFiles(dirPath, key.source, key.files);
        const setupStart = performance.now();
        const {downloads, unavailableLibraries} = await this.setupBuildEnvironment(key, dirPath, true);
        const buildEnvSetupTime = Math.round(performance.now() - setupStart);

        const inputFilename = writeSummary.inputFilename;

        const outputFilename = this.getExecutableFilename(dirPath, this.outputFilebase, key);
        this.assertInsideDir(dirPath, outputFilename);

        const buildFilters: ParseFiltersAndOutputOptions = Object.assign({}, key.filters);
        buildFilters.binaryObject = false;
        buildFilters.binary = true;
        buildFilters.execute = true;

        const overrides = this.sanitizeCompilerOverrides(key.backendOptions.overrides || []);

        const compilerArguments = this.withExtraUnits(
            _.compact(
                this.prepareArguments(
                    key.options,
                    buildFilters,
                    key.backendOptions,
                    inputFilename,
                    outputFilename,
                    key.libraries,
                    overrides,
                ),
            ),
            inputFilename,
            key.backendOptions,
            buildFilters,
        );

        const execOptions = this.getDefaultExecOptions();
        execOptions.ldPath = this.getSharedLibraryPathsAsLdLibraryPaths(key.libraries, dirPath);

        this.applyOverridesToExecOptions(execOptions, overrides);
        this.prepareExecOptionsForRequest(execOptions, key, downloads);

        const result = await this.buildExecutable(this.compiler.exe, compilerArguments, inputFilename, execOptions);
        this.noteUnavailableLibraries(result, unavailableLibraries);

        return await this.afterBuild(key, dirPath, {
            ...result,
            buildEnvSetupTime,
            downloads,
            executableFilename: outputFilename,
            compilationOptions: compilerArguments,
        });
    }

    async afterBuild(key: CacheKey, dirPath: string, buildResult: BuildResult): Promise<BuildResult> {
        if (os.platform() === 'linux' && buildResult.code === 0 && buildResult.executableFilename) {
            const libraryPaths = this.getSharedLibraryPaths(key.libraries, dirPath);
            await copyCopperSpicePlugins(dirPath, buildResult.executableFilename, key.libraries, libraryPaths);
        }

        return buildResult;
    }

    async getOrBuildExecutable(
        key: CacheKey,
        bypassCache: BypassCache,
        executablePackageHash: string,
    ): Promise<BuildResult> {
        const dirPath = await this.newTempDir();
        try {
            const buildResult = await this.getOrBuildExecutableIn(key, bypassCache, executablePackageHash, dirPath);
            // However the build went, the directory is the caller's from here: it runs what is in it, and removes it.
            if (!buildResult.dirPath) buildResult.dirPath = dirPath;
            return buildResult;
        } catch (e) {
            await this.removeTempDir(dirPath);
            throw e;
        }
    }

    private async getOrBuildExecutableIn(
        key: CacheKey,
        bypassCache: BypassCache,
        executablePackageHash: string,
        dirPath: string,
    ): Promise<BuildResult> {
        if (!bypassCompilationCache(bypassCache)) {
            const buildResult = await this.loadPackageWithExecutable(key, executablePackageHash, dirPath);
            if (buildResult) return buildResult;
        }

        let buildResult: BuildResult;
        try {
            buildResult = await this.buildExecutableInFolder(key, dirPath);
            if (buildResult.code !== 0) {
                // So the caller's cleanup can find it.
                buildResult.dirPath ??= dirPath;
                return buildResult;
            }
        } catch (e) {
            return this.handleUserBuildError(e, dirPath);
        }

        buildResult.preparedLdPaths = this.getSharedLibraryPathsAsLdLibraryPathsForExecution(key, dirPath);
        buildResult.defaultExecOptions = this.getDefaultExecOptions();

        const packageStoreStart = process.hrtime.bigint();
        if (!(await this.storePackageWithExecutable(executablePackageHash, dirPath, buildResult)))
            buildResult.packageStoreFailed = true;
        const packageStoreEnd = process.hrtime.bigint();
        buildResult.packageStoreTime = utils.deltaTimeNanoToMili(packageStoreStart, packageStoreEnd);

        return buildResult;
    }

    /**
     * The packaged build for this key if the cache has one. Deliberately answerable without a directory to put it in:
     * whether something was built before is a question about the cache alone, and asking it early is what lets the
     * caller decide whether a compiler has to run at all.
     */
    async fetchExecutablePackage(executablePackageHash: string) {
        try {
            const result = await this.env.executableCache.get(executablePackageHash);
            if (result.hit) return unwrap(result.data);
            logger.debug('Tried to get executable from cache, but got a cache miss');
        } catch (err) {
            logger.error('Tried to get executable from cache, but got an error:', {err});
        }
        return undefined;
    }

    /** Write a packaged build into a directory and read back the compilation it describes. */
    async unpackExecutablePackage(
        packaged: Awaited<ReturnType<BaseCompiler['fetchExecutablePackage']>>,
        key: CacheKey,
        executablePackageHash: string,
        dirPath: string,
    ) {
        const compilationResultFilename = 'compilation-result.json';
        try {
            const startTime = process.hrtime.bigint();
            const outputFilename = path.join(dirPath, executablePackageHash);
            await fs.writeFile(outputFilename, unwrap(packaged));
            {
                logger.debug(`Using cached package ${outputFilename}`);
                await this.packager.unpack(outputFilename, dirPath);
                const buildResultsBuf = await fs.readFile(path.join(dirPath, compilationResultFilename));
                const buildResults = JSON.parse(buildResultsBuf.toString('utf8'));
                const endTime = process.hrtime.bigint();

                let inputFilename = path.join(dirPath, this.compileFilename);
                if (buildResults.inputFilename) {
                    inputFilename = path.join(dirPath, path.basename(buildResults.inputFilename));
                }

                const executableFilename = this.getExecutableFilename(dirPath, this.outputFilebase, key);
                this.assertInsideDir(dirPath, executableFilename);
                return Object.assign({}, buildResults, {
                    code: 0,
                    inputFilename: inputFilename,
                    dirPath: dirPath,
                    executableFilename,
                    packageDownloadAndUnzipTime: utils.deltaTimeNanoToMili(startTime, endTime),
                });
            }
        } catch (err) {
            logger.error('Tried to unpack a cached executable, but got an error:', {err});
        }
        return false;
    }

    async loadPackageWithExecutable(key: CacheKey, executablePackageHash: string, dirPath: string) {
        const packaged = await this.fetchExecutablePackage(executablePackageHash);
        if (!packaged) return false;
        return await this.unpackExecutablePackage(packaged, key, executablePackageHash, dirPath);
    }

    async storePackageWithExecutable(
        executablePackageHash: string,
        dirPath: string,
        compilationResult: CompilationResult,
    ): Promise<boolean> {
        const compilationResultFilename = 'compilation-result.json';

        const packDir = await this.newTempDir();
        const packagedFile = path.join(packDir, 'package.tgz');
        try {
            // first remove tmpdir from executableFilename, this path will never be the same
            //  (it's kept in the original compilationResult to keep Tools from breaking that want the full path)
            // note: couldn't use structuredClone() here, not sure why not
            const clonedResult = JSON.parse(JSON.stringify(compilationResult));
            clonedResult.executableFilename = utils.maskRootdir(clonedResult.executableFilename);

            await fs.writeFile(path.join(dirPath, compilationResultFilename), JSON.stringify(clonedResult));
            await this.packager.package(dirPath, packagedFile);
            return await this.env.executablePut(executablePackageHash, packagedFile);
        } catch (err) {
            logger.error('Caught an error trying to put to cache: ', {err});
            return false;
        } finally {
            fs.rm(packDir, {recursive: true, force: true}).catch(() => {});
        }
    }

    protected getProblemMatchers(): readonly ProblemMatcher[] {
        if (this.compiler.problemMatcher && this.compiler.problemMatcher.length > 0) {
            return resolveProblemMatcherConfig(this.compiler.problemMatcher, this.compiler.id);
        }
        return CE_DEFAULT_PROBLEM_MATCHERS;
    }

    protected getDiagnosticExtractor(): DiagnosticExtractorSpec | undefined {
        const matchers = this.getProblemMatchers();
        if (this.compiler.supportsSarif) {
            return {
                kind: 'composite',
                extractors: [{kind: 'sarif'}, {kind: 'problem-matcher', matcher: matchers}],
            };
        }
        return {kind: 'problem-matcher', matcher: matchers};
    }

    protected processExecutionResult(input: UnprocessedExecResult, inputFilename?: string): BasicExecutionResult {
        const result = utils.processExecutionResult(input, inputFilename);
        const context = {
            inputFilename,
            sourceName: this.compiler.name,
        };
        if (input.streamedDiagnostics) {
            const stderrDiags = remapDiagnosticFiles(input.streamedDiagnostics.stderr, context);
            const stdoutDiags = remapDiagnosticFiles(input.streamedDiagnostics.stdout, context);
            if (stderrDiags.length > 0) {
                result.stderr = enrichResultLinesWithDiagnostics(result.stderr, stderrDiags);
            }
            if (stdoutDiags.length > 0) {
                result.stdout = enrichResultLinesWithDiagnostics(result.stdout, stdoutDiags);
            }
            const combined = [...stderrDiags, ...stdoutDiags];
            if (combined.length > 0) {
                result.diagnostics = combined;
            }
            return result;
        }

        const spec = this.getDiagnosticExtractor();
        if (!spec) return result;

        const stream = new DiagnosticStream(spec, context);
        const stderrDiags = stream.parseText(input.stderr);
        const stdoutDiags = stream.parseText(input.stdout);

        if (stderrDiags.length > 0) {
            result.stderr = enrichResultLinesWithDiagnostics(result.stderr, stderrDiags);
        }
        if (stdoutDiags.length > 0) {
            result.stdout = enrichResultLinesWithDiagnostics(result.stdout, stdoutDiags);
        }

        const diagnostics = [...stderrDiags, ...stdoutDiags];
        if (diagnostics.length > 0) {
            result.diagnostics = diagnostics;
        }
        return result;
    }

    async runExecutableRemotely(
        executablePackageHash: string,
        executeOptions: ExecutableExecutionOptions,
        execTriple: BaseExecutionTriple,
    ): Promise<RemoteExecution> {
        const env = new RemoteExecutionEnvironment(this.env, execTriple, executablePackageHash);
        return await env.start(executeOptions);
    }

    async runExecutable(
        executable: string,
        executeParameters: ExecutableExecutionOptions,
        homeDir: string,
    ): Promise<BasicExecutionResult> {
        const execOptionsCopy: ExecutableExecutionOptions = JSON.parse(
            JSON.stringify(executeParameters),
        ) as ExecutableExecutionOptions;

        if (this.compiler.executionWrapper) {
            execOptionsCopy.args = [...this.compiler.executionWrapperArgs, executable, ...execOptionsCopy.args];
            executable = this.compiler.executionWrapper;
        }

        const execEnv: IExecutionEnvironment = new this.executionEnvironmentClass(this.env);
        return execEnv.execBinary(executable, execOptionsCopy, homeDir);
    }

    protected fixExecuteParametersForInterpreting(
        executeParameters: ExecutableExecutionOptions,
        outputFilename: string,
    ) {
        (executeParameters.args as string[]).unshift(outputFilename);
    }

    /** The program that runs the source in handleInterpreting. */
    protected getInterpreterExe(): string {
        return this.compiler.exe;
    }

    async handleInterpreting(key: CacheKey, executeParameters: ExecutableExecutionOptions): Promise<CompilationResult> {
        const source = key.source;
        return await this.withTempDir(async dirPath => {
            const outputFilename = this.getExecutableFilename(dirPath, this.outputFilebase);

            // cant use this.writeAllFiles here because outputFilename is used as the file to execute
            //  instead of inputFilename

            await fs.writeFile(outputFilename, source);
            if (key.files && key.files.length > 0) {
                await this.writeMultipleFiles(key.files, dirPath);
            }

            this.fixExecuteParametersForInterpreting(executeParameters, outputFilename);

            const result = await this.runExecutable(this.getInterpreterExe(), executeParameters, dirPath);
            return {
                ...result,
                didExecute: true,
                buildResult: {
                    code: 0,
                    timedOut: false,
                    stdout: [],
                    stderr: [],
                    downloads: [],
                    executableFilename: outputFilename,
                    compilationOptions: [],
                },
            };
        });
    }

    async doExecution(
        key: CacheKey,
        executeParameters: ExecutableExecutionOptions,
        bypassCache: BypassCache,
    ): Promise<StartedExecution> {
        if (this.compiler.interpreted) {
            return completedExecution(await this.handleInterpreting(key, executeParameters));
        }

        const executablePackageHash = this.getExecutablePackageHash(key);
        return await this.withBuiltExecutable(key, bypassCache, executablePackageHash, buildResult =>
            this.executeBuildResult(key, executeParameters, executablePackageHash, buildResult),
        );
    }

    /**
     * Build (or fetch) the executable for `key` and hand it to `fn` to run. The result `fn` returns carries the
     * build directory for the caller to remove once it has finished with it (see doTempfolderCleanup); if `fn`
     * throws instead, this is the last chance to remove it.
     */
    protected async withBuiltExecutable<T>(
        key: CacheKey,
        bypassCache: BypassCache,
        executablePackageHash: string,
        fn: (buildResult: BuildResult) => Promise<T>,
    ): Promise<T> {
        const buildResult = await this.getOrBuildExecutable(key, bypassCache, executablePackageHash);
        try {
            return await fn(buildResult);
        } catch (e) {
            if (buildResult.dirPath) await this.removeTempDir(buildResult.dirPath);
            throw e;
        }
    }

    private async executeBuildResult(
        key: CacheKey,
        executeParameters: ExecutableExecutionOptions,
        executablePackageHash: string,
        buildResult: BuildResult,
    ): Promise<StartedExecution> {
        if (buildResult.code !== 0) {
            return completedExecution({
                code: -1,
                didExecute: false,
                buildResult,
                stderr: [{text: 'Build failed'}],
                stdout: [],
                timedOut: buildResult.timedOut,
            });
        }

        if (!(await utils.fileExists(buildResult.executableFilename))) {
            const verboseResult = {
                code: -1,
                didExecute: false,
                buildResult,
                stderr: [{text: 'Executable not found'}],
                stdout: [],
                timedOut: false,
            };

            verboseResult.buildResult.stderr.push({text: 'Compiler did not produce an executable'});

            return completedExecution(verboseResult);
        }

        if (buildResult.preparedLdPaths) {
            executeParameters.ldPath = buildResult.preparedLdPaths;
        } else {
            executeParameters.ldPath = this.getSharedLibraryPathsAsLdLibraryPathsForExecution(
                key,
                buildResult.dirPath || '',
            );
        }

        executeParameters.env.PATH = [
            ...this.getSharedLibraryBinPaths(key.libraries, buildResult.dirPath),
            executeParameters.env.PATH,
        ]
            .filter(Boolean)
            .join(path.delimiter);

        const execTriple = await RemoteExecutionQuery.guessExecutionTripleForBuildresult(buildResult);
        RemoteExecutionQuery.routeBenchmark(
            execTriple,
            RemoteExecutionQuery.benchmarkSpecialty(this.env.ceProps, executeParameters),
        );
        if (!this.compiler.emulated && !matchesCurrentHost(execTriple)) {
            if (buildResult.packageStoreFailed) {
                return completedExecution({
                    code: -1,
                    didExecute: false,
                    buildResult,
                    stderr: [{text: packageNotStoredMessage(execTriple)}],
                    stdout: [],
                    execTime: 0,
                    timedOut: false,
                    okToCache: false,
                });
            }
            if (await RemoteExecutionQuery.isPossible(execTriple)) {
                const run = await this.runExecutableRemotely(executablePackageHash, executeParameters, execTriple);
                // The worker fetches the package from storage, so nothing here reads the directory any more.
                await this.doTempfolderCleanup(buildResult);
                return {
                    remote: true,
                    cancel: run.cancel,
                    watch: run.watch,
                    finish: async () =>
                        moveArtifactsIntoResult(buildResult, {
                            ...(await run.result),
                            didExecute: true,
                            buildResult: buildResult,
                        }),
                };
            }
            return completedExecution({
                code: -1,
                didExecute: false,
                buildResult,
                stderr: [{text: `No execution available for ${execTriple.toString()}`}],
                stdout: [],
                execTime: 0,
                timedOut: false,
                // The environment may only be missing for now.
                okToCache: false,
            });
        }

        const result = await this.runExecutable(
            buildResult.executableFilename,
            executeParameters,
            unwrap<string>(buildResult.dirPath),
        );
        return completedExecution(
            moveArtifactsIntoResult(buildResult, {
                ...result,
                didExecute: true,
                buildResult: buildResult,
            }),
        );
    }

    async handleExecution(
        key: CacheKey,
        executeParameters: ExecutableExecutionOptions,
        bypassCache: BypassCache,
    ): Promise<StartedExecution> {
        // stringify now so shallow copying isn't a problem, I think the executeParameters get modified
        // A benchmark sent to dedicated hosts is a different result from one run here, so give it its own key.
        const executionSpecialty = RemoteExecutionQuery.benchmarkSpecialty(this.env.ceProps, executeParameters);
        const execKey = JSON.stringify({key, executeParameters, ...(executionSpecialty && {executionSpecialty})});
        if (!bypassExecutionCache(bypassCache)) {
            const cacheResult = await this.env.cacheGet(execKey as any);
            if (cacheResult) {
                return completedExecution({...cacheResult, retreivedFromCache: true});
            }
        }

        const started = await this.doExecution(key, executeParameters, bypassCache);
        return {
            remote: started.remote,
            cancel: started.cancel,
            watch: started.watch,
            finish: async () => {
                const result = await started.finish();
                if (result.didExecute) noteBenchmarkRun(executeParameters.runtimeTools, this.lang.id);

                this.cleanupResult(result);

                // The key holds the library version asked for, not the one used, so don't cache a run without one,
                // here or in the browser.
                if (this.hasUnresolvedLibraries(key.libraries)) result.okToCache = false;

                // Nor when the build or the run failed in a way that may not happen again, timeouts included: a
                // busy host can cause one.
                if (
                    !bypassExecutionCache(bypassCache) &&
                    result.buildResult?.okToCache !== false &&
                    result.okToCache !== false
                ) {
                    await this.env.cachePut(execKey, result, undefined);
                }
                return result;
            },
        };
    }

    getCacheKey(
        source: string,
        options: string[],
        backendOptions: CompilerBackendOptions,
        filters: ParseFiltersAndOutputOptions,
        tools: ActiveTool[],
        libraries: SelectedLibraryVersion[],
        files: FiledataPair[],
    ): CacheKey {
        return {compiler: {id: this.compiler.id}, source, options, backendOptions, filters, tools, libraries, files};
    }

    getBuildProjectCacheKey(buildSystem: BuildSystemDriver, key: ParsedRequest, files: FiledataPair[]): CmakeCacheKey {
        const cacheKey: CmakeCacheKey = {
            source: key.source,
            options: key.options,
            backendOptions: key.backendOptions,
            filters: key.filters,
            libraries: key.libraries,

            compiler: {id: this.compiler.id},
            files: files,
            api: buildSystem.id,
        };

        if (cacheKey.filters) delete cacheKey.filters.execute;
        return cacheKey;
    }

    getCompilationInfo(key: CacheKey, result: CompilationResult, customBuildPath?: string): CompilationInfo {
        return {
            outputFilename: this.getOutputFilename(customBuildPath || result.dirPath || '', this.outputFilebase, key),
            executableFilename: this.getExecutableFilename(
                customBuildPath || result.dirPath || '',
                this.outputFilebase,
                key,
            ),
            preparedLdPaths: this.getSharedLibraryPathsAsLdLibraryPathsForExecution(
                key,
                customBuildPath || result.dirPath || '',
            ),
            defaultExecOptions: this.getDefaultExecOptions(),
            asmParser: this.asm,
            ...key,
            compiler: this.compiler,
            ...result,
        } as any as CompilationInfo;
    }

    getCompilationInfoForTool(
        key: CacheKey,
        inputFilename: string,
        dirPath: string,
        outputFilename: string,
    ): CompilationInfo {
        return {
            executableFilename: this.getExecutableFilename(dirPath, this.outputFilebase, key),
            asmParser: this.asm,
            outputFilename: outputFilename,
            ...key,
            compiler: this.compiler,
            inputFilename: inputFilename,
            dirPath: dirPath,
        } as any as CompilationInfo;
    }

    tryAutodetectLibraries(libsAndOptions: LibsAndOptions): boolean {
        const linkFlag = this.compiler.linkFlag || '-l';

        const detectedLibs: SelectedLibraryVersion[] = [];
        const foundlibOptions: string[] = [];
        _.each(libsAndOptions.options, option => {
            if (option.indexOf(linkFlag) === 0) {
                const libVersion = this.findAutodetectStaticLibLink(option.substring(linkFlag.length).trim());
                if (libVersion) {
                    foundlibOptions.push(option);
                    detectedLibs.push(libVersion);
                }
            }
        });

        if (detectedLibs.length > 0) {
            libsAndOptions.options = libsAndOptions.options.filter(option => !foundlibOptions.includes(option));
            libsAndOptions.libraries = _.union(libsAndOptions.libraries, detectedLibs);

            return true;
        }
        return false;
    }

    sanitizeCompilerOverrides(overrides: ConfiguredOverrides): ConfiguredOverrides {
        const allowedRegex = /^[A-Z_]+[\dA-Z_]*$/;
        for (const override of overrides) {
            if (override.name === CompilerOverrideType.env && override.values) {
                // lowercase names are allowed, but let's assume everyone means to use uppercase
                for (const env of override.values) env.name = env.name.trim().toUpperCase();
                override.values = override.values.filter(
                    env => env.name !== 'LD_PRELOAD' && env.name.match(allowedRegex),
                );
            }
        }
        return overrides;
    }

    /**
     * Called with a request's own execution options once its build environment is set up, before the compiler runs.
     * One compiler object serves overlapping requests, so anything runCompiler needs from the request (such as which
     * libraries it selected or got) has to travel with these options rather than be kept on the compiler.
     */
    protected prepareExecOptionsForRequest(
        execOptions: ExecutionOptionsWithEnv,
        key: CacheKey,
        downloads: BuildEnvDownloadInfo[],
    ): void {}

    applyOverridesToExecOptions(execOptions: ExecutionOptions, overrides: ConfiguredOverrides): void {
        if (!execOptions.env) execOptions.env = {};

        for (const override of overrides) {
            if (override.name === CompilerOverrideType.env && override.values) {
                for (const env of override.values) {
                    execOptions.env[env.name] = env.value;
                }
            }
        }
    }

    getOptFilePath(dirPath: string, outputFilebase: string): string {
        return path.join(dirPath, `${outputFilebase}.opt.yaml`);
    }

    async doCompilation(
        inputFilename: string,
        dirPath: string,
        key: CacheKey,
        options: string[],
        filters: ParseFiltersAndOutputOptions,
        backendOptions: CompilerBackendOptions,
        libraries: SelectedLibraryVersion[],
        tools: ActiveTool[],
    ): Promise<[any, OptRemark[], StackUsage.StackUsageInfo[]]> {
        const inputFilenameSafe = this.filename(inputFilename);

        const outputFilename = this.getOutputFilename(dirPath, this.outputFilebase, key);
        this.assertInsideDir(dirPath, outputFilename);

        const overrides = this.sanitizeCompilerOverrides(backendOptions.overrides || []);

        const setupStart = performance.now();
        const {downloads, unavailableLibraries} = await this.setupBuildEnvironment(
            key,
            dirPath,
            !!filters.binary || !!filters.binaryObject,
        );
        const buildEnvSetupTime = Math.round(performance.now() - setupStart);

        options = _.compact(
            this.prepareArguments(
                options,
                filters,
                backendOptions,
                inputFilename,
                outputFilename,
                libraries,
                overrides,
            ),
        );

        const execOptions = this.getDefaultExecOptions();
        execOptions.ldPath = this.getSharedLibraryPathsAsLdLibraryPaths([], dirPath);

        this.applyOverridesToExecOptions(execOptions, overrides);
        this.prepareExecOptionsForRequest(execOptions, key, downloads);

        const makeAst = backendOptions.produceAst && this.compiler.supportsAstView;
        const makePp = this.compiler.supportsPpView && backendOptions.producePp;
        const makeGnatDebug = backendOptions.produceGnatDebug && this.compiler.supportsGnatDebugViews;
        const makeGnatDebugTree = backendOptions.produceGnatDebugTree && this.compiler.supportsGnatDebugViews;
        const makeIr = this.compiler.supportsIrView && backendOptions.produceIr;
        const makeClangir = this.compiler.supportsClangirView && backendOptions.produceClangir;
        const makeClojureMacroExp = backendOptions.produceClojureMacroExp && this.compiler.supportsClojureMacroExpView;
        const makeOptPipeline = this.compiler.optPipeline && backendOptions.produceOptPipeline;
        const makeRustMirOptPipeline = backendOptions.produceRustMirOptPipeline && this.compiler.rustMirOptPipeline;
        const makeRustMir = backendOptions.produceRustMir && this.compiler.supportsRustMirView;
        const makeRustMacroExp = backendOptions.produceRustMacroExp && this.compiler.supportsRustMacroExpView;
        const makeRustHir = backendOptions.produceRustHir && this.compiler.supportsRustHirView;
        const makeHaskellCore = backendOptions.produceHaskellCore && this.compiler.supportsHaskellCoreView;
        const makeHaskellStg = backendOptions.produceHaskellStg && this.compiler.supportsHaskellStgView;
        const makeHaskellCmm = backendOptions.produceHaskellCmm && this.compiler.supportsHaskellCmmView;
        const makeLeanC = !!backendOptions.produceLeanC && this.compiler.supportsLeanCView;
        const makeMachIr = backendOptions.produceMachIr && this.compiler.supportsMachIrView;
        const makeYul = this.compiler.supportsYulView && backendOptions.produceYul;

        const [
            asmResult,
            astResult,
            ppResult,
            irResult,
            clangirResult,
            optPipelineResult,
            rustMirOptPipelineResult,
            rustHirResult,
            rustMacroExpResult,
            clojureMacroExpResult,
            toolsResult,
        ] = await utils.allSettledOrThrow([
            this.runCompiler(
                this.compiler.exe,
                this.withExtraUnits(options, inputFilename, backendOptions, filters),
                inputFilenameSafe,
                execOptions,
                filters,
            ),
            makeAst ? this.generateAST(inputFilename, options) : undefined,
            makePp ? this.generatePP(inputFilename, options, makePp) : undefined,
            makeIr
                ? this.generateIR(
                      inputFilename,
                      options,
                      makeIr,
                      backendOptions.produceCfg ? backendOptions.produceCfg.ir : false,
                      filters,
                  )
                : undefined,
            makeClangir ? this.generateClangir(inputFilename, options, makeClangir) : undefined,
            makeOptPipeline ? this.generateOptPipeline(inputFilename, options, filters, makeOptPipeline) : undefined,
            makeRustMirOptPipeline ? this.generateRustMirOptPipeline(inputFilename, options) : undefined,
            makeRustHir ? this.generateRustHir(inputFilename, options) : undefined,
            makeRustMacroExp ? this.generateRustMacroExpansion(inputFilename, options) : undefined,
            makeClojureMacroExp ? this.generateClojureMacroExpansion(inputFilename, options) : undefined,
            utils.allSettledOrThrow(
                this.runToolsOfType(
                    tools,
                    'independent',
                    this.getCompilationInfoForTool(key, inputFilename, dirPath, outputFilename),
                ),
            ),
        ]);

        // GNAT, GCC and rustc can produce their extra output files along
        // with the main compilation command.
        const gnatDebugResults =
            makeGnatDebug || makeGnatDebugTree ? await this.processGnatDebugOutput(inputFilenameSafe, asmResult) : '';

        const gccDumpResult =
            this.compiler.supportsGccDump && backendOptions.produceGccDump?.opened
                ? await this.processGccDumpOutput(
                      backendOptions.produceGccDump,
                      asmResult,
                      !!this.compiler.removeEmptyGccDump,
                      outputFilename,
                  )
                : null;
        const rustMirResult = makeRustMir ? await this.processRustMirOutput(outputFilename, asmResult) : undefined;

        const haskellCoreResult = makeHaskellCore
            ? await this.processHaskellExtraOutput(this.getHaskellCoreOutputFilename(inputFilename), asmResult)
            : undefined;
        const haskellStgResult = makeHaskellStg
            ? await this.processHaskellExtraOutput(this.getHaskellStgOutputFilename(inputFilename), asmResult)
            : undefined;
        const haskellCmmResult = makeHaskellCmm
            ? await this.processHaskellExtraOutput(this.getHaskellCmmOutputFilename(inputFilename), asmResult)
            : undefined;

        const machIrResult = makeMachIr ? await this.processMachIrOutput(inputFilename, asmResult) : undefined;

        const leanCResult = makeLeanC
            ? await this.processLeanCOutput(outputFilename, asmResult, backendOptions.produceLeanC)
            : undefined;

        const yulResult = makeYul ? await this.processYulOutput(outputFilename, asmResult, makeYul) : undefined;

        asmResult.dirPath = dirPath;
        if (!asmResult.compilationOptions) asmResult.compilationOptions = options;
        asmResult.downloads = downloads;
        asmResult.buildEnvSetupTime = buildEnvSetupTime;
        this.noteUnavailableLibraries(asmResult, unavailableLibraries);
        // Here before the check to ensure dump reports even on failure cases
        if (this.compiler.supportsGccDump && gccDumpResult) {
            asmResult.gccDumpOutput = gccDumpResult;
        }

        if (this.compiler.supportsGnatDebugViews && gnatDebugResults) {
            asmResult.stdout = gnatDebugResults.stdout;

            if (makeGnatDebug && gnatDebugResults.expandedcode.length > 0) {
                asmResult.gnatDebugOutput = gnatDebugResults.expandedcode;
            }
            if (makeGnatDebugTree && gnatDebugResults.tree.length > 0) {
                asmResult.gnatDebugTreeOutput = gnatDebugResults.tree;
            }
        }

        asmResult.tools = toolsResult;
        this;
        if (this.compiler.supportsOptOutput && backendOptions.produceOptInfo) {
            const optPath = this.getOptFilePath(dirPath, this.outputFilebase);
            if (await utils.isRegularFile(optPath)) {
                asmResult.optPath = optPath;
            }
        }
        if (this.compiler.supportsStackUsageOutput && backendOptions.produceStackUsageInfo) {
            const suPath = path.join(dirPath, `${this.outputFilebase}.su`);
            if (await utils.isRegularFile(suPath)) {
                asmResult.stackUsagePath = suPath;
            }
        }

        asmResult.astOutput = astResult;

        asmResult.ppOutput = ppResult;

        asmResult.irOutput = irResult;
        asmResult.clangirOutput = clangirResult;
        asmResult.optPipelineOutput = optPipelineResult;
        asmResult.rustMirOptPipelineOutput = rustMirOptPipelineResult;

        asmResult.rustMirOutput = rustMirResult;
        asmResult.rustMacroExpOutput = rustMacroExpResult;
        asmResult.rustHirOutput = rustHirResult;

        asmResult.haskellCoreOutput = haskellCoreResult;
        asmResult.haskellStgOutput = haskellStgResult;
        asmResult.haskellCmmOutput = haskellCmmResult;
        asmResult.machIrOutput = machIrResult;
        asmResult.leanCOutput = leanCResult;

        asmResult.clojureMacroExpOutput = clojureMacroExpResult;

        asmResult.yulOutput = yulResult;

        if (asmResult.code !== 0) {
            return [{...asmResult, asm: '<Compilation failed>'}, [], []];
        }

        return this.checkOutputFileAndDoPostProcess(asmResult, outputFilename, filters, backendOptions.produceOptInfo);
    }

    async doTempfolderCleanup(buildResult: BuildResult | CompilationResult) {
        if (buildResult.dirPath) await this.removeTempDir(buildResult.dirPath);
        buildResult.dirPath = undefined;
    }

    getCompilerEnvironmentVariables(compilerflags: string) {
        if (this.lang.id === 'c++') {
            return {...this.cmakeBaseEnv, CXXFLAGS: compilerflags};
        }
        if (this.lang.id === 'fortran') {
            return {...this.cmakeBaseEnv, FFLAGS: compilerflags};
        }
        if (this.lang.id === 'cuda') {
            return {...this.cmakeBaseEnv, CUDAFLAGS: compilerflags};
        }
        if (this.lang.id === 'rust') {
            return {...this.cmakeBaseEnv, RUSTFLAGS: compilerflags};
        }
        return {...this.cmakeBaseEnv, CFLAGS: compilerflags};
    }

    async doBuildstep(command: string, args: string[], execParams: ExecutionOptions) {
        const result = await this.exec(command, args, execParams);
        return this.processExecutionResult(result);
    }

    handleUserError(error: any, dirPath: string): CompilationResult {
        return {
            dirPath,
            okToCache: false,
            code: -1,
            timedOut: false,
            asm: [{text: `<${error.message}>`}],
            stdout: [],
            stderr: [{text: `<${error.message}>`}],
        };
    }

    /**
     * A project build that fell over before it made anything to inspect. Shaped like the failures runBuildPlanSteps
     * reports rather than like handleUserError's, whose flat shape belongs to a single-file compilation: a project
     * build's assembly is read from the nested result, and finishProjectBuild post-processes it, so leaving that out
     * both hides the reason and takes the post-processing down with it.
     */
    private handleProjectUserError(error: any, dirPath: string): CompilationResult {
        const message = `<${error.message}>`;
        return {
            dirPath,
            okToCache: false,
            code: -1,
            timedOut: false,
            buildsteps: [],
            stdout: [],
            stderr: [{text: message}],
            result: {
                dirPath,
                okToCache: false,
                code: -1,
                timedOut: false,
                stdout: [],
                stderr: [{text: message}],
                asm: message,
            },
        };
    }

    handleUserBuildError(error: any, dirPath: string): BuildResult {
        return {
            dirPath,
            okToCache: false,
            code: -1,
            timedOut: false,
            asm: [{text: `<${error.message}>`}],
            stdout: [],
            stderr: [{text: `<${error.message}>`}],
            downloads: [],
            executableFilename: '',
            compilationOptions: [],
        };
    }

    async doBuildstepAndAddToResult(
        result: CompilationResult,
        name: string,
        command: string,
        args: string[],
        execParams: ExecutionOptions,
    ): Promise<BuildStep> {
        const stepResult: BuildStep = {
            ...(await this.doBuildstep(command, args, execParams)),
            compilationOptions: args,
            step: name,
        };
        logger.debug(name);
        assert(result.buildsteps);
        result.buildsteps.push(stepResult);
        return stepResult;
    }

    createCmakeExecParams(
        execParams: ExecutionOptionsWithEnv,
        dirPath: string,
        libsAndOptions: LibsAndOptions,
        toolchainPath: string | undefined,
    ): ExecutionOptionsWithEnv {
        const cmakeExecParams = Object.assign({}, execParams);

        const libIncludes = this.getIncludeArguments(libsAndOptions.libraries, dirPath);

        const options: string[] = [];
        if (this.compiler.options) {
            const compilerOptions = splitArguments(this.compiler.options);
            options.push(...removeToolchainArg(compilerOptions));
        }
        options.push(...libsAndOptions.options, ...libIncludes);

        _.extend(cmakeExecParams.env, this.getCompilerEnvironmentVariables(this.joinFlagsForEnvironment(options)));

        cmakeExecParams.ldPath = [dirPath];

        const libPaths = this.getSharedLibraryPathsAsArguments(
            libsAndOptions.libraries,
            dirPath,
            toolchainPath,
            dirPath,
        );
        cmakeExecParams.env.LDFLAGS = libPaths.join(' ');

        return cmakeExecParams;
    }

    createLibsAndOptions(key: ParsedRequest): LibsAndOptions {
        const libsAndOptions = {libraries: key.libraries, options: key.options};
        if (this.tryAutodetectLibraries(libsAndOptions)) {
            key.libraries = libsAndOptions.libraries;
            key.options = libsAndOptions.options;
        }
        return libsAndOptions;
    }

    /**
     * Called before a project build's artifact is disassembled, for a compiler to pick up what the build left next to
     * it, as the single-file path does in optionsForFilter.
     */
    async prepareArtifactDisassembly(
        _artifactFilename: string,
        _filters: ParseFiltersAndOutputOptions,
    ): Promise<void> {}

    /**
     * Called once a project build has succeeded, for a compiler to put next to the artifact what running it needs, as
     * the single-file path does in buildExecutableInFolder.
     */
    async prepareArtifactExecution(_artifactFilename: string): Promise<void> {}

    getExtraCMakeArgs(key: ParsedRequest): string[] {
        if (this.lang.id === 'assembly' && this.compiler.exe) {
            return [`-DCMAKE_ASM_COMPILER=${this.compiler.exe}`];
        }
        return [];
    }

    getCMakeExtToolchainParam(overrides: ConfiguredOverrides): string {
        const toolchainPath = this.getDefaultOrOverridenToolchainPath(overrides);
        if (toolchainPath) {
            return `-DCMAKE_CXX_COMPILER_EXTERNAL_TOOLCHAIN=${toolchainPath}`;
        }

        return '';
    }

    /**
     * The shell quoting is for the POSIX shell Make and Ninja use. On Windows the generated commands are not parsed
     * that way, and the quoting there is not handled yet, so the arguments are joined as they always were.
     * RUSTFLAGS is also joined plainly, because cargo splits it on whitespace and never parses quotes.
     */
    private usesPlainFlagJoin(): boolean {
        return process.platform === 'win32' || this.lang.id === 'rust';
    }

    private joinFlagsForEnvironment(options: string[]): string {
        return this.usesPlainFlagJoin() ? options.join(' ') : utils.joinArgumentsForShellEnvironment(options);
    }

    private splitFlagsFromEnvironment(flags: string | undefined): string[] {
        return this.usesPlainFlagJoin() ? splitArguments(flags) : utils.splitArgumentsFromShellEnvironment(flags);
    }

    getUsedEnvironmentVariableFlags(makeExecParams: ExecutionOptionsWithEnv) {
        if (this.lang.id === 'c++') {
            return this.splitFlagsFromEnvironment(makeExecParams.env.CXXFLAGS);
        }
        if (this.lang.id === 'fortran') {
            return this.splitFlagsFromEnvironment(makeExecParams.env.FFLAGS);
        }
        if (this.lang.id === 'cuda') {
            return this.splitFlagsFromEnvironment(makeExecParams.env.CUDAFLAGS);
        }
        if (this.lang.id === 'rust') {
            return this.splitFlagsFromEnvironment(makeExecParams.env.RUSTFLAGS);
        }
        return this.splitFlagsFromEnvironment(makeExecParams.env.CFLAGS);
    }

    async cmake(
        files: FiledataPair[],
        parsedRequest: ParsedRequest,
        bypassCache: BypassCache,
        onWaiting?: OnWaiting,
    ): Promise<CompilationResult> {
        return await this.buildProject(cmakeBuildSystem, files, parsedRequest, bypassCache, onWaiting);
    }

    /**
     * Build a whole project with a build system (CMake and friends) rather than invoking the compiler on a single
     * source file. Everything build-system-specific lives behind {@link BuildSystemDriver}; this handles the parts
     * that are the same whatever built the project.
     */
    async buildProject(
        buildSystem: BuildSystemDriver,
        files: FiledataPair[],
        parsedRequest: ParsedRequest,
        bypassCache: BypassCache,
        onWaiting?: OnWaiting,
    ): Promise<CompilationResult> {
        const unsupportedReason = await buildSystem.getUnsupportedReason(this);
        if (unsupportedReason) {
            const errorResult: CompilationResult = {
                code: -1,
                timedOut: false,
                didExecute: false,
                stderr: [],
                stdout: [],
            };

            errorResult.stderr.push({text: unsupportedReason});
            return errorResult;
        }

        buildSystem.applyRequestDefaults(this, parsedRequest);

        const libsAndOptions = this.createLibsAndOptions(parsedRequest);

        const toolchainPath = this.getDefaultOrOverridenToolchainPath(parsedRequest.backendOptions.overrides || []);

        // Read before the cache key is built: making one deletes `execute` from these very filters, which are the
        // request's own object rather than a copy of it.
        const doExecute = parsedRequest.filters.execute;
        this.fixBackendOptionsForCompiler(parsedRequest.backendOptions);
        const cacheKey = this.getBuildProjectCacheKey(buildSystem, parsedRequest, files);
        const executablePackageHash = this.getExecutablePackageHash(cacheKey);

        // Asked before any slot is waited for, and before there is anywhere to put the answer: nothing here needs a
        // directory or a compiler, and knowing whether this was built before is what decides if either is needed.
        const packaged = bypassCompilationCache(bypassCache)
            ? undefined
            : await this.fetchExecutablePackage(executablePackageHash);

        // Timed out here, so that what is measured is the wait for a slot rather than the work done once one is
        // held.
        const queueTime = performance.now();
        // Everything from here holds a queue slot, the way compile() does: the directory below is written to,
        // built in, run from and finally removed, and a slot held for only part of that would let the temp
        // directory sweep -- which asks the queue whether anything is compiling -- delete it mid-build.
        //
        // Only a build that has to run a compiler is given up for having waited too long. One the cache already
        // answered has nothing to be too late for: the client is owed the result it would have got instantly, and
        // deciding that here rather than inside is the point, staleness being judged before the job is entered.
        //
        // The slot is given up once the build is done and any remote run has been started; what is left to do runs
        // outside it, and does not touch the directory.
        //
        // Unwrapped because a server with no compilation queue cannot build anything, and this promises a result.
        const finish = unwrap(
            await this.env.enqueue(
                async (): Promise<() => Promise<CompilationResult>> => {
                    compilationQueueTimeHistogram.observe((performance.now() - queueTime) / 1000);

                    // Removed only once everything is done with it: the executable is run from it, and the tools
                    // and post-processing in finishProjectBuild read from it.
                    return await this.withTempDir(async dirPath => {
                        const build = await this.prepareProjectBuild(
                            buildSystem,
                            parsedRequest,
                            files,
                            libsAndOptions,
                            toolchainPath,
                            cacheKey,
                            executablePackageHash,
                            dirPath,
                        );
                        const {outputFilename} = build;

                        let fullResult: CompilationResult | undefined;
                        if (packaged) {
                            // Falls through to building it if the package turns out not to be usable.
                            const cached: CompilationResult | false = await this.unpackExecutablePackage(
                                packaged,
                                cacheKey,
                                executablePackageHash,
                                dirPath,
                            );
                            if (cached) {
                                cached.retreivedFromCache = true;

                                delete cached.inputFilename;
                                delete cached.dirPath;
                                cached.executableFilename = outputFilename;
                                fullResult = cached;
                            }
                        }
                        if (!fullResult) fullResult = await this.runProjectBuild(build, parsedRequest);

                        // Where the post-processing finds what was built, whichever way it got here: a package
                        // carries the path of the directory it was made in, not the one it was unpacked into.
                        if (fullResult.result) fullResult.result.dirPath = dirPath;
                        const run = doExecute ? await this.executeProjectArtifact(build, fullResult) : undefined;

                        try {
                            await this.finishProjectBuild(
                                build,
                                fullResult,
                                parsedRequest,
                                libsAndOptions,
                                bypassCache,
                            );
                        } catch (e) {
                            run?.cancel();
                            throw e;
                        }
                        return async () => {
                            if (run) {
                                onWaiting?.(run.watch);
                                fullResult.execResult = await run.result;
                                noteBenchmarkRun(build.executeOptions.runtimeTools, this.lang.id);
                            }
                            const cached = await this.cacheProjectBuild(cacheKey, fullResult);
                            await this.storeOversizedResult(fullResult, cacheKey, cached);
                            return fullResult;
                        };
                    });
                },
                {abandonIfStale: !packaged},
            ),
        );
        return await finish();
    }

    /** What a project build is building and how, worked out before any of it starts in the directory given. */
    private async prepareProjectBuild(
        buildSystem: BuildSystemDriver,
        parsedRequest: ParsedRequest,
        files: FiledataPair[],
        libsAndOptions: LibsAndOptions,
        toolchainPath: string | undefined,
        cacheKey: CmakeCacheKey,
        executablePackageHash: string,
        dirPath: string,
    ): Promise<ProjectBuild> {
        // todo: executeOptions.env should be set??
        const executeOptions: ExecutableExecutionOptions = {
            args: parsedRequest.executeParameters.args || [],
            stdin: parsedRequest.executeParameters.stdin || '',
            ldPath: this.getSharedLibraryPathsAsLdLibraryPathsForExecution(cacheKey, dirPath),
            runtimeTools: parsedRequest.executeParameters?.runtimeTools || [],
            env: {},
        };

        const buildContext: BuildContext = {
            compiler: this,
            env: this.env,
            dirPath,
            buildPath: buildSystem.getBuildPath(dirPath),
            key: cacheKey,
            parsedRequest,
            files,
            libsAndOptions,
            toolchainPath,
            buildSystemArgs: getBuildSystemArgs(parsedRequest.backendOptions),
        };

        const outputFilename = buildSystem.getArtifactFilename(buildContext);
        // Backstop for drivers that build the path themselves: CMake's comes from customOutputFilename too, by way of
        // getOutputFilename, and this is the artifact every driver goes on to write, run and post-process.
        if (!utils.isPathInside(dirPath, outputFilename)) throw new Error('Invalid filename');

        const build: ProjectBuild = {
            buildSystem,
            buildContext,
            dirPath,
            cacheKey,
            executablePackageHash,
            outputFilename,
            executeOptions,
        };

        return build;
    }

    /** Write the project out, run what the build system asks for, and make what it built inspectable. */
    private async runProjectBuild(build: ProjectBuild, parsedRequest: ParsedRequest): Promise<CompilationResult> {
        const {buildSystem, buildContext, dirPath, cacheKey, executablePackageHash, outputFilename} = build;

        const start = performance.now();

        let writeSummary;
        let buildPlan: BuildPlan;
        try {
            writeSummary = await buildSystem.writeProjectFiles(buildContext);
            await buildSystem.prepareBuildDirectory(buildContext);
            buildPlan = await buildSystem.getBuildPlan(buildContext);
        } catch (e) {
            // Anything the build system needs before it can run a step, including what it is to run: a missing
            // launcher throws from here, and the user is owed that message rather than a bare 400.
            logger.error(`${buildSystem.id}: could not set up the build`, e);
            return this.handleProjectUserError(e, dirPath);
        }

        const result: CompilationResult = {
            code: 0,
            timedOut: false,
            stdout: [],
            stderr: [],
            buildsteps: [],
            inputFilename: writeSummary.inputFilename,
            executableFilename: outputFilename,
        };

        let unavailableLibraries: UnavailableLibrary[];
        try {
            const setupStart = performance.now();
            const buildEnv = await this.setupBuildEnvironment(cacheKey, dirPath, true);
            result.buildEnvSetupTime = Math.round(performance.now() - setupStart);
            result.downloads = buildEnv.downloads;
            unavailableLibraries = buildEnv.unavailableLibraries;
        } catch (e) {
            if (e instanceof BuildEnvSetupError) {
                compilationTimeHistogram.observe((performance.now() - start) / 1000);
                return this.handleProjectUserError(e, dirPath);
            }
            throw e;
        }

        const stepsSucceeded = await this.runBuildPlanSteps(dirPath, result, buildPlan);
        // The panes show a project build's steps in place of its own output, so the note goes with the first step.
        this.noteUnavailableLibraries(result.buildsteps?.[0] ?? result, unavailableLibraries);
        if (!stepsSucceeded) {
            compilationTimeHistogram.observe((performance.now() - start) / 1000);
            return result;
        }

        let nothingToInspect: string | undefined;
        try {
            nothingToInspect = await buildSystem.finaliseArtifact(buildContext, result, outputFilename);
        } catch (e) {
            logger.error(`${buildSystem.id}: could not finalise the artifact`, e);
            return this.handleProjectUserError(e, dirPath);
        }

        if (nothingToInspect) {
            // The build itself was fine, so report what was built alongside why there is nothing to show.
            result.result = {
                dirPath,
                timedOut: false,
                stdout: [],
                stderr: [{text: nothingToInspect}],
                okToCache: false,
                code: 0,
                asm: `<${nothingToInspect}>`,
                compilationOptions: buildPlan.getCompilationOptions(),
            };
            compilationTimeHistogram.observe((performance.now() - start) / 1000);
            return result;
        }

        result.result = {
            dirPath,
            code: 0,
            timedOut: false,
            stdout: [],
            stderr: [],
            okToCache: true,
            compilationOptions: buildPlan.getCompilationOptions(),
        };

        if (!parsedRequest.backendOptions.skipAsm) {
            result.result = await buildSystem.postProcessArtifact(buildContext, result.result, outputFilename);
        }

        result.code = 0;
        if (result.buildsteps) {
            _.each(result.buildsteps, step => {
                result.code += step.code;
            });
        }

        // Ahead of packaging, so that what running it needs is in the package too
        await this.prepareArtifactExecution(outputFilename);
        if (!(await this.storePackageWithExecutable(executablePackageHash, dirPath, result)))
            result.packageStoreFailed = true;

        compilationTimeHistogram.observe((performance.now() - start) / 1000);
        return result;
    }

    /**
     * Run each step the build system asked for, in order, stopping at the first that fails: a step that does not
     * run leaves everything after it unbuilt, and its own message is what the user needs to see. Returns whether
     * they all succeeded, having put the failure into the result if one did not.
     */
    private async runBuildPlanSteps(
        dirPath: string,
        result: CompilationResult,
        buildPlan: BuildPlan,
    ): Promise<boolean> {
        for (const step of buildPlan.steps) {
            const stepResult = await this.doBuildstepAndAddToResult(
                result,
                step.name,
                step.exe,
                step.args,
                step.execParams,
            );

            if (stepResult.code !== 0) {
                // Both streams: cargo diagnoses on stderr, maven says everything on stdout. Awaited because
                // working out what to say can mean looking at what is installed, which is only worth it here.
                const explanation = await step.explainFailure?.(
                    [...stepResult.stdout, ...stepResult.stderr].map(line => line.text).join('\n'),
                );
                result.timedOut = stepResult.timedOut;
                result.result = {
                    dirPath,
                    timedOut: stepResult.timedOut,
                    stdout: [],
                    stderr: explanation ? [{text: explanation}] : [],
                    okToCache: false,
                    code: stepResult.code,
                    asm: step.failureMessage,
                };
                if (explanation) stepResult.stderr.push({text: explanation});
                if (step.reportsCompilationOptions) {
                    result.result.compilationOptions = buildPlan.getCompilationOptions();
                }
                return false;
            }
        }

        return true;
    }

    /**
     * Run what was built, here or on a machine that can, and say why not when neither is possible. A run on another
     * machine is only started: its result is the caller's to wait for.
     */
    private async executeProjectArtifact(
        build: ProjectBuild,
        fullResult: CompilationResult,
    ): Promise<RemoteExecution | undefined> {
        const {buildSystem, buildContext, dirPath, executablePackageHash, outputFilename, executeOptions} = build;
        // Nothing to run from a build that produced nothing.
        if (!fullResult.result || fullResult.result.code !== 0) return undefined;

        // Asked before anything is checked, because only the build system knows what running its build means: maven
        // runs the classes it compiled, so a missing jar is no reason not to. It answers in a sentence when there is
        // nothing to run, which is what the user is owed instead of the name of a file they never chose.
        const plan = await buildSystem.prepareExecution(buildContext, outputFilename);
        if ('cannotRun' in plan) {
            fullResult.execResult = this.cannotExecute(plan.cannotRun);
            fullResult.didExecute = false;
            return undefined;
        }

        const execTriple = await RemoteExecutionQuery.guessExecutionTripleForBuildresult({
            ...fullResult,
            downloads: fullResult.downloads || [],
            executableFilename: outputFilename,
            compilationOptions: fullResult.compilationOptions || [],
        });
        RemoteExecutionQuery.routeBenchmark(
            execTriple,
            RemoteExecutionQuery.benchmarkSpecialty(this.env.ceProps, executeOptions),
        );

        if (matchesCurrentHost(execTriple)) {
            // Ahead of the user's own, which is where a JVM wants its flags and the class to start from.
            if (plan.args) executeOptions.args = [...plan.args, ...executeOptions.args];
            fullResult.execResult = await this.runExecutable(plan.executable, executeOptions, dirPath);
            fullResult.didExecute = true;
            noteBenchmarkRun(executeOptions.runtimeTools, this.lang.id);
        } else if (fullResult.packageStoreFailed) {
            fullResult.execResult = this.cannotExecute(packageNotStoredMessage(execTriple));
            fullResult.didExecute = false;
        } else if (await RemoteExecutionQuery.isPossible(execTriple)) {
            const run = await this.runExecutableRemotely(executablePackageHash, executeOptions, execTriple);
            fullResult.didExecute = true;
            // The caller waits for its result once it has given up the slot.
            return run;
        } else {
            fullResult.execResult = this.cannotExecute(`No execution available for ${execTriple.toString()}`);
            fullResult.didExecute = false;
        }
        return undefined;
    }

    /** An execution that never happened, saying why in the pane the user is watching. */
    private cannotExecute(reason: string): BasicExecutionResult {
        return {
            code: -1,
            okToCache: false,
            stdout: [],
            stderr: [{text: reason}],
            execTime: 0,
            timedOut: false,
            filenameTransform: x => x,
        };
    }

    /** The tools, the caching and the tidying up that follow every project build, whatever it built. */
    private async finishProjectBuild(
        build: ProjectBuild,
        fullResult: CompilationResult,
        parsedRequest: ParsedRequest,
        libsAndOptions: LibsAndOptions,
        bypassCache: BypassCache,
    ): Promise<void> {
        const {buildContext, cacheKey, executeOptions} = build;

        const optOutput = undefined;
        const stackUsageOutput = undefined;
        await this.afterCmakeCompilation(
            fullResult,
            false,
            cacheKey,
            executeOptions,
            parsedRequest.tools,
            cacheKey.backendOptions,
            cacheKey.filters,
            libsAndOptions.options,
            optOutput,
            stackUsageOutput,
            bypassCache,
            buildContext.buildPath,
        );

        // The directory itself is removed by buildProject once this returns; only the paths go from the result.
        delete fullResult.dirPath;
        if (fullResult.result) delete fullResult.result.dirPath;

        this.cleanupResult(fullResult);
    }

    fixFiltersForCompiler(
        filters: ParseFiltersAndOutputOptions,
        options: string[],
        files: FiledataPair[],
        backendOptions: CompilerBackendOptions,
    ) {
        // Don't run binary for unsupported compilers, even if we're asked.
        if (filters.binary && !this.compiler.supportsBinary) {
            delete filters.binary;
        }

        // For C/C++ turn off filters when compiling with -E
        // This is done for all compilers. Not every compiler handles -E the same but they all use
        // it for preprocessor output.
        if ((this.compiler.lang === 'c++' || this.compiler.lang === 'c') && options.includes('-E')) {
            for (const key in filters) {
                (filters as any)[key] = false; // `any` cast is needed because filters can contain non-boolean fields
            }
        }

        if (filters.binaryObject && !this.compiler.supportsBinaryObject) {
            delete filters.binaryObject;
        }

        if (files && files.length > 0) {
            filters.dontMaskFilenames = true;
        }
    }

    fixBackendOptionsForCompiler(backendOptions: CompilerBackendOptions) {
        // A compiler whose output is the same on either background isn't told which one it is (for a project build that
        // also lets both themes share a cache entry), and one that varies treats a request that doesn't say like one
        // asking for a light background.
        if (this.compiler.supportsDarkBackgroundColours) {
            backendOptions.darkBackgroundColours = backendOptions.darkBackgroundColours === true;
        } else {
            delete backendOptions.darkBackgroundColours;
        }
        if (!canHandOn(this.compiler)) delete backendOptions.produceHandoff;
    }

    async compile(
        source: string,
        options: string[],
        backendOptions: CompilerBackendOptions,
        filters: ParseFiltersAndOutputOptions,
        bypassCache: BypassCache,
        tools: ActiveTool[],
        executeParameters: ExecutionParams,
        libraries: SelectedLibraryVersion[],
        files: FiledataPair[],
        onWaiting?: OnWaiting,
        // Set when compiling as a chain's upstream: nothing is run, even if the request asks to, and the compilation
        // cache is used as usual. A hand-off's extra units are put here.
        asUpstream?: UpstreamCompile,
    ) {
        const optionsError = this.checkOptions(options);
        if (optionsError) throw optionsError;

        // Request parsing has already rejected a bad filename; reaching here with one is a bug.
        assert(utils.checkCustomOutputFilename(backendOptions.customOutputFilename) === null, 'Invalid filename');

        // The cache key is the request as it arrived, so that anything able to see the request (ce-router included)
        // can compute it without knowing how this compiler adapts it below. A chained request is the exception: its
        // source is its upstream's hand-off, resolved by CompileHandler.compileParsed, so the router misses on it. It is a
        // copy, so nothing done to the request from here on can change the key it is stored under.
        const compilationCacheKey = structuredClone(
            this.getCacheKey(source, options, backendOptions, filters, tools, libraries, files),
        );

        const libsAndOptions = {libraries, options};
        if (this.tryAutodetectLibraries(libsAndOptions)) {
            libraries = libsAndOptions.libraries;
            options = libsAndOptions.options;
        }

        filters = {...this.getDefaultFilters(), ...filters};
        this.fixFiltersForCompiler(filters, options, files, backendOptions);
        this.fixBackendOptionsForCompiler(backendOptions);
        if (backendOptions.produceHandoff) handoffRequestCounter.inc({compiler: this.compiler.id});

        const executeOptions: ExecutableExecutionOptions = {
            args: executeParameters.args || [],
            stdin: executeParameters.stdin || '',
            ldPath: [],
            env: {},
            runtimeTools: executeParameters.runtimeTools || [],
        };

        const adaptedRequest = this.getCacheKey(source, options, backendOptions, filters, tools, libraries, files);

        const doExecute = filters.execute && !asUpstream;
        filters = Object.assign({}, filters);
        filters.execute = false;

        if (!bypassCompilationCache(bypassCache)) {
            const cacheRetrieveTimeStart = process.hrtime.bigint();
            const result = await this.env.cacheGet(compilationCacheKey);
            if (result) {
                const cacheRetrieveTimeEnd = process.hrtime.bigint();
                result.retreivedFromCacheTime = utils.deltaTimeNanoToMili(cacheRetrieveTimeStart, cacheRetrieveTimeEnd);
                result.retreivedFromCache = true;
                if (doExecute) {
                    const queueTime = performance.now();
                    const started = await this.env.enqueue(
                        async () => {
                            const start = performance.now();
                            executionQueueTimeHistogram.observe((start - queueTime) / 1000);
                            const res = await this.handleExecution(adaptedRequest, executeOptions, bypassCache);
                            executionTimeHistogram.observe((performance.now() - start) / 1000);
                            return res;
                        },
                        {abandonIfStale: true},
                    );
                    result.execResult = await this.waitForExecution(unwrap(started), onWaiting);

                    if (result.execResult?.buildResult) {
                        await this.doTempfolderCleanup(result.execResult.buildResult);
                    }
                }
                await this.storeOversizedResult(result, compilationCacheKey, !result.execResult);
                return result;
            }
        }
        const queueTime = performance.now();
        // The slot is given up as soon as the compile is done and any remote run has been started; what is left to
        // do runs outside it.
        const finish = await this.env.enqueue(
            async (): Promise<() => Promise<CompilationResult>> => {
                const start = performance.now();
                compilationQueueTimeHistogram.observe((start - queueTime) / 1000);
                const res = await (async () => {
                    source = this.preProcess(source, filters, options);

                    if (backendOptions.executorRequest && !asUpstream) {
                        const started = await this.handleExecution(adaptedRequest, executeOptions, bypassCache);
                        return async () => {
                            const execResult = await this.waitForExecution(started, onWaiting);
                            if (execResult?.buildResult) {
                                await this.doTempfolderCleanup(execResult.buildResult);
                            }
                            // Returning from here skips afterCompilation, so this is the only chance to
                            // put an oversized one where a reader can fetch it. The compilation cache
                            // holds the build under this key, not what running it printed, so the
                            // result needs a copy of its own.
                            await this.storeOversizedResult(execResult, compilationCacheKey, false);
                            return execResult;
                        };
                    }

                    // Ordinarily gone before this returns, afterCompilation having removed it once everything
                    // that reads from it was done; withTempDir catches the paths that return or throw before
                    // that.
                    return await this.withTempDir(async dirPath => {
                        let writeSummary;
                        try {
                            writeSummary = await this.writeAllFiles(dirPath, source, files);
                        } catch (e) {
                            const result = {...this.handleUserError(e, dirPath), dirPath: undefined};
                            return async () => result;
                        }
                        const inputFilename = writeSummary.inputFilename;

                        let compilation: Awaited<ReturnType<typeof this.doCompilation>>;
                        try {
                            compilation = await this.doCompilation(
                                inputFilename,
                                dirPath,
                                adaptedRequest,
                                options,
                                filters,
                                backendOptions,
                                libraries,
                                tools,
                            );
                        } catch (e) {
                            if (e instanceof BuildEnvSetupError) {
                                // Setup has stopped all its downloads before rejecting, so nothing still writes
                                // here, and withTempDir removes the directory on the way out.
                                const result = {...this.handleUserError(e, dirPath), dirPath: undefined};
                                return async () => result;
                            }
                            throw e;
                        }
                        const [result, optOutput, stackUsageOutput] = compilation;

                        const after = await this.afterCompilation(
                            result,
                            doExecute!,
                            adaptedRequest,
                            compilationCacheKey,
                            executeOptions,
                            tools,
                            backendOptions,
                            filters,
                            options,
                            optOutput,
                            stackUsageOutput,
                            bypassCache,
                            undefined,
                            undefined,
                            asUpstream,
                        );
                        return async () => {
                            if (after.execution) {
                                after.result.execResult = await this.waitForExecution(after.execution, onWaiting);
                                if (after.result.execResult.buildResult) {
                                    await this.doTempfolderCleanup(after.result.execResult.buildResult);
                                }
                            }
                            // What was cached is this result without the execResult attached since.
                            await this.storeOversizedResult(
                                after.result,
                                compilationCacheKey,
                                !!after.result.okToCache && !after.result.execResult,
                            );
                            return after.result;
                        };
                    });
                })();
                compilationTimeHistogram.observe((performance.now() - start) / 1000);
                return res;
            },
            {abandonIfStale: true},
        );
        return await unwrap(finish)();
    }

    /** Waits for an execution that was started in a slot which has since been given back. */
    private async waitForExecution(started: StartedExecution, onWaiting?: OnWaiting): Promise<CompilationResult> {
        if (started.remote) onWaiting?.(started.watch);
        return await started.finish();
    }

    async afterCompilation(
        result /*: CompilationResult*/,
        doExecute: boolean,
        adaptedRequest: CacheKey,
        compilationCacheKey: CacheKey,
        executeOptions: ExecutableExecutionOptions,
        tools: ActiveTool[],
        backendOptions: CompilerBackendOptions,
        filters: ParseFiltersAndOutputOptions,
        options: string[],
        optOutput: OptRemark[] | undefined,
        stackUsageOutput: StackUsage.StackUsageInfo[] | undefined,
        bypassCache: BypassCache,
        customBuildPath?: string,
        delayCaching?: boolean,
        asUpstream?: UpstreamCompile,
    ): Promise<{result: CompilationResult; execution?: StartedExecution}> {
        // Start the execution as soon as we can, but only await it at the end. Observed from the start: it can reject
        // while what follows is still awaiting, long before anything awaits it.
        const execPromise =
            doExecute && result.code === 0 ? this.handleExecution(adaptedRequest, executeOptions, bypassCache) : null;
        execPromise?.catch(() => {});

        try {
            if (result.optPath) {
                delete result.optPath;
            }
            result.optOutput = optOutput;

            if (result.stackUsagePath) {
                delete result.stackUsagePath;
                result.stackUsageOutput = stackUsageOutput;
            }

            const compilationInfo = this.getCompilationInfo(adaptedRequest, result, customBuildPath);

            if (backendOptions.produceHandoff) {
                result.handoff = await this.getHandoff(result, compilationInfo.outputFilename, filters, asUpstream);
            }

            result.tools = _.union(
                result.tools || [],
                await utils.allSettledOrThrow(this.runToolsOfType(tools, 'postcompilation', compilationInfo)),
            );

            result = await this.extractDeviceCode(result, filters, compilationInfo);

            if (backendOptions.skipAsm) {
                result.asm = [];
            } else {
                if (!result.externalParserUsed) {
                    if (result.okToCache) {
                        const res = await this.processAsm(result, filters, options);
                        result.asm = res.asm;
                        result.labelDefinitions = res.labelDefinitions;
                        result.parsingTime = res.parsingTime;
                        result.filteredCount = res.filteredCount;
                        if (res.languageId) result.languageId = res.languageId;
                        if (res.asmKeywordTypes) result.asmKeywordTypes = res.asmKeywordTypes;
                        if (result.objdumpTime) {
                            const dumpAndParseTime =
                                Number.parseInt(result.objdumpTime, 10) + Number.parseInt(result.parsingTime, 10);
                            BaseCompiler.objdumpAndParseCounter.inc(dumpAndParseTime);
                        }
                    } else {
                        result.asm = [{text: result.asm}];
                    }
                }
                // TODO rephrase this so we don't need to reassign
                result = filters.demangle
                    ? await this.postProcessAsm(result, filters, result.compilationOptions ?? options)
                    : result;
                if (this.compiler.supportsCfg && backendOptions.produceCfg && backendOptions.produceCfg.asm) {
                    const isLlvmIr =
                        this.compiler.instructionSet === 'llvm' ||
                        (options && this.isOutputLikelyLlvmIr(options)) ||
                        this.llvmIr.isLlvmIr(result.asm);
                    result.cfg = await cfg.generateStructure(this.compiler, result.asm, isLlvmIr, result);
                }
            }

            if (!backendOptions.skipPopArgs)
                result.popularArguments = this.possibleArguments.getPopularArguments(options);

            // Only cleanup immediately if not delaying caching (e.g., not in cmake flow)
            if (!delayCaching) {
                await this.doTempfolderCleanup(result);
                if (result.buildResult) {
                    await this.doTempfolderCleanup(result.buildResult);
                }
            }

            result = this.postCompilationPreCacheHook(result);

            if (this.compiler.license?.invasive) {
                result.asm = [
                    {text: `# License: ${this.compiler.license.name}`},
                    {text: `# ${this.compiler.license.preamble}`},
                    {text: `# See ${this.compiler.license.link}`},
                    ...result.asm,
                ];
            }

            this.cleanupResult(result);

            // The cache key holds the requested library version, not the resolved one, so don't cache a result compiled
            // without one.
            if (result.okToCache && this.hasUnresolvedLibraries(compilationCacheKey.libraries)) {
                result.okToCache = false;
            }
            // Nor one whose hand-off couldn't be read, which may be read next time.
            if (result.handoff && 'error' in result.handoff && result.handoff.error === UNREADABLE_HANDOFF) {
                result.okToCache = false;
            }

            if (result.okToCache && !delayCaching) {
                await this.env.cachePut(compilationCacheKey, result, undefined);
            }
        } catch (e) {
            if (execPromise) await this.abandonExecution(execPromise);
            throw e;
        }

        // A run here has finished by now; one on another machine has only been started, and is the caller's to wait
        // for once it has given the slot back.
        return {result, execution: execPromise ? await execPromise : undefined};
    }

    /** For a request that failed after its execution was started, and so has nobody to wait for it. */
    private async abandonExecution(execPromise: Promise<StartedExecution>) {
        try {
            const started = await execPromise;
            if (started.remote) {
                started.cancel();
                return;
            }
            // A run here is still using its own build directory: wait for it, so the directory can be removed and
            // the request does not give up its queue slot while it runs.
            const execResult = await started.finish();
            if (execResult.buildResult) await this.doTempfolderCleanup(execResult.buildResult);
        } catch {
            // The error the caller is already throwing is the one to report.
        }
    }

    // A result too big for the websocket is fetched from storage instead, so the worker reports
    // where to find it. When the cache already holds this exact payload the reader is pointed at
    // that; otherwise a copy goes under temp/, which is not a key cacheGet reads, so a result we
    // were told not to cache can never come back as a cache hit. Callers say which case they are
    // in, because the two flows cache at different points: see the call sites.
    protected async storeOversizedResult(
        result: CompilationResult,
        key: CacheableValue,
        cacheHoldsThisPayload: boolean,
    ): Promise<void> {
        if (!this.isCompilationWorker) return;
        const resultString = JSON.stringify(result);
        if (frameBytes(resultString) <= WEBSOCKET_SIZE_THRESHOLD) return;
        if (cacheHoldsThisPayload) {
            if (this.env.hasSharedCache()) result.s3Key = BaseCache.hash(key);
            return;
        }
        const s3Key = await this.env.tempCachePutWithTTL(key, resultString, TEMP_STORAGE_TTL_DAYS, undefined);
        if (s3Key) result.s3Key = s3Key;
    }

    async afterCmakeCompilation(
        fullResult: CompilationResult,
        doExecute: boolean,
        key: CacheKey,
        executeOptions: ExecutableExecutionOptions,
        tools: ActiveTool[],
        backendOptions: CompilerBackendOptions,
        filters: ParseFiltersAndOutputOptions,
        options: string[],
        optOutput: OptRemark[] | undefined,
        stackUsageOutput: StackUsage.StackUsageInfo[] | undefined,
        bypassCache: BypassCache,
        customBuildPath?: string,
    ) {
        // Process the inner result using existing afterCompilation logic, but skip caching
        const {result: processedResult} = await this.afterCompilation(
            fullResult.result,
            doExecute,
            key,
            key,
            executeOptions,
            tools,
            backendOptions,
            filters,
            options,
            optOutput,
            stackUsageOutput,
            bypassCache,
            customBuildPath,
            true, // delayCaching = true
        );

        // Recombine the processed result back into fullResult
        fullResult.result = processedResult;

        return fullResult;
    }

    /**
     * Cache the complete fullResult (including buildsteps) instead of just the inner result, unless the run in it
     * failed in a way that may not happen again, as handleExecution does for a single file.
     */
    async cacheProjectBuild(key: CacheKey, fullResult: CompilationResult): Promise<boolean> {
        if (!fullResult.result?.okToCache || fullResult.execResult?.okToCache === false) return false;
        await this.env.cachePut(key, fullResult, undefined);
        return true;
    }

    cleanupResult(result: CompilationResult) {
        if (result.compilationOptions) {
            result.compilationOptions = this.maskPathsInArgumentsForUser(result.compilationOptions);
        }

        if (result.inputFilename) {
            result.inputFilename = utils.maskRootdir(result.inputFilename);
        }

        if (result.buildResult) this.cleanupResult(result.buildResult);
        if (result.result) this.cleanupResult(result.result);
    }

    postCompilationPreCacheHook(result: CompilationResult): CompilationResult {
        return result;
    }

    protected isOutputLikelyLlvmIr(compilerOptions: string[]): boolean {
        return compilerOptions.includes('-emit-llvm') || compilerOptions.includes('-mlir-to-llvmir');
    }

    /**
     * The intermediate as the compiler wrote it, with its directory taken out of paths and before any asm filtering, for
     * another compiler to take as its input.
     */
    protected async getHandoff(
        result: CompilationResult,
        outputFilename: string,
        filters: ParseFiltersAndOutputOptions,
        asUpstream?: UpstreamCompile,
    ): Promise<Handoff> {
        if (result.code !== 0) return {error: 'The compilation failed'};
        const lang = this.getHandoffLanguage(result.compilationOptions ?? []);
        if (typeof lang !== 'string') return lang;
        const outputs = await this.getHandoffOutputs(result, outputFilename, filters);
        if ('error' in outputs) return outputs;
        const files: FiledataPair[] = [];
        // One limit for them all: the whole hand-off is cached, in the result and beside it.
        const maxSize = this.env.ceProps('handoffMaxSize', 16 * 1024 * 1024);
        let remaining = maxSize;
        const headers = outputs.headers ?? [];
        for (const file of [outputs.main, ...headers, ...outputs.extraUnits, ...(outputs.support ?? [])]) {
            const text = await this.readHandoffFile(result, file, remaining);
            if (text === undefined) return {error: `The hand-off is over ${maxSize} bytes`};
            if (typeof text !== 'string') return text;
            remaining = Math.max(0, remaining - Buffer.byteLength(text));
            files.push({filename: path.basename(file), contents: text});
        }
        const handoff: Handoff = {
            lang,
            files,
            mainFile: files[0].filename,
            lineSources: this.getHandoffLineSources(files[0].contents, lang),
        };
        if (this.compiler.handoffFromOptions && handoff.lineSources) this.nameSourceApart(handoff, handoff.lineSources);
        if (files.length > 1 + headers.length) {
            // Cached apart from the result, which goes to the browser: the units and support files can be hundreds of KB,
            // and only a compile naming this one as its upstream needs them.
            const units = files.slice(1 + headers.length);
            handoff.files = files.slice(0, 1 + headers.length);
            if (outputs.extraUnits.length > 0) handoff.extraUnits = outputs.extraUnits.map(file => path.basename(file));
            handoff.extraUnitsDigest = utils.getHash(units);
            await this.env.cachePut(extraUnitsCacheKey(handoff.extraUnitsDigest), units, undefined);
            if (asUpstream) asUpstream.extraUnits = units;
        }
        return handoff;
    }

    /** The CE language id of what a compilation with these options hands on, or why it hands on nothing. */
    getHandoffLanguage(options: string[]): string | {error: string} {
        return this.compiler.handoffLanguage ?? {error: "This compiler can't hand on its output"};
    }

    /**
     * The files a compilation hands on: its main output, any headers that go beside it, any other translation units to
     * compile and link with it, and any support files (e.g. a runtime's headers) that go beside it unseen.
     */
    protected async getHandoffOutputs(
        result: CompilationResult,
        outputFilename: string,
        filters: ParseFiltersAndOutputOptions,
    ): Promise<{main: string; headers?: string[]; extraUnits: string[]; support?: string[]} | {error: string}> {
        if (filters.binary || filters.binaryObject) return {error: 'Binary output cannot be handed on'};
        return {main: outputFilename, extraUnits: []};
    }

    /** A hand-off file's text, with the compilation's directory masked, or undefined if it's over `maxSize` bytes. */
    private async readHandoffFile(
        result: CompilationResult,
        filename: string,
        maxSize: number,
    ): Promise<string | {error: string} | undefined> {
        try {
            let text = await utils.readOutputFile(filename, maxSize, 'utf8');
            // The same source hands on the same text, and names the files it came from (e.g. in #line directives) as
            // the compiler that takes it reports them, with no directory.
            if (result.dirPath) {
                text = this.maskTempDir(text, result.dirPath, '');
                // In a jail the compiler saw its directory as /app, which the text may also use for other things (a
                // string "/app/data"): only paths of the files in the directory lose it.
                const jailDir = exec.maybeRemapJailedDir(result.dirPath);
                if (jailDir !== result.dirPath) {
                    for (const entry of await fs.readdir(result.dirPath)) {
                        text = text.replaceAll(path.posix.join(jailDir, entry), entry);
                    }
                }
            }
            return text;
        } catch (e) {
            if (e instanceof utils.OutputFileTooLargeError) return undefined;
            if ((e as NodeJS.ErrnoException).code === 'ENOENT') return {error: 'The compiler wrote no output file'};
            logger.error(`Can't read the hand-off of ${this.compiler.id}: ${e}`);
            return {error: UNREADABLE_HANDOFF};
        }
    }

    /** The language of a C or C++ compiler's preprocessed output (-E): its own, or the one -x names. */
    protected preprocessedLanguage(options: string[]): string | {error: string} {
        let lang: string = this.lang.id;
        for (const [index, option] of options.entries()) {
            const named = option === '-x' ? options[index + 1] : option.startsWith('-x') ? option.slice(2) : undefined;
            // A header (-x c++-header) preprocesses to its language.
            if (named !== undefined) lang = named === 'none' ? this.lang.id : named.replace(/-header$/, '');
        }
        return ['c', 'c++'].includes(lang) ? lang : {error: `Only preprocessed C or C++ can be handed on, not ${lang}`};
    }

    /**
     * Preprocessed output's line markers name the source as example.cpp, which is also what a compiler of the hand-off
     * calls its own input: gcc would quote that file's lines in its diagnostics. So they name it upstream.cpp instead.
     */
    private nameSourceApart(handoff: Handoff & {files: FiledataPair[]}, lineSources: {file: string}) {
        const name = `upstream${path.extname(this.compileFilename)}`;
        const marker = new RegExp(
            `^(\\s*#(?:line)?\\s+\\d+\\s+")${this.compileFilename.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}"`,
            'gm',
        );
        handoff.files[0].contents = handoff.files[0].contents.replace(marker, `$1${name}"`);
        lineSources.file = name;
    }

    /** Where each line of a hand-off came from in the user's source, if the class can tell. */
    protected getHandoffLineSources(text: string, lang: string): {file: string; lines: (number | null)[]} | undefined {
        return undefined;
    }

    /** The line of the user's source that a line of C or C++ output came from, by a #line directive naming it. */
    protected userSourceLine(source: AsmResultSource | null | undefined): number | null {
        return source?.file && path.basename(source.file) === this.compileFilename ? (source.line ?? null) : null;
    }

    /** Where each line of a C or C++ hand-off came from in the user's source, by its #line directives. */
    protected lineSourcesFromDirectives(text: string): {file: string; lines: (number | null)[]} | undefined {
        const lines = new AsmParserCpp().process(text, {}).asm.map(line => this.userSourceLine(line.source));
        return lines.some(line => line !== null) ? {file: this.compileFilename, lines} : undefined;
    }

    async processAsm(result, filters: ParseFiltersAndOutputOptions, options: string[]) {
        if (
            result.languageId === 'llvm-ir' ||
            (options && this.isOutputLikelyLlvmIr(options)) ||
            this.llvmIr.isLlvmIr(result.asm)
        ) {
            return await this.llvmIr.processFromFilters(result.asm, filters);
        }

        return this.asm.process(result.asm, filters);
    }

    async postProcessAsm(result, filters?: ParseFiltersAndOutputOptions, options?: string[]): Promise<ParsedAsmResult> {
        if (!result.okToCache || !this.demanglerClass || !result.asm) return result;
        const demangler = new this.demanglerClass(this.compiler.demangler, this, this.optionsForDemangler(filters));

        return await demangler.process(result);
    }

    // LLVM opt-remark yaml processing is used by at least clang, flang, rustc and ldcc.
    processRawOptRemarks(buffer: string, compileFileName = ''): OptRemark[] {
        const output: OptRemark[] = [];
        const remarksSet: Set<string> = new Set<string>();
        const remarks: any = parseAllDocuments(buffer);

        const displayOptInfo = (optInfo: OptRemark) => {
            let displayString = optInfo.Args.reduce((acc, x) => {
                let inc = '';
                for (const [key, value] of Object.entries(x)) {
                    if (key === 'DebugLoc') {
                        if (value['Line'] !== 0) {
                            inc += ' (' + value['Line'] + ':' + value['Column'] + ')';
                        }
                    } else {
                        inc += value;
                    }
                }
                return acc + inc;
            }, '');

            displayString = displayString.replaceAll('\n', ' ').replaceAll('\r', ' ');
            return displayString;
        };

        for (const doc of remarks) {
            if (doc.errors !== undefined && doc.errors.length > 0) {
                logger.warn('YAMLParseError: ' + JSON.stringify(doc.errors[0]));
                continue;
            }

            const opt = doc.toJS();
            if (!opt.DebugLoc?.File?.includes(compileFileName)) continue;

            const strOpt = JSON.stringify(opt);
            if (!remarksSet.has(strOpt)) {
                remarksSet.add(strOpt);
                opt.optType = doc.contents.tag.substring(1); // remove leading '!'
                opt.displayString = displayOptInfo(opt);

                if (opt.optType.startsWith('Missed')) opt.optType = 'Missed';
                else if (opt.optType.startsWith('Passed')) opt.optType = 'Passed';
                else opt.optType = 'Analysis'; // Catch all

                output.push(opt as OptRemark);
            }
        }

        return output;
    }

    async processOptOutput(compilationRes: CompilationResult): Promise<OptRemark[]> {
        // The distinction between clang and gcc opt remarks is a bit ad-hoc. A cleaner way might have been
        // to override processOptOutput in ClangCompiler and GCCCompiler, but that would have required having
        // all llvm-based compilers inherit ClangCompiler and all gcc-based ones inherit GCCCompiler.
        // Might be a good idea to refactor this some day.

        if (!compilationRes.optPath) return [];

        let optRemarksRaw: string;
        try {
            optRemarksRaw = await utils.readOutputFile(compilationRes.optPath, this.maxOutputSize(), 'utf8');
        } catch (e) {
            if (!(e instanceof utils.OutputFileTooLargeError)) throw e;
            return [];
        }
        const remarks = this.processRawOptRemarks(optRemarksRaw, this.compileFilename);

        if (remarks.length > 0 && this.compiler.demangler) {
            const result = JSON.stringify(remarks, null, 4);
            const demangleResult: UnprocessedExecResult = await this.exec(
                this.compiler.demangler,
                [...this.compiler.demanglerArgs, '-n'],
                {input: result},
            );
            if (demangleResult.stdout.length > 0 && !demangleResult.truncated) {
                try {
                    return JSON.parse(demangleResult.stdout) as OptRemark[];
                } catch (exception) {
                    // swallow exception and return non-demangled output
                    logger.warn(`Caught exception ${exception} during opt demangle parsing`);
                }
            }
        }
        return remarks;
    }

    async processStackUsageOutput(suPath: string): Promise<StackUsage.StackUsageInfo[]> {
        let raw: string;
        try {
            raw = await utils.readOutputFile(suPath, this.maxOutputSize(), 'utf8');
        } catch (e) {
            if (!(e instanceof utils.OutputFileTooLargeError)) throw e;
            return [];
        }
        const output = StackUsage.parse(raw);

        if (this.compiler.demangler) {
            const result = JSON.stringify(output, null, 4);
            try {
                const demangleResult = await this.exec(
                    this.compiler.demangler,
                    [...this.compiler.demanglerArgs, '-n'],
                    {input: result},
                );
                return JSON.parse(demangleResult.stdout);
            } catch (exception) {
                // swallow exception and return non-demangled output
                logger.warn(`Caught exception ${exception} during stack usage demangle parsing`);
            }
        }

        return output;
    }

    couldSupportASTDump(version: string) {
        // The AST view runs `-Xclang -ast-dump`, which only clang's C-family frontends support. Some compilers for
        // other languages still say "clang" in their version string: clang taking LLVM IR (`-x ir`) cannot apply
        // AST actions to an IR file, and Flang-based Fortran compilers such as AOCC have no such option.
        if (this.compiler.lang === 'llvm' || this.compiler.lang === 'fortran') return false;

        const versionRegex = /version (\d+.\d+)/;
        const versionMatch = versionRegex.exec(version);

        if (versionMatch) {
            const versionNum = Number.parseFloat(versionMatch[1]);
            return version.toLowerCase().includes('clang') && versionNum >= 3.3;
        }

        return false;
    }

    isCfgCompiler() {
        return !instructionSetsWithoutCfg.has(this.compiler.instructionSet);
    }

    async processGccDumpOutput(
        opts: GccDumpOptions,
        result,
        removeEmptyPasses: boolean | undefined,
        outputFilename: string,
    ) {
        const rootDir = path.dirname(result.inputFilename);

        if (opts.treeDump === false && opts.rtlDump === false && opts.ipaDump === false) {
            return {
                all: [],
                selectedPass: null,
                currentPassOutput: 'Nothing selected for dump:\nselect at least one of Tree/IPA/RTL filter',
                syntaxHighlight: false,
                passDumps: {} as Record<string, string>,
            };
        }

        const output = {
            all: [] as any[],
            selectedPass: opts.pass ?? null,
            currentPassOutput: '<No pass selected>',
            syntaxHighlight: false,
            passDumps: {} as Record<string, string>,
        };

        const notDumpedMessage = (passName: string | null) =>
            `Pass '${passName}' was requested
but nothing was dumped. Possible causes are:
 - pass is not valid in this (maybe you changed the compiler options);
 - pass is valid but did not emit anything (eg. it was not executed).`;

        if (removeEmptyPasses) {
            // Enumerate the dump files GCC actually produced (every invoked pass, including
            // passes turned on dynamically by pragmas -- see #7870) and read them all up front,
            // so that switching passes in the UI is a client-side lookup with no recompile.
            const selectedCategories = new Set<string>();
            if (opts.treeDump !== false) selectedCategories.add('tree');
            if (opts.ipaDump !== false) selectedCategories.add('ipa');
            if (opts.rtlDump !== false) selectedCategories.add('rtl');
            const categoryByLetter: Record<string, string> = {t: 'tree', r: 'rtl', i: 'ipa'};

            const sourceBasename = path.basename(result.inputFilename);
            // We force -lineno on for origin detection; only KEEP its annotations in the shown
            // dump when the user explicitly enabled the Line Numbers option. Anything else
            // (off, or unset) strips them, matching the option's default-off behaviour.
            const keepLineno = opts.dumpFlags?.lineno === true;

            const candidates: {
                filename: string;
                pass: {nnn: number; filename_suffix: string; name: string; command_prefix: string};
            }[] = [];
            for (const filename of await fs.readdir(rootDir)) {
                const pass = this.passObjectFromDumpFilename(filename);
                if (!pass) continue;
                if (!selectedCategories.has(categoryByLetter[pass.filename_suffix[0]])) continue;
                if (!(await utils.isRegularFile(path.join(rootDir, filename)))) continue;
                candidates.push({filename, pass});
            }
            // Order the drop-down by GCC's global pass-execution counter (stable secondary by name).
            candidates.sort((a, b) => a.pass.nnn - b.pass.nnn || a.pass.name.localeCompare(b.pass.name));

            // A compile can produce hundreds of dumps, so what is kept of them shares one budget. It is charged after
            // trimming, since header functions can make up most of a raw dump.
            const maxSize = this.maxOutputSize();
            let kept = 0;
            for (const {filename, pass} of candidates) {
                let raw: string | undefined;
                let tooLarge = false;
                try {
                    raw = await utils.readOutputFile(path.join(rootDir, filename), maxSize, 'utf8');
                } catch (e) {
                    tooLarge = e instanceof utils.OutputFileTooLargeError;
                }
                const trimmed = raw
                    ? this.trimGccDumpHeaderFunctions(
                          raw,
                          sourceBasename,
                          keepLineno,
                          pass.filename_suffix[0] === 'r',
                          opts.libraryFunctions ?? false,
                      )
                    : '';
                // RTL dumps repeat the absolute path of the source, and of any other user file
                // (multi-file compiles), on every insn location.
                const content = this.maskTempDir(trimmed, rootDir);
                // Skip passes that produced nothing for this source (e.g. an empty ipa-clones
                // file, or a pass whose only output was header functions we trimmed away). This
                // is the real "remove empty GCC dumps" behaviour: keep the drop-down to passes
                // that actually have content, so selecting one never yields "nothing was dumped".
                kept += content.length;
                if (tooLarge || kept > maxSize) {
                    const {nnn, ...descriptor} = pass;
                    output.all.push(descriptor);
                    output.passDumps[descriptor.filename_suffix] =
                        `<No output: the GCC dumps were larger than ${maxSize} bytes in all>`;
                    break;
                }
                if (/^\s*$/.test(content)) continue;
                const {nnn, ...descriptor} = pass;
                output.all.push(descriptor);
                output.passDumps[descriptor.filename_suffix] = content;
            }

            const selectedSuffix = opts.pass?.filename_suffix ?? null;
            if (selectedSuffix && selectedSuffix in output.passDumps) {
                const content = output.passDumps[selectedSuffix];
                if (/^\s*$/.test(content)) {
                    output.currentPassOutput = notDumpedMessage(opts.pass?.name ?? null);
                } else {
                    output.currentPassOutput = content;
                    output.syntaxHighlight = true;
                }
            } else {
                // The requested pass produced nothing (e.g. disabled by a filter change): clear
                // the selection so the frontend resets its drop-down.
                output.selectedPass = null;
            }
            return output;
        }

        // Legacy path for libgccjit-based compilers (removeEmptyGccDump === false): these cannot
        // relocate dump files, so we can only enumerate passes from the -fdump-passes stderr
        // listing and dump the single selected pass to a known file via -fdump-<cat>-<pass>=FILE.
        const treeDumpsNotInPasses: any[] = [];

        const selectedPasses: string[] = [];

        if (opts.treeDump !== false) {
            selectedPasses.push('tree');

            // Fake 2 lines as coming from -fdump-passes
            // This allows the insertion of 'gimple' and 'original'
            // tree dumps that are not really part of a tree pass.
            treeDumpsNotInPasses.push(
                [
                    {text: 'tree-original:  ON'},
                    {
                        filename_suffix: 't.original',
                        name: 'original (tree)',
                        command_prefix: '-fdump-tree-original',
                    },
                ],
                [
                    {text: 'tree-gimple:  ON'},
                    {
                        filename_suffix: 't.gimple',
                        name: 'gimple (tree)',
                        command_prefix: '-fdump-tree-gimple',
                    },
                ],
            );
        }

        if (opts.ipaDump !== false) selectedPasses.push('ipa');
        if (opts.rtlDump !== false) selectedPasses.push('rtl');

        const dumpFileName = this.getGccDumpFileName(outputFilename);
        let passFound = false;

        const filtered_stderr: any[] = [];
        const toRemoveFromStderr = /^\s*((ipa|tree|rtl)-)|(\*)([\w-]+).*(ON|OFF)$/;

        const dumpPassesLines = treeDumpsNotInPasses.concat(
            (Object.values(result.stderr) as ResultLine[]).map(x => [
                x,
                this.fromInternalGccDumpName(x.text, selectedPasses),
            ]),
        );

        for (const [obj, selectizeObject] of dumpPassesLines) {
            if (selectizeObject) {
                if (opts.pass && opts.pass.name === selectizeObject.name) passFound = true;
                output.all.push(selectizeObject);
            }

            if (!toRemoveFromStderr.test(obj.text)) {
                filtered_stderr.push(obj);
            }
        }
        result.stderr = filtered_stderr;

        if (opts.pass && passFound) {
            output.currentPassOutput = '';

            if (dumpFileName && (await utils.isRegularFile(dumpFileName))) {
                const contents = await this.readOutputText(dumpFileName, 'dump').catch(() => undefined);
                if (contents) output.currentPassOutput = contents;
            }
            // else leave the currentPassOutput empty. Can happen when some UI options are changed and a now disabled
            // pass is still requested.

            if (/^\s*$/.test(output.currentPassOutput)) {
                output.currentPassOutput = notDumpedMessage(opts.pass.name);
            } else {
                output.syntaxHighlight = true;
            }
        }
        return output;
    }

    async extractDeviceCode(
        result: CompilationResult,
        _filters: ParseFiltersAndOutputOptions,
        _compilationInfo: CompilationInfo,
    ) {
        return result;
    }

    async execPostProcess(result, postProcesses: string[], outputFilename: string, maxSize: number) {
        const postCommand = `cat "${outputFilename}" | ${postProcesses.join(' | ')}`;
        return this.handlePostProcessResult(result, await this.exec('bash', ['-c', postCommand], {maxOutput: maxSize}));
    }

    preProcess(source: string, filters: CompilerOutputOptions, options: string[] = []): string {
        // Joins lines ending in a backslash, as the preprocessor does, so a main split across them is found
        if (filters.binary && !this.stubRe.test(source.replaceAll(/\\\r?\n/g, ''))) {
            source += `\n${this.stubText}\n`;
        }
        return source;
    }

    /** Optimisation pipeline dumps hold the whole IR after every pass, so are allowed far more than other output. */
    protected readonly maxOptPipelineSize = 1024 * 1024 * 1024;

    /** The most of any one output file a compilation reads back. */
    protected maxOutputSize(): number {
        return this.env.ceProps('max-asm-size', 64 * 1024 * 1024);
    }

    protected outputTooLargeText(what: string, error: utils.OutputFileTooLargeError) {
        return `<No output: generated ${what} was too large (${error.size} > ${error.maxBytes} bytes)>`;
    }

    /** Read a compiler output as text, or the usual placeholder in its place if it is larger than `maxSize`. */
    protected async readOutputText(filename: string, what = 'output', maxSize = this.maxOutputSize()): Promise<string> {
        try {
            return await utils.readOutputFile(filename, maxSize, 'utf8');
        } catch (e) {
            if (!(e instanceof utils.OutputFileTooLargeError)) throw e;
            return this.outputTooLargeText(what, e);
        }
    }

    /** A compiler output file as one result line per line of text, or a line saying it wasn't written. */
    protected async readOutputLines(filename: string, what?: string): Promise<ResultLine[]> {
        if (!(await utils.isRegularFile(filename))) return [{text: 'Internal error; unable to open output path'}];
        const content = await this.readOutputText(filename, what);
        return content.split('\n').map(text => ({text}));
    }

    async postProcess(
        result: CompilationResult,
        outputFilename: string,
        filters: ParseFiltersAndOutputOptions,
        produceOptRemarks = false,
    ) {
        const postProcess = _.compact(this.compiler.postProcess);
        const maxSize = this.env.ceProps('max-asm-size', 64 * 1024 * 1024);
        const optPromise = produceOptRemarks ? this.processOptOutput(result) : Promise.resolve([] as OptRemark[]);
        const stackUsagePromise = result.stackUsagePath
            ? this.processStackUsageOutput(result.stackUsagePath)
            : ([] as StackUsage.StackUsageInfo[]);
        const asmPromise =
            (filters.binary || filters.binaryObject) && this.supportsObjdump()
                ? this.objdump(
                      outputFilename,
                      result,
                      maxSize,
                      !!filters.intel,
                      !!filters.demangle,
                      filters.binaryObject,
                      false,
                      filters,
                  )
                : (async () => {
                      if (result.validatorTool && result.code === 0) {
                          // A validator tool is unique because if successful, there will be no asm output
                          result.asm = '<Validator was successful>';
                          return result;
                      }
                      if (result.asmSize === undefined) {
                          result.asm = '<No output file>';
                          return result;
                      }
                      if (result.asmSize >= maxSize) {
                          result.asm =
                              '<No output: generated assembly was too large' +
                              ` (${result.asmSize} > ${maxSize} bytes)>`;
                          return result;
                      }
                      if (postProcess.length > 0) {
                          return await this.execPostProcess(result, postProcess, outputFilename, maxSize);
                      }
                      if (!(await utils.isRegularFile(outputFilename))) {
                          result.asm = '<No output file>';
                          return result;
                      }
                      result.asm = await this.readOutputText(outputFilename, 'assembly', maxSize);
                      return result;
                  })();
        return utils.allSettledOrThrow([asmPromise, optPromise, stackUsagePromise]);
    }

    handlePostProcessResult(result, postResult: UnprocessedExecResult): CompilationResult {
        result.asm = postResult.stdout;
        if (postResult.code !== 0) {
            result.asm = `<Error during post processing: ${postResult.code}>`;
            logger.error('Error during post-processing: ', result);
        }
        return result;
    }

    /**
     * Masks the temporary directory in a whole output as for other compiler output, so it reads /app/example.cpp. A
     * literal split/join, because TEMPDIR_RE backtracks on long input. On Windows the dir has backslashes but compilers
     * may print either separator, or escape the backslashes (a preprocessor's line markers), so mask every spelling.
     */
    protected maskTempDir(text: string, dirPath: string, mask = '/app/'): string {
        const masked = text.split(dirPath + path.sep).join(mask);
        if (path.sep === '/') return masked;
        return masked
            .split(dirPath.replaceAll(path.sep, '/') + '/')
            .join(mask)
            .split(dirPath.replaceAll('\\', '\\\\') + '\\\\')
            .join(mask);
    }

    /** Throws if `filename` is not inside `dirPath`. */
    assertInsideDir(dirPath: string, filename: string) {
        if (!utils.isPathInside(dirPath, filename)) throw new Error('Invalid filename');
    }

    checkOptions(options: string[]) {
        const error = this.env.findBadOptions(options);
        if (error.length > 0) return `Bad options: ${error.join(', ')}`;
        return null;
    }

    protected getArgumentParserClass(): typeof BaseParser {
        const exe = this.compiler.exe.toLowerCase();
        const exeFilename = path.basename(exe);
        if (exeFilename.includes('icc')) {
            return ICCParser;
        }
        // ClangIR compilers share the trunk clang binary, so identify them by name (as
        // ClangParser does for supportsClangirView), not by exe path.
        if (this.compiler.name?.includes('clangir')) {
            return ClangirParser;
        }
        if (exeFilename.includes('clang++') || exeFilename.includes('icpx')) {
            // check this first as "clang++" matches "g++"
            return ClangParser;
        }
        if (exeFilename.includes('clang') || exeFilename.includes('icx')) {
            return ClangCParser;
        }
        if (exeFilename.includes('gcc')) {
            return GCCCParser;
        }
        if (exeFilename.includes('g++')) {
            return GCCParser;
        }
        //there is a lot of code around that makes this assumption.
        //probably not the best thing to do :D
        return GCCParser;
    }

    async getVersion() {
        logger.info(`Gathering ${this.compiler.id} version information on ${this.compiler.exe}...`);
        if (this.compiler.explicitVersion) {
            logger.debug(`${this.compiler.id} has forced version output: ${this.compiler.explicitVersion}`);
            return {stdout: this.compiler.explicitVersion, stderr: '', code: 0};
        }
        const execOptions = this.getDefaultExecOptions();
        const versionFlag = this.compiler.versionFlag || ['--version'];
        execOptions.timeoutMs = 0; // No timeout for --version. A sort of workaround for slow EFS/NFS on the prod site
        execOptions.ldPath = this.getSharedLibraryPathsAsLdLibraryPaths([]);

        try {
            const res = await this.execCompilerCached(this.compiler.exe, versionFlag, execOptions);
            return {stdout: res.stdout, stderr: res.stderr, code: res.code};
        } catch (err) {
            logger.error(`Unable to get version for compiler '${this.compiler.exe}' - ${err}`);
            return null;
        }
    }

    initialiseLibraries(clientOptions: ClientOptionsType) {
        this.supportedLibraries = this.getSupportedLibraries(
            this.compiler.libsArr,
            clientOptions.libs[this.lang.id] || [],
        );
    }

    async getTargetsAsOverrideValues(): Promise<CompilerOverrideOption[]> {
        if (!this.buildenvsetup?.getCompilerArch()) {
            const targets = await this.argParser.getPossibleTargets();

            return targets.map(target => {
                return {
                    name: target,
                    value: target,
                };
            });
        }
        return [];
    }

    async getPossibleStdversAsOverrideValues(): Promise<CompilerOverrideOption[]> {
        return await this.argParser.getPossibleStdvers();
    }

    async populatePossibleRuntimeTools() {
        this.compiler.possibleRuntimeTools = [];

        if (HeaptrackWrapper.isSupported(this.env)) {
            this.compiler.possibleRuntimeTools.push({
                name: RuntimeToolType.heaptrack,
                description:
                    'Heaptrack gets loaded into your code and collects the heap allocations, ' +
                    "we'll display them in a flamegraph.",
                possibleOptions: [
                    {
                        name: 'graph',
                        possibleValues: ['yes'],
                    },
                    {
                        name: 'summary',
                        possibleValues: ['stderr'],
                    },
                    {
                        name: 'details',
                        possibleValues: ['stderr'],
                    },
                ],
            });
        }

        if (LibSegFaultHelper.isSupported(this.env)) {
            this.compiler.possibleRuntimeTools.push({
                name: RuntimeToolType.libsegfault,
                description: 'libSegFault will display tracing information in case of segfaults.',
                possibleOptions: [
                    {
                        name: 'enable',
                        possibleValues: ['yes'],
                    },
                    {
                        name: 'registers',
                        possibleValues: ['yes'],
                    },
                    {
                        name: 'memory',
                        possibleValues: ['yes'],
                    },
                ],
            });
        }
    }

    async populatePossibleOverrides() {
        const targets = await this.getTargetsAsOverrideValues();
        if (targets.length > 0) {
            this.compiler.possibleOverrides?.push({
                type: 'options',
                name: CompilerOverrideType.arch,
                display_title: 'Target architecture',
                description: c_default_target_description,
                flags: this.getTargetFlags(),
                values: targets,
            });
        }

        const compilerOptions = splitArguments(this.compiler.options);
        if (hasToolchainArg(compilerOptions)) {
            const possibleToolchains: CompilerOverrideOptions = await this.getPossibleToolchains();

            if (possibleToolchains.length > 0) {
                const flag = getToolchainFlagFromOptions(compilerOptions);
                this.compiler.possibleOverrides?.push({
                    type: 'options',
                    name: CompilerOverrideType.toolchain,
                    display_title: 'Toolchain',
                    description: c_default_toolchain_description,
                    flags: [flag + '<value>'],
                    values: possibleToolchains,
                });
            }
        }

        const stdVersions = await this.getPossibleStdversAsOverrideValues();
        if (stdVersions.length > 0) {
            this.compiler.possibleOverrides?.push({
                type: 'options',
                name: CompilerOverrideType.stdver,
                display_title: 'Std version',
                description: this.getStdVerOverrideDescription(),
                flags: this.getStdverFlags(),
                values: stdVersions,
            });
        }
    }

    getStdVerOverrideDescription(): string {
        return 'Change the C/C++ standard version of the compiler.';
    }

    getStdverFlags(): string[] {
        return ['-std=<value>'];
    }

    getTargetFlags(): string[] {
        if (this.compiler.supportsMarch) return [`-march=${c_value_placeholder}`];
        if (this.compiler.supportsTargetIs) return [`--target=${c_value_placeholder}`];
        if (this.compiler.supportsTarget) return ['--target', c_value_placeholder];
        if (this.compiler.supportsHyphenTarget) return ['-target', c_value_placeholder];
        return [];
    }

    getAllPossibleTargetFlags(): string[][] {
        const all: string[][] = [];
        if (this.compiler.supportsMarch) all.push([`-march=${c_value_placeholder}`]);
        if (this.compiler.supportsTargetIs) all.push([`--target=${c_value_placeholder}`]);
        if (this.compiler.supportsTarget) all.push(['--target', c_value_placeholder]);
        if (this.compiler.supportsHyphenTarget) all.push(['-target', c_value_placeholder]);
        return all;
    }

    async getPossibleToolchains(): Promise<CompilerOverrideOptions> {
        return this.env.getPossibleToolchains();
    }

    async initialise(
        mtime: Date,
        clientOptions: ClientOptionsType,
        isPrediscovered = false,
    ): Promise<BaseCompiler | null> {
        this.mtime = mtime;

        if (this.buildenvsetup) {
            await this.buildenvsetup.initialise(
                async (compiler: string, args: string[], options: ExecutionOptionsWithEnv) => {
                    return this.execCompilerCached(compiler, args, options);
                },
            );
        }

        if (this.getRemote()) return this;

        const compiler = this.compiler.exe;
        let version = this.compiler.version || '';
        if (!isPrediscovered) {
            const versionRe = new RegExp(this.compiler.versionRe || '.*', 'i');
            const result = await this.getVersion();
            if (!result) return null;
            if (result.code !== 0) {
                logger.warn(`Compiler '${compiler}' - non-zero result ${result.code}`);
            }
            const fullVersion = result.stdout + result.stderr;
            _.each(utils.splitLines(fullVersion), line => {
                if (version) return null;
                const match = line.match(versionRe);
                if (match) version = match[0];
            });
            if (!version) {
                logger.error(`Unable to find compiler version for '${compiler}' with re ${versionRe}:`, result);
                return null;
            }
            logger.debug(`${compiler} is version '${version}'`);
            this.compiler.version = version;
            this.compiler.fullVersion = fullVersion;
            this.compiler.supportsCfg = this.isCfgCompiler();
            // all C/C++ compilers support -E
            this.compiler.supportsPpView = this.compiler.lang === 'c' || this.compiler.lang === 'c++';
            this.compiler.supportsAstView = this.couldSupportASTDump(version);
        }

        try {
            this.cmakeBaseEnv = await this.getCmakeBaseEnv();
        } catch (e) {
            logger.error(e);
        }

        this.initialiseLibraries(clientOptions);

        if (isPrediscovered) {
            logger.debug(`${compiler} ${version} is ready`);
            if (this.compiler.cachedPossibleArguments) {
                this.possibleArguments.populateOptions(this.compiler.cachedPossibleArguments);
                delete this.compiler.cachedPossibleArguments;
            }
            return this;
        }
        const initResult = await this.argParser.parse();
        this.possibleArguments.possibleArguments = {};

        await this.populatePossibleOverrides();
        await this.populatePossibleRuntimeTools();

        logger.debug(`${compiler} ${version} is ready`);
        return initResult;
    }

    getModificationTime(): number | undefined {
        return this.mtime ? this.mtime.getTime() : undefined;
    }

    getInfo() {
        return this.compiler;
    }

    getDefaultFilters(): ParseFiltersAndOutputOptions {
        return {
            binary: false,
            execute: false,
            demangle: true,
            intel: true,
            commentOnly: true,
            directives: true,
            labels: true,
            optOutput: false,
            libraryCode: false,
            trim: false,
            binaryObject: false,
            debugCalls: false,
        };
    }
}
