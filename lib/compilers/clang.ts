// Copyright (c) 2018, Compiler Explorer Authors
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

import fs from 'node:fs';
import path from 'node:path';

import {splitArguments} from '../../shared/common-utils.js';
import {OptRemark} from '../../static/panes/opt-view.interfaces.js';
import type {ParsedAsmResult} from '../../types/asmresult/asmresult.interfaces.js';
import type {
    ActiveTool,
    BuildResult,
    BypassCache,
    CacheKey,
    CompilationInfo,
    CompilationResult,
    CompilerBackendOptions,
    ExecutionOptionsWithEnv,
} from '../../types/compilation/compilation.interfaces.js';
import type {ConfiguredOverrides} from '../../types/compilation/compiler-overrides.interfaces.js';
import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import type {ExecutableExecutionOptions, UnprocessedExecResult} from '../../types/execution/execution.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import type {InstructionSet} from '../../types/instructionsets.js';
import {ArtifactType} from '../../types/tool.interfaces.js';
import {addArtifactToResult} from '../artifact-utils.js';
import {BaseCompiler, UpstreamCompile} from '../base-compiler.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {LLVMWin32Demangler} from '../demangler/index.js';
import type {ParsedRequest} from '../handlers/compile.js';
import {getAmdGpuInstructionSet, getAmdGpuInstructionSetFromLabel} from '../instructionsets.js';
import {LlvmObjdumper} from '../objdumper/llvm.js';
import {AmdgpuAsmParser} from '../parsers/asm-parser-amdgpu.js';
import {HexagonAsmParser} from '../parsers/asm-parser-hexagon.js';
import {PTXAsmParser} from '../parsers/asm-parser-ptx.js';
import {StackUsageInfo} from '../stack-usage-transformer.js';
import * as utils from '../utils.js';

const offloadRegexp = /^#\s+__CLANG_OFFLOAD_BUNDLE__(__START__|__END__)\s+(.*)$/gm;

export class ClangCompiler extends BaseCompiler {
    protected asanSymbolizerPath?: string;
    protected offloadBundlerPath?: string;
    protected llvmDisassemblerPath?: string;
    protected msvcDemanglerPath?: string;
    private ptxDeviceParserInstance?: PTXAsmParser;

    static get key() {
        return 'clang';
    }

    override getHandoffLanguage(options: string[]) {
        if (!this.compiler.handoffFromOptions) return super.getHandoffLanguage(options);
        if (options.includes('-E')) return this.preprocessedLanguage(options);
        if (options.includes('-emit-llvm')) return 'llvm';
        return {error: 'Only preprocessed output (-E) or LLVM IR (-emit-llvm) can be handed on'};
    }

    // Preprocessed output's line markers say which lines came from the source; LLVM IR has none.
    protected override getHandoffLineSources(text: string, lang: string) {
        return this.compiler.handoffFromOptions && lang !== 'llvm' ? this.lineSourcesFromDirectives(text) : undefined;
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        // Prefer the demangler bundled with this clang version.
        // Still allows overriding from config (for bpf)
        if (!info.demangler || info.demangler.includes('llvm-cxxfilt')) {
            const demanglerPath = path.join(path.dirname(info.exe), 'llvm-cxxfilt');
            if (fs.existsSync(demanglerPath)) {
                info.demangler = demanglerPath;
            }
        }

        super(info, env);

        this.compiler.supportsDeviceAsmView = true;
        // Its preprocessed output (-E) and LLVM IR (-emit-llvm) are what other compilers can take.
        if (!this.compiler.handoffLanguage && ['c', 'c++'].includes(this.lang.id)) {
            this.compiler.handoffFromOptions = true;
        }

        const asanSymbolizerPath = path.join(path.dirname(this.compiler.exe), 'llvm-symbolizer');
        if (fs.existsSync(asanSymbolizerPath)) {
            this.asanSymbolizerPath = asanSymbolizerPath;
        }

        const offloadBundlerPath = path.join(path.dirname(this.compiler.exe), 'clang-offload-bundler');
        if (fs.existsSync(offloadBundlerPath)) {
            this.offloadBundlerPath = offloadBundlerPath;
        }

        const llvmDisassemblerPath = path.join(path.dirname(this.compiler.exe), 'llvm-dis');
        if (fs.existsSync(llvmDisassemblerPath)) {
            this.llvmDisassemblerPath = llvmDisassemblerPath;
        } else {
            this.llvmDisassemblerPath = this.compilerProps<string | undefined>('llvmDisassembler');
        }

        if (this.compiler.demangler) {
            const msvcDemanglerPath = path.join(path.dirname(this.compiler.demangler), 'llvm-undname');
            if (fs.existsSync(msvcDemanglerPath)) {
                this.msvcDemanglerPath = msvcDemanglerPath;
            }
        }
    }

    // Unlike getTargetHintFromCompilerArgs, accepts every spelling the driver does and lets the last one win
    protected getEffectiveTarget(options: string[]): string | undefined {
        let target: string | undefined;
        for (const [i, arg] of options.entries()) {
            if (arg.startsWith('--target=')) target = arg.substring('--target='.length);
            else if ((arg === '--target' || arg === '-target') && i + 1 < options.length) target = options[i + 1];
        }
        return target;
    }

    protected targetsMsvc(options: string[]): boolean {
        const target = this.getEffectiveTarget(options);
        return !!target && /-(windows|win32)(-msvc|$)/.test(target);
    }

    protected override getObjdumperForResult(result: CompilationResult) {
        // GNU objdump only reads the host's architecture, while clang targets whatever -target or --target names
        const target = this.getEffectiveTarget(result.compilationOptions ?? []);
        if (this.compiler.llvmObjdumper && target && !/^(x86|i[3-7]86|amd64)/.test(target)) {
            return {exe: this.compiler.llvmObjdumper, cls: LlvmObjdumper};
        }
        return super.getObjdumperForResult(result);
    }

    override async postProcessAsm(
        result,
        filters?: ParseFiltersAndOutputOptions,
        options?: string[],
    ): Promise<ParsedAsmResult> {
        // Windows MSVC targets use Microsoft name mangling, which llvm-cxxfilt doesn't understand
        if (this.msvcDemanglerPath && options && this.targetsMsvc(options)) {
            if (!result.okToCache || !result.asm) return result;
            const demangler = new LLVMWin32Demangler(this.msvcDemanglerPath, this, this.optionsForDemangler(filters));
            return await demangler.process(result);
        }
        return await super.postProcessAsm(result, filters, options);
    }

    async addTimeTraceToResult(result: CompilationResult, dirPath: string, outputFilename: string) {
        const timeTraceJson = utils.changeExtension(outputFilename, '.json');
        const alternativeFilename =
            outputFilename + '-' + utils.changeExtension(path.basename(result.inputFilename || 'example.cpp'), '.json');

        const mainFilepath = path.join(dirPath, timeTraceJson);
        const alternativeJsonFilepath = path.join(dirPath, alternativeFilename);

        let jsonFilepath = '';

        if (await utils.fileExists(mainFilepath)) {
            jsonFilepath = mainFilepath;
        } else if (await utils.fileExists(alternativeJsonFilepath)) {
            jsonFilepath = alternativeJsonFilepath;
        }

        if (jsonFilepath) {
            await addArtifactToResult(
                result,
                jsonFilepath,
                ArtifactType.timetrace,
                'Trace events JSON',
                (buffer: Buffer) => {
                    return buffer.toString('utf8').startsWith('{"traceEvents":[');
                },
            );
        }
    }

    override async afterBuild(key: CacheKey, dirPath: string, buildResult: BuildResult): Promise<BuildResult> {
        const compilationInfo = this.getCompilationInfo(key, buildResult, dirPath);

        const filename = path.basename(compilationInfo.outputFilename);
        await this.addTimeTraceToResult(buildResult, dirPath, filename);

        return super.afterBuild(key, dirPath, buildResult);
    }

    override runExecutable(executable: string, executeParameters: ExecutableExecutionOptions, homeDir: string) {
        if (this.asanSymbolizerPath) {
            executeParameters.env = {
                ASAN_SYMBOLIZER_PATH: this.asanSymbolizerPath,
                LSAN_SYMBOLIZER_PATH: this.asanSymbolizerPath,
                MSAN_SYMBOLIZER_PATH: this.asanSymbolizerPath,
                RTSAN_SYMBOLIZER_PATH: this.asanSymbolizerPath,
                TSAN_SYMBOLIZER_PATH: this.asanSymbolizerPath,
                UBSAN_SYMBOLIZER_PATH: this.asanSymbolizerPath,
                ...executeParameters.env,
            };
        }
        return super.runExecutable(executable, executeParameters, homeDir);
    }

    override fixIncompatibleOptions(
        options: string[],
        userOptions: string[],
        overrides: ConfiguredOverrides,
    ): [string[], ConfiguredOverrides] {
        // On RISC-V an explicit -march takes precedence over the ISA implied by -mcpu, so a configured default
        // -march would otherwise silently discard the extensions of a CPU the user selected.
        const isRiscv = this.compiler.instructionSet === 'riscv32' || this.compiler.instructionSet === 'riscv64';
        if (isRiscv && userOptions.some(option => option.startsWith('-mcpu=') || option.startsWith('-march='))) {
            options = options.filter(option => !option.startsWith('-march='));
        }
        return super.fixIncompatibleOptions(options, userOptions, overrides);
    }

    // Clang cross-compile with -stdlib=libc++ is currently (up to at least 18.1.0) broken:
    // https://github.com/llvm/llvm-project/issues/57104
    //
    // Below is a workaround discussed in CE issue #5293. If the llvm issue is ever resolved it would be best
    // to apply this only for clang versions up to the official resolution.
    // To smoke-test such future versions, check locally *without* this filterUserOptions overload whether
    // compiling `#include <string>` with flag `-stdlib=libc++` succeeds: https://godbolt.org/z/7dKrad7Wc

    override filterUserOptions(userOptions: string[]): string[] {
        const isCrossCompile = !this.buildenvsetup?.compilerSupportsX86;
        // clang accepts -stdlib=libc++, --stdlib=libc++ and `--stdlib libc++`
        const usesLibCxx = userOptions.some(
            (option, i) =>
                option === '-stdlib=libc++' ||
                option === '--stdlib=libc++' ||
                (option === '--stdlib' && userOptions[i + 1] === 'libc++'),
        );
        if (this.lang.id === 'c++' && isCrossCompile && usesLibCxx) {
            const addedIncludePath =
                '-I' + path.join(path.dirname(this.compiler.exe), '../include/x86_64-unknown-linux-gnu/c++/v1/');
            if (!userOptions.includes(addedIncludePath)) userOptions = userOptions.concat(addedIncludePath);
        }
        return userOptions;
    }

    override async afterCompilation(
        result: CompilationResult,
        doExecute: boolean,
        adaptedRequest: CacheKey,
        compilationCacheKey: CacheKey,
        executeParameters: ExecutableExecutionOptions,
        tools: ActiveTool[],
        backendOptions: CompilerBackendOptions,
        filters: ParseFiltersAndOutputOptions,
        options: string[],
        optOutput: OptRemark[] | undefined,
        stackUsageOutput: StackUsageInfo[] | undefined,
        bypassCache: BypassCache,
        customBuildPath?: string,
        delayCaching?: boolean,
        asUpstream?: UpstreamCompile,
    ) {
        const compilationInfo = this.getCompilationInfo(adaptedRequest, result, customBuildPath);

        const dirPath = path.dirname(compilationInfo.outputFilename);
        const filename = path.basename(compilationInfo.outputFilename);
        await this.addTimeTraceToResult(result, dirPath, filename);

        return super.afterCompilation(
            result,
            doExecute,
            adaptedRequest,
            compilationCacheKey,
            executeParameters,
            tools,
            backendOptions,
            filters,
            options,
            optOutput,
            stackUsageOutput,
            bypassCache,
            customBuildPath,
            delayCaching,
            asUpstream,
        );
    }

    async splitDeviceCode(assembly: string) {
        // Check to see if there is any offload code in the assembly file.
        if (!offloadRegexp.test(assembly)) return null;

        offloadRegexp.lastIndex = 0;
        const matches = assembly.matchAll(offloadRegexp);
        let prevStart = 0;
        const devices: Record<string, string> = {};
        for (const match of matches) {
            const [full, startOrEnd, triple] = match;
            if (startOrEnd === '__START__') {
                prevStart = match.index + full.length + 1;
            } else {
                devices[triple] = assembly.substring(prevStart, match.index);
            }
        }
        return devices;
    }

    override async extractDeviceCode(result, filters: ParseFiltersAndOutputOptions, compilationInfo: CompilationInfo) {
        const split = await this.splitDeviceCode(result.asm);
        if (!split) return result;

        result.devices = {};
        for (const key of Object.keys(split)) {
            if (key.indexOf('host-') === 0) result.asm = split[key];
            else result.devices[key] = await this.processDeviceAssembly(key, split[key], filters, compilationInfo);
        }
        return result;
    }

    async extractBitcodeFromBundle(bundlefile: string, devicename: string): Promise<string> {
        const bcfile = path.join(path.dirname(bundlefile), devicename + '.bc');

        const env = this.getDefaultExecOptions();
        env.customCwd = path.dirname(bundlefile);

        if (this.offloadBundlerPath) {
            const unbundleResult: UnprocessedExecResult = await this.exec(
                this.offloadBundlerPath,
                ['-unbundle', '--type', 's', '--inputs', bundlefile, '--outputs', bcfile, '--targets', devicename],
                env,
            );
            if (unbundleResult.code !== 0) {
                return unbundleResult.stderr;
            }
        } else {
            return '<error: no offload bundler found to unbundle device code>';
        }

        if (this.llvmDisassemblerPath) {
            const llvmirFile = path.join(path.dirname(bundlefile), devicename + '.ll');

            const disassembleResult: UnprocessedExecResult = await this.exec(this.llvmDisassemblerPath, [bcfile], env);
            if (disassembleResult.code !== 0) {
                return disassembleResult.stderr;
            }

            return await this.readOutputText(llvmirFile, 'LLVM IR');
        }
        return '<error: no llvm-dis found to disassemble bitcode>';
    }

    // Created on first use: most clang instances never see nvptx device code.
    protected get ptxDeviceParser(): PTXAsmParser {
        if (this.asm instanceof PTXAsmParser) return this.asm;
        this.ptxDeviceParserInstance ??= new PTXAsmParser(this.compilerProps);
        return this.ptxDeviceParserInstance;
    }

    async processDeviceAssembly(deviceName: string, deviceAsm: string, filters, compilationInfo: CompilationInfo) {
        if (deviceAsm.startsWith('BC')) {
            deviceAsm = await this.extractBitcodeFromBundle(compilationInfo.outputFilename, deviceName);
        }

        // Bitcode devices show LLVM IR, so an AMDGPU instruction set would be the wrong docs.
        if (this.llvmIr.isLlvmIr(deviceAsm)) return this.llvmIr.process(deviceAsm, filters);

        if (deviceName.includes('nvptx')) {
            // OpenMP device names (openmp-nvptx64-nvidia-cuda) don't name the instruction set.
            return {...(await this.ptxDeviceParser.process(deviceAsm, filters)), instructionSet: 'ptx' as const};
        }

        const processed = await this.asm.process(deviceAsm, filters);
        // Offload bundle targets embed the gfx target (hipv4-amdgcn-amd-amdhsa--gfx942); the
        // device view has nothing else to go on when picking documentation.
        const instructionSet = getAmdGpuInstructionSetFromLabel(deviceName);
        return instructionSet ? {...processed, instructionSet} : processed;
    }
}

function getCudaPath(args: string[]): string | undefined {
    const arg = args.find(arg => arg.startsWith('--cuda-path='));
    return arg ? arg.substring('--cuda-path='.length) : undefined;
}

function isGpuArchOption(option: string): boolean {
    return option.startsWith('--cuda-gpu-arch=') || option.startsWith('--offload-arch=');
}

/** The GPU architectures as CMake lists them: 75;80 for --offload-arch=sm_75,sm_80. */
function getCMakeGpuArchs(options: string[]): string {
    return options
        .filter(isGpuArchOption)
        .flatMap(option => option.substring(option.indexOf('=') + 1).split(','))
        .filter(Boolean)
        .map(arch => arch.replace(/^sm_/, ''))
        .join(';');
}

export class ClangCudaCompiler extends ClangCompiler {
    static override get key() {
        return 'clang-cuda';
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);

        this.asm = new PTXAsmParser();
    }

    override getCompilerResultLanguageId(filters?: ParseFiltersAndOutputOptions): string | undefined {
        return 'ptx';
    }

    override getExtraCMakeArgs(key: ParsedRequest): string[] {
        // CMake locates the toolkit through nvcc, so an nvcc compiler needs no help. Clang is told
        // where it is with --cuda-path, which CMake reads neither from the flags nor from the
        // compiler, and it refuses to enable the CUDA language for Clang without a toolkit.
        const args = super.getExtraCMakeArgs(key);
        const compilerOptions = splitArguments(this.compiler.options);
        const cudaPath = getCudaPath(key.options) ?? getCudaPath(compilerOptions);
        if (cudaPath) args.push(`-DCUDAToolkit_ROOT=${cudaPath}`);
        const gpuArchs = getCMakeGpuArchs(key.options) || getCMakeGpuArchs(compilerOptions);
        if (gpuArchs) args.push(`-DCMAKE_CUDA_ARCHITECTURES=${gpuArchs}`);
        return args;
    }

    override adjustCMakeEnvironment(env: Record<string, string>) {
        // CMake always names an architecture itself, and clang refuses to write two to a single output file.
        const flags = this.splitFlagsFromEnvironment(env.CUDAFLAGS).filter(flag => !isGpuArchOption(flag));
        env.CUDAFLAGS = this.joinFlagsForEnvironment(flags);
    }

    override fixIncompatibleOptions(
        options: string[],
        userOptions: string[],
        overrides: ConfiguredOverrides,
    ): [string[], ConfiguredOverrides] {
        // Clang compiles for every GPU architecture it is given, and refuses to write more than one to a single
        // output file, so an architecture the user names has to replace the configured one.
        if (userOptions.some(isGpuArchOption)) options = options.filter(option => !isGpuArchOption(option));
        return super.fixIncompatibleOptions(options, userOptions, overrides);
    }

    override optionsForFilter(filters: ParseFiltersAndOutputOptions, outputFilename: string) {
        return ['-o', this.filename(outputFilename), '-g1', filters.binary ? '-c' : '-S'];
    }

    override async objdump(outputFilename: string, result, maxSize: number) {
        // For nvdisasm.
        const args = [...this.compiler.objdumperArgs, outputFilename, '-c', '-g', '-hex'];
        const execOptions = {maxOutput: maxSize, customCwd: path.dirname(outputFilename)};

        const objResult = await this.exec(this.compiler.objdumper, args, execOptions);
        result.asm = objResult.stdout;
        if (objResult.code === 0) {
            result.objdumpTime = objResult.execTime;
        } else {
            result.asm = `<No output: nvdisasm returned ${objResult.code}>`;
        }
        return result;
    }
}

function getAmdgpuInstructionSetFromOptions(options: string[]): InstructionSet | undefined {
    // Backwards: orderArguments puts the group's --offload-arch before the user's, and
    // clang honours the last one.
    for (let i = options.length - 1; i >= 0; --i) {
        if (options[i].startsWith('--offload-arch=')) {
            return getAmdGpuInstructionSet(options[i].substring('--offload-arch='.length));
        }
    }
    return undefined;
}

export class ClangHipCompiler extends ClangCompiler {
    static override get key() {
        return 'clang-hip';
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);

        this.asm = new AmdgpuAsmParser();
    }

    override optionsForFilter(filters: ParseFiltersAndOutputOptions, outputFilename: string) {
        return ['-o', this.filename(outputFilename), '-g1', '--no-gpu-bundle-output', filters.binary ? '-c' : '-S'];
    }

    override getInstructionSetFromCompilerArgs(args: string[]): InstructionSet {
        return getAmdgpuInstructionSetFromOptions(args) || super.getInstructionSetFromCompilerArgs(args);
    }
}

export class ClangIntelCompiler extends ClangCompiler {
    static override get key() {
        return 'clang-intel';
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);

        if (!this.offloadBundlerPath) {
            // clang-offload-bundler is in a different folder in versions >= 2024.0.0
            const offloadBundlerPath = path.join(path.dirname(this.compiler.exe), '../bin-llvm/clang-offload-bundler');
            if (fs.existsSync(offloadBundlerPath)) {
                this.offloadBundlerPath = path.resolve(offloadBundlerPath);
            } else {
                const offloadBundlerPath = path.join(path.dirname(this.compiler.exe), 'compiler/clang-offload-bundler');
                if (fs.existsSync(offloadBundlerPath)) {
                    this.offloadBundlerPath = path.resolve(offloadBundlerPath);
                }
            }
        }
    }

    override getDefaultExecOptions(): ExecutionOptionsWithEnv {
        const opts = super.getDefaultExecOptions();
        opts.env.PATH = process.env.PATH + path.delimiter + path.dirname(this.compiler.exe);

        return opts;
    }

    override runExecutable(executable: string, executeParameters: ExecutableExecutionOptions, homeDir: string) {
        const base = path.dirname(this.compiler.exe);
        const ocl_pre2024 = path.resolve(`${base}/../lib/x64/libintelocl.so`);
        const ocl_2024 = path.resolve(`${base}/../lib/libintelocl.so`);
        executeParameters.env = {
            OCL_ICD_FILENAMES: `${ocl_2024}:${ocl_pre2024}`,
            ...executeParameters.env,
        };
        return super.runExecutable(executable, executeParameters, homeDir);
    }
}

export class ClangHexagonCompiler extends ClangCompiler {
    static override get key() {
        return 'clang-hexagon';
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);

        this.asm = new HexagonAsmParser();
    }
}

export class ClangDxcCompiler extends ClangCompiler {
    static override get key() {
        return 'clang-dxc';
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);

        this.compiler.supportsIntel = false;
        this.compiler.irArg = ['-Xclang', '-emit-llvm'];
        // dxc mode doesn't have -fsave-optimization-record or -fstack-usage
        this.compiler.supportsOptOutput = false;
        this.compiler.supportsStackUsageOutput = false;
    }

    override optionsForFilter(
        filters: ParseFiltersAndOutputOptions,
        outputFilename: string,
        userOptions?: string[],
    ): string[] {
        return ['--driver-mode=dxc', '-Zi', '-Qembed_debug', '-Fc', this.filename(outputFilename)];
    }
}

export class Z80ClangCompiler extends ClangCompiler {
    static override get key() {
        return 'z80-clang';
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);

        this.compiler.supportsIntel = false;
        this.compiler.irArg = ['-Xclang', '-emit-llvm'];
    }
}

export class TIClangCompiler extends ClangCompiler {
    static override get key() {
        return 'ticlang';
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);

        this.compiler.supportsIntel = false;
    }

    override couldSupportASTDump(_version: string) {
        return true;
    }
}
