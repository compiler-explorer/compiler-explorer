// Copyright (c) 2026, Compiler Explorer Authors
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

import {existsSync} from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';

import type {
    BypassCache,
    CacheKey,
    CompilationInfo,
    CompilationResult,
    ExecutionOptionsWithEnv,
    LibsAndOptions,
} from '../../types/compilation/compilation.interfaces.js';
import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import type {
    ExecutableExecutionOptions,
    ExecutableRunner,
    UnprocessedExecResult,
} from '../../types/execution/execution.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {unwrap} from '../assert.js';
import {UNREADABLE_HANDOFF} from '../base-compiler.js';
import {CompilationEnvironment} from '../compilation-env.js';
import * as utils from '../utils.js';
import {ClangCompiler} from './clang.js';

// What both the compilation and the run of a program take: the features need to be the same, and the sandbox limits the
// threads, where wasmtime would start one for each of the machine's cores.
const WASMTIME_OPTIONS = ['-W', 'exceptions=y', '-C', 'parallel-compilation=n'];

// What a program's module is called, after the name of the native code made from it.
const MODULE_SUFFIX = '.wasm';

async function isWasmModule(filename: string): Promise<boolean> {
    // A project can leave a named pipe there, and opening that would wait for something to write to it.
    if (!(await utils.fileExists(filename))) return false;
    try {
        const file = await fs.open(filename);
        try {
            const {buffer} = await file.read(Buffer.alloc(4), 0, 4, 0);
            return buffer.toString('latin1') === '\0asm';
        } finally {
            await file.close();
        }
    } catch {
        return false;
    }
}

// What code that could throw calls. The SDK has these only from version 33, and only with options that turn exceptions on,
// and without them even a std::vector wouldn't link. Left undefined, they stop the program if it does throw.
const EXCEPTION_FUNCTIONS = [
    '__cxa_allocate_exception',
    '__cxa_begin_catch',
    '__cxa_end_catch',
    '__cxa_free_exception',
    '__cxa_rethrow',
    '__cxa_throw',
];
// The file that names them for the linker.
const UNDEFINED_LIST = 'output.undefined';

/**
 * A WASI SDK clang. Besides clang's own hand-offs, its WebAssembly goes on to wasmtime as WAT: it links the code into
 * a module (the SDK has wasm-ld), with anything it doesn't define left as an import, and wasm-tools prints it.
 *
 * Its programs run under wasmtime. Building one links a module and has wasmtime compile it to native code, so that
 * running it is only running it.
 */
export class WasiClangCompiler extends ClangCompiler {
    static override get key() {
        return 'wasi-clang';
    }

    private readonly wasmTools: string | undefined;
    private readonly wasmtime: string | undefined;
    private readonly wasmtimeCpu: string;

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);
        this.wasmTools = this.compilerProps<string>('wasmTools');
        this.wasmtime = this.compilerProps<string>('wasmtime');
        // It would hide main before postProcessObjdumpOutput could rename it.
        this.externalparser = null;
        // Not the features of the CPU that compiles it, as the program may run on, or be cached for, another.
        this.wasmtimeCpu = this.compilerProps<string>('wasmtimeCpu', 'haswell');
    }

    override getHandoffLanguage(options: string[]) {
        if (!this.wasmTools || options.includes('-E') || options.includes('-emit-llvm')) {
            return super.getHandoffLanguage(options);
        }
        return 'wasm';
    }

    protected override getHandoffLineSources(text: string, lang: string) {
        return lang === 'wasm' ? undefined : super.getHandoffLineSources(text, lang);
    }

    protected override async getHandoffOutputs(
        result: CompilationResult,
        outputFilename: string,
        filters: ParseFiltersAndOutputOptions,
    ) {
        const options = unwrap(result.compilationOptions);
        if (filters.binary || filters.binaryObject || this.getHandoffLanguage(options) !== 'wasm') {
            return super.getHandoffOutputs(result, outputFilename, filters);
        }
        // Apart from the user's files, which could have any name.
        const dirPath = path.join(path.dirname(outputFilename), 'handoff');
        try {
            await fs.mkdir(dirPath, {recursive: true});
        } catch {
            return {error: `a file named ${path.basename(dirPath)} is in the way of the module`};
        }
        const module = path.join(dirPath, 'handoff.wasm');
        const main = path.join(dirPath, 'handoff.wat');
        const output = this.filename(outputFilename);
        const execOptions = this.getDefaultExecOptions();
        execOptions.customCwd = path.dirname(outputFilename);
        const linked = await this.exec(
            this.compiler.exe,
            [
                ...options
                    .filter(option => option !== '-S' && option !== '-c')
                    .map(option => (option === output ? this.filename(module) : option)),
                '-nostdlib',
                '-Wl,--no-entry',
                '-Wl,--export-all',
                '-Wl,--allow-undefined',
                '-Wl,--strip-debug',
            ],
            execOptions,
        );
        // Another try may well work, so a timeout isn't cached.
        if (linked.timedOut) return {error: UNREADABLE_HANDOFF};
        if (linked.code !== 0) {
            return {
                error: `clang couldn't link a module: ${this.maskTempDir(linked.stderr, unwrap(result.dirPath), '')}`,
            };
        }
        const printed = await this.exec(
            unwrap(this.wasmTools),
            ['print', this.filename(module), '-o', this.filename(main)],
            execOptions,
        );
        if (printed.timedOut) return {error: UNREADABLE_HANDOFF};
        if (printed.code !== 0) return {error: "wasm-tools couldn't print the module"};
        return {main, extraUnits: []};
    }

    // What clang calls a main without parameters, which would be hidden as one of the implementation's functions.
    override postProcessObjdumpOutput(output: string) {
        return output.replaceAll('<__original_main>', '<main>');
    }

    // LLVM's objdump refuses to disassemble WebAssembly when it is asked for Intel's syntax.
    override objdump(
        outputFilename: string,
        result: any,
        maxSize: number,
        _intelAsm: boolean,
        demangle: boolean,
        staticReloc: boolean | undefined,
        dynamicReloc: boolean,
        filters: ParseFiltersAndOutputOptions,
    ) {
        return super.objdump(outputFilename, result, maxSize, false, demangle, staticReloc, dynamicReloc, filters);
    }

    // wasmtime runs only what the same version of it compiled, and its path has the version. The key of a compilation has
    // to be the one that ce-router makes, so only programs and their results are kept apart by this.
    private withWasmtime<K extends CacheKey>(key: K): K {
        return {...key, backendOptions: {...key.backendOptions, wasmtime: [this.runner, this.wasmtimeCpu]}};
    }

    override handleExecution(key: CacheKey, executeParameters: ExecutableExecutionOptions, bypassCache: BypassCache) {
        return super.handleExecution(this.withWasmtime(key), executeParameters, bypassCache);
    }

    protected override getExecutablePackageHash(key: CacheKey): string {
        return super.getExecutablePackageHash(this.withWasmtime(key));
    }

    private linkOptions(dirPath: string): string[] {
        if (!this.wasmtime) return [];
        const list = path.join(dirPath, UNDEFINED_LIST);
        return [`-Wl,--allow-undefined-file=${this.filename(list)}`];
    }

    override async setupBuildEnvironment(key: CacheKey, dirPath: string, binary: boolean) {
        if (binary && this.wasmtime)
            await fs.writeFile(path.join(dirPath, UNDEFINED_LIST), EXCEPTION_FUNCTIONS.join('\n'));
        return super.setupBuildEnvironment(key, dirPath, binary);
    }

    override createCmakeExecParams(
        execParams: ExecutionOptionsWithEnv,
        dirPath: string,
        libsAndOptions: LibsAndOptions,
        toolchainPath: string | undefined,
    ) {
        const params = super.createCmakeExecParams(execParams, dirPath, libsAndOptions, toolchainPath);
        params.env.LDFLAGS = [params.env.LDFLAGS, ...this.linkOptions(dirPath)].filter(Boolean).join(' ');
        return params;
    }

    override async runCompiler(
        compiler: string,
        options: string[],
        inputFilename: string,
        execOptions: ExecutionOptionsWithEnv,
        filters?: ParseFiltersAndOutputOptions,
    ) {
        const linked = filters?.binary ? [...options, ...this.linkOptions(path.dirname(inputFilename))] : options;
        return super.runCompiler(compiler, linked, inputFilename, execOptions, filters);
    }

    override async buildExecutable(
        compiler: string,
        options: string[],
        inputFilename: string,
        execOptions: ExecutionOptionsWithEnv,
    ) {
        const linked = await super.buildExecutable(compiler, options, inputFilename, execOptions);
        const output = path.resolve(path.dirname(inputFilename), options[options.indexOf('-o') + 1]);
        // The user's own options can have it written somewhere else, and then there is nothing to run.
        if (!this.wasmtime || linked.code !== 0 || !(await isWasmModule(output))) return linked;
        // What is left of the time for the whole build, where 0 is no limit.
        const limitMs = execOptions.timeoutMs ?? this.getDefaultExecOptions().timeoutMs;
        const timeoutMs = limitMs ? Math.max(1, limitMs - (linked.execTime ?? 0)) : limitMs;
        const compiled = await this.compileModule(output, timeoutMs);
        return {
            ...linked,
            code: compiled.code,
            stderr: compiled.code === 0 ? linked.stderr : [...linked.stderr, {text: compiled.stderr}],
            execTime: (linked.execTime ?? 0) + compiled.execTime,
            timedOut: linked.timedOut || compiled.timedOut,
            okToCache: linked.okToCache !== false && compiled.okToCache,
        };
    }

    /** Has wasmtime compile a module to native code, which takes its place. The module stays beside it. */
    private async compileModule(filename: string, timeoutMs?: number): Promise<UnprocessedExecResult> {
        const module = `${filename}${MODULE_SUFFIX}`;
        await fs.rename(filename, module);
        const compiled = await this.exec(
            unwrap(this.wasmtime),
            [
                'compile',
                ...['-C', 'cache=n', '--target', 'x86_64-unknown-linux-gnu', '-C', `cranelift-${this.wasmtimeCpu}`],
                ...WASMTIME_OPTIONS,
                this.filename(module),
                '-o',
                this.filename(filename),
            ],
            {
                ...this.getDefaultExecOptions(),
                customCwd: path.dirname(filename),
                ...(timeoutMs !== undefined && {timeoutMs}),
            },
        );
        return compiled;
    }

    // wasmtime would also compile a project's module as it runs it, but that would count as the program's time.
    override async prepareArtifactExecution(artifactFilename: string) {
        if (!this.wasmtime || !(await isWasmModule(artifactFilename))) return;
        const compiled = await this.compileModule(artifactFilename);
        // Running it then says what is wrong with it, and it isn't stored.
        if (compiled.code !== 0) await fs.rename(`${artifactFilename}${MODULE_SUFFIX}`, artifactFilename);
    }

    private get runner(): ExecutableRunner | undefined {
        if (!this.wasmtime) return undefined;
        return {
            exe: this.wasmtime,
            args: ['run', ...WASMTIME_OPTIONS, '-W', 'unknown-imports-trap=y', '--allow-precompiled'],
            // It would otherwise start a thread for each of the machine's cores.
            env: {TOKIO_WORKER_THREADS: '1'},
        };
    }

    // The tools that look into a binary are for the module.
    override getCompilationInfo(key: CacheKey, result: CompilationResult, customBuildPath?: string): CompilationInfo {
        const info = super.getCompilationInfo(key, result, customBuildPath);
        const module = `${info.executableFilename}${MODULE_SUFFIX}`;
        return existsSync(module) ? {...info, executableFilename: module} : info;
    }

    // For a program that runs on another host.
    override async storePackageWithExecutable(
        executablePackageHash: string,
        dirPath: string,
        result: CompilationResult,
    ) {
        // A project's module that wasmtime ran out of time for, say, is compiled as it runs, which its times then include.
        if (this.wasmtime && result.executableFilename && (await isWasmModule(result.executableFilename))) return false;
        return super.storePackageWithExecutable(executablePackageHash, dirPath, {
            ...result,
            runner: this.runner,
        } as any);
    }

    // Another try may make the package, so the result isn't kept without one.
    override async cacheProjectBuild(key: CacheKey, fullResult: CompilationResult) {
        if (fullResult.packageStoreFailed) return false;
        return super.cacheProjectBuild(key, fullResult);
    }

    override runExecutable(executable: string, executeParameters: ExecutableExecutionOptions, homeDir: string) {
        return super.runExecutable(executable, {...executeParameters, runner: this.runner}, homeDir);
    }
}
