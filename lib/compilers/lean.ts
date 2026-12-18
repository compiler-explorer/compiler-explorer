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
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

import path from 'node:path';

import {CompilationResult, ExecutionOptionsWithEnv} from '../../types/compilation/compilation.interfaces.js';
import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {BaseCompiler} from '../base-compiler.js';
import {CompilationEnvironment} from '../compilation-env.js';

export class LeanCompiler extends BaseCompiler {
    // Lean frontend options that are forwarded to `lean` instead of `leanc`; everything else is a C compiler flag.
    // This is a subset of the options in Lean's src/util/shell.cpp. Short options that clang also uses (-c, -o, -l, -s,
    // -p, -E, -M, -MD, ...) are deliberately not listed. The options that choose an output or change what lean does
    // (--c, --bc, --o, --i, --run, --stdin, --server, --worker, --print-*, --help, --version) are not listed either:
    // Compiler Explorer passes its own --c= to read the generated C, and the others make no sense for a compile step.
    private readonly leanFlags = new Set([
        '--profile',
        '--stats',
        '--quiet',
        '-q',
        '--json',
        '--exitOnPanic',
        '--deps',
        '--src-deps',
        '--deps-json',
        '--features',
    ]);
    // Options whose value is either joined with `=` or is the next argument. -D and -j are special: their value may
    // also be joined directly to the option, see isJoinedLeanFlag.
    private readonly leanFlagsWithValue = new Set([
        '-D',
        '-j',
        '--memory',
        '--threads',
        '--tstack',
        '--trust',
        '--root',
        '--plugin',
        '--load-dynlib',
        '--setup',
        '--error',
        '--incr-save',
        '--incr-load',
        '--incr-header-save',
        '--debug',
    ]);

    static get key() {
        return 'lean';
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);
        this.compiler.supportsLeanCView = true;
    }

    override isCfgCompiler() {
        return true;
    }

    override optionsForFilter(filters: ParseFiltersAndOutputOptions, outputFilename: string) {
        return [`--c=${this.getLeanCOutputFilename(outputFilename)}`];
    }

    override getSharedLibraryPathsAsArguments() {
        return [];
    }

    // The C that leanc compiles, also shown as the "Lean C" view.
    protected override async getHandoffOutputs(result: CompilationResult, outputFilename: string) {
        return {main: this.getLeanCOutputFilename(outputFilename), extraUnits: []};
    }

    private async getLeanPrefix(compiler: string, execOptions: ExecutionOptionsWithEnv): Promise<string | null> {
        const prefixResult = await this.exec(compiler, ['--print-prefix'], execOptions);
        const prefix = prefixResult.stdout.trim();
        if (prefixResult.code === 0 && prefix) {
            return prefix;
        }

        return null;
    }

    private async getLeancPath(compiler: string, execOptions: ExecutionOptionsWithEnv): Promise<string> {
        const prefix = await this.getLeanPrefix(compiler, execOptions);
        if (prefix) return path.join(prefix, 'bin', 'leanc');

        return path.join(path.dirname(compiler), 'leanc');
    }

    private async doLeanBuildstep(
        command: string,
        args: string[],
        execOptions: ExecutionOptionsWithEnv,
        inputFilename: string,
    ) {
        const result = await this.exec(command, args, execOptions);
        const processedResult = this.processExecutionResult(result, result.filenameTransform(inputFilename));

        for (const output of [processedResult.stdout, processedResult.stderr]) {
            for (const line of output) {
                if (line.tag?.column !== undefined) {
                    // Lean reports zero-based columns, Monaco diagnostics use one-based columns
                    line.tag.column++;
                }
            }
        }

        return processedResult;
    }

    private isJoinedLeanFlag(option: string): boolean {
        if (option.length > 2 && (option.startsWith('-D') || option.startsWith('-j'))) return true;
        if (option === '--timeout' || option.startsWith('--timeout=')) return true;
        const [name, ...rest] = option.split('=');
        return rest.length > 0 && this.leanFlagsWithValue.has(name);
    }

    private partitionOptionsForSteps(
        options: string[],
        inputFilename: string,
    ): {
        leanOptions: string[];
        leancOptions: string[];
    } {
        const leanOptions: string[] = [];
        const leancOptions: string[] = [];

        for (let i = 0; i < options.length; i++) {
            const option = options[i];

            if (option.startsWith('--c=')) {
                leanOptions.push(option);
            } else if (option === inputFilename) {
                leanOptions.push(option);
            } else if (this.leanFlags.has(option) || this.isJoinedLeanFlag(option)) {
                leanOptions.push(option);
            } else if (this.leanFlagsWithValue.has(option)) {
                leanOptions.push(option);
                if (i + 1 < options.length) leanOptions.push(options[++i]);
            } else {
                leancOptions.push(option);
            }
        }

        return {leanOptions, leancOptions};
    }

    override async runCompiler(
        compiler: string,
        options: string[],
        inputFilename: string,
        execOptions: ExecutionOptionsWithEnv,
    ): Promise<CompilationResult> {
        if (!execOptions) {
            execOptions = this.getDefaultExecOptions();
        }

        const tmpDir = path.dirname(inputFilename);
        if (!execOptions.customCwd) {
            execOptions.customCwd = tmpDir;
        }

        const outputFilename = this.getOutputFilename(tmpDir, this.outputFilebase);

        const cOutputOption = options.find(option => option.startsWith('--c='));
        const cOutputFilename = cOutputOption?.substring('--c='.length) || this.getLeanCOutputFilename(outputFilename);

        const {leanOptions, leancOptions} = this.partitionOptionsForSteps(options, inputFilename);

        const leanResult = await this.doLeanBuildstep(compiler, leanOptions, execOptions, inputFilename);

        if (leanResult.code !== 0) {
            return {
                ...leanResult,
                inputFilename,
                languageId: 'asm',
            };
        }

        const leanc = await this.getLeancPath(compiler, execOptions);
        const leancResult = await this.doBuildstep(
            leanc,
            [...leancOptions, '-S', cOutputFilename, '-o', outputFilename],
            execOptions,
        );

        return {
            ...leancResult,
            okToCache: leanResult.okToCache && leancResult.okToCache,
            stdout: leanResult.stdout.concat(leancResult.stdout),
            stderr: leanResult.stderr.concat(leancResult.stderr),
            inputFilename,
            languageId: 'asm',
        };
    }
}
