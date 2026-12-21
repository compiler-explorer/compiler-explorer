// Copyright (c) 2024, Marc Auberer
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

import path from 'node:path';

import Semver from 'semver';
import _ from 'underscore';

import {ExecutionOptionsWithEnv} from '../../types/compilation/compilation.interfaces.js';
import type {LLVMIrBackendOptions} from '../../types/compilation/ir.interfaces.js';
import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import type {ExecutableExecutionOptions} from '../../types/execution/execution.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {BaseCompiler} from '../base-compiler.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {asSafeVer} from '../utils.js';

export class SpiceCompiler extends BaseCompiler {
    static get key() {
        return 'spice';
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);
        this.compiler.supportsIntel = true;
        this.compiler.supportsIrView = true;

        // Before v0.31.0 the linker is looked up only in system directories, where gcc is given gold's path in
        // '-fuse-ld=', which gcc refuses. From v0.31.0 the linker comes from the PATH: the clang of extraPath.
        if (Semver.lt(asSafeVer(this.compiler.semver), '0.31.0', true)) {
            this.compiler.supportsExecute = false;
        }

        // Before v0.24.4 there is no --output-container, so linking can only be avoided with --abort-after-dump.
        // That option was introduced in v0.19.3. Do not use it before that.
        const abortArgs = this.usesAbortAfterDump() ? ['--abort-after-dump'] : [];
        this.compiler.irArg = ['-ir', ...abortArgs];
        this.compiler.minIrArgs = ['-ir', ...abortArgs];

        this.compiler.optPipeline = {
            arg: ['-llvm', '-print-after-all', '-llvm', '-print-before-all'],
            moduleScopeArg: ['-llvm', '-print-module-scope'],
            noDiscardValueNamesArg: [],
        };
    }

    private usesAbortAfterDump(): boolean {
        const version = asSafeVer(this.compiler.semver);
        return Semver.lt(version, '0.24.4', true) && Semver.gte(version, '0.19.3', true);
    }

    override getSharedLibraryPathsAsArguments() {
        return [];
    }

    override optionsForFilter(
        filters: ParseFiltersAndOutputOptions,
        outputFilename: string,
        userOptions: string[],
    ): string[] {
        if (filters.execute) {
            return ['build', '-g', '-o', outputFilename];
        }

        const objectBase = path.join(path.dirname(outputFilename), this.outputFilebase);
        const options = ['build', '-g', '-o', objectBase, '--output-container', 'obj', '--dump-to-files', '-asm'];

        // The -q option to silence the compile progress bar was introduced in v0.28.2. Do not use it before that.
        if (Semver.gte(asSafeVer(this.compiler.semver), '0.28.2', true)) {
            options.push('-q');
        }

        if (filters.intel) {
            options.push('-llvm', '--x86-asm-syntax=intel');
        }

        if (filters.binary || filters.binaryObject) {
            options.push('--dump-object-file');
        }

        return options;
    }

    // Spice names its IR dump after the last optimisation level given. Work it out from each compilation's own
    // options, since one compiler object handles many requests at once.
    static optLevelSuffix(options: string[]): string {
        let suffix = '';
        for (const item of options) {
            if (item.startsWith('-O')) {
                if (item === '-O0') {
                    suffix = '';
                } else if (item === '-Os') {
                    suffix = '-O4';
                } else if (item === '-Oz') {
                    suffix = '-O5';
                } else {
                    suffix = item;
                }
            }
        }
        return suffix;
    }

    override getDefaultExecOptions(): ExecutionOptionsWithEnv {
        const opts = super.getDefaultExecOptions();
        opts.env.SPICE_STD_DIR = process.env.SPICE_STD_DIR || path.join(path.dirname(this.compiler.exe), 'std');
        return opts;
    }

    override runExecutable(executable: string, executeParameters: ExecutableExecutionOptions, homeDir: string) {
        return super.runExecutable(executable, executeParameters, homeDir);
    }

    override getExecutableFilename(dirPath: string, outputFilebase: string): string {
        return path.join(dirPath, outputFilebase);
    }

    override getOutputFilename(dirPath: string, outputFilebase: string, key?: any): string {
        return path.join(dirPath, 'example-assembly-code.s');
    }

    override getIrOutputFilename(
        inputFilename: string,
        filters?: ParseFiltersAndOutputOptions,
        irOptions?: LLVMIrBackendOptions,
        options?: string[],
    ): string {
        const dirPath = path.dirname(inputFilename);
        const suffix = SpiceCompiler.optLevelSuffix(options ?? []);
        return path.join(dirPath, 'example-ir-code' + suffix + '.ll');
    }

    override getObjdumpInputFilename(inputFilename: string): string {
        const dirPath = path.dirname(inputFilename);
        return path.join(dirPath, `${this.outputFilebase}.o`);
    }

    override filterUserOptions(userOptions: string[]): string[] {
        const forbiddenOptions = /^(((--(output|target))|(-o)|install|uninstall|test).*)$/;
        return _.filter(userOptions, (option: string) => !forbiddenOptions.test(option));
    }

    override isCfgCompiler(): boolean {
        return true;
    }
}
