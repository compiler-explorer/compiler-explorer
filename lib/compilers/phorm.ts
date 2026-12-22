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

import fs from 'node:fs/promises';
import path from 'node:path';

import type {CompilationResult, ExecutionOptionsWithEnv} from '../../types/compilation/compilation.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {BaseCompiler} from '../base-compiler.js';

export class PhormCompiler extends BaseCompiler {
    static get key() {
        return 'phorm';
    }

    override checkOptions(options: string[]) {
        if (options.length > 1 || options.some(option => !/^-O[012]$/.test(option))) {
            return 'Phorm accepts one optimisation level: -O0, -O1 or -O2';
        }
        return super.checkOptions(options);
    }

    override optionsForFilter(): string[] {
        // Without dump-code Phorm defaults to running the program.
        // The installed library is read-only. Cache imported modules in the
        // request directory and keep each compilation to one pool participant.
        return ['--flag', 'dump-code=asm', '--flag', 'module-cache-dir=.phorm-cache', '--flag', 'parallel-threads=1'];
    }

    override getOutputFilename(dirPath: string, outputFilebase: string) {
        return path.join(dirPath, outputFilebase + '.s');
    }

    override async processAsm(result: {asm: string}, filters: ParseFiltersAndOutputOptions, options: string[]) {
        // Phorm prints a listing without global directives. Removing apparently
        // unused labels would hide every exported function in the default view.
        return super.processAsm(result, {...filters, labels: false}, options);
    }

    override async runCompiler(
        compiler: string,
        options: string[],
        inputFilename: string,
        execOptions: ExecutionOptionsWithEnv,
        filters?: ParseFiltersAndOutputOptions,
    ): Promise<CompilationResult> {
        const dir = path.dirname(inputFilename);
        execOptions ??= this.getDefaultExecOptions();
        execOptions.customCwd ??= dir;
        execOptions.maxOutput = this.maxOutputSize();
        const result = await this.exec(compiler, options, execOptions);
        if (result.truncated) {
            result.code = 1;
            result.stderr = 'Phorm assembly exceeded the output limit';
            result.stdout = '';
        } else if (result.code === 0) {
            // Keep the function names visible even when comment filtering is enabled.
            const asm = result.stdout.replace(/^; ===== (.+?) =====\r?$/gm, '$1:');
            await fs.writeFile(this.getOutputFilename(dir, this.outputFilebase), asm);
            result.stdout = '';
        }
        return {
            ...this.transformToCompilationResult(result, inputFilename),
            languageId: this.getCompilerResultLanguageId(filters),
            instructionSet: this.getInstructionSetFromCompilerArgs(options),
        };
    }
}
