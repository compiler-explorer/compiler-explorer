// Copyright (c) 2024, Compiler Explorer Authors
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

import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {AsmParser} from '../parsers/asm-parser.js';
import {BaseSPIRVCompiler} from './spirv-base.js';

export class SlangCompiler extends BaseSPIRVCompiler {
    static get key() {
        return 'slang';
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);
        this.asm = new AsmParser(this.compilerProps);
        this.compiler.handoffLanguage ??= 'spirv';
    }

    override getHandoffLanguage(options: string[]) {
        return ['spirv', 'spirv-asm'].includes(this.getTarget(options))
            ? super.getHandoffLanguage(options)
            : {error: 'Only SPIR-V (-target spirv) can be handed on'};
    }

    getTarget(options?: string[]) {
        if (options) {
            const index = options.indexOf('-target');
            if (index !== -1) {
                return options[index + 1];
            }
        }
        return 'spirv'; // no target found, slang default to 'spirv'
    }

    override optionsForFilter(filters: ParseFiltersAndOutputOptions, outputFilename: string, userOptions?: string[]) {
        const dirPath = path.dirname(outputFilename);
        // While slang does have a way to dump spirv assembly, using spirv-dis will make the SPIR-V we display unified
        // with other things that produce SPIR-V. Any other target is text, so goes straight to the output file.
        const slangOutputFilename =
            this.getTarget(userOptions) === 'spirv'
                ? this.getSpirvFilename(dirPath)
                : this.getOutputFilename(dirPath, this.outputFilebase);
        return ['-o', slangOutputFilename, '-gminimal']; // -g provides debug info
    }

    // slangc defaults to SPIR-V as a target, but has many target it can output
    override async processAsm(result, filters: ParseFiltersAndOutputOptions, options: string[]) {
        if (result.asm.startsWith('; SPIR-V')) {
            return this.spirvAsm.processAsm(result.asm, filters);
        }
        // If not SPIR-V, just display as plain text to be safe
        return super.processAsm(result, filters, options);
    }
}
