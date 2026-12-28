// Copyright (c) 2026, 2021, 2024 Compiler Explorer Authors, Arm Ltd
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

import type {CompilationResult, ExecutionOptionsWithEnv} from '../../types/compilation/compilation.interfaces.js';
import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {BaseCompiler} from '../base-compiler.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {logger} from '../logger.js';
import {SPIRVAsmParser} from '../parsers/asm-parser-spirv.js';
import * as utils from '../utils.js';

/** A compiler that writes a SPIR-V binary, which is then run through spirv-dis to get the text to show. */
export abstract class BaseSPIRVCompiler extends BaseCompiler {
    protected readonly disassemblerPath: string;
    protected readonly spirvAsm: SPIRVAsmParser;

    constructor(compilerInfo: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(compilerInfo, env);

        this.spirvAsm = new SPIRVAsmParser(this.compilerProps);
        this.asm = this.spirvAsm;
        this.disassemblerPath = this.compilerProps<string>('disassemblerPath');
    }

    protected getSpirvFilename(dirPath: string) {
        return path.join(dirPath, `${this.outputFilebase}.spv`);
    }

    // TODO: Check this to see if it needs key
    override getOutputFilename(dirPath: string, outputFilebase: string) {
        return path.join(dirPath, `${outputFilebase}.spvasm`);
    }

    override optionsForFilter(filters: ParseFiltersAndOutputOptions, outputFilename: string, userOptions?: string[]) {
        return ['-o', this.getSpirvFilename(path.dirname(outputFilename)), '-g']; // -g provides debug info
    }

    override async runCompiler(
        compiler: string,
        options: string[],
        inputFilename: string,
        execOptions: ExecutionOptionsWithEnv,
    ): Promise<CompilationResult> {
        const sourceDir = path.dirname(inputFilename);
        execOptions.customCwd = sourceDir;

        const output = await this.exec(compiler, options, execOptions);
        const result = this.transformToCompilationResult(output, inputFilename);
        if (output.code !== 0 || !(await utils.fileExists(this.getSpirvFilename(sourceDir)))) {
            return result;
        }
        return this.addDisassembly(result, sourceDir, execOptions);
    }

    protected override getHandoffLineSources(text: string) {
        return this.lineSourcesFromParsed(this.spirvAsm.processAsm(text, {}).asm);
    }

    protected async runDisassembler(dirPath: string, execOptions: ExecutionOptionsWithEnv) {
        const spvasmFilename = this.getOutputFilename(dirPath, this.outputFilebase);
        const disassemblerFlags = [this.getSpirvFilename(dirPath), '-o', spvasmFilename, '--comment'];
        const output = await this.exec(this.disassemblerPath, disassemblerFlags, execOptions);
        if (output.code !== 0) {
            logger.error('SPIR-V binary to text failed', output);
        }
        return output;
    }

    protected async addDisassembly(result: CompilationResult, dirPath: string, execOptions: ExecutionOptionsWithEnv) {
        const output = await this.runDisassembler(dirPath, execOptions);
        result.stdout = result.stdout.concat(utils.parseOutput(output.stdout));
        result.stderr = result.stderr.concat(utils.parseOutput(output.stderr));
        result.languageId = 'spirv';
        return result;
    }
}
