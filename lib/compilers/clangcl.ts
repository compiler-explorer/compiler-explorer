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

import path from 'node:path';

import {splitArguments} from '../../shared/common-utils.js';
import {LLVMIrBackendOptions} from '../../types/compilation/ir.interfaces.js';
import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {AstResultLine} from '../../types/resultline/resultline.interfaces.js';
import {unwrap} from '../assert.js';
import {CompilationEnvironment} from '../compilation-env.js';
import type {ParsedRequest} from '../handlers/compile.js';
import {ClangCLParser} from './argument-parsers.js';
import {Win32Compiler} from './win32.js';

export class ClangCLCompiler extends Win32Compiler {
    static override get key() {
        return 'clang-cl';
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);

        this.compiler.supportsIrView = true;
        this.compiler.irArg = ['-Xclang', '-emit-llvm', '-c'];
        this.compiler.minIrArgs = ['-emit-llvm'];
        this.compiler.supportsIntel = false;
        this.compiler.includeFlag = '/clang:-isystem';
    }

    protected override getArgumentParserClass() {
        return ClangCLParser;
    }

    override async generateIR(
        inputFilename: string,
        options: string[],
        irOptions: LLVMIrBackendOptions,
        produceCfg: boolean,
        filters: ParseFiltersAndOutputOptions,
    ) {
        // These options make Clang produce an IR
        const newOptions = this.optionsForIntermediate(options).concat(unwrap(this.compiler.irArg));

        const execOptions = this.getDefaultExecOptions();
        // A higher max output is needed for when the user includes headers
        execOptions.maxOutput = 1024 * 1024 * 1024;

        const output = await this.runCompiler(this.compiler.exe, newOptions, this.filename(inputFilename), execOptions);
        const result = {code: output.code, compilationOptions: newOptions, okToCache: output.okToCache};
        if (output.code !== 0) {
            return {
                asm: [{text: 'Failed to run compiler to get IR code'}],
                ...result,
            };
        }
        const ir = await this.processIrOutput(output, irOptions, filters);
        return {
            asm: ir.asm,
            ...result,
        };
    }

    override generateAST(inputFilename: string, options: string[]): Promise<AstResultLine[]> {
        return super.generateAST(inputFilename, this.optionsForIntermediate(options));
    }

    override getIrOutputFilename(inputFilename: string): string {
        return this.filename(path.dirname(inputFilename) + '/output.s.obj');
    }

    override getExtraCMakeArgs(key: ParsedRequest): string[] {
        const toolsDir = path.dirname(this.compiler.exe).replace(/\\/g, '/');
        const options = splitArguments(this.compiler.options);
        // CMake links with lld-link itself, which needs to be told where the libraries are just as clang-cl was
        const linkerFlags = ['/vctoolsdir', '/winsdkdir']
            .map(flag => [flag, options[options.indexOf(flag) + 1]])
            .filter(([flag]) => options.includes(flag))
            .map(([flag, dir]) => `${flag}:${dir}`);

        return [
            ...this.getMsvcStyleCMakeArgs(linkerFlags),
            // Without these CMake would look for MSVC's tools, or MinGW's
            `-DCMAKE_C_COMPILER=${this.compiler.exe.replace(/\\/g, '/')}`,
            `-DCMAKE_CXX_COMPILER=${this.compiler.exe.replace(/\\/g, '/')}`,
            `-DCMAKE_LINKER=${toolsDir}/lld-link.exe`,
            `-DCMAKE_RC_COMPILER=${toolsDir}/llvm-rc.exe`,
            `-DCMAKE_MT=${toolsDir}/llvm-mt.exe`,
        ];
    }

    override optionsForFilter(filters: ParseFiltersAndOutputOptions, outputFilename: string) {
        const options = super.optionsForFilter(filters, outputFilename);

        // Force the debugging info flag or we can't source locations.
        return ['/Z7'].concat(options);
    }

    protected optionsForIntermediate(options: string[]) {
        options = options.filter(option => option !== '/FA' && !option.startsWith('/Fa'));
        const linkIdx = options.findIndex(option => option === '/link' || option === '-link');
        if (linkIdx !== -1) {
            return options.slice(0, linkIdx);
        }
        return options;
    }
}
