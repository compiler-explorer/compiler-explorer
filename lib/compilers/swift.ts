// Copyright (c) 2017, Compiler Explorer Authors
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

import type {LLVMIrBackendOptions} from '../../types/compilation/ir.interfaces.js';
import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import type {AstResultLine, ResultLine} from '../../types/resultline/resultline.interfaces.js';
import {BaseCompiler, removeOption} from '../base-compiler.js';
import {CompilationEnvironment} from '../compilation-env.js';
import * as utils from '../utils.js';
import {SwiftParser} from './argument-parsers.js';

// A node of the user's own file, as in `range=[<source>:2:1 - line:4:1]`
const sourceRangeRegex = /range=\[<source>:(\d+):(\d+) - line:(\d+):(\d+)\]/;

// Links each line of a `-dump-ast` dump to the span of source its node covers, so the AST pane can highlight it.
export function addSwiftAstSourceRanges(lines: ResultLine[]): AstResultLine[] {
    return lines.map(({text}) => {
        const match = sourceRangeRegex.exec(text);
        if (!match) return {text};
        const [fromLine, fromCol, toLine, toCol] = match.slice(1).map(Number);
        return {text, source: {from: {line: fromLine, col: fromCol}, to: {line: toLine, col: toCol}}};
    });
}

export class SwiftCompiler extends BaseCompiler {
    static get key() {
        return 'swift';
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);
        this.compiler.supportsIrView = true;
        this.compiler.irArg = ['-emit-ir'];
        this.compiler.minIrArgs = ['-emit-ir'];
        this.compiler.optPipeline = {
            arg: ['-Xllvm', '-print-after-all', '-Xllvm', '-print-before-all'],
            moduleScopeArg: ['-Xllvm', '-print-module-scope'],
            noDiscardValueNamesArg: [],
        };
    }

    override getSharedLibraryPathsAsArguments() {
        return [];
    }

    override getArgumentParserClass() {
        return SwiftParser;
    }

    override couldSupportASTDump() {
        return true;
    }

    override async generateAST(inputFilename: string, options: string[]): Promise<AstResultLine[]> {
        // Without -o, swiftc prints the AST to stdout (from Swift 5.0) or stderr (before that). The main compile's
        // mode flag, such as -S or a user's -emit-sil, gives way to -dump-ast, as the last mode flag wins.
        const newOptions = [...options];
        removeOption(newOptions, '-o');
        newOptions.push('-dump-ast');
        const result = await this.runCompiler(
            this.compiler.exe,
            newOptions,
            this.filename(inputFilename),
            this.getDefaultExecOptions(),
        );
        return addSwiftAstSourceRanges([...result.stdout, ...result.stderr]);
    }

    override getIrOutputFilename(inputFilename: string): string {
        // swiftc names the module after the output file, so the IR's has to differ only in its extension.
        const outputFilename = this.getOutputFilename(path.dirname(inputFilename), this.outputFilebase);
        return utils.changeExtension(outputFilename, '.ll');
    }

    override async generateIR(
        inputFilename: string,
        options: string[],
        irOptions: LLVMIrBackendOptions,
        produceCfg: boolean,
        filters: ParseFiltersAndOutputOptions,
    ) {
        // swiftc writes the IR to the -o path. The main compilation runs at the same time, so the IR needs a file of
        // its own.
        const newOptions = [...options];
        removeOption(newOptions, '-o');
        newOptions.push('-o', this.getIrOutputFilename(inputFilename));
        return super.generateIR(inputFilename, newOptions, irOptions, produceCfg, filters);
    }
}
