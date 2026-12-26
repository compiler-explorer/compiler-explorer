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

import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {BaseCompiler} from '../base-compiler.js';
import * as utils from '../utils.js';
import {WasmtimeParser} from './argument-parsers.js';

export class WasmtimeCompiler extends BaseCompiler {
    static get key() {
        return 'wasmtime';
    }

    override optionsForFilter(filters: ParseFiltersAndOutputOptions, outputFilename: string, userOptions?: string[]) {
        filters.binary = true;
        return ['-o', this.filename(outputFilename)];
    }

    override orderArguments(
        options: string[],
        inputFilename: string,
        libIncludes: string[],
        libOptions: string[],
        libPaths: string[],
        libLinks: string[],
        userOptions: string[],
        staticLibLinks: string[],
    ): string[] {
        return ['compile', inputFilename]
            .concat(options)
            .concat(libIncludes, libOptions, libPaths, libLinks, userOptions, staticLibLinks);
    }

    override getOutputFilename(dirPath: string, outputFilebase: string): string {
        return path.join(dirPath, `${outputFilebase}.cwasm`);
    }

    override getArgumentParserClass() {
        return WasmtimeParser;
    }

    override getSharedLibraryPathsAsArguments() {
        // Wasmtime does not have an equivalent to -Wl,-rpath in its driver, return
        // an empty list.
        return [];
    }

    // Functions are aligned with zeros, which llvm-objdump only skips in long runs. It decodes the rest as instructions,
    // the last of which can run into the next function. Only x86-64 is cleaned up: zeros are a trap on RISC-V and s390x.
    override postProcessObjdumpOutput(output: string) {
        if (!/file format elf64-x86-64$/m.test(output)) return output;

        const lines: string[] = [];
        let nextFunction: number | null = null;
        for (const line of utils.splitLines(output).reverse()) {
            const label = line.match(/^([\da-f]+) <.+>:$/);
            if (label) nextFunction = Number.parseInt(label[1], 16);

            const instruction = line.match(/^\s*([\da-f]+):\s*((?:[\da-f]{2} ?)+)/);
            if (instruction && nextFunction !== null) {
                const opcodes = instruction[2].replaceAll(' ', '');
                const end = Number.parseInt(instruction[1], 16) + opcodes.length / 2;
                if (/^0+$/.test(opcodes) || (opcodes.startsWith('00') && end > nextFunction)) continue;
                nextFunction = null;
            }
            lines.push(line);
        }
        return lines.reverse().join('\n');
    }
}
