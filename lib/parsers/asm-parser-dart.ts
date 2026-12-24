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

import {AsmResultSource, ParsedAsmResult, ParsedAsmResultLine} from '../../types/asmresult/asmresult.interfaces.js';
import {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {assert} from '../assert.js';
import * as utils from '../utils.js';
import {AsmParser, truncatedLine} from './asm-parser.js';

export class DartAsmParser extends AsmParser {
    constructor() {
        super();

        // Program files are `file:///app/example.dart:3`, inlined SDK and package code `dart:core/uri.dart:619`
        this.lineRe = /^(?:file:(?:\/\/)?)?(?<file>(?:(?:dart|package):|\/)[^:]+):(?<line>\d+).*/;
    }

    // A program can hold several functions with the same name, so links go by the address the target function starts at.
    protected override parseOpcodeLine(
        line: string,
        groups: Record<string, string>,
        source: AsmResultSource | undefined | null,
        filters: ParseFiltersAndOutputOptions,
    ): ParsedAsmResultLine {
        const result = super.parseOpcodeLine(line, groups, source, filters);
        const dest = line.match(this.destRe);
        if (dest) {
            const [, address, , offset = '0'] = dest;
            const start = Number.parseInt(address, 16) - Number.parseInt(offset, 16);
            for (const label of result.labels ?? []) label.target = start.toString(16);
        }
        return result;
    }

    override processBinaryAsm(asmResult: string, filters: ParseFiltersAndOutputOptions): ParsedAsmResult {
        const startTime = process.hrtime.bigint();
        const asm: ParsedAsmResultLine[] = [];
        const labelDefinitions: Record<string, number> = {};
        const dontMaskFilenames = filters.dontMaskFilenames;

        let asmLines = asmResult.split('\n');
        const startingLineCount = asmLines.length;
        let source: AsmResultSource | null = null;
        let func: string | null = null;
        let functionAddress = '';
        let functionStart: number | null = null;
        let isLibraryFunction = filters.libraryCode;

        // Only a function that stays in the output gets a label definition, so that calls to the others aren't links.
        function finishFunction() {
            if (functionStart === null) return;
            if (isLibraryFunction) asm.splice(functionStart);
            else labelDefinitions[functionAddress] = functionStart + 1;
        }

        // Handle "error" documents.
        if (asmLines.length === 1 && asmLines[0][0] === '<') {
            return {
                asm: [{text: asmLines[0], source: null}],
            };
        }

        if (filters.preProcessBinaryAsmLines !== undefined) {
            asmLines = filters.preProcessBinaryAsmLines(asmLines);
        }

        for (const line of asmLines) {
            if (asm.length >= this.maxAsmLines && !isLibraryFunction) {
                // The function may have run past the limit while it still looked like library code
                asm.splice(this.maxAsmLines, asm.length, truncatedLine());
                continue;
            }
            let match = line.match(this.lineRe);
            if (match) {
                assert(match.groups);
                const file = match.groups.file;
                const mainsource = this.stdInLooking.test(file);
                source = {
                    file: dontMaskFilenames || !mainsource ? utils.maskRootdir(file) : null,
                    line: Number.parseInt(match.groups.line, 10),
                    mainsource,
                };
                if (mainsource || utils.isProgramFile(file)) isLibraryFunction = false;
                continue;
            }

            match = line.match(this.labelRe);
            if (match) {
                finishFunction();
                isLibraryFunction = filters.libraryCode;
                source = null;
                func = match[2];
                functionAddress = Number.parseInt(match[1], 16).toString(16);
                functionStart = null;
                if (this.isUserFunction(func)) {
                    functionStart = asm.length;
                    asm.push({
                        text: func + ':',
                        source: null,
                        labels: [],
                    });
                }
                continue;
            }

            if (func && line === `${func}():`) continue;

            if (!func || !this.isUserFunction(func)) continue;

            match = line.match(this.asmOpcodeRe);
            if (match) {
                assert(match.groups);
                asm.push(this.parseOpcodeLine(line, match.groups, source, filters));
            }
        }

        finishFunction();

        this.removeLabelsWithoutDefinition(asm, labelDefinitions);

        const endTime = process.hrtime.bigint();

        return {
            asm: asm,
            labelDefinitions: labelDefinitions,
            parsingTime: utils.deltaTimeNanoToMili(startTime, endTime),
            filteredCount: startingLineCount - asm.length,
        };
    }
}
