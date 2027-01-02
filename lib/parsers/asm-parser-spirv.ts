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

import {AsmResultLabel, ParsedAsmResult, ParsedAsmResultLine} from '../../types/asmresult/asmresult.interfaces.js';
import {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import * as utils from '../utils.js';
import {AsmParser} from './asm-parser.js';

export class SPIRVAsmParser extends AsmParser {
    parseOpString(asmLines: string[]) {
        const opString = /^\s*%(\d+)\s+=\s+OpString\s+"([^"]+)"$/;
        const files: Record<number, string> = {};
        for (const line of asmLines) {
            const match = line.match(opString);
            if (match) {
                const lineNum = Number.parseInt(match[1], 10);
                files[lineNum] = match[2];
            }
        }
        return files;
    }

    private findLabelIndex(line: string, label: string, from: number): number {
        for (const start of [from, 0]) {
            let index = line.indexOf(label, start);
            while (index !== -1) {
                if (!/\w/.test(line.charAt(index + label.length))) return index;
                index = line.indexOf(label, index + 1);
            }
        }
        return -1;
    }

    override getUsedLabelsInLine(line: string): AsmResultLabel[] {
        const labelsInLine: AsmResultLabel[] = [];

        const labelPatterns = [
            /OpFunctionCall\s+%\w+\s+(%\w+)/,
            /OpBranch\s+(%\w+)/,
            /OpBranchConditional\s+%\w+\s+(%\w+)\s+(%\w+)/,
            /OpSelectionMerge\s+(%\w+)/,
            /OpLoopMerge\s+(%\w+)\s+(%\w+)/,
        ];
        let labels: string[] = [];
        for (const pattern of labelPatterns) {
            const labelMatches = line.match(pattern);
            if (labelMatches) {
                labels = labels.concat(labelMatches.slice(1));
            }
        }

        const switchMatches = line.match(/OpSwitch\s+%\w+\s+(%\w+)((?:\s+-?\d+\s+%\w+)*)/);
        if (switchMatches) {
            // default case
            labels.push(switchMatches[1]);
            const cases = switchMatches[2];
            const caseMatches = cases.matchAll(/\d+\s+(%\w+)/g);
            for (const caseMatch of caseMatches) {
                labels.push(caseMatch[1]);
            }
        }

        let searchFrom = 0;
        for (const label of labels) {
            const index = this.findLabelIndex(line, label, searchFrom);
            const startCol = index + 1;
            searchFrom = index + label.length;
            labelsInLine.push({
                name: label,
                range: {
                    startCol: startCol,
                    endCol: startCol + label.length,
                },
            });
        }

        return labelsInLine;
    }

    override processAsm(asmResult: string, filters: ParseFiltersAndOutputOptions): ParsedAsmResult {
        const startTime = process.hrtime.bigint();

        const asm: ParsedAsmResultLine[] = [];
        const labelDefinitions: Record<string, number> = {};

        let asmLines = utils.splitLines(asmResult);
        const startingLineCount = asmLines.length;
        if (filters.preProcessLines !== undefined) {
            asmLines = filters.preProcessLines(asmLines);
        }
        const opStrings = this.parseOpString(asmLines);

        const sourceTag = /^\s*OpLine\s+%(\d+)\s+(\d+)\s+(\d*)$/;
        const endBlock = /OpFunctionEnd/;
        const commentOnly = /^\s*;/; // the whole line is a comment
        const emptyLine = /^\s*$/;
        const opLine = /OpLine/;
        const opNoLine = /OpNoLine/;
        const opExtDbg = /OpExtInst\s+%void\s+%\d+\s+Debug/;
        const opExtDbgLine =
            /^\s*%\w+\s+=\s+OpExtInst\s+%\w+\s+%\w+\s+DebugLine\s+(%\w+)\s+(%\w+)\s+(%\w+)(?:\s+(%\w+)\s+(%\w+))?/;
        const opExtDbgNoLine = /OpExtInst\s+%\w+\s+%\w+\s+DebugNoLine\b/;
        const opModuleProcessed = /OpModuleProcessed/;
        const opString = /OpString/;
        const opSource = /OpSource/;
        const opName = /OpName/;
        const opMemberName = /OpMemberName/;
        const opLabel = /OpLabel/;

        // Need to build constants values to get line numbers from DebugInfo.
        // It is validated these will only be int/uint so can ignore floats
        const opConstant = /(%\w+)\s+=\s+OpConstant\s+%\w+\s+(\d+)/;
        const constantIdToValue: Record<string, number> = {};
        const opDebugSource = /^\s*(%\w+)\s+=\s+OpExtInst\s+%\w+\s+%\w+\s+DebugSource\s+(%\w+)/;
        const idToOpString: Record<string, string> = {};

        const labelDef = /^\s*(%\w+)\s*=\s*(?:OpFunction\s+|OpLabel)/;

        const unclosedString = /^[^"]+"(?:[^"\\]|\\.)*$/;
        const closeQuote = /^(?:[^"\\]|\\.)*"/;
        let inString = false;

        let source: any = null;
        let lastLine = '';

        for (let line of asmLines) {
            if (inString) {
                if (closeQuote.test(line)) {
                    inString = false;
                }

                continue;
            }

            let match = line.match(opConstant);
            if (match) {
                constantIdToValue[match[1]] = Number.parseInt(match[2], 10);
            }
            match = line.match(opDebugSource);
            if (match) {
                idToOpString[match[1]] = match[2];
            }

            match = line.match(opExtDbgLine);
            if (match) {
                const opStringId = idToOpString[match[1]];
                const rawFile = opStringId ? opStrings[Number.parseInt(opStringId.slice(1), 10)] : undefined;
                const lineNum = constantIdToValue[match[2]];
                if (rawFile !== undefined && lineNum !== undefined) {
                    source = {
                        file: utils.maskRootdir(rawFile),
                        line: lineNum,
                        mainsource: true,
                    };
                    const colNum = match[4] ? constantIdToValue[match[4]] : undefined;
                    if (colNum !== undefined && colNum !== 0) {
                        source.column = colNum;
                    }
                    if (opLabel.test(lastLine) && asm.length > 0) {
                        asm[asm.length - 1].source = source;
                    }
                }
            }

            // Will only have either OpLine or DebugLine
            match = line.match(sourceTag);
            if (match) {
                source = {
                    file: utils.maskRootdir(opStrings[Number.parseInt(match[1], 10)]),
                    line: Number.parseInt(match[2], 10),
                    mainsource: true,
                };
                const sourceCol = Number.parseInt(match[3], 10);
                if (!Number.isNaN(sourceCol) && sourceCol !== 0) {
                    source.column = sourceCol;
                }
                // generators will tend to go
                //    OpLabel
                //    OpLine
                // but we want the OpLabel to be part of this line since that is when a Block starts
                if (opLabel.test(lastLine)) {
                    asm[asm.length - 1].source = source;
                }
            }

            // OpLabel are by definition the start of a block, so don't include in previous source
            if (endBlock.test(line) || opNoLine.test(line) || opExtDbgNoLine.test(line) || opLabel.test(line)) {
                source = null;
            }

            if (filters.commentOnly) {
                if (commentOnly.test(line) || emptyLine.test(line)) {
                    continue;
                }
                // strip the comment at end of the line
                const commentIndex = line.search(/;(?=(?:[^"]|"[^"]*")*$)/);
                if (commentIndex > 0) {
                    line = line.substring(0, commentIndex);
                }
            }
            if (filters.directives) {
                if (
                    opLine.test(line) ||
                    opExtDbg.test(line) ||
                    opModuleProcessed.test(line) ||
                    opNoLine.test(line) ||
                    opString.test(line) ||
                    opSource.test(line) ||
                    opName.test(line) ||
                    opMemberName.test(line)
                ) {
                    if (unclosedString.test(line)) {
                        inString = true;
                    }
                    continue;
                }
            }

            line = utils.expandTabs(line);

            const labelDefMatch = line.match(labelDef);
            if (labelDefMatch) {
                labelDefinitions[labelDefMatch[1]] = asm.length + 1;
            }

            const labelsInLine = this.getUsedLabelsInLine(line);
            asm.push({
                text: line,
                source: source,
                labels: labelsInLine,
            });
            lastLine = line;
        }

        const endTime = process.hrtime.bigint();
        return {
            asm: asm,
            labelDefinitions,
            languageId: 'spirv',
            parsingTime: utils.deltaTimeNanoToMili(startTime, endTime),
            filteredCount: startingLineCount - asm.length,
        };
    }
}
