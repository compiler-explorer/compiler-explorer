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

import _ from 'underscore';

import type {
    AsmResultSource,
    ParsedAsmResult,
    ParsedAsmResultLine,
} from '../../types/asmresult/asmresult.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import type {PropertyGetter} from '../properties.interfaces.js';
import * as utils from '../utils.js';
import {AsmParser} from './asm-parser.js';
import {AsmRegex} from './asmregex.js';

const functionSourceRe = /^--- FUNCTION SOURCE \((?:file:\/\/)?(?<name>.*)\) id\{[\d,-]+\} start\{(?<start>\d+)\} ---$/;
const nameRe = /^name = (?<name>.+)$/m;
const instructionRe = /^0x[\da-f]+ +(?<offset>[\da-f]+) {2}[\da-f]+ +(?<code>.*)$/;
const jumpRe = /^(?<opcode>\w+ )0x[\da-f]+ {2}<\+(?<target>0x[\da-f]+)>/;
const jumpTableEntryRe = /^(?<opcode>jump table entry +)(?<target>\d+)/;
const deoptExitRe = /;; debug: deopt position, script offset '(?<position>[\da-f]+)'/;
const commentRe = /^\s*;;/;
const positionRe = /^ +(?<offset>[\da-f]+) +(?<position>\d+)/;

interface FunctionSource {
    name: string;
    start: number;
    text: string;
}

function decodeEscapes(text: string) {
    return text.replaceAll(/\\(?:x([\da-f]{2})|u([\da-f]{4}))/g, (_match, byte, unit) =>
        String.fromCharCode(Number.parseInt(byte ?? unit, 16)),
    );
}

/** Finds the source of the function and of all functions inlined into it, or none if one of them is incomplete. */
function parseFunctionSources(lines: string[]) {
    const sources: FunctionSource[] = [];
    for (let i = 0; i < lines.length; ++i) {
        const groups = lines[i].match(functionSourceRe)?.groups;
        if (!groups) continue;
        const end = lines.indexOf('--- END ---', i);
        if (end === -1) return [];
        const text = decodeEscapes(lines.slice(i + 1, end).join('\n'));
        sources.push({name: groups.name, start: Number(groups.start), text});
        i = end;
    }
    return sources;
}

function parseInstruction(line: string) {
    const groups = line.match(instructionRe)?.groups;
    if (!groups) return {line};
    const jump = groups.code.match(jumpRe) ?? groups.code.match(jumpTableEntryRe);
    return {
        line,
        code: groups.code,
        offset: Number.parseInt(groups.offset, 16),
        jump: jump?.groups && {
            opcode: jump.groups.opcode,
            target: Number(jump.groups.target),
            rest: groups.code.slice(jump[0].length),
        },
    };
}

function parseFunction(block: string[]) {
    const source = block.findIndex(line => functionSourceRe.test(line));
    // The source above the header can hold any text
    const header = block.lastIndexOf('--- Optimized code ---');
    const code = block.findIndex((line, i) => i > header && line.startsWith('Instructions (size = '));
    const tables = block.indexOf('', code);
    if (source === -1 || header < source || code === -1 || tables === -1) return null;

    return {
        name: block.slice(header, code).join('\n').match(nameRe)?.groups?.name ?? '<anonymous>',
        sources: parseFunctionSources(block.slice(source, header)),
        otherOutput: block.slice(0, source),
        description: block.slice(source, code + 1),
        instructions: block.slice(code + 1, tables).map(parseInstruction),
        tables: block.slice(tables),
    };
}

/** Parses the code that V8 prints for `--print-opt-code --print-opt-source --detailed-line-info`. */
export class V8AsmParser extends AsmParser {
    private readonly lineStarts: number[];

    constructor(
        compilerProps: PropertyGetter | undefined,
        private readonly filename: string,
        private readonly script: string,
    ) {
        super(compilerProps);
        this.lineStarts = [0, ...Array.from(script.matchAll(/\n/g), match => match.index + 1)];
    }

    /** The positions don't name their script, and V8 may read it differently: Node.js drops a byte order mark. */
    private areInScript(sources: FunctionSource[]) {
        const prefix = `/app/${this.filename}:`;
        return (
            sources.length > 0 &&
            sources.every(
                ({name, start, text}) =>
                    utils.maskRootdirKeepingAppPrefix(name.replaceAll('\\', '/')).startsWith(prefix) &&
                    this.script.startsWith(text, start),
            )
        );
    }

    private getSource(position: number, file: string | null): AsmResultSource | null {
        if (position > this.script.length) return null;
        const line = _.sortedIndex(this.lineStarts, position + 1);
        return {file, line, column: position - this.lineStarts[line - 1] + 1, mainsource: true};
    }

    private getPositions(tables: string[]) {
        const start = tables.indexOf('Source positions:');
        const rows = start === -1 ? [] : tables.slice(start, tables.indexOf('', start));
        const positions = new Map<number, number>();
        for (const row of rows) {
            const groups = row.match(positionRe)?.groups;
            if (groups) positions.set(Number.parseInt(groups.offset, 16), Number(groups.position));
        }
        return positions;
    }

    override processAsm(asm: string, filters: ParseFiltersAndOutputOptions): ParsedAsmResult {
        const startTime = process.hrtime.bigint();
        const result: ParsedAsmResultLine[] = [];
        const labelDefinitions: Record<string, number> = {};
        const addText = (lines: string[]) => {
            for (const text of lines) result.push({text, source: null});
        };

        const asmLines = asm.split('\n');
        if (asmLines.at(-1) === '') asmLines.pop();
        const onlyCode = filters.directives;
        const file = filters.dontMaskFilenames ? this.filename : null;
        let labelCount = 0;
        for (let start = 0, end = 0; start < asmLines.length; start = end) {
            end = asmLines.indexOf('--- End code ---', start) + 1 || asmLines.length;
            const block = asmLines.slice(start, end);
            const func = parseFunction(block);
            if (!func) {
                addText(block);
                continue;
            }

            addText(func.otherOutput);
            addText(onlyCode ? [`${func.name}:`] : func.description);

            const targets = new Set(func.instructions.flatMap(({jump}) => jump?.target ?? []));
            const labels = new Map<number, string>();
            for (const {offset} of func.instructions) {
                if (offset !== undefined && targets.has(offset)) labels.set(offset, `.L${++labelCount}`);
            }
            const isInScript = this.areInScript(func.sources);
            const positions = this.getPositions(func.tables);
            let position: number | undefined;
            let source: AsmResultSource | null = null;
            for (const {line, code, offset, jump} of func.instructions) {
                if (offset === undefined) {
                    if (filters.commentOnly && commentRe.test(line)) continue;
                    result.push({text: AsmRegex.filterAsmLine(line, filters), source});
                    continue;
                }

                position = positions.get(offset) ?? position;
                const deoptExit = line.match(deoptExitRe)?.groups;
                if (deoptExit) position = Number.parseInt(deoptExit.position, 16);
                source = isInScript && position !== undefined ? this.getSource(position, file) : null;
                // The table ends before the deopt exits, so padding after them has no source
                if (deoptExit) position = undefined;

                if (!onlyCode) {
                    result.push({text: AsmRegex.filterAsmLine(line, filters), source});
                    continue;
                }

                const label = labels.get(offset);
                if (label) {
                    addText([`${label}:`]);
                    labelDefinitions[label] = result.length;
                }
                const targetLabel = jump && labels.get(jump.target);
                const text = AsmRegex.filterAsmLine(
                    `        ${targetLabel ? `${jump.opcode}${targetLabel}${jump.rest}` : code}`,
                    filters,
                );
                const startCol = targetLabel ? text.indexOf(targetLabel) + 1 : 0;
                result.push({
                    text,
                    source,
                    labels: targetLabel
                        ? [{name: targetLabel, range: {startCol, endCol: startCol + targetLabel.length}}]
                        : [],
                });
            }

            if (!onlyCode) addText(func.tables);
        }

        return {
            asm: result,
            labelDefinitions,
            parsingTime: utils.deltaTimeNanoToMili(startTime, process.hrtime.bigint()),
            filteredCount: Math.max(0, asmLines.length - result.length),
        };
    }
}
