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

import {AssemblyLine} from './base.js';
import {BytecodeCFGParser, branchTo, Instruction, jumpTo, NamedRange, switchTo} from './bytecode.js';

const functionHeader = /^\s*(?:\.\w+\s+)*\.(?:entry|func)\b/;
const branchTargets = /^\s*([\w$%]+):\s*\.branchtargets\b(.*)$/;

const withoutComment = (text: string) => text.replace(/\/\/.*$/, '');

export class PtxCFGParser extends BytecodeCFGParser {
    static isPtx(code: AssemblyLine[]) {
        return code.some(({text}) => functionHeader.test(text));
    }

    protected override findFunctions(code: AssemblyLine[]): NamedRange[] {
        const functions: NamedRange[] = [];
        for (let i = 0; i < code.length; i++) {
            if (!functionHeader.test(code[i].text)) continue;
            let header = '';
            while (i < code.length && !/[{;]/.test(header)) header += ` ${withoutComment(code[i++].text)}`;
            // A declaration
            if (!header.includes('{')) {
                i--;
                continue;
            }
            // What it returns comes before its name, e.g. `.visible .func (.param .b32 func_retval0) helper(...)`
            const name = header.match(/\.(?:entry|func)\s*(?:\([^)]*\)\s*)?([^\s({]+)/)?.[1];
            const start = i;
            let depth = 1;
            for (; i < code.length; i++) {
                for (const brace of withoutComment(code[i].text).match(/[{}]/g) ?? []) depth += brace === '{' ? 1 : -1;
                if (depth <= 0) break;
            }
            if (name) functions.push({name, start, end: i});
        }
        return functions;
    }

    protected override parseInstructions(lines: string[]): Instruction[] {
        const instructions: Instruction[] = [];
        const targetLists = new Map<string, string[]>();
        let labels: string[] = [];
        for (let i = 0; i < lines.length; i++) {
            const table = lines[i].match(branchTargets);
            if (table) {
                // e.g. `ts: .branchtargets L0, L1, L2;`
                let list = table[2];
                while (!list.includes(';') && i + 1 < lines.length) list += lines[++i];
                targetLists.set(table[1], list.match(/[\w$%]+/g) ?? []);
                continue;
            }
            const label = lines[i].match(/^\s*([\w$%]+):(?!:)/);
            if (label) labels.push(label[1]);
            const text = lines[i].slice(label?.[0].length ?? 0);
            if (!withoutComment(text).trim()) continue;
            instructions.push({text, labels});
            labels = [];
        }
        for (const instruction of instructions) Object.assign(instruction, this.getFlow(instruction.text, targetLists));
        return instructions;
    }

    private getFlow(text: string, targetLists: Map<string, string[]>): Pick<Instruction, 'branches' | 'next'> {
        // e.g. `@!%p1 bra.uni $L__BB0_2;`
        const match = text.match(/^\s*(@!?[\w$%]+\s+)?(bra|brx\.idx|ret|exit|trap)(?:\.uni)?\b\s*([^;]*)/);
        if (!match) return {};
        const [, predicate, opcode, operands] = match;
        const next = predicate ? 'red' : null;
        if (opcode === 'bra') return predicate ? branchTo(operands.trim()) : jumpTo(operands.trim());
        if (opcode === 'brx.idx') {
            const list = operands.split(',').at(-1)!.trim();
            return switchTo(targetLists.get(list) ?? [], next);
        }
        return {next};
    }
}
