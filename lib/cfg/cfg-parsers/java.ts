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

// javap output
export class JavaCFGParser extends BytecodeCFGParser {
    protected override findFunctions(code: AssemblyLine[]): NamedRange[] {
        const classes: {name: string; line: number}[] = [];
        const methods: NamedRange[] = [];
        for (const [i, {text}] of code.entries()) {
            // e.g. `public final class Outer$Inner extends Base {`
            const className = text.match(/^(?=\S).*?\b(?:class|interface)\s+([^\s<{]+).*{\s*$/)?.[1];
            if (className) classes.push({name: className, line: i});

            // e.g. `  static int loop(int, int[]);`
            const method = text.match(/^ {2}(\S.*);\s*$/)?.[1];
            if (!className && !method) continue;
            const previous = methods.at(-1);
            if (previous) previous.end = Math.min(previous.end, i);
            if (method) methods.push({name: method, start: i + 1, end: code.length});
        }
        if (classes.length < 2) return methods;
        return methods.map(method => {
            const owner = classes.findLast(({line}) => line < method.start);
            return owner ? {...method, name: `${owner.name}: ${method.name}`} : method;
        });
    }

    protected override parseInstructions(lines: string[]): Instruction[] {
        const instructions: Instruction[] = [];
        for (let i = 0; i < lines.length; i++) {
            const match = lines[i].match(/^\s*(\d+): ([a-z]\w*)\s*(\d*)/);
            if (!match) continue;
            const [, address, opcode, operand] = match;
            const switchLines = [lines[i]];
            if (opcode.endsWith('switch')) {
                while (i + 1 < lines.length && !switchLines.at(-1)!.trim().startsWith('}'))
                    switchLines.push(lines[++i]);
            }
            instructions.push({
                text: switchLines.join('\n'),
                address,
                ...this.getFlow(opcode, operand, switchLines.slice(1)),
            });
        }
        return instructions;
    }

    private getFlow(opcode: string, operand: string, cases: string[]) {
        // e.g. `       1: 28` and `   default: 37`
        if (opcode.endsWith('switch')) return switchTo(cases.flatMap(line => line.match(/: (\d+)\s*$/)?.[1] ?? []));
        if (/^(if\w*|jsr(_w)?)$/.test(opcode)) return branchTo(operand);
        if (/^goto(_w)?$/.test(opcode)) return jumpTo(operand);
        if (/^([ilfda]?return|athrow|ret|ret_w)$/.test(opcode)) return {next: null};
        return {};
    }
}
