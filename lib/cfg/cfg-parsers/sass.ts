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

const labelRe = /^(\S.*):$/;

// `nvdisasm` output
export class SassCFGParser extends BytecodeCFGParser {
    protected override findFunctions(code: AssemblyLine[]): NamedRange[] {
        const functions: NamedRange[] = [];
        for (const [i, {text}] of code.entries()) {
            const label = text.match(labelRe)?.[1];
            if (!label || (label.startsWith('.L') && functions.length > 0)) continue;
            const previous = functions.at(-1);
            if (previous) previous.end = i;
            functions.push({name: label, start: i + 1, end: code.length});
        }
        return functions;
    }

    protected override parseInstructions(lines: string[]): Instruction[] {
        const instructions: Instruction[] = [];
        let labels: string[] = [];
        for (const line of lines) {
            const label = line.match(labelRe)?.[1];
            if (label) {
                labels.push(label);
            } else if (line.trim()) {
                instructions.push({text: line, labels, ...this.getFlow(line.trim())});
                labels = [];
            }
        }
        // Every function ends in a branch to itself, then NOPs
        return this.trimPadding(
            instructions,
            ({text, labels, branches}) => text.trim() === 'NOP' || !!branches?.some(({to}) => labels?.includes(to)),
        );
    }

    private getFlow(text: string): Pick<Instruction, 'branches' | 'next'> {
        // e.g. "@!P1 BRA `(.L_x_0)", or "BRA.U UP0, `(.L_x_0)" on newer GPUs
        const match = text.match(
            /^(?:@(!?\w+)\s+)?(BRA|BRX|BRXU|JMP|JMX|JMXU|EXIT|RET|KIL|SYNC|BRK|CONT)(?:\.\S+)?(?:\s+(.*))?$/,
        );
        if (!match) return {};
        const [, predicate = 'PT', opcode, operands = ''] = match;
        const condition = operands.match(/^([^`]+),\s*`/)?.[1] ?? 'PT';
        const isConditional = [predicate, condition].some(p => !/^U?PT$/.test(p));
        const next = isConditional ? 'red' : null;

        // e.g. `BRX R2 -0xa50 (*"BRANCH_TARGETS .L_x_7,.L_x_8,.L_x_9"*)`
        const targets = operands.match(/"BRANCH_TARGETS ([^"]*)"/)?.[1];
        if (targets)
            return switchTo(
                targets.split(',').map(target => target.trim()),
                next,
            );

        // Before Volta these pop their target off a stack, and nvdisasm says which it is, e.g.
        // `@P0 SYNC (*"TARGET= .L_3 "*)`
        const target = operands.match(/`\(([^)]+)\)/)?.[1] ?? operands.match(/"TARGET=\s*(\S+?)\s*"/)?.[1];
        // A return names the function it goes back to
        if (!target || opcode === 'RET') return {next};
        return isConditional ? branchTo(target) : jumpTo(target);
    }
}
