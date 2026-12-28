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
import {BytecodeCFGParser, branchTo, Instruction, jumpTo, NamedRange} from './bytecode.js';

// Source line if it changed, offset, opcode and operand, e.g. `  5        14 GetLocal                  3`
const instructionRe = /^(?: {2}(\d+))?\s+(\d+) ([A-Z]\w*)(?:\s+(\d+))?/;

// `hook --dump` output
export class HookCFGParser extends BytecodeCFGParser {
    protected override findFunctions(code: AssemblyLine[]): NamedRange[] {
        const functions: NamedRange[] = [];
        // Only there when comments aren't filtered out, e.g. `; sum in /app/example.hk at 0x5fc9f33da770`
        let nameInComment: string | undefined;
        for (const [i, {text}] of code.entries()) {
            nameInComment = text.match(/^; (.+) in .* at 0x[\da-f]+$/)?.[1] ?? nameInComment;
            const match = text.match(instructionRe);
            if (match?.[2] !== '0') continue;
            const previous = functions.at(-1);
            if (previous) previous.end = i;
            const name = nameInComment ?? (previous ? `function at line ${match[1]}` : 'main');
            functions.push({name, start: i, end: code.length});
            nameInComment = undefined;
        }
        return functions;
    }

    protected override parseInstructions(lines: string[]): Instruction[] {
        return lines.flatMap(text => {
            const match = text.match(instructionRe);
            if (!match) return [];
            const [, , address, opcode, operand] = match;
            return [{text, address, ...this.getFlow(opcode, operand)}];
        });
    }

    private getFlow(opcode: string, target: string): Pick<Instruction, 'branches' | 'next'> {
        if (opcode === 'Jump') return jumpTo(target);
        if (opcode.startsWith('JumpIf')) return branchTo(target);
        if (opcode.startsWith('Return')) return {next: null};
        return {};
    }
}
