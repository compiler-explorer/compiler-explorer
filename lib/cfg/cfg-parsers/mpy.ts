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
import {BytecodeCFGParser, branchTo, Instruction, jumpTo, NamedRange, setHandler} from './bytecode.js';

// `mpy-tool.py -d` output
export class MicroPythonCFGParser extends BytecodeCFGParser {
    protected override findFunctions(code: AssemblyLine[]): NamedRange[] {
        const functions: NamedRange[] = [];
        for (const [i, {text}] of code.entries()) {
            const name = text.match(/^\s*simple_name: (.*)$/)?.[1];
            if (!name) continue;
            const previous = functions.at(-1);
            if (previous) previous.end = i;
            functions.push({name, start: i + 1, end: code.length});
        }
        return functions;
    }

    protected override parseInstructions(lines: string[]): Instruction[] {
        const instructions: Instruction[] = [];
        let offset = 0;
        for (const line of lines) {
            // The instruction's bytes, then what they mean, e.g. `  42:61       JUMP 33`
            const match = line.match(/^\s*([\da-f]{2}(?::[\da-f]{2})*)\s+([A-Z][A-Z_]+)\s*(.*)$/);
            if (!match) continue;
            const [, bytes, opcode] = match;
            const operand = match[3].trimEnd();
            const start = offset;
            offset += bytes.split(':').length;
            // UNWIND_JUMP has a byte after the distance, which the distance counts from the start of
            const target = (opcode === 'UNWIND_JUMP' ? offset - 1 : offset) + Number.parseInt(operand, 10);
            const flow = this.getFlow(opcode, String(target));
            // The listing gives distances only, which are hard to follow without offsets to count from
            const annotation = flow.branches ? ` (to ${target})` : '';
            instructions.push({
                text: `${String(start).padStart(4)} ${`${opcode} ${operand}`.trimEnd()}${annotation}`,
                address: String(start),
                ...flow,
            });
        }
        return instructions;
    }

    private getFlow(opcode: string, target: string): Pick<Instruction, 'branches' | 'next'> {
        if (/^(JUMP|UNWIND_JUMP|POP_EXCEPT_JUMP)$/.test(opcode)) return jumpTo(target);
        if (/^(POP_JUMP_IF_|JUMP_IF_|FOR_ITER$)/.test(opcode)) return branchTo(target);
        if (/^SETUP_(WITH|EXCEPT|FINALLY)$/.test(opcode)) return setHandler(target);
        if (opcode === 'RETURN_VALUE' || opcode.startsWith('RAISE_')) return {next: null};
        return {};
    }
}
