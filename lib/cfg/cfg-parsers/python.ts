// Copyright (c) 2025, Compiler Explorer Authors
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

type Block = {opcode: string; end: string};

// What Python's `dis` module prints, for CPython and PyPy, versions 2.7 and up
export class PythonCFGParser extends BytecodeCFGParser {
    protected override findFunctions(code: AssemblyLine[]): NamedRange[] {
        const functions: NamedRange[] = [];
        for (const [i, {text}] of code.entries()) {
            // `Disassembly of <code object square at 0x55a2b8e95ff0, file "example.py", line 1>:`
            // What comes before the first of these is the module's own code, which mostly just defines the functions
            const name = text.match(/^Disassembly of <code object (.+?)(?: at 0x[\da-f]+)?, file /)?.[1];
            if (!name) continue;
            const previous = functions.at(-1);
            if (previous) previous.end = i;
            functions.push({name, start: i + 1, end: code.length});
        }
        return functions;
    }

    protected override parseInstructions(lines: string[]): Instruction[] {
        const tableStart = lines.findIndex(line => line.startsWith('ExceptionTable:'));
        const instructions: Instruction[] = [];
        const blocks: Block[] = [];
        for (const line of tableStart === -1 ? lines : lines.slice(0, tableStart)) {
            // Up to 3.12 instructions have offsets, since then only labels. Either can follow a line number:
            // `  6     >>   22 LOAD_FAST                0 (num)`
            // `  6    L1:     LOAD_FAST                0 (num)`
            const match = line.match(/^[-\s\d>]*?(?:(L\d+):\s+)?(?:(?<!\d)(\d+) )?([A-Z<]\S*)(.*)/);
            if (!match) continue;
            const [, label, offset, opcode, operand] = match;
            const address = label ?? offset;
            instructions.push({text: line, address, ...this.getFlow(opcode, operand, address, blocks)});
        }
        if (tableStart !== -1) this.addHandlers(instructions, lines.slice(tableStart + 1));
        return instructions;
    }

    private getFlow(
        opcode: string,
        operand: string,
        address: string | undefined,
        blocks: Block[],
    ): Pick<Instruction, 'branches' | 'next'> {
        // `POP_JUMP_IF_FALSE        5 (to 22)`, but up to 3.9 only relative jumps have the part in brackets, and
        // absolute ones are just `POP_JUMP_IF_FALSE       22`
        const target = operand.match(/\(to (\w+)\)/)?.[1] ?? operand.trim();

        // Up to 3.7, BREAK_LOOP doesn't say where it goes: that was given by the SETUP_LOOP it is in. A block normally
        // ends with a POP_BLOCK, which is left out if it can't be reached
        while (blocks.length > 0 && Number(address) >= Number(blocks[blocks.length - 1].end)) blocks.pop();
        if (opcode === 'POP_BLOCK') blocks.pop();
        if (opcode === 'BREAK_LOOP') {
            const loop = blocks.findLast(block => block.opcode === 'SETUP_LOOP');
            return loop ? jumpTo(loop.end) : {next: null};
        }
        if (/^SETUP_(LOOP|EXCEPT|FINALLY|WITH|ASYNC_WITH)$/.test(opcode)) {
            blocks.push({opcode, end: target});
            return opcode === 'SETUP_LOOP' ? {} : setHandler(target);
        }

        if (/JUMP_(\w+_)?IF_/.test(opcode) || opcode === 'FOR_ITER' || opcode === 'SEND') return branchTo(target);
        if (opcode.startsWith('JUMP') || opcode === 'CONTINUE_LOOP') return jumpTo(target);
        // Runs a `finally` block, which comes back here
        if (opcode === 'CALL_FINALLY') return {branches: [{to: target, color: 'blue'}], next: 'grey'};
        if (/^(RETURN_VALUE|RETURN_CONST|RAISE_VARARGS|RERAISE)$/.test(opcode)) return {next: null};
        return {};
    }

    // The table 3.11 and up have in place of SETUP_ instructions. `4 to 22 -> 26 [0]` includes the instruction at 22,
    // `L1 to L2 -> L3 [0]` doesn't include the one at L2
    private addHandlers(instructions: Instruction[], table: string[]) {
        const indexOf = new Map(instructions.map(({address}, i) => [address, i]));
        for (const line of table) {
            const match = line.match(/^\s*(\w+) to (\w+) -> (\w+)/);
            if (!match) continue;
            const [, from, to, handler] = match;
            const isPastEnd = to.startsWith('L')
                ? ({address}: Instruction) => address === to
                : ({address}: Instruction) => Number(address) > Number(to);
            for (let i = indexOf.get(from) ?? instructions.length; i < instructions.length; i++) {
                if (isPastEnd(instructions[i])) break;
                instructions[i].handlers = [handler];
            }
        }
    }
}
