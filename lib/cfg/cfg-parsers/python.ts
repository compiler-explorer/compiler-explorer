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
import {BytecodeCFGParser, branchTo, Instruction, jumpTo, NamedRange} from './bytecode.js';

type Op = {text: string; address?: string; opcode: string; target: string};

// What a SETUP_ instruction puts on Python's block stack, or HANDLER while in the code such a block leads to
type Block = {opcode: string; target: string};

type Successor = {index: number | undefined; stack: Block[]};

type Step = {flow: Pick<Instruction, 'branches' | 'next' | 'handlers'>; successors: Successor[]};

const isHandler = ({opcode}: Block) => opcode === 'HANDLER';
const isFinalizer = ({opcode}: Block) => /^SETUP_(FINALLY|WITH|ASYNC_WITH)$/.test(opcode);
const catches = (block: Block) => block.opcode === 'SETUP_EXCEPT' || isFinalizer(block);

/**
 * Up to 3.10 Python kept a stack of the blocks it was in, which this follows through a function. It says where an
 * exception goes and, up to 3.8, where a `break` goes, and what a `return` has to run first. The code of a `finally`
 * was shared by all the ways to get to it, and END_FINALLY went on with whatever had been interrupted.
 */
class BlockStackTracer {
    private readonly indexOf: Map<string | undefined, number>;
    private readonly stacks = new Map<number, Block[]>();
    private readonly queue: number[] = [];
    // By the address of the handler: what its END_FINALLY can go on with, and where that is
    private readonly exits = new Map<string, Set<string>>();
    private readonly ends = new Map<string, Set<number>>();

    constructor(private readonly ops: Op[]) {
        this.indexOf = new Map(ops.map(({address}, i) => [address, i]));
    }

    trace(): Instruction[] {
        const flows: Step['flow'][] = [];
        this.visit({index: 0, stack: []});
        for (let i = this.queue.pop(); i !== undefined; i = this.queue.pop()) {
            const {flow, successors} = this.step(i, this.stacks.get(i)!);
            flows[i] = flow;
            for (const successor of successors) this.visit(successor);
        }
        return this.ops.map(({text, address}, i) => ({text, address, ...(flows[i] ?? this.step(i, []).flow)}));
    }

    private visit({index, stack}: Successor) {
        if (index === undefined || index >= this.ops.length) return;
        const {address} = this.ops[index];
        if (address && this.exits.has(address) && stack.at(-1)?.target !== address) {
            // Got to a `finally` with nothing to interrupt. Setting it up has already visited it
            this.addExit(address, 'NEXT');
            return;
        }
        if (this.stacks.has(index)) return;
        this.stacks.set(index, stack);
        this.queue.push(index);
    }

    private addExit(handler: string, exit: string) {
        const exits = this.exits.get(handler);
        if (!exits || exits.has(exit)) return;
        exits.add(exit);
        this.queue.push(...(this.ends.get(handler) ?? []));
    }

    private step(i: number, stack: Block[]): Step {
        const {flow, successors} = this.getStep(i, stack);
        const handler = stack.findLast(catches);
        return {flow: handler ? {...flow, handlers: [handler.target]} : flow, successors};
    }

    private getStep(i: number, stack: Block[]): Step {
        const {opcode, target} = this.ops[i];
        const proceed = (newStack: Block[]) => ({flow: {}, successors: [{index: i + 1, stack: newStack}]});
        switch (opcode) {
            case 'SETUP_LOOP':
                return proceed([...stack, {opcode, target}]);
            case 'SETUP_EXCEPT':
            case 'SETUP_FINALLY':
            case 'SETUP_WITH':
            case 'SETUP_ASYNC_WITH': {
                // An __exit__ can swallow the exception
                if (!this.exits.has(target)) this.exits.set(target, new Set(opcode.endsWith('WITH') ? ['NEXT'] : []));
                const {flow, successors} = proceed([...stack, {opcode, target}]);
                return {flow, successors: [...successors, this.enterHandler(target, stack)]};
            }
            case 'POP_BLOCK':
                return proceed(
                    stack.slice(
                        0,
                        Math.max(
                            0,
                            stack.findLastIndex(block => !isHandler(block)),
                        ),
                    ),
                );
            case 'BEGIN_FINALLY':
                return proceed([...stack, {opcode: 'HANDLER', target: ''}]);
            case 'POP_FINALLY':
                return proceed(stack.slice(0, Math.max(0, stack.findLastIndex(isHandler))));
            case 'POP_TOP':
            case 'END_ASYNC_FOR':
                return proceed(this.isInExcept(stack) ? stack.slice(0, -1) : stack);
            case 'CALL_FINALLY':
                this.addExit(target, `JUMP ${this.ops[i + 1]?.address}`);
                return {flow: jumpTo(target), successors: [this.enterHandler(target, stack)]};
            case 'END_FINALLY': {
                const depth = stack.findLastIndex(isHandler);
                if (depth === -1) return {flow: {next: null}, successors: []};
                const handler = stack[depth].target;
                this.ends.set(handler, (this.ends.get(handler) ?? new Set()).add(i));
                return this.leave([...(this.exits.get(handler) ?? [])], i, stack.slice(0, depth));
            }
            case 'BREAK_LOOP':
            case 'RETURN_VALUE':
                return this.leave([opcode], i, stack);
            case 'CONTINUE_LOOP':
                return this.leave([`${opcode} ${target}`], i, stack);
        }
        const flow = getSimpleFlow(opcode, target);
        const targets = (flow.branches ?? []).map(({to}) => ({index: this.indexOf.get(to), stack}));
        return {flow, successors: flow.next === null ? targets : [...targets, {index: i + 1, stack}]};
    }

    private enterHandler(target: string, stack: Block[]): Successor {
        return {index: this.indexOf.get(target), stack: [...stack, {opcode: 'HANDLER', target}]};
    }

    // Whether this is an `except` that hasn't matched yet: from the first POP_TOP the exception is dealt with. Up to 3.7
    // SETUP_EXCEPT would tell, but 3.8 has SETUP_FINALLY for both
    private isInExcept(stack: Block[]) {
        const block = stack.at(-1);
        if (!block || !isHandler(block)) return false;
        const first = this.ops[this.indexOf.get(block.target) ?? -1]?.opcode;
        return first === 'DUP_TOP' || first === 'POP_TOP' || first === 'END_ASYNC_FOR';
    }

    private leave(exits: string[], i: number, stack: Block[]): Step {
        const successors = exits
            .map(exit => this.getExitTarget(exit, i, stack))
            .filter(({index}) => index !== undefined);
        const jumps = successors.filter(({index}) => index !== i + 1);
        return {
            flow: {
                branches: jumps.map(({index}) => ({to: this.ops[index!].address!, color: 'blue'})),
                next: jumps.length < successors.length ? 'grey' : null,
            },
            successors,
        };
    }

    private getExitTarget(exit: string, i: number, stack: Block[]): Successor {
        const [opcode, target] = exit.split(' ');
        if (opcode === 'NEXT') return {index: i + 1, stack};
        if (opcode === 'JUMP') return {index: this.indexOf.get(target), stack};
        for (const [depth, block] of [...stack.entries()].reverse()) {
            const outer = stack.slice(0, depth);
            if (isFinalizer(block)) {
                this.addExit(block.target, exit);
                return this.enterHandler(block.target, outer);
            }
            if (block.opcode === 'SETUP_LOOP') {
                if (opcode === 'BREAK_LOOP') return {index: this.indexOf.get(block.target), stack: outer};
                if (opcode === 'CONTINUE_LOOP') return {index: this.indexOf.get(target), stack: [...outer, block]};
            }
        }
        return {index: undefined, stack};
    }
}

function getSimpleFlow(opcode: string, target: string): Pick<Instruction, 'branches' | 'next'> {
    if (/JUMP_(\w+_)?IF_/.test(opcode) || opcode === 'FOR_ITER' || opcode === 'SEND') return branchTo(target);
    if (opcode.startsWith('JUMP')) return jumpTo(target);
    if (/^(RETURN_CONST|RAISE_VARARGS|RERAISE)$/.test(opcode)) return {next: null};
    return {};
}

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
        const ops: Op[] = [];
        for (const line of tableStart === -1 ? lines : lines.slice(0, tableStart)) {
            // Up to 3.12 instructions have offsets, since then only labels. Either can follow a line number:
            // `  6     >>   22 LOAD_FAST                0 (num)`
            // `  6    L1:     LOAD_FAST                0 (num)`
            const match = line.match(/^[-\s\d>]*?(?:(L\d+):\s+)?(?:(?<!\d)(\d+) )?([A-Z<]\S*)(.*)/);
            if (!match) continue;
            const [, label, offset, opcode, operand] = match;
            // `POP_JUMP_IF_FALSE        5 (to 22)`, but up to 3.9 only relative jumps have the part in brackets, and
            // absolute ones are just `POP_JUMP_IF_FALSE       22`
            const target = operand.match(/\(to (\w+)\)/)?.[1] ?? operand.trim();
            ops.push({text: line, address: label ?? offset, opcode, target});
        }
        const instructions = new BlockStackTracer(ops).trace();
        if (tableStart !== -1) this.addHandlers(instructions, lines.slice(tableStart + 1));
        return instructions;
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
