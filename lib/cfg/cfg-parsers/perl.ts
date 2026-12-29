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

type Loop = {label?: string; next: string; last: string; redo: string};

type Op = {
    sequence: string;
    name: string;
    text: string;
    next: string;
    // Innermost last
    loops: Loop[];
};

// Sequence number, class, the op itself and what runs next, e.g. `7  <|> or(other->8) sK/1 ->9`
const opRe = /^(\S+)(\s+)(<.>\s+(\w+)(.*) ->(\S+))\s*$/;

/**
 * `perl -MO=Concise` output. It prints ops as a tree, with a sequence number on those that run and `-` on those that
 * were optimised away. Execution order is in the numbers and in the op to run next at the end of each line.
 */
export class PerlCFGParser extends BytecodeCFGParser {
    protected override findFunctions(code: AssemblyLine[]): NamedRange[] {
        const functions: NamedRange[] = [];
        for (const [i, {text}] of code.entries()) {
            const name = text.match(/^(\S.*):$/)?.[1];
            if (!name) continue;
            const previous = functions.at(-1);
            if (previous) previous.end = i;
            functions.push({name, start: i + 1, end: code.length});
        }
        return functions;
    }

    protected override parseInstructions(lines: string[]): Instruction[] {
        const ops = this.parseOps(lines);
        const labelled = new Map<string, string>();
        for (const {name, text, sequence} of ops) {
            const label = name === 'nextstate' || name === 'dbstate' ? this.getStatementLabel(text) : undefined;
            if (label) labelled.set(label, sequence);
        }
        const substitutions = new Map<string, Op>();
        for (const op of ops) if (op.name === 'subst') substitutions.set(op.sequence, op);

        return ops.map((op, i) => {
            const instruction = {
                text: op.text,
                address: op.sequence,
                ...this.getFlow(op, labelled, substitutions),
            };
            if (instruction.next === null || op.next === ops[i + 1]?.sequence) return instruction;
            const {branches = [], next: color = 'blue'} = instruction;
            return {...instruction, branches: [...branches, {to: op.next, color}], next: null};
        });
    }

    private getStatementLabel(text: string) {
        // e.g. `nextstate(OUTER: main 89 example.pl:4) v:{ ->m`
        return text.match(/state\((\w+): /)?.[1];
    }

    // In the order they're numbered, which is the order they run in apart from jumps
    private parseOps(lines: string[]): Op[] {
        const ops: Op[] = [];
        // What encloses the current line, going by indentation
        const parents: {indent: number; loop?: Loop}[] = [];
        let label: string | undefined;
        for (const line of lines) {
            const match = line.match(opRe);
            if (!match) continue;
            const [, sequence, space, text, name, rest, next] = match;
            const indent = sequence.length + space.length;
            while (parents.length > 0 && parents.at(-1)!.indent >= indent) parents.pop();

            if (name === 'nextstate' || name === 'dbstate') label = this.getStatementLabel(text);
            // The first child of the leaveloop that ends the loop
            const loop = rest.match(/^\(next->(\S+) last->(\S+) redo->(\S+)\)/);
            const parent = parents.at(-1);
            if (loop && parent) parent.loop = {label, next: loop[1], last: loop[2], redo: loop[3]};
            const loops = parents.flatMap(({loop}) => loop ?? []);
            parents.push({indent});

            if (sequence === '-') continue;
            ops.push({sequence, name, text: `${sequence.padEnd(3)} ${text}`, next, loops});
        }
        const order = (op: Op) => Number.parseInt(op.sequence, 36);
        return ops.sort((a, b) => order(a) - order(b));
    }

    private getFlow(
        {name, text, loops}: Op,
        labelled: Map<string, string>,
        substitutions: Map<string, Op>,
    ): Pick<Instruction, 'branches' | 'next'> {
        const other = text.match(/^\S+\s+<\|>\s+\w+\(other->(\w+)\)/)?.[1];
        switch (name) {
            case 'return':
            case 'die':
            case 'exit':
                return {next: null};
            case 'next':
            case 'last':
            case 'redo': {
                const label = text.match(/\w+\("(\w+)"\)/)?.[1];
                const loop = loops.findLast(loop => label === undefined || loop.label === label);
                return loop ? jumpTo(loop[name]) : {next: null};
            }
            case 'goto': {
                const target = labelled.get(text.match(/\w+\("(\w+)"\)/)?.[1] ?? '');
                return target ? jumpTo(target) : {next: null};
            }
            case 'entertry':
            case 'entertrycatch':
                return other ? setHandler(other) : {};
            case 'catch':
                return other ? jumpTo(other) : {};
            case 'subst': {
                const replacement = text.match(/ replstart->(\w+)\)/)?.[1];
                return replacement ? branchTo(replacement) : {};
            }
            case 'substcont': {
                // Evaluates the replacement again for each further match, then carries on after the substitution
                const op = other ? substitutions.get(other) : undefined;
                const replacement = op?.text.match(/ replstart->(\w+)\)/)?.[1];
                if (!op || !replacement) return {next: null};
                return {
                    branches: [
                        {to: replacement, color: 'green'},
                        {to: op.next, color: 'red'},
                    ],
                    next: null,
                };
            }
        }
        return other ? branchTo(other) : {};
    }
}
