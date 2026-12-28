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
import {BytecodeCFGParser, branchTo, Instruction, jumpTo, NamedRange, setHandler, switchTo} from './bytecode.js';

const functionHeader = /^\{function, ?(.+), ?(\d+), ?(\d+)\}\.$/;

// Neither falls through to the next instruction
const terminators = new Set([
    'return',
    'func_info',
    'call_only',
    'call_last',
    'call_ext_only',
    'call_ext_last',
    'apply_last',
    'badmatch',
    'badrecord',
    'case_end',
    'if_end',
    'try_case_end',
]);
const jumps = new Set(['jump', 'wait', 'loop_rec_end']);
// These refer to a function or mark a position, where other instructions name the label they go to on failure
const nonBranches = new Set(['call', 'make_fun', 'make_fun2', 'make_fun3', 'call_fun2', 'recv_mark', 'recv_set']);

const label = (number: string) => `{label,${number}}`;

// Indentation doesn't tell a term's first line from the rest once the `trim` filter has squashed it. A term ends in a full
// stop, and a comment can follow, as in `{call_only,1,{f,2}}. % f/1`. What precedes a double quote may be in a string
const endsTerm = (line: string) => /\.\s*(?:%.*)?$/.test(line.slice(line.lastIndexOf('"') + 1));

// `erlc -S` output
export class BeamCFGParser extends BytecodeCFGParser {
    protected override findFunctions(code: AssemblyLine[]): NamedRange[] {
        const functions: NamedRange[] = [];
        for (const [i, {text}] of code.entries()) {
            const match = text.trimEnd().match(functionHeader);
            if (!match) continue;
            const previous = functions.at(-1);
            if (previous) previous.end = i;
            functions.push({name: `${match[1]}/${match[2]}`, start: i, end: code.length});
        }
        return functions;
    }

    protected override formatLabel(label: string) {
        return `${label}.`;
    }

    protected override parseInstructions([header, ...lines]: string[]): Instruction[] {
        const instructions: Instruction[] = [];
        let labels: string[] = [];
        let isInsideTerm = false;
        for (const line of lines) {
            if (!line.trim()) continue;
            const labelNumber = line.match(/^\s*\{label,(\d+)\}\.\s*$/)?.[1];
            if (isInsideTerm) {
                instructions.at(-1)!.text += `\n${line}`;
            } else if (labelNumber) {
                labels.push(label(labelNumber));
            } else {
                instructions.push({text: line, labels});
                labels = [];
            }
            isInsideTerm = !endsTerm(line);
        }
        for (const instruction of instructions) Object.assign(instruction, this.getFlow(instruction.text));
        return this.startAtEntry(instructions, label(header.trimEnd().match(functionHeader)![3]));
    }

    // The code before a function's entry point only raises function_clause, and runs when a branch goes there
    private startAtEntry(instructions: Instruction[], entryLabel: string) {
        const entry = instructions.findIndex(({labels}) => labels?.includes(entryLabel));
        if (entry <= 0) return instructions;
        const preamble = instructions.slice(0, entry);
        const isUsed = instructions.some(({branches}) =>
            branches?.some(({to}) => preamble.some(({labels}) => labels?.includes(to))),
        );
        return [...instructions.slice(entry), ...(isUsed ? preamble : [])];
    }

    private getFlow(text: string): Pick<Instruction, 'branches' | 'next'> {
        const term = text.replace(/\n\s*/g, '').trim();
        const opcode = term.match(/^\{?'?(\w+)/)?.[1] ?? '';
        const labelsIn = (s: string) => [...s.matchAll(/\{f,(\d+)\}/g)].map(match => label(match[1]));

        if (opcode.startsWith('select_')) return switchTo(labelsIn(term));
        // A tail call to the function itself is how Erlang loops
        if (opcode === 'call_only' || opcode === 'call_last') return switchTo(labelsIn(term));
        if (terminators.has(opcode)) return {next: null};
        if (term.startsWith('{bif,raise,') || /^\{call_ext,\d+,\{extfunc,erlang,(error|exit|throw),/.test(term)) {
            return {next: null};
        }
        if (nonBranches.has(opcode)) return {};
        if (opcode === 'try' || opcode === 'catch') {
            const handler = labelsIn(term)[0];
            return handler ? setHandler(handler) : {};
        }

        // The label is the first operand, as in `{wait_timeout,{f,21},{integer,1000}}`, or the second after a name, as
        // in `{test,is_lt,{f,3},[...]}`. Label 0 stands for raising an exception rather than branching
        const target = term.match(/^\{\w+,(?:[^{},]+,)?\{f,([1-9]\d*)\}/)?.[1];
        if (target === undefined) return {};
        return jumps.has(opcode) ? jumpTo(label(target)) : branchTo(label(target));
    }
}
