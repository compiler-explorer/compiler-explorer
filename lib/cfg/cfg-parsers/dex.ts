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

const multiLineDirective = /^\.(annotation|array-data|packed-switch|sparse-switch)\b/;

// Smali, as baksmali and d8 print it
export class DexCFGParser extends BytecodeCFGParser {
    protected override findFunctions(code: AssemblyLine[]): NamedRange[] {
        const hasManyClasses = code.filter(line => line.text.startsWith('.class ')).length > 1;
        const methods: NamedRange[] = [];
        let className = '';
        let start: number | undefined;
        for (const [i, {text}] of code.entries()) {
            if (text.startsWith('.class ')) {
                className = text.trim().split(/\s+/).at(-1)!;
            } else if (text.startsWith('.method ')) {
                start = i;
            } else if (text.startsWith('.end method') && start !== undefined) {
                // e.g. `.method static synthetic loop(I[I)I`
                const signature = code[start].text.match(/[^\s(]+\(.*$/)?.[0] ?? code[start].text;
                const name = hasManyClasses ? `${className}->${signature}` : signature;
                methods.push({name, start: start + 1, end: i});
                start = undefined;
            }
        }
        return methods;
    }

    protected override formatLabel(label: string) {
        return label;
    }

    protected override parseInstructions(lines: string[]): Instruction[] {
        const instructions: Instruction[] = [];
        const labelPositions = new Map<string, number>();
        const switchTargets = new Map<string, string[]>();
        const catches: {from: string; to: string; handler: string}[] = [];
        let labels: string[] = [];
        let address: string | undefined;

        for (let i = 0; i < lines.length; i++) {
            const text = lines[i].trim();
            if (/^:\S+$/.test(text)) {
                labels.push(text);
                labelPositions.set(text, instructions.length);
            } else if (text.startsWith('#@')) {
                address = text;
            } else if (multiLineDirective.test(text)) {
                const end = `.end ${text.match(multiLineDirective)![1]}`;
                const targets: string[] = [];
                while (++i < lines.length && lines[i].trim() !== end) {
                    // e.g. `:pswitch_25` or `0x61 -> :sswitch_12`
                    const target = lines[i].match(/(?:^|->)\s*(:\S+)\s*$/)?.[1];
                    if (target) targets.push(target);
                }
                // The labels are the data's, not the next instruction's
                for (const label of labels) switchTargets.set(label, targets);
                labels = [];
            } else if (text.startsWith('.catch')) {
                // e.g. `.catch Ljava/lang/Exception; {:try_start_2 .. :try_end_13} :catch_20`
                const match = text.match(/{(:\S+) \.\. (:\S+)}\s+(:\S+)/);
                if (match) catches.push({from: match[1], to: match[2], handler: match[3]});
            } else if (/^[a-z]/.test(text)) {
                instructions.push({text, labels, address});
                labels = [];
                address = undefined;
            }
        }

        for (const instruction of instructions)
            Object.assign(instruction, this.getFlow(instruction.text, switchTargets));
        for (const {from, to, handler} of catches) {
            for (const instruction of instructions.slice(labelPositions.get(from), labelPositions.get(to))) {
                instruction.handlers = [...(instruction.handlers ?? []), handler];
            }
        }
        return this.trimPadding(instructions, ({text, labels}) => text === 'nop' && !labels?.length);
    }

    private getFlow(text: string, switchTargets: Map<string, string[]>) {
        const opcode = text.split(/\s/, 1)[0];
        const target = text.slice(text.lastIndexOf(' ') + 1);
        if (opcode.endsWith('-switch')) return switchTo(switchTargets.get(target) ?? [], 'red');
        if (opcode.startsWith('if-')) return branchTo(target);
        if (/^goto(\/|$)/.test(opcode)) return jumpTo(target);
        if (opcode.startsWith('return') || opcode === 'throw') return {next: null};
        return {};
    }
}
