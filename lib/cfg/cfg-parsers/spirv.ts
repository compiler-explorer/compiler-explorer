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
import {BytecodeCFGParser, Instruction, jumpTo, NamedRange, switchTo} from './bytecode.js';

const terminators = new Set([
    'OpReturn',
    'OpReturnValue',
    'OpKill',
    'OpUnreachable',
    'OpTerminateInvocation',
    'OpIgnoreIntersectionKHR',
    'OpTerminateRayKHR',
    'OpEmitMeshTasksEXT',
    'OpAbortKHR',
]);

// `spirv-dis` output
export class SpirvCFGParser extends BytecodeCFGParser {
    protected override findFunctions(code: AssemblyLine[]): NamedRange[] {
        const names = this.getNames(code);
        const functions: NamedRange[] = [];
        let current: NamedRange | undefined;
        for (const [i, {text}] of code.entries()) {
            const id = text.match(/^\s*(%\S+) = OpFunction\s/)?.[1];
            if (id) {
                current = {name: names.get(id) ?? id, start: i + 1, end: code.length};
            } else if (current && /^\s*OpFunctionEnd\b/.test(text)) {
                functions.push({...current, end: i});
                current = undefined;
            }
        }
        return functions;
    }

    // Best first: the name of an entry point, then of a linked symbol, then one that's just for debugging
    private getNames(code: AssemblyLine[]) {
        const patterns = [
            /^\s*OpName (?<id>%\S+) "(?<name>[^"]+)"/,
            /^\s*OpDecorate (?<id>%\S+) LinkageAttributes "(?<name>[^"]+)"/,
            /^\s*OpEntryPoint \w+ (?<id>%\S+) "(?<name>[^"]+)"/,
        ];
        const names = new Map<string, string>();
        for (const pattern of patterns) {
            for (const {text} of code) {
                const groups = text.match(pattern)?.groups;
                if (groups) names.set(groups.id, groups.name);
            }
        }
        return names;
    }

    protected override formatLabel(label: string) {
        return `${label} = OpLabel`;
    }

    protected override parseInstructions(lines: string[]): Instruction[] {
        const instructions: Instruction[] = [];
        let labels: string[] | undefined;
        for (const line of lines) {
            const text = line.trim();
            const label = text.match(/^(%\S+) = OpLabel\b/)?.[1];
            if (label) {
                labels = [...(labels ?? []), label];
            } else if (text && (labels || instructions.length > 0)) {
                instructions.push({text, labels, ...this.getFlow(text)});
                labels = undefined;
            }
        }
        return instructions;
    }

    private getFlow(text: string): Pick<Instruction, 'branches' | 'next'> {
        const [opcode, ...operands] = text.split(/\s+/);
        const ids = operands.filter(operand => operand.startsWith('%'));
        switch (opcode) {
            case 'OpBranch':
                return jumpTo(ids[0]);
            case 'OpBranchConditional':
                return {
                    branches: [
                        {to: ids[1], color: 'green'},
                        {to: ids[2], color: 'red'},
                    ],
                    next: null,
                };
            case 'OpSwitch':
                return switchTo(ids.slice(1));
        }
        return terminators.has(opcode) ? {next: null} : {};
    }
}
