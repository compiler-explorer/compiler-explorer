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

import {GolangInstructionSetInfo} from '../instruction-sets/golang.js';
import {AssemblyLine, BaseCFGParser, Range} from './base.js';

// Each function starts at its TEXT pseudo-instruction, e.g. `TEXT main.main(SB), ABIInternal, $56-0`
const TEXT_RE = /^\s*TEXT\s+(.+?)\(SB\)/;
// The pseudo-labels GolangCompiler.convertNewGoL gives branch targets, e.g. `main_main_pc85:`
const LABEL_RE = /^\S.*_pc\d+(?:_\d+)?:$/;

export class GolangCFGParser extends BaseCFGParser {
    // convertNewGoL's labels on function entries, each mapped to the name the entry gets here
    private readonly entryLabels = new Map<string, string>();

    static override get key() {
        return 'golang';
    }

    // Whether this is gc's assembly listing, as opposed to a disassembled binary
    static isGcAssembly(asm: AssemblyLine[]) {
        return asm.some(line => TEXT_RE.test(line.text));
    }

    // Drops directives, and names every function's entry after the function. convertNewGoL only labels an entry that
    // something jumps back to. Go symbols always hold a dot and its labels never do, so these names are unique.
    override filterData(assembly: AssemblyLine[]) {
        const result: AssemblyLine[] = [];
        for (const line of assembly) {
            if (!line.text.trim() || /^\s*\./.test(line.text)) continue;
            const fn = line.text.match(TEXT_RE);
            if (fn) {
                const entry = `${fn[1]}:`;
                const label = result.at(-1)?.text;
                if (label && LABEL_RE.test(label)) {
                    this.entryLabels.set(label, entry);
                    result.pop();
                }
                result.push({text: entry});
            }
            result.push(line);
        }
        return result;
    }

    override splitToFunctions(asmArr: AssemblyLine[]): Range[] {
        const starts = asmArr.flatMap((line, i) => (TEXT_RE.test(line.text) ? [i - 1] : []));
        return starts.map((start, i) => ({start, end: starts[i + 1] ?? asmArr.length}));
    }

    protected override isBasicBlockEnd(inst: string) {
        return LABEL_RE.test(inst);
    }

    protected override extractJmpTargetName(inst: string) {
        const label = `${GolangInstructionSetInfo.getBranchTarget(inst)}:`;
        return this.entryLabels.get(label) ?? label;
    }

    // A function's last block often ends in a call that doesn't return, e.g. to runtime.panicBounds, and would
    // otherwise fall through into the next function's entry
    override generateFunctionCfg(code: AssemblyLine[], fn: Range) {
        const {nodes, edges} = super.generateFunctionCfg(code, fn);
        const ids = new Set(nodes.map(node => node.id));
        return {nodes, edges: edges.filter(edge => ids.has(edge.to))};
    }

    override getFnName(code: AssemblyLine[], fn: Range) {
        return code[fn.start].text.slice(0, -1).replace(/^[".]+/, '');
    }
}
