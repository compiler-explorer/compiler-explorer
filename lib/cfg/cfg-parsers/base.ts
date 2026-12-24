// Copyright (c) 2023, Compiler Explorer Authors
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

import _ from 'underscore';

import type {AsmResultLabel} from '../../../types/asmresult/asmresult.interfaces.js';
import {EdgeColor} from '../../../types/compilation/cfg.interfaces.js';
import {CompilationResult} from '../../../types/compilation/compilation.interfaces.js';
import type {ResultLineSource} from '../../../types/resultline/resultline.interfaces.js';
import {logger} from '../../logger.js';
import {BaseInstructionSetInfo, InstructionType} from '../instruction-sets/base.js';
import {findJumpTables, JumpTable, resolveIndirectJumps} from '../jump-tables.js';

export type Range = {
    start: number;
    end: number;
};

export type BBRange = {
    nameId: string;
    start: number;
    end: number;
    actionPos: number[];
};

export type CanonicalBB = {
    nameId: string;
    start: number;
    end: number;
};

export type Node = {
    id: string;
    label: string;
};

export type Edge = {
    from: string;
    to: string;
    arrows: string;
    color: EdgeColor;
};

export type AssemblyLine = {
    text: string;
    source?: ResultLineSource | undefined;
    // Only disassembled binaries have addresses
    address?: number;
    labels?: AsmResultLabel[];
};

type BinaryLine = AssemblyLine & {address: number};

// GNU as numeric local labels never name a function. GCC puts one on MIPS PIC calls for their R_MIPS_JALR
// relocation, e.g. `1:      jalr    $25`
function isNumericLabel(text: string) {
    return /^\d+:/.test(text);
}

// objdump follows a direct branch's target address with the symbol it falls in, e.g. `jge 116d <f(int)+0x3d>`,
// and on AArch64 sometimes a comment, e.g. `b.ne 14 <f(int)+0x14>  // b.any`. llvm-objdump writes the address
// with 0x. The symbol can be any demangled name, so classifying an instruction has to ignore it: `call 1139
// <f(int, b)>` isn't a branch for `b`
const binarySymbolAnnotation = /\s*<.*>(?:\s*\/\/.*)?\s*$/;
const binaryAnnotatedAddress = /[\s,](?:0x)?([\da-f]+)\s+<.*>(?:\s*\/\/.*)?\s*$/i;
// Alignment the assembler pads with, at a function's end and before branch targets, e.g.
// `data16 cs nop WORD PTR [rax+rax*1+0x0]`
const binaryPadding = /^\s*(?:(?:data16|addr32|[c-gs]s|rex\.?\w*)\s+)*(?:c\.)?nop\w*\b|^\s*xchg\s+%?ax,\s*%?ax\s*$/i;
// In an object file objdump lists each relocation after the instruction it patches, e.g. `R_X86_64_PLT32 g(int)-0x4`
const binaryRelocation = /^\s*R_[\dA-Z_]+\b/;

export class BaseCFGParser {
    // By the label of each block they list
    private readonly jumpTables = new Map<string, JumpTable[]>();

    static get key() {
        return 'base';
    }

    constructor(public readonly instructionSetInfo: BaseInstructionSetInfo) {}

    public filterData(assembly: AssemblyLine[]): AssemblyLine[] {
        const jmpLabelRegex = /[.$]L\d+:/;
        const isCode = (x: AssemblyLine) =>
            x?.text && (x.source !== null || jmpLabelRegex.test(x.text) || this.isFunctionName(x));
        return this.filterTextSection(assembly).map(_.clone).filter(isCode);
    }

    // Leaves out the jump tables, which aren't code, and keeps every label they list
    public extractJumpTables(asm: AssemblyLine[]): AssemblyLine[] {
        const tableLines = new Set<number>();
        for (const table of findJumpTables(asm, this.instructionSetInfo.localLabelPrefixes)) {
            for (let line = table.start; line < table.end; line++) tableLines.add(line);
            for (const target of table.targets) {
                const tables = this.jumpTables.get(`${target}:`);
                if (tables) tables.push(table);
                else this.jumpTables.set(`${target}:`, [table]);
            }
        }
        if (tableLines.size === 0) return asm;
        return asm
            .filter((_line, i) => !tableLines.has(i))
            .map(line => {
                const label = line.text.split(/\s/, 1)[0];
                // Without a null source, filterData keeps even the labels it doesn't know, e.g. clang's `.Ltmp4`
                return this.jumpTables.has(label) ? {text: label} : line;
            });
    }

    public splitToFunctions(asmArr: AssemblyLine[]): Range[] {
        if (asmArr.length === 0) return [];
        const result: Range[] = [];
        let cur = 1;
        const last = asmArr.length;
        const fnRange: Range = {start: 0, end: 0};
        while (cur !== last) {
            if (this.isFunctionEnd(asmArr[cur].text)) {
                fnRange.end = cur;
                if (fnRange.end > fnRange.start + 1) result.push(_.clone(fnRange));
                fnRange.start = cur;
            }
            ++cur;
        }

        fnRange.end = last;
        if (fnRange.end > fnRange.start + 1) result.push(_.clone(fnRange));
        return result;
    }

    protected getBbId(firstInst: string): string {
        return firstInst;
    }

    protected getBbFirstInstIdx(firstLine: number) {
        //inst is expected to be .L*: where * in 1,2,...
        return firstLine + 1;
    }

    protected splitToBasicBlocks(asmArr: AssemblyLine[], range: Range) {
        let cur = range.start;
        const last = range.end;
        if (cur === last) return [];
        const functionName = asmArr[cur].text;
        ++cur;

        let rangeBb: BBRange = {nameId: functionName, start: cur, end: 0, actionPos: []};
        const result: BBRange[] = [];

        const newRangeWith = (oldRange: BBRange, nameId: string, start: number) => ({
            nameId: nameId,
            start: start,
            actionPos: [],
            end: oldRange.end,
        });

        while (cur < last) {
            const inst = asmArr[cur].text;
            const prevInst = asmArr[cur - 1] ? asmArr[cur - 1].text : '';
            if (this.isBasicBlockEnd(inst, prevInst)) {
                rangeBb.end = cur;
                result.push(_.clone(rangeBb));
                rangeBb = newRangeWith(rangeBb, this.getBbId(inst), this.getBbFirstInstIdx(cur));
            } else if (this.instructionSetInfo.isJmpInstruction(inst)) {
                const endsAfterDelaySlot =
                    this.instructionSetInfo.hasDelaySlot(inst) &&
                    cur + 1 < last &&
                    !this.isBasicBlockEnd(asmArr[cur + 1].text, inst);
                rangeBb.actionPos.push(endsAfterDelaySlot ? cur + 1 : cur);
            }
            ++cur;
        }

        rangeBb.end = last;
        result.push(_.clone(rangeBb));
        return result;
    }

    protected isFunctionName(line: AssemblyLine) {
        const text = line.text.trim();
        return (!this.isLocalLabelOrDirective(text) && !isNumericLabel(text)) || line.text.startsWith('.omp_');
    }

    protected isLocalLabelOrDirective(text: string) {
        return this.instructionSetInfo.localLabelPrefixes.some(prefix => text.startsWith(prefix));
    }

    public async processFuncNames(code: AssemblyLine[], fullRes?: CompilationResult): Promise<AssemblyLine[]> {
        return code;
    }

    protected getAsmDirective(txt: string) {
        const pattern = /^\s*(\.[^ L]\S*)/;
        const match = txt.match(pattern);
        if (match !== null) {
            return match[1];
        }
        return null;
    }

    protected filterTextSection(data: AssemblyLine[]): AssemblyLine[] {
        let useCurrentSection = true;
        const result: AssemblyLine[] = [];
        for (const i in data) {
            const x = data[i];
            const directive = this.getAsmDirective(x.text);
            if (directive != null) {
                if (directive === '.text' || directive === '.data') {
                    useCurrentSection = directive === '.text';
                } else if (directive === '.section') {
                    // Only patttern match for now.
                    // Extracting section name would require adjusting demangling code
                    // as demangled name could contain various symbols including ','.
                    useCurrentSection = /\.section\s*"?\.text/.test(x.text);
                } else if (useCurrentSection) {
                    result.push(x);
                }
            } else if (useCurrentSection) {
                result.push(x);
            }
        }
        return result;
    }

    protected isFunctionEnd(x: string) {
        return (
            x[0] !== ' ' &&
            (!this.isLocalLabelOrDirective(x) || x.startsWith('.omp_')) &&
            !isNumericLabel(x) &&
            x.includes(':')
        );
    }

    protected isBasicBlockEnd(inst: string, prevInst: string) {
        return this.isLocalLabelOrDirective(inst) || prevInst.includes(' ret');
    }

    protected extractJmpTargetName(inst: string) {
        return inst.match(/[.$]L\d+/) + ':';
    }

    protected extractNodeIdFromInst(inst: string) {
        return inst;
    }

    protected extractAltJmpTargetName(asmArr: AssemblyLine[], bbIdx: number, arrBB: CanonicalBB[]): string {
        const hasName = (asmArr: AssemblyLine[], cbb: CanonicalBB) => {
            const asm = asmArr[cbb.end];
            return asm ? this.isBasicBlockEnd(asm.text, '') : false;
        };

        const generateName = (name: string, suffix: number) => {
            const pos = name.indexOf(this.getLabelSeparator());
            if (pos === -1) return `${name + this.getLabelSeparator() + suffix}`;
            return name.substring(0, pos + 1) + suffix;
        };
        const bb = arrBB[bbIdx];
        if (hasName(asmArr, bb)) return asmArr[bb.end].text;
        const newBbName = generateName(bb.nameId, bb.end);
        // bbIdx can be the last canonical basic block in the function (e.g. when a
        // conditional jump is the final instruction and there's no fallthrough block
        // to rename). In that case there's nothing to point the "not taken" edge at,
        // so we still return a name for the edge but skip mutating a block that
        // doesn't exist. The layout code already ignores edges whose target isn't a
        // real node (see graph-layout-core.ts), so this degrades gracefully.
        if (arrBB[bbIdx + 1]) {
            arrBB[bbIdx + 1].nameId = newBbName;
        }
        return newBbName;
    }

    protected getLabelSeparator() {
        return '@';
    }

    // Names the block that starts at `start`, after a jump inside `basicBlock`
    protected getSplitBlockName(asmArr: AssemblyLine[], basicBlock: BBRange, start: number): string {
        return basicBlock.nameId + this.getLabelSeparator() + start;
    }

    protected splitToCanonicalBasicBlock(asmArr: AssemblyLine[], basicBlock: BBRange): CanonicalBB[] {
        const starts = basicBlock.actionPos.map(pos => pos + 1);
        // A jump that ends the block has nothing after it to split off
        if (starts[starts.length - 1] === basicBlock.end) starts.pop();
        starts.unshift(basicBlock.start);
        return starts.map((start, i) => ({
            nameId: i === 0 ? basicBlock.nameId : this.getSplitBlockName(asmArr, basicBlock, start),
            start,
            end: starts[i + 1] ?? basicBlock.end,
        }));
    }

    protected concatInstructions(asmArr: AssemblyLine[], first: number, last: number) {
        return asmArr
            .slice(first, last)
            .map(x => x.text)
            .join('\n');
    }

    protected makeNodes(asms: AssemblyLine[], arrOfCanonicalBasicBlock: CanonicalBB[]): Node[] {
        return arrOfCanonicalBasicBlock.map(e => ({
            id: e.nameId,
            label: `${e.nameId}${e.nameId.includes(':') ? '' : ':'}\n${this.concatInstructions(asms, e.start, e.end)}`,
        }));
    }

    protected makeEdges(asmArr: AssemblyLine[], arrOfCanonicalBasicBlock: CanonicalBB[]) {
        const edges: Edge[] = [];

        const setEdge = (sourceNode: string, targetNode: string, color: EdgeColor) => ({
            from: sourceNode,
            to: targetNode,
            arrows: 'to',
            color: color,
        });

        /* note: x.end-1 possible values:
            jmp .L*, {jne,je,jg,...} .L*, ret/rep ret, call and any other instruction that doesn't change control flow
        */

        for (const [i, x] of arrOfCanonicalBasicBlock.entries()) {
            const lastInst = asmArr[this.getBlockTerminatorIndex(asmArr, x)].text;
            switch (this.instructionSetInfo.getInstructionType(lastInst)) {
                case InstructionType.jmp: {
                    //we have to deal only with jmp destination, jmp instruction are always taken.
                    //edge from jump inst
                    const targetNode = this.extractJmpTargetName(lastInst);
                    edges.push(setEdge(x.nameId, targetNode, 'blue'));
                    break;
                }
                case InstructionType.conditionalJmpInst: {
                    //deal with : branch taken, branch not taken
                    const targetNode1 = this.extractJmpTargetName(lastInst);
                    edges.push(setEdge(x.nameId, targetNode1, 'green'));
                    const targetNode2 = this.extractAltJmpTargetName(asmArr, i, arrOfCanonicalBasicBlock);
                    edges.push(setEdge(x.nameId, targetNode2, 'red'));
                    break;
                }
                case InstructionType.notRetInst: {
                    //precondition: lastInst is not last instruction in asmArr (but it is in canonical basic block)
                    //note : asmArr[x.end] expected to be .L*:(name of a basic block)
                    //       this .L*: has to be exactly after the last instruction in the current canonical basic block
                    if (asmArr[x.end]) {
                        const targetNode = this.extractNodeIdFromInst(asmArr[x.end].text);
                        edges.push(setEdge(x.nameId, targetNode, 'grey'));
                    }
                    break;
                }
                case InstructionType.retInst: {
                    break;
                }
            }
        }
        logger.debug(edges);
        return edges;
    }

    // The instruction that decides where control goes after the block, which a delay slot may follow
    protected getBlockTerminatorIndex(asmArr: AssemblyLine[], bb: CanonicalBB) {
        const beforeLast = bb.end - 2;
        if (beforeLast >= bb.start && this.instructionSetInfo.hasDelaySlot(asmArr[beforeLast].text)) {
            return beforeLast;
        }
        return bb.end - 1;
    }

    // A disassembled binary has no compiler labels to split blocks on, only the function's own symbol, so blocks
    // start wherever a branch's target address lands instead
    protected generateBinaryFunctionCfg(code: AssemblyLine[], fn: Range) {
        const lines = code.slice(fn.start + 1, fn.end).filter((line): line is BinaryLine => line.address !== undefined);
        while (lines.length > 1 && binaryPadding.test(lines[lines.length - 1].text)) lines.pop();
        // A relocation is shown in its instruction's block, but has no part in control flow; on AArch64 it even
        // shares its instruction's address
        const insts = lines.flatMap((line, lineIndex) =>
            binaryRelocation.test(line.text) ? [] : [{...line, lineIndex}],
        );
        const lineIndexOf = (i: number) => insts[i]?.lineIndex ?? lines.length;
        const ops = insts.map(line => ({text: line.text.replace(binarySymbolAnnotation, '')}));
        const indexOfAddress = new Map(insts.map((line, i) => [line.address, i]));
        const getTargetIndex = (i: number) => {
            // A relocated branch's address is only a placeholder for the linker to fill in, e.g. a tail call to g()
            // shows as `jmp 9 <f(int)+0x9>`
            if (lineIndexOf(i + 1) - lineIndexOf(i) > 1) return undefined;
            const match = insts[i].text.match(binaryAnnotatedAddress);
            return match ? indexOfAddress.get(Number.parseInt(match[1], 16)) : undefined;
        };
        const isBranch = (type: InstructionType) =>
            type === InstructionType.jmp || type === InstructionType.conditionalJmpInst;

        const starts = new Set([0]);
        for (const [i, op] of ops.entries()) {
            const type = this.instructionSetInfo.getInstructionType(op.text);
            if (type === InstructionType.notRetInst) continue;
            starts.add(this.instructionSetInfo.hasDelaySlot(op.text) ? i + 2 : i + 1);
            const target = isBranch(type) ? getTargetIndex(i) : undefined;
            if (target !== undefined) starts.add(target);
        }
        const sortedStarts = [...starts].filter(i => i < insts.length).sort((a, b) => a - b);
        const blocks: CanonicalBB[] = sortedStarts.map((start, i) => ({
            // Named as the asm view's address column shows it
            nameId: i === 0 ? code[fn.start].text : insts[start].address.toString(16),
            start,
            end: sortedStarts[i + 1] ?? insts.length,
        }));
        const blockNameAt = new Map(blocks.map(bb => [bb.start, bb.nameId]));

        const edges: Edge[] = [];
        const addEdge = (from: string, to: string | undefined, color: EdgeColor) => {
            if (to !== undefined) edges.push({from, to, arrows: 'to', color});
        };
        for (const [i, bb] of blocks.entries()) {
            const terminator = this.getBlockTerminatorIndex(ops, bb);
            const targetIndex = getTargetIndex(terminator);
            const target = targetIndex === undefined ? undefined : blockNameAt.get(targetIndex);
            const next = blocks[i + 1]?.nameId;
            switch (this.instructionSetInfo.getInstructionType(ops[terminator].text)) {
                case InstructionType.jmp:
                    addEdge(bb.nameId, target, 'blue');
                    break;
                case InstructionType.conditionalJmpInst:
                    addEdge(bb.nameId, target, 'green');
                    addEdge(bb.nameId, next, 'red');
                    break;
                case InstructionType.notRetInst:
                    addEdge(bb.nameId, next, 'grey');
                    break;
            }
        }

        const reached = new Set(edges.map(edge => edge.to));
        const unreachablePadding = new Set(
            blocks
                .filter(
                    (bb, i) =>
                        i > 0 &&
                        !reached.has(bb.nameId) &&
                        insts.slice(bb.start, bb.end).every(line => binaryPadding.test(line.text)),
                )
                .map(bb => bb.nameId),
        );
        const keptBlocks = blocks
            .filter(bb => !unreachablePadding.has(bb.nameId))
            .map(bb => ({...bb, start: lineIndexOf(bb.start), end: lineIndexOf(bb.end)}));
        return {
            nodes: this.makeNodes(lines, keptBlocks),
            edges: edges.filter(edge => !unreachablePadding.has(edge.from)),
        };
    }

    public generateFunctionCfg(code: AssemblyLine[], fn: Range) {
        if (code.slice(fn.start + 1, fn.end).some(line => line.address !== undefined)) {
            return this.generateBinaryFunctionCfg(code, fn);
        }
        // Split fn to basic blocks by compiler-given labels
        const basicBlocks = this.splitToBasicBlocks(code, fn);
        // Split further, as a jump also ends a block
        const arrOfCanonicalBasicBlock = basicBlocks.flatMap(bb => this.splitToCanonicalBasicBlock(code, bb));
        const nodes = this.makeNodes(code, arrOfCanonicalBasicBlock);
        const edges = this.makeEdges(code, arrOfCanonicalBasicBlock);
        const tables = new Set(nodes.flatMap(node => this.jumpTables.get(node.id) ?? []));
        if (tables.size === 0) return {nodes, edges};
        const blocks = arrOfCanonicalBasicBlock.map(bb => ({...bb, jump: this.getBlockTerminatorIndex(code, bb)}));
        const jumps = resolveIndirectJumps(code, blocks, edges, [...tables]);
        return {
            nodes,
            edges: edges.flatMap(
                edge => jumps.get(edge.from)?.targets.map(target => ({...edge, to: `${target}:`})) ?? edge,
            ),
        };
    }

    public getFnName(code: AssemblyLine[], fn: Range) {
        return code[fn.start].text;
    }
}
