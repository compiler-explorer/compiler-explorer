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

import type {AssemblyLine, CanonicalBB, Edge} from './cfg-parsers/base.js';

// A switch reads the address it jumps to from a table of labels, and so does a computed goto:
//
//         jmp     [QWORD PTR .L4[0+rdi*8]]        lea     rdx, [rip + .LJTI0_0]
// .L4:                                            movsxd  rcx, dword ptr [rdx + 4*rcx]
//         .quad   .L9                             add     rcx, rdx
//         .quad   .L8                             jmp     rcx
export type JumpTable = {
    name: string;
    targets: string[];
    // Its first line, which holds its label, and the line after its last entry
    start: number;
    end: number;
};

const labelDefinition = /^([^\s\d#@/;].*?):(?:\s|$)/;
// GCC's `1:      jalr    $25` on MIPS
const numericLabel = /^\d+:/;
const instruction = /^\s+[a-z]/i;
// `.quad .L8`, `.long .LBB0_3-.LJTI0_0`, `.byte (.L8 - .Lrtx4) / 4`
const tableEntry = /^\s*\.(?:[1248]?byte|[dx]?word|gpd?word|quad|long|short|hword|half)\s+\(*([.$][\w$.]+)/;

function getLabels({labels = []}: AssemblyLine): string[] {
    return labels.map(label => label.target ?? label.name);
}

// Finds the data that lists labels of code and that an instruction refers to. The debug info lists labels too, but no
// instruction refers to it
export function findJumpTables(asm: AssemblyLine[], localLabelPrefixes: string[]): JumpTable[] {
    const tables: JumpTable[] = [];
    const codeLabels = new Set<string>();
    const usedLabels = new Set<string>();
    let labels: string[] = [];
    let lastLabel: {name: string; line: number} | undefined;
    for (const [i, line] of asm.entries()) {
        const name = line.text.match(labelDefinition)?.[1];
        const target = line.text.match(tableEntry)?.[1];
        if (name !== undefined) {
            lastLabel = {name, line: i};
            // Data ahead of a function has labels too, but they don't mark its code
            if (localLabelPrefixes.some(prefix => name.startsWith(prefix))) labels.push(name);
            else labels = [];
        } else if (instruction.test(line.text)) {
            for (const label of labels) codeLabels.add(label);
            for (const label of getLabels(line)) usedLabels.add(label);
            labels = [];
            lastLabel = undefined;
        } else if (target && lastLabel) {
            if (tables.at(-1)?.start !== lastLabel.line) {
                tables.push({name: lastLabel.name, targets: [], start: lastLabel.line, end: i});
            }
            const table = tables[tables.length - 1];
            table.targets.push(target);
            table.end = i + 1;
            labels = [];
        }
    }
    for (const table of tables) {
        table.targets = [...new Set(table.targets)].filter(target => codeLabels.has(target));
    }
    // A single label is a function descriptor, in PowerPC's 64-bit ELFv1 ABI
    return tables.filter(table => table.targets.length > 1 && usedLabels.has(table.name));
}

// The table that a register or a stack slot has the address of, or something read from it or computed from it
type Values = Map<string, JumpTable>;

const operand = /(?:\([^)]*\)|\[[^\]]*\]|[^,([])+/g;
// GCC's name the variables: `movq    0(%rbp), %rax   #* o, o_442->m`
const comment = /\s(?:#|@|\/\/)(?:[\s,*].*)?$/;
// AT&T syntax has the destination last, and so have Arm, MIPS and RISC-V in a store
const attRegister = /%\w+(?![\w(])/;
const store = /^(?:s[dw]|str)$/;
// With two operands these also read their destination
const readsDestination = /^(?:add|sub|and|or|xor|sh[lr]|sa[lr])/;
const call = /^\s*(?:call[lq]?|jalr?|blx?)\s/;
const returnRegisters = ['rax', 'a0', '2', 'r0', 'x0'];
// On x86 these write rax and, unless they work on bytes, rdx without naming them
const multiplyOrDivide = /^\s*(?:i?(?:mul|div)[blq]?\s+[^,]+|cdq|cqo|cltd|cqto)$/;
const onBytes = /\b(?:i?(?:mul|div)b|byte|[a-d][lh]|[sd]il|[sb]pl|r\d+b)\b/i;

// `ecx` is part of `rcx`, `r8d` of `r8` and, on AArch64, `w9` of `x9`. A stack slot goes by its address: `-8(%rbp)`
function getPlace(name: string): string {
    return name
        .replace(/[\s%$*]/g, '')
        .replace(/^e([a-d]x|[sd]i|[sb]p)$/, 'r$1')
        .replace(/^(r\d+)d$/, '$1')
        .replace(/^w(\d+)$/, 'x$1');
}

function parseInstruction(text: string) {
    const code = text.replace(numericLabel, '').replace(comment, '');
    const [, mnemonic = '', rest = ''] = code.match(/^\s*(\S+)\s*(.*)$/) ?? [];
    return {code, mnemonic, operands: (rest.match(operand) ?? []).map(text => text.trim())};
}

function getTable(
    line: AssemblyLine,
    operands: string[],
    values: Values,
    tables: Map<string, JumpTable>,
): JumpTable | undefined {
    const label = getLabels(line).find(name => tables.has(name));
    if (label) return tables.get(label);
    for (const name of operands.flatMap(text => [text, ...(text.match(/\w+/g) ?? [])])) {
        const table = values.get(getPlace(name));
        if (table) return table;
    }
    return undefined;
}

function getUnnamedDestinations(text: string): string[] {
    if (call.test(text)) return returnRegisters;
    if (!multiplyOrDivide.test(text)) return [];
    return onBytes.test(text) ? ['rax'] : ['rax', 'rdx'];
}

function applyInstruction(line: AssemblyLine, values: Values, tables: Map<string, JumpTable>) {
    const {code, mnemonic, operands} = parseInstruction(line.text);
    const unnamed = getUnnamedDestinations(code);
    for (const register of unnamed) values.delete(register);
    if (unnamed.length > 0 || operands.length === 0) return;
    if (attRegister.test(code) || store.test(mnemonic)) operands.reverse();
    const [destination, ...sources] = operands;
    if (sources.length === 1 && readsDestination.test(mnemonic)) {
        // `xor eax, eax` reads nothing
        if (sources[0] === destination) sources.pop();
        else sources.push(destination);
    }
    const table = getTable(line, sources, values, tables);
    if (table) values.set(getPlace(destination), table);
    else values.delete(getPlace(destination));
}

// Follows the addresses of a function's tables through its registers and stack slots to the jumps that use them, and
// returns the table of each block that ends in such a jump
export function resolveIndirectJumps(
    asm: AssemblyLine[],
    // Each with the line of the jump it may end in, which a delay slot may follow
    blocks: (CanonicalBB & {jump: number})[],
    edges: Edge[],
    functionTables: JumpTable[],
): Map<string, JumpTable> {
    const tables = new Map(functionTables.map(table => [table.name, table]));
    const blockIndex = new Map(blocks.map((block, i) => [block.nameId, i]));
    const successors = blocks.map((): number[] => []);
    const unresolved = new Set<number>();
    for (const {from, to, color} of edges) {
        const source = blockIndex.get(from)!;
        const target = blockIndex.get(to);
        if (target !== undefined) successors[source].push(target);
        else if (color === 'blue') unresolved.add(source);
    }

    const resolved = new Map<string, JumpTable>();
    const visited = new Set<number>();
    // Starts at the function's entry, which ends up last. The other blocks are only there for those that no edge leads
    // to, after a jump that can't be resolved. One visit is enough: what a jump reads from a register is the same on
    // every way there
    const queue = blocks.map((_block, i) => ({i, entry: new Map() as Values})).reverse();
    while (queue.length > 0) {
        const {i, entry} = queue.pop()!;
        if (visited.has(i)) continue;
        visited.add(i);
        const {nameId, start, end, jump} = blocks[i];
        const values = new Map(entry);
        let table: JumpTable | undefined;
        for (const [offset, line] of asm.slice(start, end).entries()) {
            if (start + offset === jump && unresolved.has(i)) {
                table = getTable(line, parseInstruction(line.text).operands, values, tables);
            } else {
                applyInstruction(line, values, tables);
            }
        }
        if (table) {
            resolved.set(nameId, table);
            successors[i].push(...table.targets.flatMap(target => blockIndex.get(`${target}:`) ?? []));
        }
        for (const successor of successors[i]) queue.push({i: successor, entry: values});
    }
    return resolved;
}
