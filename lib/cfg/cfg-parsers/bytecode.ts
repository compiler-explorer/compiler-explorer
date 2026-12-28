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

import _ from 'underscore';

import {EdgeColor} from '../../../types/compilation/cfg.interfaces.js';
import {AssemblyLine, BaseCFGParser, Edge, Node, Range} from './base.js';

export type NamedRange = Range & {name: string};

export type Branch = {to: string; color: EdgeColor};

export type Instruction = {
    // As shown in its block. Can span lines
    text: string;
    // Labels on this instruction. A branch can refer to it by any of them, or by its address
    labels?: string[];
    address?: string;
    branches?: Branch[];
    // Colour of the edge to the next instruction, null if control never gets there. Left out when the instruction has
    // no say in control flow
    next?: EdgeColor | null;
    // Where an exception thrown here is caught
    handlers?: string[];
};

type ParsedFunction = NamedRange & {instructions: Instruction[]};

export function jumpTo(to: string): Pick<Instruction, 'branches' | 'next'> {
    return {branches: [{to, color: 'blue'}], next: null};
}

export function branchTo(to: string): Pick<Instruction, 'branches' | 'next'> {
    return {branches: [{to, color: 'green'}], next: 'red'};
}

// Same colours as an LLVM invoke's normal and unwind destinations
export function setHandler(to: string): Pick<Instruction, 'branches' | 'next'> {
    return {branches: [{to, color: 'grey'}], next: 'green'};
}

export function switchTo(targets: string[], next: EdgeColor | null = null): Pick<Instruction, 'branches' | 'next'> {
    return {branches: targets.map(to => ({to, color: 'blue'})), next};
}

function getTargets({branches = [], handlers = []}: Instruction) {
    return [...branches.map(({to}) => to), ...handlers];
}

/**
 * For bytecodes and intermediate languages, where unlike in assembly a branch can have any number of targets and names
 * them explicitly. Subclasses find the functions and say what each instruction does, and blocks and edges follow.
 */
export abstract class BytecodeCFGParser extends BaseCFGParser {
    protected abstract findFunctions(code: AssemblyLine[]): NamedRange[];

    protected abstract parseInstructions(lines: string[]): Instruction[];

    protected formatLabel(label: string) {
        return `${label}:`;
    }

    override filterData(assembly: AssemblyLine[]) {
        return assembly;
    }

    override splitToFunctions(code: AssemblyLine[]): ParsedFunction[] {
        const timesSeen = new Map<string, number>();
        const functions: ParsedFunction[] = [];
        for (const fn of this.findFunctions(code)) {
            const instructions = this.parseInstructions(code.slice(fn.start, fn.end).map(line => line.text));
            if (instructions.length === 0) continue;
            const count = (timesSeen.get(fn.name) ?? 0) + 1;
            timesSeen.set(fn.name, count);
            functions.push({...fn, name: count === 1 ? fn.name : `${fn.name} (${count})`, instructions});
        }
        return functions;
    }

    override getFnName(code: AssemblyLine[], fn: ParsedFunction) {
        return fn.name;
    }

    override generateFunctionCfg(code: AssemblyLine[], {name, instructions}: ParsedFunction) {
        const indexOf = new Map<string, number>();
        for (const [i, {labels, address}] of instructions.entries()) {
            for (const label of labels ?? []) indexOf.set(label, i);
            if (address !== undefined) indexOf.set(address, i);
        }

        const starts = new Set([0]);
        for (const [i, instruction] of instructions.entries()) {
            if (instruction.next !== undefined) starts.add(i + 1);
            if (i > 0 && !_.isEqual(instruction.handlers, instructions[i - 1].handlers)) starts.add(i);
            for (const target of getTargets(instruction)) {
                const index = indexOf.get(target);
                if (index !== undefined) starts.add(index);
            }
        }
        const sortedStarts = [...starts].filter(i => i < instructions.length).sort((a, b) => a - b);

        const idOf = new Map(
            sortedStarts.map(start => {
                const {labels, address} = instructions[start];
                // The colon keeps a function called `a` apart from a block called `a`
                return [start, start === 0 ? `${name}:` : (labels?.[0] ?? address ?? `${name}@${start}`)];
            }),
        );
        const idOfTarget = (target: string) => {
            const index = indexOf.get(target);
            return index === undefined ? undefined : idOf.get(index);
        };

        const nodes: Node[] = [];
        const edges: Edge[] = [];
        for (const [i, start] of sortedStarts.entries()) {
            const end = sortedStarts[i + 1] ?? instructions.length;
            const block = instructions.slice(start, end);
            const id = idOf.get(start)!;
            nodes.push({id, label: this.makeBlockText(id, block, start === 0)});

            const targets = new Set<string>();
            const addEdge = (to: string | undefined, color: EdgeColor) => {
                if (to === undefined || targets.has(to)) return;
                targets.add(to);
                edges.push({from: id, to, arrows: 'to', color});
            };
            const {branches, next = 'grey'} = block[block.length - 1];
            for (const branch of branches ?? []) addEdge(idOfTarget(branch.to), branch.color);
            if (next !== null) addEdge(idOf.get(end), next);
            for (const handler of block.flatMap(instruction => instruction.handlers ?? [])) {
                addEdge(idOfTarget(handler), 'grey');
            }
        }
        return {nodes, edges};
    }

    private makeBlockText(id: string, block: Instruction[], isEntry: boolean) {
        const texts = block.map(({text}) => text.split('\n'));
        const indent = texts
            .flat()
            .filter(line => line.trim())
            .reduce((min, line) => Math.min(min, line.search(/\S/)), Infinity);

        const isLabelled = !isEntry && block[0].labels?.[0] === id;
        // An entry block's id ends in a colon
        const shownLabel = isEntry ? id.slice(0, -1) : id;
        const lines = [isEntry ? id : isLabelled ? this.formatLabel(id) : `${id}:`];
        for (const [i, {labels = []}] of block.entries()) {
            for (const label of labels) {
                if (i > 0 || label !== shownLabel) lines.push(this.formatLabel(label));
            }
            for (const line of texts[i]) lines.push(line.slice(indent).trimEnd());
        }
        return lines.join('\n');
    }

    // Drops what pads the end of a function, except for what control can reach
    protected trimPadding(instructions: Instruction[], isPadding: (instruction: Instruction) => boolean) {
        let end = instructions.length;
        while (end > 1 && isPadding(instructions[end - 1])) end--;

        const targets = new Set(instructions.slice(0, end).flatMap(getTargets));
        const lastTarget = instructions.findLastIndex(
            ({labels, address}) =>
                labels?.some(label => targets.has(label)) || (address !== undefined && targets.has(address)),
        );
        end = Math.max(end, lastTarget + 1);
        while (end < instructions.length && instructions[end - 1].next !== null) end++;
        return instructions.slice(0, end);
    }
}
