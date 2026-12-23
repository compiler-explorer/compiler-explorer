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
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

import {shortName} from '../../shared/benchmark-call-stacks.js';
import type {PerfFunction, PerfLine} from './quick-bench-perf.js';

// Splits a function's disassembly into basic blocks, runs of instructions with no jump into or out of the middle, and
// works out which of them to show: a function of any size has a few where the time goes and many that hardly run.

export type Instruction = Required<PerfLine> & {
    // Index into the function's lines.
    index: number;
};

export type BasicBlock = {
    // The address of its first instruction.
    id: string;
    instructions: Instruction[];
    // The share of the function's samples.
    percent: number;
    // Ends in a jump to an address that is only known as the program runs, such as a switch's.
    computedJump?: boolean;
};

// Where control goes from a block: to a jump's target, or on to the next block.
export type BlockEdge = {from: string; to: string; kind: 'taken' | 'not-taken' | 'always'};

export type BlockGraph = {blocks: BasicBlock[]; edges: BlockEdge[]};

type Flow = 'on' | 'end' | 'always' | 'maybe';

const PREFIXES = /^(?:(?:bnd|notrack|rep\w*|data16|addr32|[c-gs]s)\s+)+/;
const COMMENT = /\s+(?:# |\/\/).*$/;
const TARGET = /(?:^|[\s,])(?:0x)?([\da-f]+)(?:\s+<.*>)?$/;
const PADDING = /^(?:(?:data16|addr32|[c-gs]s)\s+)*(?:nop\w*|int3)\b|^xchg\s+%?ax,\s*%?ax$/;

// x86 and AArch64, in either of x86's syntaxes.
function flowOf(text: string): Flow {
    const op = text.replace(PREFIXES, '').split(/[\s,]/, 1)[0];
    if (/^(?:jmpq?|b|br|braaz?|brabz?)$/.test(op)) return 'always';
    if (/^(?:j[a-z]+|loop\w*|bc?\.[a-z]+|cbn?z|tbn?z)$/.test(op)) return 'maybe';
    if (/^(?:ret[a-z]*|ud[0-9f][a-z]*|hlt|brk)$/.test(op)) return 'end';
    return 'on';
}

function targetOf(text: string): string | undefined {
    const operands = text
        .replace(PREFIXES, '')
        .replace(COMMENT, '')
        .trim()
        .replace(/^\S+\s*/, '');
    return TARGET.exec(operands)?.[1];
}

export function basicBlocks(fn: PerfFunction): BlockGraph {
    const all = fn.lines.flatMap(({address, percent, text}, index) =>
        address === undefined ? [] : [{address, percent: percent ?? 0, text, index}],
    );
    const jumpedTo = new Set(all.map(({text}) => (flowOf(text) === 'on' ? undefined : targetOf(text))));
    const isIdlePadding = ({text, percent}: Instruction) => PADDING.test(text) && percent === 0;
    while (all.length > 1 && isIdlePadding(all[all.length - 1]) && !jumpedTo.has(all[all.length - 1].address)) {
        all.pop();
    }
    if (all.length === 0) return {blocks: [], edges: []};
    const at = new Map(all.map(({address}, i) => [address, i]));
    const flows = all.map(({text}) => flowOf(text));
    const targets = all.map(({text}, i) =>
        flows[i] === 'always' || flows[i] === 'maybe' ? targetOf(text) : undefined,
    );
    const starts = new Set([0]);
    for (const [i, flow] of flows.entries()) {
        if (flow === 'on') continue;
        if (i + 1 < all.length) starts.add(i + 1);
        const target = at.get(targets[i] ?? '');
        if (target !== undefined) starts.add(target);
    }
    const sorted = [...starts].sort((a, b) => a - b);
    const blocks: BasicBlock[] = [];
    const edges: BlockEdge[] = [];
    for (const [i, start] of sorted.entries()) {
        const end = sorted[i + 1] ?? all.length;
        const instructions = all.slice(start, end);
        const id = all[start].address;
        const last = end - 1;
        const next = all[end]?.address;
        const flow = flows[last];
        const target = targets[last];
        blocks.push({
            id,
            instructions,
            percent: instructions.reduce((sum, {percent}) => sum + percent, 0),
            ...(flow === 'always' && target === undefined ? {computedJump: true} : {}),
        });
        // A jump out of the function has nowhere to go here.
        if (target !== undefined && at.has(target)) {
            edges.push({from: id, to: target, kind: flow === 'maybe' ? 'taken' : 'always'});
        }
        if (next !== undefined && (flow === 'maybe' || flow === 'on')) {
            edges.push({from: id, to: next, kind: flow === 'maybe' ? 'not-taken' : 'always'});
        }
    }
    // What pads the code up to a jump's target only counts if something runs it.
    const reached = new Set(edges.map(({to}) => to));
    const dropped = new Set(
        blocks
            .slice(1)
            .filter(({id, instructions}) => !reached.has(id) && instructions.every(isIdlePadding))
            .map(({id}) => id),
    );
    return {
        blocks: blocks.filter(({id}) => !dropped.has(id)),
        edges: edges.filter(({from}) => !dropped.has(from)),
    };
}

// In percent of the function's samples. A block with less isn't where the time goes.
const HOT = 1;
// A function with no more blocks than this is shown whole.
const FEW = 12;
// With less of the samples than this in hot blocks, the time is spread thin, and the biggest blocks are shown anyway.
const MOST_OF_IT = 50;
// In percent. Blocks with more than this between them aren't cold, however little each has.
const COLD = 5;

export type ShownBlock =
    | {id: string; kind: 'hot' | 'cold'; block: BasicBlock}
    // Several blocks in one box, which each have little of the time. `cold` if they have little between them too.
    | {id: string; kind: 'folded'; blocks: BasicBlock[]; percent: number; cold: boolean};

export type ShownGraph = {nodes: ShownBlock[]; edges: BlockEdge[]; foldable: boolean};

function hotBlocks(blocks: BasicBlock[]): Set<string> {
    const biggest = blocks.filter(({percent}) => percent > 0).sort((a, b) => b.percent - a.percent);
    let hot = biggest.filter(({percent}) => percent >= HOT);
    if (hot.reduce((sum, {percent}) => sum + percent, 0) < MOST_OF_IT)
        hot = biggest.slice(0, Math.max(FEW, hot.length));
    return new Set(hot.map(({id}) => id));
}

/**
 * What to draw: the function's first block, those where the time goes and the single cold ones between two of those.
 * The rest are folded together, each group that is connected in one box, unless `all` are wanted or the group has one of
 * the `opened` blocks.
 */
export function foldBlocks(
    {blocks, edges}: BlockGraph,
    all = false,
    opened: ReadonlySet<string> = new Set(),
): ShownGraph {
    const hot = hotBlocks(blocks);
    const kept = new Set([...hot, ...blocks.slice(0, 1).map(({id}) => id)]);
    const after = new Set(edges.filter(({from}) => hot.has(from)).map(({to}) => to));
    const before = new Set(edges.filter(({to}) => hot.has(to)).map(({from}) => from));
    for (const {id} of blocks) if (after.has(id) && before.has(id)) kept.add(id);

    const neighbors = new Map<string, string[]>(blocks.map(({id}) => [id, []]));
    for (const {from, to} of edges) {
        neighbors.get(from)?.push(to);
        neighbors.get(to)?.push(from);
    }
    // The groups that would be folded, by the block each one starts at.
    const groupOf = new Map<string, string>();
    for (const {id} of blocks) {
        if (kept.has(id) || groupOf.has(id)) continue;
        const waiting = [id];
        groupOf.set(id, id);
        for (let at = waiting.pop(); at !== undefined; at = waiting.pop()) {
            for (const next of neighbors.get(at)!) {
                if (kept.has(next) || groupOf.has(next)) continue;
                groupOf.set(next, id);
                waiting.push(next);
            }
        }
    }
    const members = new Map<string, BasicBlock[]>();
    for (const block of blocks) {
        const group = groupOf.get(block.id);
        if (group === undefined) continue;
        const list = members.get(group);
        if (list) list.push(block);
        else members.set(group, [block]);
    }
    // Those with no link to one another, such as the cases of a switch, go together if there are many.
    const alone = [...members.values()].filter(group => group.length === 1).flat();
    if (alone.length > FEW) {
        for (const {id} of alone) {
            members.delete(id);
            groupOf.set(id, alone[0].id);
        }
        members.set(alone[0].id, alone);
    }
    const foldable = blocks.length > FEW && [...members.values()].some(group => group.length > 1);
    const folds = new Set(
        [...members.values()].filter(
            group => foldable && !all && group.length > 1 && !group.some(({id}) => opened.has(id)),
        ),
    );

    const shownAs = new Map<string, string>();
    const nodes: ShownBlock[] = [];
    for (const block of blocks) {
        const {id} = block;
        const group = members.get(groupOf.get(id) ?? '');
        if (!group || !folds.has(group)) {
            shownAs.set(id, id);
            nodes.push({id, kind: hot.has(id) ? 'hot' : 'cold', block});
            continue;
        }
        const folded = `folded ${group[0].id}`;
        shownAs.set(id, folded);
        if (id === group[0].id) {
            const percent = group.reduce((sum, member) => sum + member.percent, 0);
            nodes.push({id: folded, kind: 'folded', blocks: group, percent, cold: percent < COLD});
        }
    }
    const shownEdges = new Map<string, BlockEdge>();
    for (const {from, to, kind} of edges) {
        const [a, b] = [shownAs.get(from)!, shownAs.get(to)!];
        // Jumps among folded blocks don't show.
        if (a === b && a.startsWith('folded ')) continue;
        // Out of a folded box go the ways of several jumps, so what one of them did says little.
        const edge = {from: a, to: b, kind: a.startsWith('folded ') ? ('always' as const) : kind};
        const key = `${a}\n${b}`;
        if (!shownEdges.has(key)) shownEdges.set(key, edge);
        // Both ways out of a block lead to the same box.
        else if (shownEdges.get(key)!.kind !== edge.kind) shownEdges.set(key, {...edge, kind: 'always'});
    }
    return {nodes, edges: [...shownEdges.values()], foldable};
}

// Runs of unsampled instructions longer than this are cut to one row.
const MOST_COLD = 3;

export type BlockRow = Instruction | {skipped: number; index: number};

const CALL = /^(?:call\w*|blr?|blx)\b/;

/**
 * A block's instructions, without most of those that got no samples. Its last, which is where it leaves, stays, and so do
 * those that can be why another has samples: a call, and the one before, whose time often shows on the next.
 */
export function blockRows({instructions}: BasicBlock): BlockRow[] {
    const rows: BlockRow[] = [];
    const last = instructions.length - 1;
    const stays = (i: number) =>
        instructions[i].percent > 0 ||
        instructions[i + 1].percent > 0 ||
        CALL.test(instructions[i].text.replace(PREFIXES, ''));
    for (let i = 0; i <= last; ) {
        let end = i;
        while (end < last && !stays(end)) end++;
        if (end - i > MOST_COLD) {
            rows.push({skipped: end - i, index: instructions[i].index});
            i = end;
        } else rows.push(instructions[i++]);
    }
    return rows;
}

// What an instruction refers to by an address and `<a name>`, and the code before that. There may be a comment after it.
// One expression for all of it would take minutes for a name of a hundred thousand characters.
function symbolIn(text: string): {code: string; name: string} | undefined {
    const address = /(?:^|\s)(?:0x)?[\da-f]+\s+</.exec(text);
    if (!address) return undefined;
    const start = address.index + address[0].length;
    for (let end = text.indexOf('>', start + 1); end >= 0; end = text.indexOf('>', end + 1)) {
        const after = text.slice(end + 1, end + 20).trimStart();
        if (after === '' || after.startsWith('#') || after.startsWith('//'))
            return {code: text.slice(0, address.index), name: text.slice(start, end)};
    }
    return undefined;
}

/** An instruction's text for a box: jumps by their address alone, calls by the function's short name. */
export function briefly(text: string): string {
    const symbol = symbolIn(text);
    const flow = flowOf(text);
    const spaced = (code: string) => code.replace(/\s+/g, ' ').trim();
    if (!symbol) return spaced(text.replace(/\s+#\s.*$/, ''));
    if (flow === 'always' || flow === 'maybe') {
        const inside = /\+0x[\da-f]+$/.test(symbol.name);
        return inside ? spaced(text.replace(/\s*<.*$/, '')) : `${spaced(symbol.code)} ${shortName(symbol.name)}`;
    }
    return /^(?:call|bl)/.test(symbol.code)
        ? `${spaced(symbol.code)} ${shortName(symbol.name)}`
        : spaced(text.replace(/\s+#\s.*$/, ''));
}
