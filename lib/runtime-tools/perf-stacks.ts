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

import path from 'node:path';

import type {CallNode} from '../../shared/benchmark-call-stacks.js';
import type {StackFunction, StackNode} from '../../types/execution/perf-functions.interfaces.js';
import {parseTimeNs} from './perf-counters.js';
import type {InlinedFrame} from './perf-lines.js';

// Folds the call stacks perf recorded with the samples into one tree for the whole run and one for each benchmark.

// The biggest nodes of a tree that are sent, and the nodes that all the trees may have before that.
export const MAX_STACK_NODES = 1500;
export const MAX_BUILT_NODES = 100_000;
// A stack is followed this far in from the root. perf gives up to 127 frames, each with what is inlined there.
const MAX_STEPS = 400;

export type StackFrame = {dso: string; name: string; offset?: number};
// The frames go from the code that was running outwards to its callers.
export type StackSample = {tid: string; timeNs: number; frames: StackFrame[]};

const HEADER = /^\s*(\d+)\s+(\d+\.\d+):\s*$/;
// As in perf-functions.ts, a path can have brackets itself.
const FRAME = /^\s+[0-9a-f]+\s+(.*) \((\/.*?|[^()]*?)(?:\+0x([0-9a-f]+))?\)$/;

/**
 * Reads the output of `perf script --ns --no-inline -F tid,time,ip,sym,dso,dsoff` for samples with stacks: a line with
 * the thread and the time, then one for each frame. The same line gives the same frame object each time. Returns
 * undefined if a line is not in that form.
 */
export function parseStackSamples(text: string): StackSample[] | undefined {
    const samples: StackSample[] = [];
    const known = new Map<string, StackFrame>();
    let start = 0;
    // The text can be tens of megabytes, so it is not split into an array of lines.
    while (start < text.length) {
        const newline = text.indexOf('\n', start);
        const end = newline < 0 ? text.length : newline;
        const row = text.slice(start, end);
        start = end + 1;
        if (row.trim() === '') continue;
        let frame = known.get(row);
        if (!frame) {
            const header = HEADER.exec(row);
            if (header) {
                samples.push({tid: header[1], timeNs: parseTimeNs(header[2]), frames: []});
                continue;
            }
            const match = row.endsWith(')') ? FRAME.exec(row) : null;
            if (!match) return undefined;
            const [, symbol, object, offset] = match;
            frame = {
                dso: object.startsWith('/') ? path.basename(object) : object,
                name: symbol === '[unknown]' ? '' : symbol,
                ...(offset !== undefined && {offset: Number.parseInt(offset, 16)}),
            };
            known.set(row, frame);
        }
        const sample = samples.at(-1);
        if (!sample) return undefined;
        sample.frames.push(frame);
    }
    return samples;
}

// Google Benchmark's function that calls the benchmark. It and its callers are the same for every benchmark.
const HARNESS = 'benchmark::internal::BenchmarkInstance::Run(';

type TreeNode = {fn: number; line: number; samples: number; self: number; children: Map<string, TreeNode>};

export type FoldedTree = {
    // The biggest nodes, with functions by their index in `sentFunctions`.
    nodes: StackNode[];
    // All of the tree, with functions by their index in `allFunctions`.
    roots: CallNode[];
};

export type FoldedStacks = {
    // Only those that are in some of the nodes sent.
    sentFunctions: StackFunction[];
    allFunctions: StackFunction[];
    run: FoldedTree;
    benchmarks: Map<string, FoldedTree>;
};

function emptyNode(fn: number, line: number): TreeNode {
    return {fn, line, samples: 0, self: 0, children: new Map()};
}

function flatten(root: TreeNode, useFunction: (fn: number) => number): StackNode[] {
    const all: {node: TreeNode; depth: number}[] = [];
    const list = (node: TreeNode, depth: number) => {
        for (const child of node.children.values()) {
            all.push({node: child, depth});
            list(child, depth + 1);
        }
    };
    list(root, 0);
    // A caller has at least the samples of what it calls and is less deep, so this never leaves out a node's parent but
    // not the node.
    all.sort((a, b) => b.node.samples - a.node.samples || a.depth - b.depth);
    const biggest = new Set(all.slice(0, MAX_STACK_NODES).map(({node}) => node));
    const nodes: StackNode[] = [];
    const add = (node: TreeNode, parent: number) => {
        const children = [...node.children.values()].filter(child => biggest.has(child));
        children.sort((a, b) => b.samples - a.samples || a.fn - b.fn || a.line - b.line);
        for (const child of children) {
            nodes.push([parent, useFunction(child.fn), child.line, child.samples, child.self]);
            add(child, nodes.length - 1);
        }
    };
    add(root, -1);
    return nodes;
}

function toCallNodes({children}: TreeNode): CallNode[] {
    return [...children.values()].map(node => ({
        fn: node.fn,
        line: node.line,
        samples: node.samples,
        self: node.self,
        children: toCallNodes(node),
    }));
}

// Where a program or a thread starts, so nothing is missing outside of it.
function isEntry({name}: StackFrame): boolean {
    return /^(?:_start|main|__libc_start_\w+|(?:__)?clone3?|start_thread)(?:@|$)/.test(name);
}

/**
 * Folds the samples into trees. `inlinedAt` gives the functions inlined at a frame's address, from the innermost out to
 * the frame's own, and `benchmarkOf` the benchmark whose timing loop a sample was taken in. Google Benchmark's frames
 * around a benchmark are left out, so that its function is at the root. A stack that ends anywhere else than at a
 * benchmark or where a thread starts was cut short, and goes under a root for callers that aren't known.
 *
 * The trees stop growing at a limit. Samples that need more nodes than that then count for the callers that are there,
 * but as neither their own code nor a call.
 */
export function foldStacks(
    samples: StackSample[],
    ownDso: string,
    inlinedAt: (frame: StackFrame, running: boolean) => InlinedFrame[] | undefined,
    benchmarkOf: (sample: StackSample) => string | undefined,
): FoldedStacks | undefined {
    const functions: StackFunction[] = [];
    const functionIds = new Map<string, number>();
    const idOf = (fn: StackFunction): number => {
        const key = `${fn.dso}\t${fn.name}\t${fn.inlined ?? false}`;
        let id = functionIds.get(key);
        if (id === undefined) {
            id = functions.push(fn) - 1;
            functionIds.set(key, id);
        }
        return id;
    };

    // Most samples have a stack that others have too, so count those first.
    type Counted = {frames: StackFrame[]; benchmark?: string; count: number};
    const frameIds = new Map<StackFrame, number>();
    const counted = new Map<string, Counted>();
    for (const sample of samples) {
        const benchmark = benchmarkOf(sample);
        let key = `${benchmark ?? ''}\t`;
        for (const frame of sample.frames) {
            let id = frameIds.get(frame);
            if (id === undefined) {
                id = frameIds.size;
                frameIds.set(frame, id);
            }
            key += `${id},`;
        }
        const same = counted.get(key);
        if (same) same.count++;
        else counted.set(key, {frames: sample.frames, benchmark, count: 1});
    }
    if (frameIds.size === 0) return undefined;

    type Step = {fn: number; line: number};
    // A frame as the steps it adds to a path from the root: its function, then what is inlined there.
    const stepsOf = (frame: StackFrame, running: boolean): Step[] => {
        const own = frame.dso === ownDso;
        const inlined = (own && inlinedAt(frame, running)) || [];
        const outer = {fn: idOf({dso: frame.dso, name: frame.name, own}), line: inlined.at(-1)?.line ?? 0};
        const inner = inlined
            .slice(0, -1)
            .reverse()
            .map(({name, line}) => ({fn: idOf({dso: frame.dso, name, own, inlined: true}), line: line ?? 0}));
        return [outer, ...inner];
    };
    const callerSteps = new Map<StackFrame, Step[]>();
    const runningSteps = new Map<StackFrame, Step[]>();
    const cachedSteps = (frame: StackFrame, running: boolean): Step[] => {
        const cache = running ? runningSteps : callerSteps;
        let steps = cache.get(frame);
        if (!steps) {
            steps = stepsOf(frame, running);
            cache.set(frame, steps);
        }
        return steps;
    };

    const harnessAt = (frames: StackFrame[]) => frames.findIndex(frame => frame.name.startsWith(HARNESS));
    const stacks = [...counted.values()];
    // The benchmarks' own functions: those that the harness called.
    const outermost = new Set<string>();
    const nameOf = ({dso, name}: StackFrame) => `${dso}\t${name}`;
    for (const {frames} of stacks) {
        const harness = harnessAt(frames);
        if (harness > 0) outermost.add(nameOf(frames[harness - 1]));
    }
    let built = 0;
    const count = (root: TreeNode, stack: Counted) => {
        const harness = harnessAt(stack.frames);
        // The harness's own frame stays if it is what was running.
        const frames = harness > 0 ? stack.frames.slice(0, harness) : harness === 0 ? [stack.frames[0]] : stack.frames;
        const steps = frames.flatMap((_, i) => cachedSteps(frames[frames.length - 1 - i], i === frames.length - 1));
        // Code that can't be unwound, such as a JIT compiler's, has no frames at all.
        const last = frames.at(-1);
        if (!last || (harness < 0 && !outermost.has(nameOf(last)) && !isEntry(last)))
            steps.unshift({fn: idOf({dso: '', name: '', own: false}), line: 0});
        root.samples += stack.count;
        let node = root;
        for (const {fn, line} of steps.slice(0, MAX_STEPS)) {
            const key = `${fn}:${line}`;
            let child = node.children.get(key);
            if (!child) {
                if (++built > MAX_BUILT_NODES) return;
                child = emptyNode(fn, line);
                node.children.set(key, child);
            }
            child.samples += stack.count;
            node = child;
        }
        if (steps.length <= MAX_STEPS) node.self += stack.count;
    };
    const run = emptyNode(-1, 0);
    const perBenchmark = new Map<string, TreeNode>();
    // The biggest first, so that the limit leaves out the rarest.
    stacks.sort((a, b) => b.count - a.count);
    for (const stack of stacks) {
        count(run, stack);
        if (stack.benchmark === undefined) continue;
        let root = perBenchmark.get(stack.benchmark);
        if (!root) {
            root = emptyNode(-1, 0);
            perBenchmark.set(stack.benchmark, root);
        }
        count(root, stack);
    }

    // Only the functions that are left in some tree are sent.
    const used: StackFunction[] = [];
    const newIds = new Map<number, number>();
    const useFunction = (fn: number): number => {
        let id = newIds.get(fn);
        if (id === undefined) {
            id = used.push(functions[fn]) - 1;
            newIds.set(fn, id);
        }
        return id;
    };
    const folded = (root: TreeNode): FoldedTree => ({nodes: flatten(root, useFunction), roots: toCallNodes(root)});
    return {
        run: folded(run),
        benchmarks: new Map([...perBenchmark].map(([name, root]) => [name, folded(root)])),
        sentFunctions: used,
        allFunctions: functions,
    };
}
