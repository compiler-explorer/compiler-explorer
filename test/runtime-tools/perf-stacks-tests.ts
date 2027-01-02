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

import {describe, expect, it} from 'vitest';

import type {TimedSpans} from '../../lib/runtime-tools/perf-counters.js';
import {benchmarkFinder} from '../../lib/runtime-tools/perf-functions.js';
import {foldStacks, MAX_STACK_NODES, parseStackSamples} from '../../lib/runtime-tools/perf-stacks.js';

const LOOP = 'BM_One(benchmark::State&) (/tmp/home/bench+0xca3a)';
const HARNESS = [
    '\t    613d6c4aa828 benchmark::internal::BenchmarkInstance::Run(long, int) const (/tmp/home/bench+0x5f828)',
    '\t    613d6c454100 main (/tmp/home/bench+0xb100)',
];
const sample = (time: string, ...frames: string[]) => [`1339236 ${time}: `, ...frames, ''];
const frame = (text: string) => `\t    7569dc2bc391 ${text}`;

// What perf prints with `script --ns --no-inline -F tid,time,ip,sym,dso,dsoff`.
const TEXT = [
    ...sample('10.500000000', frame('__popcountdi2 (/usr/lib/libgcc_s.so.1+0x6391)'), frame(LOOP), ...HARNESS),
    ...sample('10.500000250', frame('__popcountdi2 (/usr/lib/libgcc_s.so.1+0x6391)'), frame(LOOP), ...HARNESS),
    ...sample('10.500000500', frame(LOOP), ...HARNESS),
    // Too deep to get to the benchmark.
    ...sample(
        '10.500000750',
        frame('[unknown] (/usr/lib/libc.so.6+0x10)'),
        frame('deep(int) (/tmp/home/bench+0xd000)'),
    ),
    // Outside the timing loop.
    ...sample('12.000000000', frame('main (/tmp/home/bench+0xb200)')),
].join('\n');

const spans: TimedSpans = {
    threads: new Map([['1339236', 0]]),
    benchmarks: new Map([['BM_One', [{thread: 0, startNs: 10_000_000_000, endNs: 11_000_000_000}]]]),
};

describe('The call stacks of samples', () => {
    it('reads the frames from the innermost out', () => {
        const samples = parseStackSamples(TEXT)!;
        expect(samples).toHaveLength(5);
        expect(samples[0]).toMatchObject({tid: '1339236', timeNs: 10_500_000_000});
        expect(samples[0].frames.slice(0, 2)).toEqual([
            {dso: 'libgcc_s.so.1', name: '__popcountdi2', offset: 0x6391},
            {dso: 'bench', name: 'BM_One(benchmark::State&)', offset: 0xca3a},
        ]);
        expect(samples[3].frames[0]).toEqual({dso: 'libc.so.6', name: '', offset: 0x10});
        expect(parseStackSamples('not what perf script prints\n')).toBeUndefined();
        expect(parseStackSamples('')).toEqual([]);
    });

    it('folds them by benchmark, with inlined functions as nodes and the harness left out', () => {
        const stacks = foldStacks(
            parseStackSamples(TEXT)!,
            'bench',
            // The sample in the loop's own code is in something inlined; the call is on another line.
            ({offset}, running) =>
                offset !== 0xca3a
                    ? undefined
                    : running
                      ? [
                            {name: 'add(int)', line: 5},
                            {name: 'BM_One', line: 9},
                        ]
                      : [{name: 'BM_One', line: 8}],
            benchmarkFinder(spans),
        )!;
        const names = stacks.sentFunctions.map(fn => `${fn.dso}:${fn.name}${fn.inlined ? ' inlined' : ''}`);
        const describeNodes = (nodes: typeof stacks.run.nodes) =>
            nodes.map(([caller, fn, line, samples, self]) => [caller, names[fn], line, samples, self]);
        const loop = 'bench:BM_One(benchmark::State&)';
        expect(describeNodes(stacks.benchmarks.get('BM_One')!.nodes)).toEqual([
            [-1, loop, 8, 2, 0],
            [0, 'libgcc_s.so.1:__popcountdi2', 0, 2, 2],
            [-1, loop, 9, 1, 0],
            [2, 'bench:add(int) inlined', 5, 1, 1],
            // Nobody knows who called these.
            [-1, ':', 0, 1, 0],
            [4, 'bench:deep(int)', 0, 1, 0],
            [5, 'libc.so.6:', 0, 1, 1],
        ]);
        expect(describeNodes(stacks.run.nodes)).toContainEqual([-1, 'bench:main', 0, 1, 1]);
        expect(stacks.run.nodes.filter(([caller]) => caller === -1).reduce((sum, node) => sum + node[3], 0)).toBe(5);
    });

    it('counts samples without any frames, whose callers nobody knows', () => {
        const text = [TEXT, ...sample('10.700000000'), ...sample('10.800000000')].join('\n');
        const {
            sentFunctions: functions,
            benchmarks,
            run,
        } = foldStacks(parseStackSamples(text)!, 'bench', () => undefined, benchmarkFinder(spans))!;
        const unknown = functions.findIndex(({dso, name}) => dso === '' && name === '');
        const root = benchmarks.get('BM_One')!.nodes.find(([caller, fn]) => caller === -1 && fn === unknown)!;
        // One had frames that go no further than somewhere unknown.
        expect(root.slice(3)).toEqual([3, 2]);
        expect(run.roots.reduce((sum, node) => sum + node.samples, 0)).toBe(7);

        const none = parseStackSamples(sample('10.700000000').join('\n'))!;
        expect(foldStacks(none, 'bench', () => undefined, benchmarkFinder(spans))).toBeUndefined();
    });

    it('reads frames in a file that is gone', () => {
        const text = sample('10.500000000', '\t    7f0000000007 [unknown] (/memfd:jit (deleted)+0x7)').join('\n');
        expect(parseStackSamples(text)![0].frames).toEqual([{dso: 'memfd:jit (deleted)', name: '', offset: 7}]);
    });

    it('sends as much as it may of chains that all have the same samples', () => {
        const samples = Array.from({length: 20}, (_, chain) => ({
            tid: '1',
            timeNs: 0,
            frames: Array.from({length: 100}, (_, i) => ({dso: 'bench', name: `f${chain}_${i}`})),
        }));
        const {nodes} = foldStacks(
            samples,
            'bench',
            () => undefined,
            () => undefined,
        )!.run;
        expect(nodes).toHaveLength(MAX_STACK_NODES);
        for (const [i, [caller]] of nodes.entries()) expect(caller).toBeLessThan(i);
    });

    it('knows a stack that ends at the benchmark for a whole one', () => {
        const text = [TEXT, ...sample('10.600000000', frame(LOOP))].join('\n');
        const {sentFunctions: functions, benchmarks} = foldStacks(
            parseStackSamples(text)!,
            'bench',
            () => undefined,
            benchmarkFinder(spans),
        )!;
        const roots = benchmarks.get('BM_One')!.nodes.filter(([caller]) => caller === -1);
        expect(roots.map(([, fn, , samples]) => [functions[fn].name, samples])).toEqual([
            ['BM_One(benchmark::State&)', 4],
            ['', 1],
        ]);
    });

    it('leaves out the smallest nodes of a big tree, and no node without its caller', () => {
        const samples = Array.from({length: 4000}, (_, i) => ({
            tid: '1',
            timeNs: 0,
            frames: [
                {dso: 'bench', name: `leaf${i % 2000}`},
                {dso: 'bench', name: `caller${i % 7}`},
                {dso: 'libc.so.6', name: ''},
            ],
        }));
        samples.push(...Array.from({length: 1000}, () => samples[0]));
        const {
            run: {nodes: run, roots},
        } = foldStacks(
            samples,
            'bench',
            () => undefined,
            () => undefined,
        )!;
        expect(run.length).toBeLessThanOrEqual(MAX_STACK_NODES);
        for (const [i, [caller]] of run.entries()) expect(caller).toBeLessThan(i);
        expect(run[2][3]).toBeGreaterThan(1000);
        expect(run).toHaveLength(MAX_STACK_NODES);
        // All of it is there for the totals.
        const leaves = roots[0].children[0].children.flatMap(caller => caller.children);
        expect(leaves.reduce((sum, leaf) => sum + leaf.self, 0)).toBe(5000);
        expect(
            foldStacks(
                [],
                'bench',
                () => undefined,
                () => undefined,
            ),
        ).toBeUndefined();
    });
});
