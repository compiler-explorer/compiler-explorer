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

import {hostWarning, pairRows, paneLabels, sharedNamesNote} from '../../../shared/benchmark-compare.js';
import {type FunctionCompareRow, functionCompareRows} from '../../../shared/benchmark-perf-functions.js';
import {type BenchmarkRow, describeRatio, shortRatio} from '../../../shared/benchmark-results.js';
import type {PerfFunctionsBlock} from '../../../types/execution/perf-functions.interfaces.js';

const row = (name: string, cpuTime: number): BenchmarkRow => ({
    name,
    family: name,
    cpuTime,
    realTime: cpuTime,
    counters: {},
});

describe('Two benchmark panes side by side', () => {
    it("matches benchmarks by name, in this pane's order, with the other's own ones last", () => {
        const pairs = pairRows(
            [row('B', 1), row('A', 2), row('Mine', 3)],
            [row('Theirs', 4), row('A', 5), row('B', 6)],
        );
        expect(pairs.map(pair => [pair.name, pair.mine?.cpuTime, pair.theirs?.cpuTime])).toEqual([
            ['B', 1, 6],
            ['A', 2, 5],
            ['Mine', 3, undefined],
            ['Theirs', undefined, 4],
        ]);
    });

    it('compares nothing with a name that several benchmarks have, as it is the time of only one of them', () => {
        const twice = {...row('Same', 400), sharedName: true as const};
        const alone = [
            ['Same', 400, undefined],
            ['Same', undefined, 800],
        ];
        const timesOf = (mine: BenchmarkRow[], theirs: BenchmarkRow[]) =>
            pairRows(mine, theirs).map(pair => [pair.name, pair.mine?.cpuTime, pair.theirs?.cpuTime]);
        expect(timesOf([twice], [row('Same', 800)])).toEqual(alone);
        expect(timesOf([row('Same', 400)], [{...twice, cpuTime: 800}])).toEqual(alone);
        expect(sharedNamesNote([twice], [row('Same', 800), row('A', 1)])).toBe(
            "Several benchmarks are called Same, so it isn't compared.",
        );
        expect(sharedNamesNote([row('A', 1)], [row('A', 2)])).toBeUndefined();
    });

    it('calls a pane by its given name, or its compiler and options, numbered only where two are the same', () => {
        const labels = paneLabels([
            {id: 1, compiler: 'g++ 15.2', options: ' -O2 '},
            {id: 2, compiler: 'clang 20', options: '-O2'},
            {id: 3, compiler: 'clang 20', options: '-O2'},
            {id: 4, compiler: 'clang 20', options: '-O2', paneName: 'Fast one'},
            {id: 5},
        ]);
        expect([...labels.values()]).toEqual([
            'g++ 15.2 -O2',
            'clang 20 -O2 (#2)',
            'clang 20 -O2 (#3)',
            'Fast one',
            'No compiler',
        ]);
    });

    it('warns unless both runs were on the same model of CPU', () => {
        expect(hostWarning({cpuModel: 'X'}, {cpuModel: 'X'})).toBeUndefined();
        expect(hostWarning({cpuModel: 'X'}, {cpuModel: 'Y'})).toContain('this one on X and the other on Y');
        expect(hostWarning({cpuModel: 'X'}, {})).toContain('may have been');
        expect(hostWarning({}, {})).toContain('may have been');
    });

    it('gives the ratio alone, or with what it is against', () => {
        expect(shortRatio(10, 20)).toBe('2.00x faster');
        expect(shortRatio(20, 10)).toBe('2.00x slower');
        expect(shortRatio(10, 10)).toBe('same time');
        expect(shortRatio(0, 10)).toBe('');
        expect(describeRatio(10, 20, 'B')).toBe('2.00x faster than B (20 ns)');
        expect(describeRatio(10, 10, 'B')).toBe('same time as B (10 ns)');
        expect(describeRatio(0, 10, 'B')).toBe('');
    });
});

describe('The function table across two runs', () => {
    const block = (dso: string, sort: string, samples: number[]): PerfFunctionsBlock => {
        const functions = [
            {dso, name: 'BM_Sort(benchmark::State&)', samples: samples[0], own: true},
            {dso, name: sort, samples: samples[1], own: true},
            {dso: 'libc.so.6', name: 'memcpy', samples: samples[2], own: false},
        ];
        const total = samples.reduce((sum, count) => sum + count, 0);
        return {
            event: 'cpu-clock:u',
            samples: total,
            functions,
            benchmarks: [{name: 'BM_Sort', samples: total, functions}],
        };
    };
    const summary = (rows: FunctionCompareRow[] | undefined) =>
        rows?.map(entry => [entry.label, entry.time, entry.otherTime, entry.change]);

    it("sets a benchmark beside itself in another run, matching the program's code whatever its binary is called", () => {
        const mine = block('output.s', 'loop() [clone .isra.0]', [50, 40, 10]);
        const theirs = block('a.out', 'loop()', [20, 70, 10]);
        const rows = functionCompareRows(
            mine,
            [{name: 'BM_Sort(benchmark::State&)'}],
            {name: 'BM_Sort', cpuNs: 100},
            {name: 'BM_Sort', cpuNs: 200},
            theirs,
        );
        expect(summary(rows)).toEqual([
            ['(total)', '100 ns', '200 ns', '\u2212100 ns'],
            ['loop() [clone .isra.0]', '40 ns', '140 ns', '\u2212100 ns'],
            ['BM_Sort(benchmark::State&)', '50 ns', '40 ns', '+10 ns'],
            ['memcpy', '10 ns', '20 ns', '\u221210 ns'],
        ]);
        expect(rows?.find(entry => entry.label.startsWith('BM_Sort'))?.annotated).toBe(0);
    });

    it('does not guess which copy of a function is which', () => {
        const mine = block('output.s', 'loop() [clone .isra.0]', [50, 40, 10]);
        const theirs = block('a.out', 'loop() [clone .part.0]', [20, 70, 10]);
        theirs.benchmarks![0].functions.push({dso: 'a.out', name: 'loop() [clone .cold]', samples: 5, own: true});
        const scope = {name: 'BM_Sort', cpuNs: 100};
        const rows = functionCompareRows(mine, [], scope, scope, theirs);
        const loops = rows?.filter(entry => entry.label.startsWith('loop()'));
        expect(loops?.map(entry => entry.label).sort()).toEqual([
            'loop() [clone .cold]',
            'loop() [clone .isra.0]',
            'loop() [clone .part.0]',
        ]);
    });

    it('still has nothing to say about a benchmark against itself in one run', () => {
        const mine = block('output.s', 'loop()', [50, 40, 10]);
        const scope = {name: 'BM_Sort', cpuNs: 100};
        expect(functionCompareRows(mine, [], scope, scope)).toBeUndefined();
    });
});
