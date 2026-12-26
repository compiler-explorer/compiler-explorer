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

import {
    type FunctionCompareRow,
    type FunctionTableScope,
    functionCompareRows,
    functionTableRows,
    OWN_LABEL,
    parsePerfFunctions,
    REST_LABEL,
    TOTAL_LABEL,
    UNLISTED_TIME,
    UNNAMED_LABEL,
    UNNAMED_TITLE,
} from '../../../shared/benchmark-perf-functions.js';
import type {PerfFunctionsBlock} from '../../../types/execution/perf-functions.interfaces.js';

const SORT_LOOP = 'void std::__introsort_loop<unsigned int*, long>(unsigned int*, unsigned int*, long) [clone .isra.0]';

// A run that spent most of its time in libc and libm, as the server reports it.
const BLOCK: PerfFunctionsBlock = {
    event: 'cycles:u',
    samples: 10549,
    functions: [
        {dso: 'libc.so.6', name: '', samples: 4274, own: false},
        {dso: 'libm.so.6', name: '', samples: 2399, own: false},
        {dso: 'output.s', name: SORT_LOOP, samples: 1642, own: true},
        {dso: 'output.s', name: 'BM_Sort(benchmark::State&)', samples: 616, own: true},
        {dso: 'output.s', name: 'BM_Map(benchmark::State&)', samples: 452, own: true},
        {dso: 'libc.so.6', name: 'cfree', samples: 189, own: false},
        {dso: 'output.s', name: 'tiny()', samples: 60, own: true},
    ],
};

// The annotation of the same run: the hotter of the program's own functions, in perf's order.
const ANNOTATED = [
    {name: SORT_LOOP, samples: 1642},
    {name: 'BM_Sort(benchmark::State&)', samples: 616},
    {name: 'BM_Map(benchmark::State&)', samples: 452},
];

describe('The table of where a benchmark run spent its samples', () => {
    it('reads the block the server sends, and nothing else', () => {
        expect(parsePerfFunctions(JSON.stringify(BLOCK))).toEqual(BLOCK);
        expect(parsePerfFunctions('')).toBeUndefined();
        expect(parsePerfFunctions('[]')).toBeUndefined();
        expect(parsePerfFunctions(JSON.stringify({...BLOCK, samples: 0}))).toBeUndefined();
        expect(parsePerfFunctions(JSON.stringify({...BLOCK, functions: []}))).toBeUndefined();
        // Counts that can't all be read say nothing about shares.
        const counted = (instructions: unknown) =>
            parsePerfFunctions(
                JSON.stringify({
                    ...BLOCK,
                    benchmarks: [{name: 'A', samples: 9, functions: BLOCK.functions, instructions}],
                }),
            )!.benchmarks![0].instructions;
        expect(counted([[16, 80]])).toEqual([[16, 80]]);
        expect(
            counted([
                [16, 80],
                [17, null],
            ]),
        ).toBeUndefined();
        // Rows that aren't rows are dropped.
        const odd = {...BLOCK, functions: [...BLOCK.functions, {dso: 'x', name: 3, samples: 5, own: true}, null]};
        expect(parsePerfFunctions(JSON.stringify(odd))).toEqual(BLOCK);
    });

    it('shows each row as a share of all the samples, with where the code is', () => {
        const rows = functionTableRows(BLOCK, ANNOTATED);
        expect(rows.slice(0, 3).map(row => [row.share, row.samples, row.where])).toEqual([
            ['40.5%', '4,274', 'libc.so.6'],
            ['22.7%', '2,399', 'libm.so.6'],
            ['15.6%', '1,642', OWN_LABEL],
        ]);
    });

    it("says what a library's row stands for when perf has no names for its code", () => {
        const [libc] = functionTableRows(BLOCK, ANNOTATED);
        expect(libc).toMatchObject({label: UNNAMED_LABEL, title: UNNAMED_TITLE});
        expect(libc.annotated).toBeUndefined();
    });

    it('keeps the whole of a long name for the tooltip', () => {
        expect(functionTableRows(BLOCK, ANNOTATED)[2]).toMatchObject({label: SORT_LOOP, title: SORT_LOOP});
    });

    it('links a function to its disassembly only when the annotation has that very function', () => {
        const rows = functionTableRows(BLOCK, ANNOTATED);
        expect(rows.map(row => row.annotated)).toEqual([
            undefined,
            undefined,
            0,
            1,
            2,
            undefined,
            undefined,
            undefined,
        ]);
        // Not in the annotation.
        expect(rows[6]).toMatchObject({label: 'tiny()', where: OWN_LABEL});
        // A library's function of the same name is not the program's.
        const lib = {
            ...BLOCK,
            functions: [{dso: 'libfoo.so', name: 'BM_Sort(benchmark::State&)', samples: 616, own: false}],
        };
        expect(functionTableRows(lib, ANNOTATED)[0].annotated).toBeUndefined();
        // Two functions can share a name (static ones in different files), and then the samples tell them apart.
        const twins = [
            {name: 'helper()', samples: 100},
            {name: 'helper()', samples: 300},
        ];
        const twin = {...BLOCK, functions: [{dso: 'output.s', name: 'helper()', samples: 300, own: true}]};
        expect(functionTableRows(twin, twins)[0].annotated).toEqual(1);
        expect(functionTableRows(BLOCK, [])[2].annotated).toBeUndefined();
    });

    it('ends with the samples that were in rows too small to list', () => {
        const rows = functionTableRows(BLOCK, ANNOTATED);
        const listed = BLOCK.functions.reduce((sum, row) => sum + row.samples, 0);
        expect(rows.at(-1)).toMatchObject({
            label: REST_LABEL,
            samples: (10549 - listed).toLocaleString('en-US'),
            share: `${((100 * (10549 - listed)) / 10549).toFixed(1)}%`,
            where: '',
        });
        const whole = {...BLOCK, samples: listed};
        expect(functionTableRows(whole, ANNOTATED).map(row => row.label)).not.toContain(REST_LABEL);
    });

    // The same run with the samples told apart for two of its benchmarks.
    const SPLIT: PerfFunctionsBlock = {
        ...BLOCK,
        benchmarks: [
            {
                name: 'BM_Sort',
                samples: 2000,
                functions: [
                    {dso: 'output.s', name: SORT_LOOP, samples: 1500, own: true},
                    {dso: 'output.s', name: 'BM_Sort(benchmark::State&)', samples: 480, own: true},
                ],
            },
            {name: 'BM_Copy', samples: 1000, functions: [{dso: 'libc.so.6', name: '', samples: 1000, own: false}]},
        ],
    };

    it('reads the split by benchmark, leaving out entries that are not one', () => {
        expect(parsePerfFunctions(JSON.stringify(SPLIT))).toEqual(SPLIT);
        const odd = {
            ...SPLIT,
            benchmarks: [...SPLIT.benchmarks!, {name: 'BM_None', samples: 10, functions: []}, {name: 7}, null],
        };
        expect(parsePerfFunctions(JSON.stringify(odd))).toEqual(SPLIT);
        expect(parsePerfFunctions(JSON.stringify({...BLOCK, benchmarks: 'no'}))).toEqual(BLOCK);
        expect(parsePerfFunctions(JSON.stringify({...BLOCK, benchmarks: []}))).toEqual(BLOCK);
    });

    it("shows one benchmark's samples as shares of its own, and as time per iteration", () => {
        // 51.4 µs per iteration: three quarters of it in the sort's loop.
        const rows = functionTableRows(SPLIT, ANNOTATED, {name: 'BM_Sort', cpuNs: 51400});
        expect(rows.map(row => [row.share, row.time, row.samples, row.label])).toEqual([
            ['75.0%', '38.5 µs', '1,500', SORT_LOOP],
            ['24.0%', '12.3 µs', '480', 'BM_Sort(benchmark::State&)'],
            ['1.0%', '514 ns', '20', REST_LABEL],
        ]);
        const copy = functionTableRows(SPLIT, ANNOTATED, {name: 'BM_Copy', cpuNs: 26000});
        expect(copy).toEqual([
            {
                share: '100.0%',
                time: '26 µs',
                samples: '1,000',
                where: 'libc.so.6',
                label: UNNAMED_LABEL,
                title: UNNAMED_TITLE,
            },
        ]);
    });

    it('has no time for a benchmark whose results give none, nor for the whole run', () => {
        expect(functionTableRows(SPLIT, ANNOTATED, {name: 'BM_Sort'}).every(row => row.time === undefined)).toBe(true);
        expect(functionTableRows(SPLIT, ANNOTATED).every(row => row.time === undefined)).toBe(true);
    });

    it("links a benchmark's functions to the disassembly by name, as its sample counts are its own", () => {
        const rows = functionTableRows(SPLIT, ANNOTATED, {name: 'BM_Sort', cpuNs: 51400});
        expect(rows.map(row => row.annotated)).toEqual([0, 1, undefined]);
        // A name that two annotated functions share can't be told apart by one benchmark's counts.
        const twins = [
            {name: 'BM_Sort(benchmark::State&)', samples: 616},
            {name: 'BM_Sort(benchmark::State&)', samples: 20},
        ];
        expect(functionTableRows(SPLIT, twins, {name: 'BM_Sort'})[1].annotated).toBeUndefined();
        expect(functionTableRows(SPLIT, twins)[3].annotated).toEqual(0);
        // Unless only one of them has samples there.
        const cold = twins.map((fn, i) => (i === 0 ? {...fn, samples: 0} : fn));
        expect(functionTableRows(SPLIT, cold, {name: 'BM_Sort'})[1].annotated).toBe(1);
    });

    describe('compared with another benchmark of the run', () => {
        // Two ways to do the same work: one calls a helper and libc, the other does it all in its own loop.
        const PAIR: PerfFunctionsBlock = {
            ...BLOCK,
            benchmarks: [
                {
                    name: 'BM_Old',
                    samples: 1000,
                    functions: [
                        {dso: 'output.s', name: 'helper(int)', samples: 600, own: true},
                        {dso: 'libc.so.6', name: '', samples: 300, own: false},
                        {dso: 'output.s', name: 'BM_Old(benchmark::State&)', samples: 90, own: true},
                    ],
                },
                {
                    name: 'BM_New',
                    samples: 2000,
                    functions: [
                        {dso: 'output.s', name: 'BM_New(benchmark::State&)', samples: 1600, own: true},
                        {dso: 'output.s', name: 'helper(int)', samples: 400, own: true},
                    ],
                },
            ],
        };
        const cells = (rows: FunctionCompareRow[]) =>
            rows.map(row => [row.time, row.otherTime, row.change, row.where, row.label]);

        it('puts the time per iteration in each beside the difference, biggest difference first', () => {
            // 50 ns per iteration against 200 ns.
            const rows = functionCompareRows(PAIR, [], {name: 'BM_New', cpuNs: 50}, {name: 'BM_Old', cpuNs: 200})!;
            expect(cells(rows)).toEqual([
                ['50 ns', '200 ns', '\u2212150 ns', '', TOTAL_LABEL],
                ['10 ns', '120 ns', '\u2212110 ns', OWN_LABEL, 'helper(int)'],
                [UNLISTED_TIME, '60 ns', '\u221260 ns', 'libc.so.6', UNNAMED_LABEL],
                ['40 ns', UNLISTED_TIME, '+40 ns', OWN_LABEL, 'BM_New(benchmark::State&)'],
                [UNLISTED_TIME, '18 ns', '\u221218 ns', OWN_LABEL, 'BM_Old(benchmark::State&)'],
                ['0 ns', '2 ns', '\u22122 ns', '', REST_LABEL],
            ]);
            expect(rows.map(row => row.total)).toEqual([true, undefined, undefined, undefined, undefined, undefined]);
        });

        it('turns the signs around with the benchmarks', () => {
            const rows = functionCompareRows(PAIR, [], {name: 'BM_Old', cpuNs: 200}, {name: 'BM_New', cpuNs: 50})!;
            expect(cells(rows)[0]).toEqual(['200 ns', '50 ns', '+150 ns', '', TOTAL_LABEL]);
            expect(cells(rows)[1]).toEqual(['120 ns', '10 ns', '+110 ns', OWN_LABEL, 'helper(int)']);
        });

        it('has no row for the rest when both list every sample, and shows no change as none', () => {
            const same: PerfFunctionsBlock = {
                ...BLOCK,
                benchmarks: ['BM_A', 'BM_B'].map(name => ({
                    name,
                    samples: 3,
                    functions: [
                        {dso: 'output.s', name: 'f()', samples: 1, own: true},
                        {dso: 'output.s', name: 'g()', samples: 2, own: true},
                    ],
                })),
            };
            const rows = functionCompareRows(same, [], {name: 'BM_A', cpuNs: 0.7}, {name: 'BM_B', cpuNs: 0.7})!;
            expect(rows.map(row => [row.change, row.label])).toEqual([
                ['0 ns', TOTAL_LABEL],
                ['0 ns', 'f()'],
                ['0 ns', 'g()'],
            ]);
        });

        it('links a function to its disassembly when the annotation has just one of that name', () => {
            const annotated = [{name: 'BM_Old(benchmark::State&)'}, {name: 'helper(int)'}];
            const rows = functionCompareRows(
                PAIR,
                annotated,
                {name: 'BM_New', cpuNs: 50},
                {name: 'BM_Old', cpuNs: 200},
            )!;
            expect(rows.map(row => row.annotated)).toEqual([undefined, 1, undefined, undefined, 0, undefined]);
        });

        it('is nothing without the samples and the CPU time of both', () => {
            const pair = (a: FunctionTableScope, b: FunctionTableScope) => functionCompareRows(PAIR, [], a, b);
            expect(pair({name: 'BM_New', cpuNs: 50}, {name: 'BM_Old'})).toBeUndefined();
            expect(pair({name: 'BM_New'}, {name: 'BM_Old', cpuNs: 200})).toBeUndefined();
            expect(pair({name: 'BM_New', cpuNs: 50}, {name: 'BM_Gone', cpuNs: 200})).toBeUndefined();
            expect(pair({name: 'BM_New', cpuNs: 50}, {name: 'BM_New', cpuNs: 50})).toBeUndefined();
            expect(
                functionCompareRows(BLOCK, [], {name: 'BM_New', cpuNs: 50}, {name: 'BM_Old', cpuNs: 200}),
            ).toBeUndefined();
        });
    });

    it('shows the whole run for a benchmark the block has no split for', () => {
        expect(functionTableRows(SPLIT, ANNOTATED, {name: 'BM_Gone', cpuNs: 100})).toEqual(
            functionTableRows(SPLIT, ANNOTATED),
        );
        expect(functionTableRows(BLOCK, ANNOTATED, {name: 'BM_Sort', cpuNs: 100})).toEqual(
            functionTableRows(BLOCK, ANNOTATED),
        );
    });
});
