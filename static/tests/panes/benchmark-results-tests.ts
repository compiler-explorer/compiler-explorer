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

import type {CompilationResult} from '../../../types/compilation/compilation.interfaces.js';
import {
    describeArchive,
    describeRatio,
    divisorFor,
    findNoop,
    formatNs,
    formatNumber,
    linkedDebugLibrary,
    looksOptimised,
    looksOptimisedAway,
    parseArchivedQuickBench,
    parseBenchmarkJson,
    resultsNotice,
    sameSource,
    sourceFingerprint,
    splitFamily,
    suitsLineChart,
    useLogArgAxis,
} from '../../panes/benchmark-results.js';

const entry = (name: string, cpu: number, extra: Record<string, unknown> = {}) => ({
    name,
    run_name: name,
    run_type: 'iteration',
    iterations: 1000,
    real_time: cpu,
    cpu_time: cpu,
    time_unit: 'ns',
    ...extra,
});

const aggregate = (run: string, agg: string, cpu: number) => ({
    name: `${run}_${agg}`,
    run_name: run,
    run_type: 'aggregate',
    repetitions: 5,
    aggregate_name: agg,
    iterations: 5,
    real_time: cpu,
    cpu_time: cpu,
    time_unit: 'ns',
});

describe('Benchmark result parsing', () => {
    it('reads single runs, converting units to ns', () => {
        const parsed = parseBenchmarkJson(
            JSON.stringify({
                context: {num_cpus: 4, ce_cpu_model: 'CPU', library_build_type: 'release'},
                benchmarks: [entry('A', 2), entry('B', 3, {time_unit: 'us'})],
            }),
        )!;
        expect(parsed.context).toMatchObject({numCpus: 4, cpuModel: 'CPU', libraryBuildType: 'release'});
        expect(parsed.rows.map(r => [r.name, r.cpuTime, r.iterations])).toEqual([
            ['A', 2, 1000],
            ['B', 3000, 1000],
        ]);
    });

    it('prefers median and stddev aggregates, and drops the repetition count as iterations', () => {
        const parsed = parseBenchmarkJson(
            JSON.stringify({
                benchmarks: [
                    aggregate('A', 'mean', 11),
                    aggregate('A', 'median', 10),
                    aggregate('A', 'stddev', 1),
                    aggregate('A', 'cv', 0.1),
                ],
            }),
        )!;
        expect(parsed.rows).toHaveLength(1);
        expect(parsed.rows[0]).toMatchObject({name: 'A', cpuTime: 10, cpuStddev: 1});
        expect(parsed.rows[0].iterations).toBeUndefined();
    });

    it('keeps iterations from per-repetition entries', () => {
        const parsed = parseBenchmarkJson(
            JSON.stringify({benchmarks: [entry('A', 12), entry('A', 9), aggregate('A', 'median', 10)]}),
        )!;
        expect(parsed.rows[0]).toMatchObject({cpuTime: 10, iterations: 1000});
    });

    it('collects user counters but not standard fields', () => {
        const parsed = parseBenchmarkJson(
            JSON.stringify({benchmarks: [entry('A', 1, {items_per_second: 5e9, threads: 1, label: 'x'})]}),
        )!;
        expect(parsed.rows[0].counters).toEqual({items_per_second: 5e9});
    });

    it('skips errored and malformed entries', () => {
        const parsed = parseBenchmarkJson(
            JSON.stringify({
                benchmarks: [
                    entry('Bad', 1, {error_occurred: true}),
                    null,
                    'nope',
                    {name: 'NoTimes'},
                    entry('Good', 1),
                    {cpu_time: 1, real_time: 1},
                ],
            }),
        )!;
        expect(parsed.rows.map(r => r.name)).toEqual(['Good']);
    });

    it('rejects things that are not results', () => {
        expect(parseBenchmarkJson('nope')).toBeUndefined();
        expect(parseBenchmarkJson('null')).toBeUndefined();
        expect(parseBenchmarkJson('{"benchmarks": {}}')).toBeUndefined();
    });

    it('splits families only on a trailing number', () => {
        expect(splitFamily('BM_x/64')).toEqual({family: 'BM_x', arg: 64});
        expect(splitFamily('BM_x/8/64')).toEqual({family: 'BM_x/8', arg: 64});
        expect(splitFamily('BM_x/real_time')).toEqual({family: 'BM_x/real_time'});
        expect(splitFamily('BM_x/1024/real_time')).toEqual({family: 'BM_x/real_time', arg: 1024});
        expect(splitFamily('BM_x/64/min_time:1.000')).toEqual({family: 'BM_x/min_time:1.000', arg: 64});
        expect(splitFamily('BM_x/64/threads:4')).toEqual({family: 'BM_x/threads:4', arg: 64});
        expect(splitFamily('BM_x/8/64/iterations:100/real_time')).toEqual({
            family: 'BM_x/8/iterations:100/real_time',
            arg: 64,
        });
        expect(splitFamily('BM_x/-5')).toEqual({family: 'BM_x', arg: -5});
        expect(splitFamily('BM_x/-8/16')).toEqual({family: 'BM_x/-8', arg: 16});
        expect(splitFamily('BM_x/NaN')).toEqual({family: 'BM_x/NaN'});
        expect(splitFamily('BM_x/0.5')).toEqual({family: 'BM_x/0.5'});
        expect(splitFamily('BM_x/n:64')).toEqual({family: 'BM_x', arg: 64});
        expect(splitFamily('BM_x/threads:4')).toEqual({family: 'BM_x/threads:4'});
        expect(splitFamily('BM_x<std::vector<int>>/16383/1/min_time:1.000')).toEqual({
            family: 'BM_x<std::vector<int>>/16383/min_time:1.000',
            arg: 1,
        });
        expect(splitFamily('BM_x')).toEqual({family: 'BM_x'});
        expect(splitFamily('/5')).toEqual({family: '/5'});
    });

    it('uses a line chart when some family has two members, most rows take an argument and they are positive', () => {
        const rowsOf = (...names: string[]) =>
            parseBenchmarkJson(JSON.stringify({benchmarks: names.map(n => entry(n, 1))}))!.rows;
        expect(suitsLineChart(rowsOf('A/8', 'A/16'))).toBe(true);
        expect(suitsLineChart(rowsOf('A/8', 'B/8'))).toBe(false);
        expect(suitsLineChart(rowsOf('A/8', 'A/16', 'B'))).toBe(true);
        expect(suitsLineChart(rowsOf('A/8', 'A/16', 'B', 'C', 'D'))).toBe(false);
        expect(suitsLineChart(rowsOf('A/0', 'A/16'))).toBe(true);
        expect(suitsLineChart(rowsOf('A/64/real_time', 'A/128/real_time', 'Noop'))).toBe(true);
    });
});

describe('Quick Bench archive records', () => {
    const record = {
        id: 'AAAKL644HkKE7g6iVEUfd5QvHvc',
        options: {compiler: 'clang-17.0', optim: '0'},
        result: {context: {num_cpus: 1}, benchmarks: [entry('BM_A', 10), entry('Noop', 1)]},
        ranAt: '2024-12-25T02:26:08Z',
        hasPerf: true,
    };

    it('reads the original results and where they came from', () => {
        const archive = parseArchivedQuickBench(record)!;
        expect(archive.parsed.rows.map(r => r.name)).toEqual(['BM_A', 'Noop']);
        expect(archive.parsed.context.numCpus).toEqual(1);
        expect(archive.compiler).toEqual('clang-17.0');
        expect(archive.date).toEqual('25 Dec 2024');
        expect(archive.year).toEqual('2024');
        expect(archive.hasPerf).toBe(true);
        expect(describeArchive(archive, '-std=c++20 -O0 ')).toEqual(
            "Quick Bench's run, 25 Dec 2024: clang-17.0 -std=c++20 -O0.",
        );
    });

    it('leaves out what the record lacks', () => {
        const archive = parseArchivedQuickBench({result: record.result, ranAt: '2024-13-01'})!;
        expect(archive.year).toBeUndefined();
        expect(archive.hasPerf).toBe(false);
        expect(describeArchive(archive, '')).toEqual("Quick Bench's run.");
    });

    it.each([
        ['nothing', null],
        ['no result', {options: record.options}],
        ['no benchmarks', {result: {benchmarks: []}}],
    ])('gives nothing for a record with %s', (_, value) => {
        expect(parseArchivedQuickBench(value)).toBeUndefined();
    });
});

describe('Matching source', () => {
    it('ignores line endings', () => {
        expect(sameSource('int a;\r\nint b;\r', 'int a;\nint b;\n')).toBe(true);
    });

    it('notices any other change', () => {
        expect(sameSource('int a;', 'int b;')).toBe(false);
        expect(sameSource('int a;', 'int a; // note')).toBe(false);
        expect(sameSource('int a;', 'inta;')).toBe(false);
        expect(sameSource('"a b"', '"ab"')).toBe(false);
        expect(sameSource('"a  b"', '"a b"')).toBe(false);
        // Reformatting is a change too.
        expect(sameSource('if(x){y();}', 'if (x) {\n    y();\n}\n')).toBe(false);
    });

    it('fingerprints the same way', () => {
        expect(sourceFingerprint('int a;\r\n')).toEqual(sourceFingerprint('int a;\n'));
        expect(sourceFingerprint('int a;')).not.toEqual(sourceFingerprint('int b;'));
        expect(sourceFingerprint('int a;')).toMatch(/^[0-9a-f]{8}$/);
    });
});

describe('Benchmark normalisation', () => {
    const rows = parseBenchmarkJson(
        JSON.stringify({benchmarks: [entry('A', 10), entry('B', 20), entry('Noop', 0.5), entry('Gone', 0.6)]}),
    )!.rows;

    it('divides by Noop when there is one', () => {
        expect(divisorFor(rows, 'noop', undefined)).toEqual({mode: 'noop', divisor: 0.5, against: 'Noop'});
        const noNoop = rows.filter(r => r.name !== 'Noop');
        expect(divisorFor(noNoop, 'noop', undefined).mode).toEqual('absolute');
    });

    it('treats Noop with arguments as the Noop', () => {
        const withArgs = parseBenchmarkJson(
            JSON.stringify({benchmarks: [entry('A', 10), entry('Noop/1024', 0.7), entry('Noop/512', 0.5)]}),
        )!.rows;
        expect(findNoop(withArgs)?.name).toEqual('Noop/512');
        expect(divisorFor(withArgs, 'noop', undefined)).toEqual({mode: 'noop', divisor: 0.5, against: 'Noop/512'});
        expect(divisorFor(withArgs, 'baseline', undefined)).toMatchObject({against: 'A'});
        const noopArg = findNoop(withArgs);
        expect(looksOptimisedAway(withArgs[0], noopArg)).toBe(false);
        expect(looksOptimisedAway(withArgs[1], noopArg)).toBe(false);
        const close = parseBenchmarkJson(
            JSON.stringify({benchmarks: [entry('Gone', 0.6), entry('Noop/512', 0.5)]}),
        )!.rows;
        expect(looksOptimisedAway(close[0], findNoop(close))).toBe(true);
    });

    it('divides by the chosen baseline, else the first non-Noop benchmark', () => {
        expect(divisorFor(rows, 'baseline', 'B')).toMatchObject({divisor: 20, against: 'B'});
        expect(divisorFor(rows, 'baseline', 'Missing')).toMatchObject({divisor: 10, against: 'A'});
    });

    it('divides by the chosen time', () => {
        const [a] = parseBenchmarkJson(JSON.stringify({benchmarks: [entry('A', 10, {real_time: 30})]}))!.rows;
        expect(divisorFor([a], 'baseline', 'A', 'cpu').divisor).toEqual(10);
        expect(divisorFor([a], 'baseline', 'A', 'real').divisor).toEqual(30);
    });

    it('flags benchmarks close to Noop', () => {
        const noop = rows.find(r => r.name === 'Noop');
        expect(looksOptimisedAway(rows[3], noop)).toBe(true);
        expect(looksOptimisedAway(rows[0], noop)).toBe(false);
        expect(looksOptimisedAway(rows[2], noop)).toBe(false);
        expect(looksOptimisedAway(rows[3], undefined)).toBe(false);
    });
});

describe('Benchmark formatting', () => {
    it('formats numbers', () => {
        expect(formatNumber(1.23456)).toEqual('1.23');
        expect(formatNumber(1234)).toEqual('1234');
        expect(formatNumber(12345)).toEqual('12.3k');
        expect(formatNumber(1.079e10)).toEqual('10.8G');
        expect(formatNumber(1e-7)).toEqual('<0.001');
        expect(formatNumber(0)).toEqual('0');
    });

    it('formats times with a fitting unit', () => {
        expect(formatNs(2.5)).toEqual('2.5 ns');
        expect(formatNs(1350)).toEqual('1.35 µs');
        expect(formatNs(3.2e7)).toEqual('32 ms');
        expect(formatNs(2e9)).toEqual('2 s');
    });

    it('describes ratios', () => {
        expect(describeRatio(10, 14, 'B')).toEqual('1.40x faster than B (14 ns)');
        expect(describeRatio(14, 10, 'A')).toEqual('1.40x slower than A (10 ns)');
        expect(describeRatio(10, 13.8, 'B')).toEqual('1.38x faster than B (13.8 ns)');
        expect(describeRatio(10, 10.04, 'A')).toEqual('same time as A (10 ns)');
        expect(describeRatio(10, 10.06, 'A')).toEqual('1.01x faster than A (10.1 ns)');
        expect(describeRatio(999.7, 1, 'Noop')).toEqual('1000x slower than Noop (1 ns)');
        expect(describeRatio(12345.6, 1, 'Noop')).toEqual('12300x slower than Noop (1 ns)');
        expect(describeRatio(0.3, 3e7, 'A')).toEqual('100000000x faster than A (30 ms)');
        expect(describeRatio(0, 10, 'A')).toEqual('');
    });
});

describe('Benchmark results notice', () => {
    const result = (extra: Partial<CompilationResult>): CompilationResult => ({
        code: 0,
        timedOut: false,
        stdout: [],
        stderr: [],
        didExecute: true,
        ...extra,
    });

    it('says nothing when the program failed', () => {
        expect(resultsNotice(result({code: 1}), false, 0)).toBeUndefined();
    });

    it('explains a timeout, unreadable results and a non-benchmark program', () => {
        expect(resultsNotice(result({timedOut: true, code: -1}), false, 0)).toMatch(
            /ran out of time before any benchmark finished.*all of its repetitions/,
        );
        expect(resultsNotice(result({}), true, 0)).toMatch(/could be read/);
        expect(resultsNotice(result({}), false, 0)).toMatch(/BENCHMARK_MAIN/);
    });

    it('says when results are partial because of a timeout, and nothing when they are complete', () => {
        expect(resultsNotice(result({timedOut: true, code: -1}), true, 5)).toMatch(
            /only 5 of the benchmarks.*repetitions of the benchmark it was running are lost/,
        );
        expect(resultsNotice(result({}), true, 5)).toBeUndefined();
        expect(resultsNotice(result({code: 139}), true, 5)).toMatch(/may be incomplete/);
    });
});

describe('Benchmark optimisation flag check', () => {
    it('spots optimisation flags', () => {
        for (const opts of ['-O2', '-O', '-O3 -march=native', '-g -Ofast', '-Os', '/O2', '-O0 -O2'])
            expect(looksOptimised(opts)).toBe(true);
    });

    it('treats -O0, -Og and no flag as unoptimised', () => {
        for (const opts of ['', '-O0', '-Og', '-g', '-fno-O2', '-DO2', '-O2 -O0'])
            expect(looksOptimised(opts)).toBe(false);
    });
});

describe('Benchmark library build type', () => {
    it('flags a Debug build of Google Benchmark', () => {
        expect(linkedDebugLibrary({libraryBuildType: 'debug'})).toBe(true);
        expect(linkedDebugLibrary({libraryBuildType: 'DEBUG'})).toBe(true);
    });

    it('does not flag a Release build, or results that do not say', () => {
        expect(linkedDebugLibrary({libraryBuildType: 'release'})).toBe(false);
        expect(linkedDebugLibrary({})).toBe(false);
    });
});

describe('Argument axis', () => {
    it('is logarithmic only for a geometric sweep', () => {
        expect(useLogArgAxis([8, 64, 512, 4096, 8192])).toBe(true);
        expect(useLogArgAxis([1024, 2048, 4096, 8192, 16384, 32768])).toBe(true);
        expect(useLogArgAxis([4, 8, 16, 32])).toBe(false);
        expect(useLogArgAxis([7, 17, 57, 177])).toBe(true);
        expect(useLogArgAxis([0, 1, 10, 100, 1000])).toBe(false);
        expect(useLogArgAxis([...Array(100).keys()].map(i => i + 1))).toBe(false);
        expect(useLogArgAxis([304089172, 424238335, 596516649, 2044897763])).toBe(false);
        expect(useLogArgAxis([8, 64, 512, 4096, 4200])).toBe(true);
        expect(useLogArgAxis([8, 64, 512, 4096, 5000])).toBe(true);
        expect(useLogArgAxis([1, 2, 3, 100, 10000])).toBe(false);
        expect(useLogArgAxis([8, 8192])).toBe(false);
    });
});
