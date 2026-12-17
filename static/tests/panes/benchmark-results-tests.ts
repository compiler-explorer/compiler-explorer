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
    describeArchive,
    describeRatio,
    divisorFor,
    findNoop,
    formatNs,
    formatNumber,
    HARDWARE_GROUP_TITLE,
    hardwareCell,
    hardwareNote,
    IPC_HINT,
    ipcCell,
    ipcFollows,
    linkedDebugLibrary,
    looksOptimised,
    looksOptimisedAway,
    offeredPerfEvent,
    parseArchivedQuickBench,
    parseBenchmarkJson,
    perfEventLabel,
    resultsNotice,
    sameSource,
    sourceFingerprint,
    splitFamily,
    suitsLineChart,
    useLogArgAxis,
} from '../../../shared/benchmark-results.js';
import type {CompilationResult} from '../../../types/compilation/compilation.interfaces.js';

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

    it('asks perf for the chosen event only while the site offers it', () => {
        const offered = ['cycles', 'cpu-clock'];
        expect(offeredPerfEvent('cpu-clock', offered)).toBe('cpu-clock');
        // The first is the host's own event, so the request names none: it is the request a pane with no picker sends.
        expect(offeredPerfEvent('cycles', offered)).toBeUndefined();
        expect(offeredPerfEvent('', offered)).toBeUndefined();
        expect(offeredPerfEvent(undefined, offered)).toBeUndefined();
        // A link saved where the event was offered, opened where it isn't.
        expect(offeredPerfEvent('cpu-clock', [])).toBeUndefined();
        expect(offeredPerfEvent('instructions', offered)).toBeUndefined();
        expect(offeredPerfEvent(['cycles'], offered)).toBeUndefined();
    });

    it('names the default event and the cheaper ones in the picker', () => {
        expect(perfEventLabel('cycles', true)).toBe('perf: cycles (default)');
        expect(perfEventLabel('cpu-clock', false)).toBe('perf: cpu-clock (lower overhead)');
        expect(perfEventLabel('cpu-clock', true)).toBe('perf: cpu-clock (default)');
        expect(perfEventLabel('cycles', false)).toBe('perf: cycles');
        expect(perfEventLabel('constructor', false)).toBe('perf: constructor');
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
            /ran out of time before any benchmark finished.*all of its repetitions have run/,
        );
        expect(resultsNotice(result({}), true, 0)).toMatch(/could be read/);
        expect(resultsNotice(result({}), false, 0)).toMatch(/BENCHMARK_MAIN/);
    });

    it('says when results are partial because of a timeout, and nothing when they are complete', () => {
        expect(resultsNotice(result({timedOut: true, code: -1}), true, 5)).toMatch(
            /only 5 of the benchmarks.*all of its repetitions have run/,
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

const COUNTERS = [
    ['instructions', 'Instructions', 'Instructions executed in user space.'],
    ['l1d', 'L1D misses', 'Cache lines brought into the L1 data cache because the data was not already there.'],
    ['l2', 'L2 misses', 'Requests that missed the L2 cache and went on to L3 or memory: data, code and prefetches.'],
    ['dtlb', 'dTLB walks', 'Data loads whose address was in no TLB, so the CPU walked the page tables.'],
    ['itlb', 'iTLB walks', 'Instruction fetches whose address was in no TLB, so the CPU walked the page tables.'],
].map(([id, name, description]) => ({id, name, description}));

// A benchmark's CPU time (ns), then its counts in COUNTERS order (all measured over 512 ms) or the reason it has none.
type Counted = [name: string, cpu: number, counts?: number[] | string, extra?: Record<string, unknown>];

// Google Benchmark's JSON as a server with hardware counters sends it. A null block leaves the block out.
function benchmarkJson(rows: Counted[], block: Record<string, unknown> | null = {}, counters = COUNTERS) {
    const benchmarks = Object.fromEntries(
        rows
            .filter(([, , counts]) => counts)
            .map(([name, , counts, extra]) => [
                name,
                typeof counts === 'string'
                    ? {unavailable: counts}
                    : {
                          cpuNs: 512e6,
                          activeFraction: 1,
                          approximate: false,
                          counts: Object.fromEntries(counters.map((c, i) => [c.id, counts![i]])),
                          ...extra,
                      },
            ]),
    );
    return {
        context: {num_cpus: 4, ce_cpu_model: 'Intel(R) Xeon(R) Platinum 8488C'},
        benchmarks: rows.map(([name, cpu]) => entry(name, cpu)),
        ...(block && {ce_perf_counters: {counters, benchmarks, ...block}}),
    };
}

const CHASE: Counted[] = [
    ['BM_Chase/16384', 1.21, [2538842975, 507769, 169256, 0, 0]],
    ['BM_Chase/1048576', 4.84, [634710744, 101553719, 105785, 42314, 31736]],
    ['BM_Chase/268435456', 71.3, [43085554, 23984292, 19962973, 10340533, 8617]],
];

const FIXTURES: Record<string, object> = {
    'all-counters': benchmarkJson(CHASE),
    'no-block': benchmarkJson(
        [
            ['BM_Sort', 18400],
            ['BM_Copy', 320],
        ],
        null,
    ),
    mixed: benchmarkJson([
        ['BM_Sort', 18400, [5899130435, 52869565, 345043, 8626, 56], {activeFraction: 0.74, approximate: true}],
        ['BM_Tiny', 0.24, 'too-short'],
        ['BM_Pause', 950, 'timing-unclear'],
        ['BM_Copy', 320, [2240000000, 40000000, 1280000, 16000, 1600]],
    ]),
    'range-family': benchmarkJson([
        ['BM_Chase/4096', 0.9, [3413333333, 284444, 0, 0, 0]],
        ['BM_Chase/32768', 1.1, [2792727273, 930909, 93091, 0, 186182]],
        ['BM_Chase/262144', 2.6, [1181538462, 88615385, 295385, 39385, 78769]],
        ['BM_Chase/2097152', 4.9, [626938776, 101355102, 52244898, 62694, 52245]],
        ['BM_Chase/16777216', 38.2, [80418848, 13269110, 24125654, 4691099, 5361]],
        ['BM_Chase/134217728', 69.5, [44201439, 7366906, 21364029, 9576978, 3683]],
    ]),
};
// A host that counts cycles too. The counts are in this order.
const WITH_CYCLES = [
    COUNTERS[0],
    {id: 'cycles', name: 'Cycles', description: 'CPU cycles spent in user space.'},
    {id: 'brmiss', name: 'Branch misses', description: 'Branches mispredicted.'},
];
FIXTURES['with-cycles'] = benchmarkJson(
    [
        ['BM_BranchRandom', 1030000, [1370000000, 1918000000, 65000000]],
        ['BM_Arith', 35100, [2940000000, 1960000000, 142000], {activeFraction: 0.74, approximate: true}],
        ['BM_Chase', 415000, [8380000, 1000000000, 4000]],
        ['BM_Stalled', 415000, [20000, 1000000000, 0]],
        ['BM_RoundsDown', 415000, [7149000, 1000000000, 0]],
        ['BM_RoundsUp', 415000, [8351000, 1000000000, 0]],
        ['BM_Tiny', 0.24, 'too-short'],
        ['BM_Idle', 100, [1000, 0, 0]],
    ],
    {},
    WITH_CYCLES,
);
for (const reason of ['not-counted', 'unmatched', 'interleaved', 'failed']) {
    FIXTURES[`run-${reason}`] = benchmarkJson([['BM_Sort', 18400]], {unavailable: reason});
}

function fixture(name: string): string {
    return JSON.stringify(FIXTURES[name]);
}

describe('Hardware counters in benchmark results', () => {
    const cellsOf = (name: string, row: string) => {
        const parsed = parseBenchmarkJson(fixture(name))!;
        const found = parsed.rows.find(r => r.name === row)!;
        return parsed.hardware!.counters.map(counter => hardwareCell(found, counter)!);
    };

    it('shows nothing for results without the block, such as archived ones', () => {
        const parsed = parseBenchmarkJson(fixture('no-block'))!;
        expect(parsed.hardware).toBeUndefined();
        expect(parsed.rows.every(r => r.hardware === undefined)).toBe(true);
        expect(parsed.rows.every(r => Object.keys(r.counters).length === 0)).toBe(true);
        expect(hardwareNote(parsed.hardware)).toBeUndefined();
        const archived = parseArchivedQuickBench({result: JSON.parse(fixture('no-block')), ranAt: '2018-10-14'})!;
        expect(archived.parsed.hardware).toBeUndefined();
    });

    it("is not mistaken for the benchmark's own counters", () => {
        const parsed = parseBenchmarkJson(fixture('all-counters'))!;
        expect(parsed.rows.every(r => Object.keys(r.counters).length === 0)).toBe(true);
        expect(parsed.hardware!.counters.map(c => c.name)).toEqual([
            'Instructions',
            'L1D misses',
            'L2 misses',
            'dTLB walks',
            'iTLB walks',
        ]);
    });

    it('multiplies the counts per CPU time by the CPU time of one iteration', () => {
        expect(cellsOf('all-counters', 'BM_Chase/16384').map(c => c.text)).toEqual(['6', '0.0012', '<0.001', '0', '0']);
        expect(cellsOf('all-counters', 'BM_Chase/268435456').map(c => c.text)).toEqual([
            '6',
            '3.34',
            '2.78',
            '1.44',
            '0.0012',
        ]);
    });

    it('shows a counter that read zero as 0, not as unavailable', () => {
        const cell = cellsOf('all-counters', 'BM_Chase/16384')[4];
        expect(cell).toMatchObject({text: '0', unavailable: false});
    });

    it('explains each cell by its working, relative to the instructions', () => {
        const [instructions, l1d] = cellsOf('all-counters', 'BM_Chase/1048576');
        expect(instructions.title).toEqual('Counted 635M over 512 ms of timed runs.');
        expect(l1d.title).toEqual('160 per 1,000 instructions. Counted 102M over 512 ms of timed runs.');
    });

    it('puts a ~ before approximate numbers, and says how long the counters were on', () => {
        const [instructions, l1d] = cellsOf('mixed', 'BM_Sort');
        expect(instructions.text).toEqual('~212k');
        expect(l1d.text).toEqual('~1900');
        expect(l1d.title).toContain('The counters were active for only 74% of that time, so this is approximate.');
        expect(cellsOf('mixed', 'BM_Copy')[1].text).toEqual('25');
        expect(cellsOf('mixed', 'BM_Copy')[1].title).not.toContain('approximate');
    });

    it('gives n/a, with the reason, to a benchmark that has no counts', () => {
        const short = cellsOf('mixed', 'BM_Tiny');
        expect(short.map(c => c.text)).toEqual(['n/a', 'n/a', 'n/a', 'n/a', 'n/a']);
        expect(short.every(c => c.unavailable)).toBe(true);
        expect(short[0].title).toEqual(
            'The timed runs were too short to count. A longer --benchmark_min_time would fit.',
        );
        expect(cellsOf('mixed', 'BM_Pause')[0].title).toEqual(
            'This benchmark pauses and resumes timing too often to tell its timed code from the rest.',
        );
    });

    it('adds instructions per cycle after the cycles, for a run that counted both', () => {
        const withCycles = parseBenchmarkJson(fixture('with-cycles'))!.hardware!.counters;
        expect(withCycles.map(counter => ipcFollows(counter, withCycles))).toEqual([false, true, false]);
        const without = parseBenchmarkJson(fixture('all-counters'))!.hardware!.counters;
        expect(without.some(counter => ipcFollows(counter, without))).toBe(false);
        const cyclesOnly = withCycles.slice(1);
        expect(cyclesOnly.some(counter => ipcFollows(counter, cyclesOnly))).toBe(false);
        expect(IPC_HINT).toContain('not a count per iteration');
    });

    it('shows instructions per cycle as a ratio, with the counts behind it', () => {
        const rows = parseBenchmarkJson(fixture('with-cycles'))!.rows;
        const cellOf = (name: string) => ipcCell(rows.find(r => r.name === name)!);
        expect(cellOf('BM_BranchRandom')).toEqual({
            text: '0.714',
            title: 'Counted 1.37G instructions and 1.92G cycles over 512 ms of timed runs.',
            unavailable: false,
        });
        expect(cellOf('BM_Arith')!.text).toEqual('~1.5');
        expect(cellOf('BM_Arith')!.title).toContain('active for only 74% of that time');
        // At most four decimals, however slow the code: 0.00838 instructions per cycle.
        expect(cellOf('BM_Chase')!.text).toEqual('0.0084');
        expect(cellOf('BM_Stalled')!.text).toEqual('<0.0001');
        // Rounded once, not to three figures and then to four decimals: 0.007149 and 0.008351.
        expect(cellOf('BM_RoundsDown')!.text).toEqual('0.0071');
        expect(cellOf('BM_RoundsUp')!.text).toEqual('0.0084');
        expect(cellOf('BM_Tiny')).toMatchObject({text: 'n/a', unavailable: true});
        // No cycles counted leaves the cell empty rather than dividing by zero.
        expect(cellOf('BM_Idle')).toBeUndefined();
        const noCycles = parseBenchmarkJson(fixture('all-counters'))!.rows[0];
        expect(ipcCell(noCycles)).toBeUndefined();
    });

    it('has a row for each size of an argument family', () => {
        const parsed = parseBenchmarkJson(fixture('range-family'))!;
        expect(parsed.rows.map(r => r.arg)).toEqual([4096, 32768, 262144, 2097152, 16777216, 134217728]);
        const l1d = parsed.hardware!.counters[1];
        const counted = parsed.rows.map(
            r => ((r.hardware as any).counts.get(l1d.id) / (r.hardware as any).cpuNs) * r.cpuTime,
        );
        expect(counted).toEqual([...counted].sort((a, b) => a - b));
        expect(hardwareCell(parsed.rows[0], l1d)!.text).toEqual('<0.001');
        expect(hardwareCell(parsed.rows.at(-1)!, l1d)!.text).toEqual('1');
    });

    it.each([
        ['not-counted', "No hardware counters for this run: the CPU's counters were not available."],
        ['unmatched', "Hardware counters could not be matched to this run's benchmarks."],
        ['interleaved', "Hardware counters can't be split between benchmarks when random interleaving is on."],
        ['failed', 'Hardware counters could not be read for this run.'],
    ])('says in one note, with no cells, that a run is %s', (reason, note) => {
        const parsed = parseBenchmarkJson(fixture(`run-${reason}`))!;
        expect(parsed.hardware!.unavailable).toEqual(reason);
        expect(hardwareNote(parsed.hardware)).toEqual(note);
        expect(parsed.rows[0].hardware).toBeUndefined();
    });

    it('describes the group', () => {
        // Which counters exist is up to the host's configuration, so the text can't claim any are missing.
        expect(HARDWARE_GROUP_TITLE).not.toContain('L3');
    });

    it('takes a benchmark called constructor or __proto__ for what it is', () => {
        const json = JSON.parse(fixture('all-counters'));
        json.benchmarks = [
            {run_name: 'constructor', name: 'constructor', cpu_time: 1, real_time: 1, run_type: 'iteration'},
            {run_name: '__proto__', name: '__proto__', cpu_time: 1, real_time: 1, run_type: 'iteration'},
        ];
        json.ce_perf_counters.benchmarks = JSON.parse(
            '{"__proto__": {"cpuNs": 1e8, "activeFraction": 1, "approximate": false, "counts": {"instructions": 5e8}}}',
        );
        const parsed = parseBenchmarkJson(JSON.stringify(json))!;
        expect(parsed.rows[0].hardware).toBeUndefined();
        expect(parsed.rows[1].hardware).toMatchObject({kind: 'counts'});
    });

    it('ignores a block it does not understand, leaving the results as they are', () => {
        for (const block of [
            'text',
            {counters: 'none'},
            {counters: []},
            {counters: [{id: 'x'}], benchmarks: {}},
            {counters: [{id: 'i', name: 'I', description: ''}], unavailable: 'because'},
            {counters: [{id: 'i', name: 'I', description: ''}]},
        ]) {
            const json = JSON.parse(fixture('all-counters'));
            json.ce_perf_counters = block;
            const parsed = parseBenchmarkJson(JSON.stringify(json))!;
            expect(parsed.hardware).toBeUndefined();
            expect(parsed.rows).toHaveLength(3);
        }
        const json = JSON.parse(fixture('all-counters'));
        json.ce_perf_counters.benchmarks['BM_Chase/16384'] = {unavailable: 'because'};
        json.ce_perf_counters.benchmarks['BM_Chase/1048576'] = {cpuNs: 0, activeFraction: 1, counts: {}};
        const rows = parseBenchmarkJson(JSON.stringify(json))!.rows;
        expect(rows[0].hardware).toBeUndefined();
        expect(rows[1].hardware).toBeUndefined();
        expect(rows[2].hardware).toMatchObject({kind: 'counts'});
    });
});
