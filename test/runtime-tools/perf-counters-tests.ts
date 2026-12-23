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

import {afterEach, describe, expect, it, vi} from 'vitest';

import * as exec from '../../lib/exec.js';
import {PerfSettings, recordWithPerf} from '../../lib/runtime-tools/perf.js';
import {
    addPerfCounters,
    countBenchmarks,
    countersWrapperArgs,
    getPerfCounters,
    PerfCounter,
    PerfScript,
    parsePerfScript,
    TimedStretches,
    timedSpansOf,
} from '../../lib/runtime-tools/perf-counters.js';
import {CompilationResult, ExecutionOptions} from '../../types/compilation/compilation.interfaces.js';
import {UnprocessedExecResult} from '../../types/execution/execution.interfaces.js';
import type {PerfCountersBlock} from '../../types/execution/perf-counters.interfaces.js';
import {ArtifactType} from '../../types/tool.interfaces.js';

// The fixtures below are synthetic, in the layout of `perf script -F tid,time,period,event` output: one line per
// member of the group that counted something at a sample, "tid time: delta event:".

const counters: PerfCounter[] = [
    {id: 'instructions', event: 'instructions', name: 'Instructions', description: 'Instructions executed.'},
    {id: 'l1d', event: 'l1d.replacement', name: 'L1D misses', description: 'Lines brought into L1D.'},
];

const settings: PerfSettings = {
    recordPath: '/var/lib/ce-perf/perf',
    annotatePath: '/usr/bin/perf',
    addr2linePath: '/usr/bin/addr2line',
    cxxfiltPath: '/usr/bin/c++filt',
    callGraph: '',
    annotateTimeoutMs: 2000,
    counters,
    countersPeriodNs: 1000000,
    countersTimeoutMs: 1500,
    sampledEvent: 'cycles',
    sampledEvents: ['cycles'],
};

const ran: UnprocessedExecResult = {
    code: 0,
    okToCache: true,
    timedOut: false,
    filenameTransform: x => x,
    stdout: '',
    stderr: '',
    truncated: false,
    execTime: 1,
};

const MS = 1e6;
const START_NS = 1e11;
const at = (ms: number) => START_NS + ms * MS;

// What one thread did in one millisecond slice: the CPU time and the events counted.
type Slice = {cpuNs?: number; instructions?: number; l1d?: number};

const slices = (n: number, per: Slice = {}): Slice[] =>
    Array.from({length: n}, () => ({instructions: 3000000, l1d: 1000, ...per}));

// Prints the slices of one thread the way perf script would, one line per member, starting at the given millisecond.
function script(tid: number, startMs: number, threadSlices: Slice[]): string {
    return threadSlices
        .flatMap((slice, i) => {
            const time = (at(startMs + i + 1) / 1e9).toFixed(9);
            const line = (delta: number, event: string) => `${String(tid).padStart(7)} ${time}: ${delta} ${event}: \n`;
            return [
                line(slice.cpuNs ?? MS, 'task-clock/period=1000000/u'),
                // Like perf, leave out the members that counted nothing.
                slice.instructions ? line(slice.instructions, 'instructions:u') : '',
                slice.l1d ? line(slice.l1d, 'l1d.replacement:u') : '',
            ];
        })
        .join('');
}

// The line for a thread that Google Benchmark named, once it had started.
const named = (tid: number, name: string) =>
    `${String(tid).padStart(7)} 100.000000000: PERF_RECORD_COMM: ${name}:7/${tid}\n`;

describe('perf script parsing', () => {
    const samplesOf = (text: string, group = counters) => parsePerfScript(text, group)?.samples;

    it('reads one sample from the lines of its members', () => {
        const samples = samplesOf(script(4242, 0, [{instructions: 7, l1d: 3}]));
        expect(samples).toEqual([
            {
                tid: '4242',
                timeNs: at(1),
                deltas: new Map([
                    ['timer', 1000000],
                    ['instructions', 7],
                    ['l1d', 3],
                ]),
            },
        ]);
    });

    it('keeps samples of different threads or times apart', () => {
        const samples = samplesOf(script(1, 0, [{}, {}]) + script(2, 0, [{}]))!;
        expect(samples.map(s => [s.tid, s.timeNs])).toEqual([
            ['1', at(1)],
            ['1', at(2)],
            ['2', at(1)],
        ]);
    });

    it('recognises events however perf spells the PMU and the modifiers', () => {
        const text = [
            '1 5.000000001: 1000000 task-clock/period=1000000/u:',
            '1 5.000000001: 12 cpu/instructions/u:',
            '1 5.000000001: 3 l1d.replacement:u:',
        ].join('\n');
        expect(samplesOf(text)![0].deltas.get('instructions')).toEqual(12);
    });

    it('reads events that are named through their PMU with period=0, as perf prints them', () => {
        // Two samples of a c8i host's counting group, as perf script printed them.
        const text = [
            '   3297   364.863037:    1006609                    task-clock/period=1000000/u: ',
            '   3297   364.863037:    1338915                                 instructions:u: ',
            '   3297   364.863037:       2252        cpu/mem_load_retired.l1_miss,period=0/u: ',
            '   3297   364.863037:        403        cpu/mem_load_retired.l2_miss,period=0/u: ',
            '   3297   364.863037:        275 cpu/dtlb_load_misses.walk_completed,period=0/u: ',
            '   3297   364.863037:        579      cpu/itlb_misses.walk_completed,period=0/u: ',
            '   3297   364.864036:     999564                    task-clock/period=1000000/u: ',
            '   3297   364.864036:    5595185                                 instructions:u: ',
            '   3297   364.864036:        118        cpu/mem_load_retired.l1_miss,period=0/u: ',
            '   3297   364.864036:          2        cpu/mem_load_retired.l2_miss,period=0/u: ',
            '   3297   364.864036:          1 cpu/dtlb_load_misses.walk_completed,period=0/u: ',
            '   3297   364.864036:         22      cpu/itlb_misses.walk_completed,period=0/u: ',
            '',
        ].join('\n');
        const event = (id: string, name: string): PerfCounter => ({id, event: name, name: id, description: ''});
        const samples = samplesOf(text, [
            event('instructions', 'instructions'),
            event('l1d', 'cpu/mem_load_retired.l1_miss,period=0/'),
            event('l2', 'cpu/mem_load_retired.l2_miss,period=0/'),
            event('dtlb', 'cpu/dtlb_load_misses.walk_completed,period=0/'),
            event('itlb', 'cpu/itlb_misses.walk_completed,period=0/'),
        ])!;
        expect(samples.map(sample => Object.fromEntries(sample.deltas))).toEqual([
            {timer: 1006609, instructions: 1338915, l1d: 2252, l2: 403, dtlb: 275, itlb: 579},
            {timer: 999564, instructions: 5595185, l1d: 118, l2: 2, dtlb: 1, itlb: 22},
        ]);
    });

    it('keeps events apart whose names through the PMU start alike', () => {
        const text = [
            '1 5.000000001: 1000000 task-clock/period=1000000/u:',
            '1 5.000000001: 7 cpu/l2_rqsts.miss,period=0/u:',
            '1 5.000000001: 9 cpu/l2_rqsts.miss_rate,period=0/u:',
        ].join('\n');
        const event = (id: string, name: string): PerfCounter => ({id, event: name, name: id, description: ''});
        const both = [event('rate', 'cpu/l2_rqsts.miss_rate,period=0/'), event('miss', 'cpu/l2_rqsts.miss,period=0/')];
        const deltas = samplesOf(text, both)![0].deltas;
        expect([deltas.get('miss'), deltas.get('rate')]).toEqual([7, 9]);
        // An event of the group only: one that merely starts like it is refused.
        expect(samplesOf(text, [both[1]])).toBeUndefined();
    });

    it('reads nothing as no samples', () => {
        expect(samplesOf('')).toEqual([]);
        expect(samplesOf('\n\n')).toEqual([]);
    });

    it('refuses output that is not in the expected form', () => {
        const good = script(1, 0, [{}]);
        expect(samplesOf('1 5.000000001: 7\n')).toBeUndefined();
        expect(samplesOf(good.replace('task-clock', 'cycles'))).toBeUndefined();
        expect(samplesOf(good.replace(' 1000000 ', ' lots '))).toBeUndefined();
        expect(samplesOf(good.replace(/(\d+\.\d+):/g, 'noon:'))).toBeUndefined();
        expect(samplesOf(good.replace('100.001000000:', '100.x:'))).toBeUndefined();
    });

    it('reads a sample that has only the leader line as having counted nothing else', () => {
        const samples = samplesOf('   1543   877.740441130:   1000486       task-clock/period=1000000/u: \n', counters);
        expect(samples).toEqual([
            {
                tid: '1543',
                timeNs: 877740441130,
                deltas: new Map([
                    ['timer', 1000486],
                    ['instructions', 0],
                    ['l1d', 0],
                ]),
            },
        ]);
    });

    it('refuses an event that is not one of the group', () => {
        expect(samplesOf('1 5.000000001: 7 cycles:u:\n')).toBeUndefined();
    });

    it('finds the threads that Google Benchmark timed among the task events', () => {
        const text = [
            '      0     0.000000000: PERF_RECORD_COMM: perf-exec:10990/10990',
            '  10994   981.547796077: PERF_RECORD_COMM exec: a.out:10994/10994',
            '  10994   981.555574952: PERF_RECORD_COMM: ce-timer-0:10994/10994',
            '  10994   981.560087487:    1000000  task-clock:u: ',
            '  10994   981.563644525: PERF_RECORD_FORK(10994:10995):(10994:10994)',
            '  10996   981.563844667: PERF_RECORD_COMM: ce-timer-12:10994/10996',
            '  10995   981.570346012: PERF_RECORD_EXIT(10994:10995):(10992:10992)',
        ].join('\n');
        const {samples, timedThreads} = parsePerfScript(text, counters)!;
        expect(samples.length).toEqual(1);
        expect(timedThreads).toEqual(
            new Map([
                ['10994', 0],
                ['10996', 12],
            ]),
        );
    });
});

describe('counting each benchmark', () => {
    const scriptOf = (...scripts: string[]): PerfScript => parsePerfScript(scripts.join(''), counters)!;
    const main = named(1, 'ce-timer-0');
    // The stretches of one thread, as [from, to] in milliseconds.
    const timed = (run_name: string, stretches: [number, number][], shortMs = 0, thread = 0): TimedStretches => ({
        run_name,
        thread,
        short_ns: shortMs * MS,
        stretches: stretches.map(([from, to]) => [at(from), at(to)]),
    });
    const count = (samples: PerfScript, ...stretches: TimedStretches[]) =>
        countBenchmarks(samples, stretches, counters).benchmarks!;

    it('gives each benchmark the slices that were wholly inside its stretches, whatever order they ran in', () => {
        const samples = scriptOf(main, script(1, 0, [...slices(41), ...slices(100, {instructions: 1000000, l1d: 50})]));
        expect(
            count(
                samples,
                timed('A', [
                    [0.5, 20.5],
                    [21.5, 40.5],
                ]),
                timed('B', [
                    [41.5, 70],
                    [80, 90.5],
                ]),
            ),
        ).toEqual({
            A: {
                cpuNs: 37 * MS,
                activeFraction: 1,
                approximate: false,
                counts: {instructions: 37 * 3000000, l1d: 37 * 1000},
            },
            B: {
                cpuNs: 38 * MS,
                activeFraction: 1,
                approximate: false,
                counts: {instructions: 38 * 1000000, l1d: 38 * 50},
            },
        });
    });

    it('takes repetitions and benchmarks that are interleaved for what they are', () => {
        const samples = scriptOf(main, script(1, 0, slices(100)));
        const counted = count(
            samples,
            timed('A', [
                [0, 20],
                [50, 70],
            ]),
            timed('B', [
                [20, 50],
                [70, 100],
            ]),
        );
        // The first sample has no known start.
        expect(counted).toMatchObject({A: {cpuNs: 39 * MS}, B: {cpuNs: 60 * MS}});
    });

    it('adds up the threads of a benchmark, each by its own stretches', () => {
        const samples = scriptOf(main, named(2, 'ce-timer-1'), script(1, 0, slices(50)), script(2, 0, slices(50)));
        // The second thread has its timer paused for part of the time that the first one is timing.
        const counted = count(
            samples,
            timed('A', [[10, 40]]),
            timed(
                'A',
                [
                    [10, 15],
                    [35, 40],
                ],
                0,
                1,
            ),
        );
        expect(counted).toMatchObject({A: {cpuNs: 40 * MS, activeFraction: 1}});
    });

    it("leaves out threads of the program's own, which Google Benchmark doesn't time", () => {
        const samples = scriptOf(main, script(1, 0, slices(50, {cpuNs: 0.01 * MS})), script(2, 0, slices(50)));
        expect(count(samples, timed('A', [[0, 50]]))).toEqual({A: {unavailable: 'too-short'}});
    });

    it('says why a benchmark has no counts, and still counts the others', () => {
        const samples = scriptOf(main, script(1, 0, slices(200)));
        expect(
            count(
                samples,
                timed('Counted', [[10, 50]], 30),
                timed('Empty', [], 0.01),
                timed('Short', [[60, 75]]),
                timed('Pauses', [[80, 105]], 300),
            ),
        ).toMatchObject({
            Counted: {cpuNs: 40 * MS},
            Empty: {unavailable: 'too-short'},
            Short: {unavailable: 'too-short'},
            Pauses: {unavailable: 'timing-unclear'},
        });
    });

    it('marks counts approximate when the counters were on the CPU for under 90% of the time', () => {
        const samples = scriptOf(main, script(1, 0, slices(50, {cpuNs: 0.8 * MS})));
        expect(count(samples, timed('A', [[0, 50]])).A).toMatchObject({approximate: true});
    });

    it('reports that nothing was counted when the group never produced a sample', () => {
        expect(countBenchmarks(parsePerfScript('', counters)!, [timed('A', [[0, 50]])], counters)).toMatchObject({
            unavailable: 'not-counted',
        });
    });

    it('keeps a benchmark called __proto__ as an ordinary entry', () => {
        const counted = count(scriptOf(main, script(1, 0, slices(50))), timed('__proto__', [[0, 50]]));
        expect(Object.keys(counted)).toEqual(['__proto__']);
    });
});

describe("when each benchmark's timing loops ran", () => {
    const stretches = (run_name: string, list: [number, number][], thread = 0, short_ns = 0): TimedStretches => ({
        run_name,
        thread,
        short_ns,
        stretches: list.map(([from, to]) => [at(from), at(to)]),
    });
    const spansOf = (text: string, ...timed: TimedStretches[]) => {
        const recorded = parsePerfScript(text, counters)!;
        return timedSpansOf(recorded, timed, countBenchmarks(recorded, timed, counters));
    };
    const main = named(1, 'ce-timer-0');

    it('gives each counted benchmark its stretches, the one that ran first at the front', () => {
        // The library lists the benchmarks by name.
        const spans = spansOf(
            main + script(1, 0, slices(100)),
            stretches('BM_A', [[60, 95]]),
            stretches('BM_B', [
                [5, 30],
                [32, 55],
            ]),
        );
        expect([...spans.threads]).toEqual([['1', 0]]);
        expect([...spans.benchmarks]).toEqual([
            [
                'BM_B',
                [
                    {thread: 0, startNs: at(5), endNs: at(30)},
                    {thread: 0, startNs: at(32), endNs: at(55)},
                ],
            ],
            ['BM_A', [{thread: 0, startNs: at(60), endNs: at(95)}]],
        ]);
    });

    it('knows every thread that had an index, also one that was too idle for a count', () => {
        const spans = spansOf(
            main +
                named(2, 'ce-timer-1') +
                named(3, 'ce-timer-1') +
                script(1, 0, slices(100)) +
                script(2, 5, slices(40)),
            stretches('BM_A', [[5, 45]]),
            stretches('BM_A', [[6, 44]], 1),
            stretches('BM_B', [[55, 95]]),
            stretches('BM_B', [[56, 94]], 1),
        );
        expect([...spans.threads]).toEqual([
            ['1', 0],
            ['2', 1],
            ['3', 1],
        ]);
        expect([...spans.benchmarks.values()].map(list => list.map(({thread}) => thread))).toEqual([
            [0, 1],
            [0, 1],
        ]);
    });

    it('takes no more room for more threads, as a program chooses how many have an index', () => {
        const timedThreads = new Map(Array.from({length: 1000}, (_, i) => [String(i), 0]));
        const timed = stretches('BM_A', Array(1000).fill([0, 1e6]));
        const block: PerfCountersBlock = {
            counters: [],
            benchmarks: {BM_A: {cpuNs: 1, activeFraction: 1, approximate: false, counts: {}}},
        };
        const {benchmarks} = timedSpansOf({samples: [], timedThreads}, [timed], block);
        expect(benchmarks.get('BM_A')).toHaveLength(1000);
    });

    it('has none for a benchmark without counts, or for a run without any', () => {
        const spans = spansOf(
            main + script(1, 0, slices(100)),
            stretches('BM_Short', [[1, 6]]),
            stretches('BM_Paused', [[10, 40]], 0, 500 * MS),
            stretches('BM_Long', [[50, 90]]),
        );
        expect([...spans.benchmarks.keys()]).toEqual(['BM_Long']);
        expect(spansOf('', stretches('BM_Long', [[50, 90]])).benchmarks.size).toBe(0);
    });
});

describe('perf counters in the run', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('reads the counters from properties', () => {
        const props = {
            perfCounters: 'instructions:l1d',
            'perfCounter.instructions.event': 'instructions',
            'perfCounter.instructions.name': 'Instructions',
            'perfCounter.instructions.description': 'Instructions executed.',
            'perfCounter.l1d.event': 'l1d.replacement',
            'perfCounter.l1d.name': 'L1D misses',
            'perfCounter.l1d.description': 'Lines brought into L1D.',
        } as Record<string, string>;
        expect(getPerfCounters(((key: string, d?: string) => props[key] ?? d) as any)).toEqual(counters);
        expect(getPerfCounters(((_key: string, d?: string) => d) as any)).toEqual([]);
    });

    it('wraps the annotating perf in a counting perf, with the clock that the timed stretches are on', () => {
        const options: ExecutionOptions = {timeoutMs: 30000};
        recordWithPerf(options, settings, '/tmp/home');
        expect(options.wrapper).toEqual('/var/lib/ce-perf/perf');
        const args = options.wrapperArgs!;
        expect(args.slice(0, 7)).toEqual([
            'record',
            '-q',
            '-k',
            'CLOCK_MONOTONIC',
            '--no-buildid',
            '--no-buildid-cache',
            '-o',
        ]);
        expect(args[7]).toEqual(path.join('/tmp/home', 'perf-counters.data'));
        expect(args.slice(8, 12)).toEqual([
            '-e',
            '{task-clock/period=1000000/u,instructions:u,l1d.replacement:u}:S',
            '--',
            '/var/lib/ce-perf/perf',
        ]);
        // The annotating perf is the rest, as it is without counters.
        expect(args.slice(12, 15)).toEqual(['record', '-q', '-e']);
        expect(args.slice(-3)).toEqual(['-o', path.join('/tmp/home', 'perf.data'), '--']);
    });

    it('puts the modifier of an event that is named through its PMU after the slash', () => {
        const l1d = {...counters[1], event: 'cpu/mem_load_retired.l1_miss,period=0/'};
        const args = countersWrapperArgs({...settings, counters: [counters[0], l1d]}, '/tmp/home');
        expect(args[args.indexOf('-e') + 1]).toEqual(
            '{task-clock/period=1000000/u,instructions:u,' + 'cpu/mem_load_retired.l1_miss,period=0/u}:S',
        );
    });

    it('adds no counting perf without counters', () => {
        expect(countersWrapperArgs({...settings, counters: []}, '/tmp/home')).toEqual([]);
        const options: ExecutionOptions = {timeoutMs: 30000};
        recordWithPerf(options, {...settings, counters: []}, '/tmp/home');
        expect(options.wrapperArgs?.slice(0, 3)).toEqual(['record', '-q', '-e']);
    });

    describe('read-back', () => {
        const timed = [
            {run_name: 'BM_A', thread: 0, short_ns: 0, stretches: [[at(0), at(31)]]},
            {run_name: 'BM_B', thread: 0, short_ns: 0, stretches: [[at(31), at(71)]]},
        ];
        const benchmarkJson = {context: {num_cpus: 2}, benchmarks: [{name: 'BM_A'}, {name: 'BM_B'}]};
        const output = named(7, 'ce-timer-0') + script(7, 0, slices(80));
        const newResult = (ce_timed_stretches: unknown = timed) =>
            ({
                okToCache: true,
                artifacts: [
                    {
                        type: ArtifactType.googlebenchmarkjson,
                        name: 'benchmark.json',
                        title: 'Google Benchmark results',
                        content: Buffer.from(JSON.stringify({...benchmarkJson, ce_timed_stretches})).toString('base64'),
                    },
                ],
            }) as unknown as CompilationResult;
        const blockOf = (result: CompilationResult) =>
            JSON.parse(Buffer.from(result.artifacts![0].content, 'base64').toString('utf8'));

        it('reads the recording jailed, in parallel limits, and puts the counts in the results', async () => {
            const execute = vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: output});
            const result = newResult();
            const spans = await addPerfCounters(result, '/tmp/home', settings, 1200);
            expect([...spans!.benchmarks.keys()]).toEqual(['BM_A', 'BM_B']);
            expect(spans!.threads.size).toBeGreaterThan(0);

            const [command, args, options] = execute.mock.calls[0];
            expect(command).toEqual('/usr/bin/perf');
            expect(args).toEqual([
                'script',
                '-i',
                path.join('/tmp/home', 'perf-counters.data'),
                '--ns',
                '--show-task-events',
                '-F',
                'tid,time,period,event',
            ]);
            expect(options).toMatchObject({customCwd: '/tmp/home', appHome: '/tmp/home', timeoutMs: 1200});
            expect(options?.env).toMatchObject({PERF_CONFIG_NOGLOBAL: '1', PERF_CONFIG_NOSYSTEM: '1'});
            const out = blockOf(result);
            expect(out.context).toEqual({num_cpus: 2});
            expect(out.ce_perf_counters.counters.map((c: any) => c.id)).toEqual(['instructions', 'l1d']);
            expect(out.ce_timed_stretches).toBeUndefined();
            expect(Object.keys(out.ce_perf_counters.benchmarks)).toEqual(['BM_A', 'BM_B']);
            expect(out.ce_perf_counters.benchmarks.BM_B.counts.instructions).toEqual(120000000);
            expect(result.okToCache).toBe(true);
        });

        it('never takes more time than the annotation is given, or than perfCountersTimeoutMs', async () => {
            const execute = vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: output});
            await addPerfCounters(newResult(), '/tmp/home', settings, 5000);
            expect(execute.mock.calls[0][2]?.timeoutMs).toEqual(1500);
        });

        it('has no counts to add if the program wrote no results', async () => {
            const execute = vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: output});
            const result = {okToCache: true} as CompilationResult;
            await addPerfCounters(result, '/tmp/home', settings, 1200);
            expect(execute).not.toHaveBeenCalled();
            expect(result.artifacts).toBeUndefined();
        });

        it.each([
            ['exits with an error', {...ran, code: 1, stderr: 'no such file'}],
            ['times out', {...ran, code: 0, timedOut: true, stdout: output}],
            ['prints something else', {...ran, stdout: 'Warning: hello\n'}],
        ])('says it failed, and keeps the run out of the cache, when perf script %s', async (_what, outcome) => {
            vi.spyOn(exec, 'execute').mockResolvedValue(outcome);
            const result = newResult();
            await addPerfCounters(result, '/tmp/home', settings, 1200);
            expect(blockOf(result).ce_perf_counters.unavailable).toEqual('failed');
            expect(blockOf(result).ce_perf_counters.benchmarks).toBeUndefined();
            expect(result.okToCache).toBe(false);
        });

        it('says it failed, but lets the run be cached, when perf script prints more than it may', async () => {
            // A rerun would print as much again.
            vi.spyOn(exec, 'execute').mockResolvedValue({...ran, truncated: true, stdout: output});
            const result = newResult();
            await addPerfCounters(result, '/tmp/home', settings, 1200);
            expect(blockOf(result).ce_perf_counters.unavailable).toEqual('failed');
            expect(result.okToCache).toBe(true);
        });

        it("says it failed, without an unhandled rejection, when perf script can't start", async () => {
            vi.spyOn(exec, 'execute').mockRejectedValue(new Error('spawn ENOENT'));
            const result = newResult();
            await addPerfCounters(result, '/tmp/home', settings, 1200);
            expect(blockOf(result).ce_perf_counters.unavailable).toEqual('failed');
            expect(result.okToCache).toBe(false);
        });

        it('says nothing was counted when perf script printed no samples, and keeps the run out of the cache', async () => {
            vi.spyOn(exec, 'execute').mockResolvedValue(ran);
            const result = newResult();
            await addPerfCounters(result, '/tmp/home', settings, 1200);
            expect(blockOf(result).ce_perf_counters.unavailable).toEqual('not-counted');
            expect(result.okToCache).toBe(false);
        });

        it.each([
            ['no timings', undefined],
            ['timings of another form', [{run_name: 'BM_A', thread: 0, short_ns: 0, stretches: [[1]]}]],
        ])('says so, without reading anything, if the results have %s', async (_what, stretches) => {
            const execute = vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: output});
            const result = newResult(stretches ?? null);
            await addPerfCounters(result, '/tmp/home', settings, 1200);
            expect(execute).not.toHaveBeenCalled();
            expect(blockOf(result).ce_perf_counters.unavailable).toEqual('no-timings');
            expect(result.okToCache).toBe(true);
        });

        it('leaves unreadable results alone but keeps them out of the cache', async () => {
            const execute = vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: output});
            const result = newResult();
            result.artifacts![0].content = Buffer.from('not json').toString('base64');
            await addPerfCounters(result, '/tmp/home', settings, 1200);
            expect(execute).not.toHaveBeenCalled();
            expect(result.okToCache).toBe(false);
        });
    });
});
