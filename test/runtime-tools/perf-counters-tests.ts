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

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import {afterAll, afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import * as exec from '../../lib/exec.js';
import {PerfSettings, recordWithPerf} from '../../lib/runtime-tools/perf.js';
import {
    addPerfCounters,
    attributeSlices,
    CounterSample,
    countersWrapperArgs,
    FlushWatcher,
    finalCpuNsOf,
    getPerfCounters,
    MAX_FLUSHES,
    PerfCounter,
    Progress,
    parsePerfScript,
    progressOf,
    runNamesOf,
    sliceSamples,
} from '../../lib/runtime-tools/perf-counters.js';
import {CompilationResult, ExecutionOptions} from '../../types/compilation/compilation.interfaces.js';
import {UnprocessedExecResult} from '../../types/execution/execution.interfaces.js';
import {ArtifactType} from '../../types/tool.interfaces.js';

// Most fixtures below are synthetic, in the layout of `perf script -F tid,time,period,event` output: one line per
// member of the group that counted something at a sample, "tid time: delta event:". The last describe block runs a
// real capture from a c8i host.

const counters: PerfCounter[] = [
    {id: 'instructions', event: 'instructions', name: 'Instructions', description: 'Instructions executed.'},
    {id: 'l1d', event: 'l1d.replacement', name: 'L1D misses', description: 'Lines brought into L1D.'},
];

const settings: PerfSettings = {
    recordPath: '/var/lib/ce-perf/perf',
    annotatePath: '/usr/bin/perf',
    annotateTimeoutMs: 2000,
    counters,
    countersPeriodNs: 1000000,
    countersTimeoutMs: 1500,
    tracefsPath: '',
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

const MS = 1000000n;
const START_NS = 100000000000n;

// What one thread did in one millisecond slice: the calls its timer made, the CPU time, and the events counted.
type Slice = {clock?: number; cpuNs?: number; instructions?: number; l1d?: number};

const timed = (n: number, per: Slice = {}): Slice[] =>
    Array.from({length: n}, () => ({instructions: 3000000, l1d: 1000, ...per}));

// A benchmark's slices: the timer starts, the loop runs, the timer stops, and the program sets up the next benchmark.
const benchmark = (loopSlices: number, per: Slice = {}): Slice[] => [
    {clock: 1},
    ...timed(loopSlices, per),
    {clock: 1},
    {},
];

function secondsText(ns: bigint): string {
    return `${ns / 1000000000n}.${String(ns % 1000000000n).padStart(9, '0')}`;
}

// Prints the slices of one thread the way perf script would, one line per member, starting at the given millisecond.
function scriptLines(tid: number, startMs: number, slices: Slice[]): {timeNs: bigint; lines: string[]}[] {
    return slices.map((slice, i) => {
        const timeNs = START_NS + BigInt(startMs + i + 1) * MS;
        const time = secondsText(timeNs);
        // Like perf, leave out the members that counted nothing.
        const line = (delta: number, event: string) => `${String(tid).padStart(7)} ${time}: ${delta} ${event}: `;
        return {
            timeNs,
            lines: [
                line(slice.cpuNs ?? 1000000, 'task-clock/period=1000000/u'),
                ...[
                    [slice.clock ?? 0, 'syscalls:sys_enter_clock_gettime'],
                    [slice.instructions ?? 0, 'instructions:u'],
                    [slice.l1d ?? 0, 'l1d.replacement:u'],
                ]
                    .filter(([delta]) => delta !== 0)
                    .map(([delta, event]) => line(delta as number, event as string)),
            ],
        };
    });
}

function script(...threads: {timeNs: bigint; lines: string[]}[][]): string {
    return (
        threads
            .flat()
            .sort((a, b) => (a.timeNs < b.timeNs ? -1 : a.timeNs > b.timeNs ? 1 : 0))
            .flatMap(sample => sample.lines)
            .join('\n') + '\n'
    );
}

// When the program flushed its results file, in the gap after the given millisecond.
const flushAfter = (ms: number): bigint => START_NS + BigInt(ms) * MS + MS / 2n;

// Progress noted at each of the times, one more benchmark finished at each, starting from `first`.
const progressAt = (times: bigint[], first = 0): Progress[] =>
    times.map((timeNs, i) => ({timeNs, finished: first + i}));

function samplesOf(...slices: Slice[][]): CounterSample[] {
    return parsePerfScript(script(...slices.map((s, i) => scriptLines(i + 1, 0, s))), counters)!;
}

describe('perf script parsing', () => {
    it('reads one sample from the lines of its members', () => {
        const samples = parsePerfScript(script(scriptLines(4242, 0, [{clock: 2, instructions: 7, l1d: 3}])), counters);
        expect(samples).toEqual([
            {
                tid: '4242',
                timeNs: START_NS + MS,
                deltas: new Map([
                    ['timer', 1000000],
                    ['clock', 2],
                    ['instructions', 7],
                    ['l1d', 3],
                ]),
            },
        ]);
    });

    it('keeps samples of different threads or times apart', () => {
        const samples = parsePerfScript(script(scriptLines(1, 0, [{}, {}]), scriptLines(2, 0, [{}])), counters)!;
        expect(samples.map(s => [s.tid, s.timeNs])).toEqual([
            ['1', START_NS + MS],
            ['2', START_NS + MS],
            ['1', START_NS + 2n * MS],
        ]);
    });

    it('recognises events however perf spells the PMU and the modifiers', () => {
        const text = [
            '1 5.000000001: 1000000 task-clock/period=1000000/u:',
            '1 5.000000001: 0 syscalls:sys_enter_clock_gettime:',
            '1 5.000000001: 12 cpu/instructions/u:',
            '1 5.000000001: 3 l1d.replacement:u:',
        ].join('\n');
        expect(parsePerfScript(text, counters)![0].deltas.get('instructions')).toEqual(12);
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
            '   3297   364.864036:          5               syscalls:sys_enter_clock_gettime: ',
            '   3297   364.864036:    5595185                                 instructions:u: ',
            '   3297   364.864036:        118        cpu/mem_load_retired.l1_miss,period=0/u: ',
            '   3297   364.864036:          2        cpu/mem_load_retired.l2_miss,period=0/u: ',
            '   3297   364.864036:          1 cpu/dtlb_load_misses.walk_completed,period=0/u: ',
            '   3297   364.864036:         22      cpu/itlb_misses.walk_completed,period=0/u: ',
            '',
        ].join('\n');
        const event = (id: string, name: string): PerfCounter => ({id, event: name, name: id, description: ''});
        const samples = parsePerfScript(text, [
            event('instructions', 'instructions'),
            event('l1d', 'cpu/mem_load_retired.l1_miss,period=0/'),
            event('l2', 'cpu/mem_load_retired.l2_miss,period=0/'),
            event('dtlb', 'cpu/dtlb_load_misses.walk_completed,period=0/'),
            event('itlb', 'cpu/itlb_misses.walk_completed,period=0/'),
        ])!;
        expect(samples.map(sample => Object.fromEntries(sample.deltas))).toEqual([
            {timer: 1006609, clock: 0, instructions: 1338915, l1d: 2252, l2: 403, dtlb: 275, itlb: 579},
            {timer: 999564, clock: 5, instructions: 5595185, l1d: 118, l2: 2, dtlb: 1, itlb: 22},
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
        const deltas = parsePerfScript(text, both)![0].deltas;
        expect([deltas.get('miss'), deltas.get('rate')]).toEqual([7, 9]);
        // An event of the group only: one that merely starts like it is refused.
        expect(parsePerfScript(text, [both[1]])).toBeUndefined();
    });

    it('reads nothing as no samples', () => {
        expect(parsePerfScript('', counters)).toEqual([]);
        expect(parsePerfScript('\n\n', counters)).toEqual([]);
    });

    it('refuses output that is not in the expected form', () => {
        const good = script(scriptLines(1, 0, [{}]));
        expect(parsePerfScript('1 5.000000001: 7\n', counters)).toBeUndefined();
        expect(parsePerfScript(good.replace('task-clock', 'cycles'), counters)).toBeUndefined();
        expect(parsePerfScript(good.replace(' 1000000 ', ' lots '), counters)).toBeUndefined();
        expect(parsePerfScript(good.replace(/(\d+\.\d+):/g, 'noon:'), counters)).toBeUndefined();
        expect(parsePerfScript(good.replace('100.001000000:', '100.x:'), counters)).toBeUndefined();
    });

    it('reads a sample that has only the leader line as having counted nothing else', () => {
        const samples = parsePerfScript(
            '   1543   877.740441130:   1000486       task-clock/period=1000000/u: \n',
            counters,
        );
        expect(samples).toEqual([
            {
                tid: '1543',
                timeNs: 877740441130n,
                deltas: new Map([
                    ['timer', 1000486],
                    ['clock', 0],
                    ['instructions', 0],
                    ['l1d', 0],
                ]),
            },
        ]);
    });

    it('refuses an event that is not one of the group', () => {
        expect(parsePerfScript('1 5.000000001: 7 cycles:u:\n', counters)).toBeUndefined();
    });
});

describe('perf counter slices', () => {
    it('counts a slice as timed while its thread has made an odd number of timer calls', () => {
        const slices = sliceSamples(samplesOf([{}, {clock: 1}, {}, {}, {clock: 1}, {}, {clock: 1}, {}, {clock: 1}]));
        // Idle, start, timed, timed, stop, idle, start, timed, stop.
        expect(slices.map(s => s.kind)).toEqual([
            'idle',
            'boundary',
            'timed',
            'timed',
            'boundary',
            'idle',
            'boundary',
            'timed',
            'boundary',
        ]);
    });

    it('drops a slice in which the timer started and stopped, even if the count ends up even', () => {
        expect(sliceSamples(samplesOf([{clock: 2}, {}])).map(s => s.kind)).toEqual(['boundary', 'idle']);
    });

    it('follows each thread by itself', () => {
        const first = [{}, {clock: 1}, {}, {}, {clock: 1}];
        const second = [{}, {}, {clock: 1}, {}, {}];
        const slices = sliceSamples(samplesOf(first, second));
        const kinds = (tid: string) =>
            slices.filter((_, i) => samplesOf(first, second)[i].tid === tid).map(s => s.kind);
        expect(kinds('1')).toEqual(['idle', 'boundary', 'timed', 'timed', 'boundary']);
        expect(kinds('2')).toEqual(['idle', 'idle', 'boundary', 'timed', 'timed']);
    });

    it('measures the wall time since the thread was last sampled', () => {
        const slices = sliceSamples(samplesOf([{}, {}, {}]));
        expect(slices.map(s => s.wallNs)).toEqual([undefined, 1000000, 1000000]);
    });
});

describe('perf counter attribution', () => {
    function attribute(
        slices: Slice[][],
        flushes: bigint[],
        names: string[],
        finalCpuNs = new Map<string, number>(),
        failed: string[] = [],
    ) {
        const runNames = {all: names, failed: new Set(failed)};
        // Google Benchmark flushes its results file's header before the first benchmark. Tests that don't say when
        // get it before anything else.
        const withHeader = flushes.length > 0 && flushes[0] <= flushAfter(0) ? flushes : [START_NS, ...flushes];
        return attributeSlices(
            sliceSamples(samplesOf(...slices)),
            progressAt(withHeader),
            runNames,
            counters,
            finalCpuNs,
        );
    }

    const info = counters.map(({id, name, description}) => ({id, name, description}));

    it('gives each benchmark the timed slices between the flushes before and after it', () => {
        // Slices 1-34 are the first benchmark (set-up, 30 timed slices, the stop, the gap), then 35-72 the second.
        const first = benchmark(30);
        const second = benchmark(36, {instructions: 1000000, l1d: 50});
        const block = attribute(
            [[...first, ...second]],
            [flushAfter(0), flushAfter(first.length), flushAfter(first.length + second.length)],
            ['BM_A/8', 'BM_B'],
        );
        expect(block.counters).toEqual(info);
        expect(block.unavailable).toBeUndefined();
        expect(block.benchmarks).toEqual({
            'BM_A/8': {
                cpuNs: 30000000,
                activeFraction: 1,
                approximate: false,
                counts: {instructions: 90000000, l1d: 30000},
            },
            BM_B: {
                cpuNs: 36000000,
                activeFraction: 1,
                approximate: false,
                counts: {instructions: 36000000, l1d: 1800},
            },
        });
    });

    it('leaves out the boundary slices, which are partly timed', () => {
        const slices = benchmark(30);
        slices[0] = {clock: 1, instructions: 999999999, l1d: 999999999};
        slices[31] = {clock: 1, instructions: 999999999, l1d: 999999999};
        const block = attribute([slices], [flushAfter(slices.length)], ['BM']);
        expect(block.benchmarks!.BM).toMatchObject({counts: {instructions: 90000000, l1d: 30000}});
    });

    it('adds up the threads of a multi-threaded benchmark', () => {
        const flush = flushAfter(33);
        const block = attribute([benchmark(30), benchmark(30)], [flush], ['BM/threads:2']);
        expect(block.benchmarks!['BM/threads:2']).toMatchObject({
            cpuNs: 60000000,
            counts: {instructions: 180000000, l1d: 60000},
        });
    });

    it('counts a benchmark and its repetitions together, since they share one flush', () => {
        const slices = [...benchmark(30), ...benchmark(30), ...benchmark(30)];
        const block = attribute([slices], [flushAfter(slices.length)], ['BM']);
        expect(block.benchmarks!.BM).toMatchObject({cpuNs: 90000000, approximate: false});
    });

    it('leaves out the start-up before the results file header, even when the program reads its CPU clock in it', () => {
        // The program reads the clock before it writes the header, which would otherwise be a window of its own.
        const startUp: Slice[] = [{clock: 2}, {}, {}];
        const slices = [...startUp, ...benchmark(30)];
        const block = attributeSlices(
            sliceSamples(samplesOf(slices)),
            progressAt([flushAfter(startUp.length), flushAfter(slices.length)]),
            {all: ['BM'], failed: new Set()},
            counters,
            new Map(),
        );
        expect(block.benchmarks!.BM).toMatchObject({cpuNs: 30000000});
        const alone = benchmark(30);
        expect(attribute([alone], [flushAfter(alone.length)], ['BM'])).toEqual(block);
    });

    it('gives the first benchmark its window if its flush came in one event with the header', () => {
        const first = benchmark(30);
        const second = benchmark(40);
        const block = attributeSlices(
            sliceSamples(samplesOf([...first, ...second])),
            progressAt([flushAfter(first.length), flushAfter(first.length + second.length)], 1),
            {all: ['A', 'B'], failed: new Set()},
            counters,
            new Map(),
        );
        expect(block.benchmarks!.A).toMatchObject({cpuNs: 30000000});
        expect(block.benchmarks!.B).toMatchObject({cpuNs: 40000000});
        // With no flush at all, a single benchmark's window is still the only one.
        const noFlush = attributeSlices(
            sliceSamples(samplesOf(first)),
            [],
            {all: ['A'], failed: new Set()},
            counters,
            new Map(),
        );
        expect(noFlush.benchmarks!.A).toMatchObject({cpuNs: 30000000});
    });

    it('ignores events in which no benchmark finished, and the idle time after the last one', () => {
        const first = benchmark(30);
        const slices = [...first, {}, {}, {}];
        const block = attributeSlices(
            sliceSamples(samplesOf(slices)),
            [0, 1, 1, 1].map((finished, i) => ({timeNs: flushAfter(i === 0 ? 0 : first.length + i), finished})),
            {all: ['BM'], failed: new Set()},
            counters,
            new Map(),
        );
        expect(block.benchmarks!.BM).toMatchObject({cpuNs: 30000000});
    });

    it('gives the slices after the last flush to the last benchmark, if the event for its flush never came', () => {
        const first = benchmark(30);
        const second = benchmark(36, {instructions: 1000000, l1d: 50});
        const block = attribute([[...first, ...second]], [flushAfter(0), flushAfter(first.length)], ['A', 'B']);
        expect(block.unavailable).toBeUndefined();
        expect(block.benchmarks!.A).toMatchObject({cpuNs: 30000000, counts: {instructions: 90000000, l1d: 30000}});
        expect(block.benchmarks!.B).toMatchObject({cpuNs: 36000000, counts: {instructions: 36000000, l1d: 1800}});
    });

    it('gives a slice to the window it started in, so the stop of the last timer is not a window of its own', () => {
        // The last slice of the loop and the stop are samples 31 and 32; the flush comes after the stop began, and
        // before the sample that holds it was taken.
        const slices = benchmark(30);
        const block = attribute([slices], [flushAfter(31)], ['BM']);
        expect(block.unavailable).toBeUndefined();
        expect(block.benchmarks!.BM).toMatchObject({cpuNs: 30000000});
    });

    it('is unmatched if timed code came before the header, as when its event came late', () => {
        const slices = benchmark(30);
        const block = attributeSlices(
            sliceSamples(samplesOf(slices)),
            progressAt([flushAfter(10), flushAfter(slices.length)]),
            {all: ['BM'], failed: new Set()},
            counters,
            new Map(),
        );
        expect(block).toEqual({counters: info, unavailable: 'unmatched'});
    });

    describe('with the header noted after the first timer started', () => {
        const names = {all: ['BM'], failed: new Set<string>()};
        // The timer starts in sample 1, so the loop's first slice runs from 1 ms to 2 ms. It counted its own amounts.
        const slices = [{clock: 1}, {instructions: 7, l1d: 5}, ...timed(29), {clock: 1}, {}];
        const end = flushAfter(slices.length);

        it('gives the first benchmark a timed slice that was under way when the header was noted', () => {
            const block = attributeSlices(
                sliceSamples(samplesOf(slices)),
                progressAt([flushAfter(1), end]),
                names,
                counters,
                new Map(),
            );
            expect(block.unavailable).toBeUndefined();
            expect(block.benchmarks!.BM).toMatchObject({
                cpuNs: 30000000,
                counts: {instructions: 87000007, l1d: 29005},
            });
        });

        it('does so for each thread that had one', () => {
            const block = attributeSlices(
                sliceSamples(samplesOf(slices, slices)),
                progressAt([flushAfter(1), end]),
                names,
                counters,
                new Map(),
            );
            expect(block.benchmarks!.BM).toMatchObject({cpuNs: 60000000, counts: {instructions: 174000014}});
        });

        it('is still unmatched if the slice was over as the header was noted', () => {
            const block = attributeSlices(
                sliceSamples(samplesOf(slices)),
                progressAt([START_NS + 2n * MS, end]),
                names,
                counters,
                new Map(),
            );
            expect(block).toEqual({counters: info, unavailable: 'unmatched'});
        });

        it('is still unmatched if another thread had a timed slice that was over before the header was noted', () => {
            const sample = (tid: string, microseconds: number, clock = 0): CounterSample => ({
                tid,
                timeNs: START_NS + BigInt(microseconds) * 1000n,
                deltas: new Map([
                    ['timer', 1000000],
                    ['clock', clock],
                    ['instructions', 3000000],
                    ['l1d', 1000],
                ]),
            });
            // Thread 1's timer is running from 1 ms and its next sample is at 4 ms, so that slice is under way when
            // the header is noted at 2.5 ms. Thread 2's slice, from 1.2 ms to 2.2 ms, began after it and was over.
            const samples = [sample('1', 1000, 1), sample('2', 1200, 1), sample('2', 2200), sample('1', 4000)];
            const block = attributeSlices(
                sliceSamples(samples),
                progressAt([flushAfter(2), flushAfter(10)]),
                names,
                counters,
                new Map(),
            );
            expect(block).toEqual({counters: info, unavailable: 'unmatched'});
        });

        it('gives no counts to a program whose own call to the CPU clock made that slice look timed', () => {
            // One call of the program's own before the header turns the timer's calls odd where they are even: the
            // slice under way at the header looks timed, the 30 ms of the timing loop don't, and what follows it does.
            const stray = [{clock: 1}, {}, {clock: 1}, ...timed(30), {clock: 1}, {}, {}];
            const blockOf = (finalCpuNs: Map<string, number>) =>
                attributeSlices(
                    sliceSamples(samplesOf(stray)),
                    progressAt([flushAfter(1), flushAfter(stray.length)]),
                    names,
                    counters,
                    finalCpuNs,
                );
            // Against the 30 ms that Google Benchmark timed, the window has 3 ms.
            expect(blockOf(new Map([['BM', 30e6]])).benchmarks).toEqual({BM: {unavailable: 'timing-unclear'}});
            // Without that figure, the window is too short to count.
            expect(blockOf(new Map()).benchmarks).toEqual({BM: {unavailable: 'too-short'}});
        });

        it('leaves the slices where they are if the first flush already had a benchmark in it', () => {
            // No note of the header alone. The first note says A had finished, and is put part way through A's
            // slices, where no real run has it, so that a slice is under way at it.
            const first = benchmark(30);
            const second = benchmark(36);
            const block = attributeSlices(
                sliceSamples(samplesOf([...first, ...second])),
                progressAt([flushAfter(25), flushAfter(first.length + second.length)], 1),
                {all: ['A', 'B'], failed: new Set()},
                counters,
                new Map(),
            );
            // The slice from 25 ms to 26 ms was under way at the note, and stays with the window it started in.
            expect(block.benchmarks!.A).toMatchObject({cpuNs: 25000000});
            expect(block.benchmarks!.B).toMatchObject({cpuNs: 41000000});
        });
    });

    describe('with a benchmark too quick to have a sample, or an event, of its own', () => {
        // A loop the compiler emptied: Google Benchmark's own figure for the final runs is next to nothing.
        const quick = new Map([['Noop', 2e5]]);
        const first = benchmark(30);
        const second = benchmark(40);

        it('gives it no counts, and the next benchmark its own, when its window has no slice', () => {
            const block = attribute(
                [[...first, ...second]],
                [flushAfter(0) + 1000n, flushAfter(first.length), flushAfter(first.length + second.length)],
                ['Noop', 'A', 'B'],
                quick,
            );
            expect(block.benchmarks!.Noop).toEqual({unavailable: 'too-short'});
            expect(block.benchmarks!.A).toMatchObject({cpuNs: 30000000});
            expect(block.benchmarks!.B).toMatchObject({cpuNs: 40000000});
        });

        it('gives a window to the one benchmark that took time, when the quick one finished in it too', () => {
            const block = attributeSlices(
                sliceSamples(samplesOf([...first, ...second])),
                [
                    {timeNs: flushAfter(0), finished: 0},
                    {timeNs: flushAfter(first.length), finished: 2},
                    {timeNs: flushAfter(first.length + second.length), finished: 3},
                ],
                {all: ['A', 'Noop', 'B'], failed: new Set()},
                counters,
                quick,
            );
            expect(block.benchmarks!.A).toMatchObject({cpuNs: 30000000});
            expect(block.benchmarks!.Noop).toEqual({unavailable: 'too-short'});
            expect(block.benchmarks!.B).toMatchObject({cpuNs: 40000000});
        });

        it('says the timing is unclear for benchmarks that took time and finished in one window', () => {
            const block = attributeSlices(
                sliceSamples(samplesOf([...first, ...second])),
                [{timeNs: flushAfter(0), finished: 0}],
                {all: ['A', 'Noop', 'B'], failed: new Set()},
                counters,
                quick,
            );
            expect(block.benchmarks).toEqual({
                A: {unavailable: 'timing-unclear'},
                Noop: {unavailable: 'too-short'},
                B: {unavailable: 'timing-unclear'},
            });
        });
    });

    describe('with benchmarks that errored or were skipped', () => {
        const first = benchmark(30);
        const second = benchmark(36, {instructions: 1000000, l1d: 50});
        const third = benchmark(40);
        const flushesOf = (...parts: Slice[][]) => {
            let at = 0;
            // The first flush is the results file's header, before the first benchmark.
            return [flushAfter(0), ...parts.map(part => flushAfter((at += part.length)))];
        };

        it('gives a failed benchmark that had a window its place, and leaves it out of the result', () => {
            const block = attribute(
                [[...first, ...second, ...third]],
                flushesOf(first, second, third),
                ['A', 'Bad', 'C'],
                new Map(),
                ['Bad'],
            );
            expect(Object.keys(block.benchmarks!)).toEqual(['A', 'C']);
            expect(block.benchmarks!.A).toMatchObject({cpuNs: 30000000});
            expect(block.benchmarks!.C).toMatchObject({cpuNs: 40000000});
        });

        it('gives the window to the benchmark before one that failed before its loop, if both finished in it', () => {
            const [header, afterFirst, afterThird] = flushesOf(first, third);
            const block = attributeSlices(
                sliceSamples(samplesOf([...first, ...third])),
                [
                    {timeNs: header, finished: 0},
                    {timeNs: afterFirst, finished: 2},
                    {timeNs: afterThird, finished: 3},
                ],
                {all: ['A', 'Skipped', 'C'], failed: new Set(['Skipped'])},
                counters,
                new Map([['Skipped', 0]]),
            );
            expect(Object.keys(block.benchmarks!)).toEqual(['A', 'C']);
            expect(block.benchmarks!.A).toMatchObject({cpuNs: 30000000});
            expect(block.benchmarks!.C).toMatchObject({cpuNs: 40000000});
        });
    });

    it('reports that nothing was counted when the group never produced a sample', () => {
        expect(
            attributeSlices([], progressAt([flushAfter(10)]), {all: ['A'], failed: new Set()}, counters, new Map()),
        ).toEqual({
            counters: info,
            unavailable: 'not-counted',
        });
    });

    it('says why a short benchmark has no counts, and still counts the others', () => {
        const slices = [...benchmark(10), ...benchmark(30)];
        const block = attribute([slices], [flushAfter(12), flushAfter(slices.length)], ['Short', 'Long']);
        expect(block.benchmarks!.Short).toEqual({unavailable: 'too-short'});
        expect(block.benchmarks!.Long).toMatchObject({cpuNs: 30000000});
    });

    it('says why a benchmark that pauses and resumes its timer all the time has no counts', () => {
        const pausing: Slice[] = [];
        for (let i = 0; i < 40; i++) pausing.push({clock: 2}, {clock: 2}, ...timed(1));
        const block = attribute([pausing], [flushAfter(pausing.length)], ['BM_Pause']);
        expect(block.benchmarks!.BM_Pause).toEqual({unavailable: 'timing-unclear'});
    });

    it('still reports a benchmark whose timer boundaries are a minority of its slices', () => {
        const slices = [{clock: 1}, ...timed(15), {clock: 2}, ...timed(15), {clock: 1}, {}];
        const block = attribute([slices], [flushAfter(slices.length)], ['BM']);
        expect(block.benchmarks!.BM).toMatchObject({cpuNs: 30000000});
    });

    it('does not mistake a benchmark that is all boundaries for one that did not run', () => {
        const slices = [{clock: 2}, {clock: 2}, {clock: 2}];
        const block = attribute([slices], [flushAfter(slices.length)], ['BM']);
        expect(block.benchmarks!.BM).toEqual({unavailable: 'timing-unclear'});
    });

    it('marks counts approximate when the counters were on the CPU for under 90% of the time', () => {
        const block = attribute(
            [[...benchmark(60, {cpuNs: 740000}), ...benchmark(30, {cpuNs: 950000})]],
            [flushAfter(63), flushAfter(96)],
            ['Multiplexed', 'Steady'],
        );
        expect(block.benchmarks!.Multiplexed).toMatchObject({approximate: true, activeFraction: 0.74});
        expect(block.benchmarks!.Steady).toMatchObject({approximate: false, activeFraction: 0.95});
    });

    describe('against the CPU time Google Benchmark reports', () => {
        const slices = benchmark(30);
        const flushes = [flushAfter(slices.length)];

        it('reports a benchmark whose window is about its final runs, which the window also holds the calibration of', () => {
            const block = attribute([slices], flushes, ['BM'], new Map([['BM', 20e6]]));
            expect(block.benchmarks!.BM).toMatchObject({cpuNs: 30000000});
        });

        it('says the timing is unclear when the window holds far more CPU time than the final runs', () => {
            // Untimed code that a program's own clock() call made look timed.
            const long = benchmark(210);
            const block = attribute([long], [flushAfter(long.length)], ['BM'], new Map([['BM', 20e6]]));
            expect(block.benchmarks!.BM).toEqual({unavailable: 'timing-unclear'});
        });

        it('says the timing is unclear when the window holds far less CPU time than the final runs', () => {
            const block = attribute([slices], flushes, ['BM'], new Map([['BM', 100e6]]));
            expect(block.benchmarks!.BM).toEqual({unavailable: 'timing-unclear'});
        });

        it('allows for a long warm-up, which is timed and so in the window but not in the final runs', () => {
            const long = benchmark(90);
            const block = attribute([long], [flushAfter(long.length)], ['BM'], new Map([['BM', 20e6]]));
            expect(block.benchmarks!.BM).toMatchObject({cpuNs: 90000000});
        });

        it('gives no verdict on a benchmark that Google Benchmark has no CPU time for', () => {
            const block = attribute([slices], flushes, ['BM'], new Map([['Other', 1e9]]));
            expect(block.benchmarks!.BM).toMatchObject({cpuNs: 30000000});
        });
    });

    it('takes the active fraction over the slices with a known wall time only', () => {
        // The thread's first sample has no time before it, so it can't be part of the wall time.
        const slices = [{clock: 1}, ...timed(30, {cpuNs: 900000}), {clock: 1}, {}];
        const block = attribute([slices], [flushAfter(slices.length)], ['BM']);
        expect(block.benchmarks!.BM).toMatchObject({activeFraction: 0.9});
        // The second thread's first sample is a timed slice with a CPU time but no wall time.
        const late = [{}, {clock: 1}, ...timed(30, {cpuNs: 900000}), {clock: 1}, {}];
        const first = [...Array(20).fill({}), {clock: 1}, ...timed(10), {clock: 1}, {}];
        const two = attribute([late, first], [flushAfter(40)], ['BM']);
        expect(two.benchmarks!.BM).toMatchObject({activeFraction: expect.closeTo(0.925, 2)});
    });

    it('says a benchmark is too short when none of its timed slices has a known wall time', () => {
        // A thread whose only sample is inside the timing loop.
        const only = attributeSlices(
            [{timeNs: START_NS, startNs: START_NS, kind: 'timed', cpuNs: 30e6, wallNs: undefined, deltas: new Map()}],
            [{timeNs: START_NS - MS, finished: 0}],
            {all: ['BM'], failed: new Set()},
            counters,
            new Map(),
        );
        expect(only.benchmarks!.BM).toEqual({unavailable: 'too-short'});
    });

    it('keeps a benchmark called __proto__ as an ordinary entry', () => {
        const slices = benchmark(30);
        const block = attribute([slices], [flushAfter(slices.length)], ['__proto__']);
        expect(Object.keys(block.benchmarks!)).toEqual(['__proto__']);
        expect(JSON.stringify(block)).toContain('"__proto__":{"cpuNs"');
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

    it('wraps the annotating perf in a counting perf, with the same clock as the flush times', () => {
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
            '{task-clock/period=1000000/u,syscalls:sys_enter_clock_gettime:u,instructions:u,l1d.replacement:u}:S',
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
            '{task-clock/period=1000000/u,syscalls:sys_enter_clock_gettime:u,instructions:u,' +
                'cpu/mem_load_retired.l1_miss,period=0/u}:S',
        );
    });

    it('points the counting perf, and only that one, at a copy of tracefs where one is set', () => {
        const options: ExecutionOptions = {timeoutMs: 30000};
        recordWithPerf(options, {...settings, tracefsPath: '/var/lib/ce-perf/tracefs'}, '/tmp/home');
        expect(options.wrapper).toEqual('/usr/bin/env');
        const plain: ExecutionOptions = {timeoutMs: 30000};
        recordWithPerf(plain, settings, '/tmp/home');
        expect(options.wrapperArgs).toEqual([
            'TRACEFS_PATH=/var/lib/ce-perf/tracefs',
            '/var/lib/ce-perf/perf',
            ...plain.wrapperArgs!,
        ]);
        // Without counters there is no tracepoint, so nothing to point anywhere.
        const uncounted: ExecutionOptions = {timeoutMs: 30000};
        recordWithPerf(uncounted, {...settings, counters: [], tracefsPath: '/var/lib/ce-perf/tracefs'}, '/tmp/home');
        expect(uncounted.wrapper).toEqual('/var/lib/ce-perf/perf');
    });

    it('adds no counting perf without counters', () => {
        expect(countersWrapperArgs({...settings, counters: []}, '/tmp/home')).toEqual([]);
        const options: ExecutionOptions = {timeoutMs: 30000};
        recordWithPerf(options, {...settings, counters: []}, '/tmp/home');
        expect(options.wrapperArgs?.slice(0, 3)).toEqual(['record', '-q', '-e']);
    });

    describe('read-back', () => {
        const names = ['BM_A', 'BM_B'];
        const benchmarkJson = {
            context: {num_cpus: 2},
            benchmarks: [
                {name: 'BM_A', run_name: 'BM_A'},
                {name: 'BM_B', run_name: 'BM_B'},
            ],
        };
        const slices = [...benchmark(30), ...benchmark(40)];
        const output = script(scriptLines(7, 0, slices));
        // The results file as Google Benchmark writes it, which the flushes' sizes are taken from.
        const header = '{\n  "context": {"num_cpus": 2},\n  "benchmarks": [\n';
        const entries = names.map(name => `    {"name": "${name}", "run_name": "${name}"}`);
        const home = fs.mkdtempSync(path.join(os.tmpdir(), 'ce-perf-counters-test-'));
        fs.writeFileSync(path.join(home, 'benchmark.json'), header + entries.join(',\n') + '\n  ]\n}\n');
        afterAll(() => fs.rmSync(home, {recursive: true, force: true}));
        const flushes = (): FlushWatcher => {
            const watcher = new FlushWatcher(os.tmpdir());
            watcher.close();
            watcher.flushes.push(
                {timeNs: flushAfter(0), size: header.length},
                {timeNs: flushAfter(33), size: header.length + entries[0].length},
                {timeNs: flushAfter(slices.length), size: header.length + entries.join(',\n').length},
            );
            return watcher;
        };
        const newResult = () =>
            ({
                okToCache: true,
                artifacts: [
                    {
                        type: ArtifactType.googlebenchmarkjson,
                        name: 'benchmark.json',
                        title: 'Google Benchmark results',
                        content: Buffer.from(JSON.stringify(benchmarkJson)).toString('base64'),
                    },
                ],
            }) as unknown as CompilationResult;
        const blockOf = (result: CompilationResult) =>
            JSON.parse(Buffer.from(result.artifacts![0].content, 'base64').toString('utf8'));

        it('reads the recording jailed, in parallel limits, and puts the counts in the results', async () => {
            const execute = vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: output});
            const result = newResult();
            await addPerfCounters(result, home, settings, 1200, flushes(), []);

            const [command, args, options] = execute.mock.calls[0];
            expect(command).toEqual('/usr/bin/perf');
            expect(args).toEqual([
                'script',
                '-i',
                path.join(home, 'perf-counters.data'),
                '--ns',
                '-F',
                'tid,time,period,event',
            ]);
            expect(options).toMatchObject({customCwd: home, appHome: home, timeoutMs: 1200});
            expect(options?.env).toMatchObject({PERF_CONFIG_NOGLOBAL: '1', PERF_CONFIG_NOSYSTEM: '1'});
            const out = blockOf(result);
            expect(out.context).toEqual({num_cpus: 2});
            expect(out.ce_perf_counters.counters.map((c: any) => c.id)).toEqual(['instructions', 'l1d']);
            expect(Object.keys(out.ce_perf_counters.benchmarks)).toEqual(names);
            expect(out.ce_perf_counters.benchmarks.BM_B.counts.instructions).toEqual(120000000);
            expect(result.okToCache).toBe(true);
        });

        it('never takes more time than the annotation is given, or than perfCountersTimeoutMs', async () => {
            const execute = vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: output});
            await addPerfCounters(newResult(), home, settings, 5000, flushes(), []);
            expect(execute.mock.calls[0][2]?.timeoutMs).toEqual(1500);
        });

        it('has no counts to add if the program wrote no results', async () => {
            const execute = vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: output});
            const result = {okToCache: true} as CompilationResult;
            await addPerfCounters(result, home, settings, 1200, flushes(), []);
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
            await addPerfCounters(result, home, settings, 1200, flushes(), []);
            expect(blockOf(result).ce_perf_counters.unavailable).toEqual('failed');
            expect(blockOf(result).ce_perf_counters.benchmarks).toBeUndefined();
            expect(result.okToCache).toBe(false);
        });

        it('says it failed, but lets the run be cached, when perf script prints more than it may', async () => {
            // A rerun would print as much again.
            vi.spyOn(exec, 'execute').mockResolvedValue({...ran, truncated: true, stdout: output});
            const result = newResult();
            await addPerfCounters(result, home, settings, 1200, flushes(), []);
            expect(blockOf(result).ce_perf_counters.unavailable).toEqual('failed');
            expect(result.okToCache).toBe(true);
        });

        it("says it failed, without an unhandled rejection, when perf script can't start", async () => {
            vi.spyOn(exec, 'execute').mockRejectedValue(new Error('spawn ENOENT'));
            const result = newResult();
            await addPerfCounters(result, home, settings, 1200, flushes(), []);
            expect(blockOf(result).ce_perf_counters.unavailable).toEqual('failed');
            expect(result.okToCache).toBe(false);
        });

        it('says it failed, without reading anything, if the flush times could not be recorded', async () => {
            const execute = vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: output});
            const watcher = flushes();
            watcher.failed = true;
            const result = newResult();
            await addPerfCounters(result, home, settings, 1200, watcher, []);
            expect(execute).not.toHaveBeenCalled();
            expect(blockOf(result).ce_perf_counters.unavailable).toEqual('failed');
            expect(result.okToCache).toBe(false);
        });

        it('says nothing was counted when perf script printed no samples, and keeps the run out of the cache', async () => {
            vi.spyOn(exec, 'execute').mockResolvedValue(ran);
            const result = newResult();
            await addPerfCounters(result, home, settings, 1200, flushes(), []);
            expect(blockOf(result).ce_perf_counters.unavailable).toEqual('not-counted');
            expect(result.okToCache).toBe(false);
        });

        it('says the benchmarks could not be matched, and lets the run be cached, if the file was rewritten', async () => {
            vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: output});
            const watcher = flushes();
            watcher.flushes.push({timeNs: flushAfter(slices.length + 1), size: 1e6});
            const result = newResult();
            await addPerfCounters(result, home, settings, 1200, watcher, []);
            expect(blockOf(result).ce_perf_counters.unavailable).toEqual('unmatched');
            expect(result.okToCache).toBe(true);
        });

        it('says the benchmarks could not be matched, without reading anything, if the program flushed too often', async () => {
            const execute = vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: output});
            const watcher = flushes();
            watcher.overflowed = true;
            const result = newResult();
            await addPerfCounters(result, home, settings, 1200, watcher, []);
            expect(execute).not.toHaveBeenCalled();
            expect(blockOf(result).ce_perf_counters.unavailable).toEqual('unmatched');
            expect(result.okToCache).toBe(true);
        });

        it.each([
            [['--benchmark_enable_random_interleaving']],
            [['--benchmark_enable_random_interleaving=true']],
            [['--benchmark_enable_random_interleaving=1']],
            [['--benchmark_enable_random_interleaving=TRUE']],
            [['--benchmark_enable_random_interleaving=false', '--benchmark_enable_random_interleaving']],
        ])('says the counts can not be split when the program is run with %j, without reading anything', async args => {
            const execute = vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: output});
            const result = newResult();
            await addPerfCounters(result, home, settings, 1200, flushes(), args);
            expect(execute).not.toHaveBeenCalled();
            expect(blockOf(result).ce_perf_counters.unavailable).toEqual('interleaved');
            expect(blockOf(result).ce_perf_counters.benchmarks).toBeUndefined();
            expect(result.okToCache).toBe(true);
        });

        it.each([
            [[]],
            [['--benchmark_filter=A']],
            [['--benchmark_enable_random_interleaving=false']],
            [['--benchmark_enable_random_interleaving=0']],
            [['--benchmark_enable_random_interleaving=No']],
            [['--benchmark_enable_random_interleaving=OFF']],
            [['--benchmark_enable_random_interleaving', '--benchmark_enable_random_interleaving=false']],
        ])('counts as usual when the program is run with %j', async args => {
            vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: output});
            const result = newResult();
            await addPerfCounters(result, home, settings, 1200, flushes(), args);
            expect(blockOf(result).ce_perf_counters.unavailable).toBeUndefined();
        });

        it('leaves unreadable results alone but keeps them out of the cache', async () => {
            const execute = vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: output});
            const result = newResult();
            result.artifacts![0].content = Buffer.from('not json').toString('base64');
            await addPerfCounters(result, home, settings, 1200, flushes(), []);
            expect(execute).not.toHaveBeenCalled();
            expect(result.okToCache).toBe(false);
        });
    });
});

describe('benchmark names', () => {
    it('lists each run name once, in the order Google Benchmark ran them', () => {
        expect(
            runNamesOf({
                benchmarks: [
                    {name: 'B/8', run_name: 'B/8'},
                    {name: 'B/8', run_name: 'B/8'},
                    {name: 'B/8_median', run_name: 'B/8', run_type: 'aggregate'},
                    {name: 'A'},
                    7,
                    null,
                ],
            }),
        ).toEqual({all: ['B/8', 'A'], failed: new Set()});
        expect(runNamesOf({})).toEqual({all: [], failed: new Set()});
    });

    it('keeps a benchmark that failed or was skipped, and says so, since it may have had a window', () => {
        expect(
            runNamesOf({
                benchmarks: [
                    {name: 'Good', run_name: 'Good'},
                    {name: 'Bad', run_name: 'Bad', error_occurred: true, error_message: 'no'},
                    {name: 'Skipped', run_name: 'Skipped', skipped: true},
                ],
            }),
        ).toEqual({all: ['Good', 'Bad', 'Skipped'], failed: new Set(['Bad', 'Skipped'])});
    });

    it('leaves out the BigO and RMS entries that a complexity analysis adds under the name without arguments', () => {
        expect(
            runNamesOf({
                benchmarks: [
                    {name: 'BM/8', run_name: 'BM/8'},
                    {name: 'BM/16', run_name: 'BM/16'},
                    {name: 'BM_BigO', run_name: 'BM', run_type: 'aggregate', aggregate_name: 'BigO'},
                    {name: 'BM_RMS', run_name: 'BM', run_type: 'aggregate', aggregate_name: 'RMS'},
                    {name: 'Old_BigO', run_name: 'Old', big_o: 'N'},
                    {name: 'Old_RMS', run_name: 'Old', rms: 0.1},
                ],
            }).all,
        ).toEqual(['BM/8', 'BM/16']);
    });
});

describe('the CPU time of the final runs', () => {
    it('adds up the iterations of each repetition, in ns whatever the unit', () => {
        const times = finalCpuNsOf({
            benchmarks: [
                {run_name: 'A', iterations: 1000, cpu_time: 2, time_unit: 'us'},
                {run_name: 'A', iterations: 500, cpu_time: 4, time_unit: 'us'},
                {run_name: 'A', run_type: 'aggregate', iterations: 2, cpu_time: 1e6, time_unit: 'ns'},
                {name: 'B', iterations: 10, cpu_time: 3, time_unit: 'ms'},
                {run_name: 'C', iterations: 10, cpu_time: 7},
                {run_name: 'Bad', iterations: 10, cpu_time: 7, error_occurred: true},
                {run_name: 'Skipped', iterations: 10, cpu_time: 7, skipped: true},
                {run_name: 'BM', run_type: 'aggregate', aggregate_name: 'BigO', iterations: 10, cpu_time: 7},
                {run_name: 'Old', big_o: 'N', iterations: 10, cpu_time: 7},
                // Failed before its loop, which is no time at all.
                {run_name: 'Early', iterations: 0, error_occurred: true},
            ],
        });
        expect([...times]).toEqual([
            ['A', 4e6],
            ['B', 3e7],
            ['C', 70],
            ['Early', 0],
        ]);
    });

    it('has no figure for a benchmark with threads, or with a unit or number it does not know', () => {
        const times = finalCpuNsOf({
            benchmarks: [
                {run_name: 'Threads', iterations: 10, cpu_time: 3, time_unit: 'ns', threads: 2},
                {run_name: 'Unit', iterations: 10, cpu_time: 3, time_unit: 'fortnights'},
                {run_name: 'Number', iterations: 10, cpu_time: null, time_unit: 'ns'},
                {run_name: 'Fine', iterations: 10, cpu_time: 3, time_unit: 'ns', threads: 1},
            ],
        });
        expect([...times.keys()]).toEqual(['Fine']);
        expect(finalCpuNsOf({})).toEqual(new Map());
    });
});

describe('progress from the results file', () => {
    // As Google Benchmark writes it: the header, then each benchmark's entries once it has finished.
    const header = '{\n  "context": {"num_cpus": 2},\n  "benchmarks": [\n';
    const entry = (name: string) => `    {"name": "${name}", "run_name": "${name}", "cv": NaN}`;
    const text = header + [entry('Noop'), entry('A'), entry('A'), entry('B')].join(',\n') + '\n  ]\n}\n';
    const end = (needle: string, nth = 1) => {
        let at = -1;
        for (let i = 0; i < nth; i++) at = text.indexOf(needle, at + 1);
        return at + needle.length;
    };
    const names = ['Noop', 'A', 'B'];
    const progress = (...sizes: number[]) =>
        progressOf(
            Buffer.from(text),
            sizes.map((size, i) => ({timeNs: BigInt(i), size})),
            names,
        );

    it('counts the benchmarks finished at each flush, however many one event covers', () => {
        // The closing brackets at the end are no flush.
        expect(progress(header.length, end('NaN}', 3), end('NaN}', 4), text.length)).toEqual([
            {timeNs: 0n, finished: 0},
            {timeNs: 1n, finished: 2},
            {timeNs: 2n, finished: 3},
        ]);
    });

    it('notes no progress for a write part way through a report', () => {
        const afterA = end('NaN}', 2);
        expect(progress(header.length, afterA + 2, end('NaN}', 4))).toEqual([
            {timeNs: 0n, finished: 0},
            {timeNs: 2n, finished: 3},
        ]);
    });

    it('refuses a benchmark named again in a later write, as a second run under the same name would be', () => {
        expect(progress(header.length, end('NaN}', 2), end('NaN}', 3))).toBeUndefined();
    });

    it('refuses a file that Google Benchmark did not write as it went', () => {
        expect(progress(end('NaN}', 3), end('NaN}', 1))).toBeUndefined();
        expect(progress(text.length + 1)).toBeUndefined();
        expect(
            progressOf(Buffer.from(text.replaceAll('"Noop"', '"Nope"')), [{timeNs: 0n, size: end('NaN}')}], names),
        ).toBeUndefined();
    });
});

describe('flush watcher', () => {
    let dir: string;
    beforeEach(() => {
        dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ce-flush-test-'));
    });
    afterEach(() => {
        fs.rmSync(dir, {recursive: true, force: true});
    });

    async function waitFor(condition: () => boolean) {
        for (let i = 0; i < 100 && !condition(); i++) await new Promise(resolve => setTimeout(resolve, 20));
    }

    it.skipIf(process.platform !== 'linux')('notes when the results file changes, and nothing else', async () => {
        const watcher = new FlushWatcher(dir);
        try {
            fs.writeFileSync(path.join(dir, 'other.txt'), 'x');
            // Google Benchmark creates the file well before it writes anything to it.
            fs.closeSync(fs.openSync(path.join(dir, 'benchmark.json'), 'w'));
            await new Promise(resolve => setTimeout(resolve, 100));
            expect(watcher.flushes).toEqual([]);
            const before = process.hrtime.bigint();
            fs.writeFileSync(path.join(dir, 'benchmark.json'), '{}');
            await waitFor(() => watcher.flushes.length > 0);
            expect(watcher.flushes.length).toBeGreaterThan(0);
            expect(watcher.flushes[0].timeNs).toBeGreaterThanOrEqual(before);
            expect(watcher.flushes[0].size).toEqual(2);
            expect(watcher.failed).toBe(false);
        } finally {
            watcher.close();
        }
        // Closing twice, or after the directory is gone, is harmless.
        watcher.close();
    });

    it('counts the events of one write as one', () => {
        const watcher = new FlushWatcher(dir);
        watcher.close();
        for (const [ms, size] of [
            [0n, 10],
            [0n, 10],
            [1n, 20],
            [5n, 20],
            [6n, 30],
        ] as const)
            watcher.note(ms, size);
        expect(watcher.flushes).toEqual([
            {timeNs: 0n, size: 10},
            {timeNs: 1n, size: 20},
            {timeNs: 6n, size: 30},
        ]);
        expect(watcher.overflowed).toBe(false);
    });

    it('stops recording, and says so, once the program has written more often than a benchmark run could', () => {
        const watcher = new FlushWatcher(dir, 3);
        // Writes that leave the size alone count too.
        for (let i = 0; i < 10; i++) watcher.note(BigInt(i), Math.min(i, 2));
        expect(watcher.flushes).toHaveLength(3);
        expect(watcher.overflowed).toBe(true);
        expect(MAX_FLUSHES).toBeGreaterThan(1000);
    });

    it('says it failed, instead of throwing, when the directory cannot be watched', () => {
        const watcher = new FlushWatcher(path.join(dir, 'missing'));
        expect(watcher.failed).toBe(true);
        expect(() => watcher.close()).not.toThrow();
    });
});

describe('a real capture from a c8i host', () => {
    // A pointer chase over 16 KB, 256 KB and 2 MB, recorded through nsjail with the counters' group: the output of
    // perf script, the results file, and the CLOCK_MONOTONIC time of each change of the results file.
    const dir = path.join(__dirname, 'perf-counters-capture');
    const captureCounters: PerfCounter[] = [
        {id: 'instructions', event: 'instructions', name: 'Instructions', description: ''},
        {id: 'l1d', event: 'l1d.replacement', name: 'L1D', description: ''},
        {id: 'l2', event: 'l2_rqsts.miss', name: 'L2', description: ''},
        {id: 'dtlb', event: 'dtlb_load_misses.walk_completed', name: 'dTLB', description: ''},
        {id: 'itlb', event: 'itlb_misses.walk_completed', name: 'iTLB', description: ''},
    ];
    const benchmarkJson = JSON.parse(fs.readFileSync(path.join(dir, 'fx.json'), 'utf8'));
    const flushes = fs
        .readFileSync(path.join(dir, 'flush.txt'), 'utf8')
        .split('\n')
        .filter(line => line.startsWith('FLUSH '))
        .map(line => BigInt(line.split(' ')[1]));

    // fx.json was reformatted after the capture, so the file sizes no longer fit it. The first flush is the header's.
    function perIteration(withFlushes: bigint[]) {
        const progress = progressAt(withFlushes);
        const samples = parsePerfScript(fs.readFileSync(path.join(dir, 'fx.txt'), 'utf8'), captureCounters)!;
        expect(samples).toBeDefined();
        const block = attributeSlices(
            sliceSamples(samples),
            progress,
            runNamesOf(benchmarkJson),
            captureCounters,
            finalCpuNsOf(benchmarkJson),
        );
        expect(block.unavailable).toBeUndefined();
        const result: Record<string, Record<string, number>> = {};
        for (const entry of benchmarkJson.benchmarks) {
            const counts = block.benchmarks![entry.run_name];
            expect(counts, entry.run_name).not.toHaveProperty('unavailable');
            const {cpuNs, counts: totals} = counts as {cpuNs: number; counts: Record<string, number>};
            result[entry.run_name] = Object.fromEntries(
                Object.entries(totals).map(([id, count]) => [id, (count / cpuNs) * entry.cpu_time]),
            );
        }
        return result;
    }

    it('gives every benchmark its counts, and those of the 256 KB chase match perf stat', () => {
        const result = perIteration(flushes);
        expect(Object.keys(result)).toEqual(['BM_Chase/16384', 'BM_Chase/262144']);
        // Measured with perf stat outside the jail: 827 L1D replacements and 4007 instructions per iteration.
        expect(Math.abs(result['BM_Chase/262144'].l1d / 827 - 1)).toBeLessThan(0.05);
        expect(Math.abs(result['BM_Chase/262144'].instructions / 4007 - 1)).toBeLessThan(0.05);
    });

    it('still matches if the event for the last flush was never delivered', () => {
        expect(perIteration(flushes.slice(0, -1))).toEqual(perIteration(flushes));
    });
});
