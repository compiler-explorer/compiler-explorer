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

import {CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import {
    BenchmarkCounts,
    BenchmarkUnavailableReason,
    PerfCounterInfo,
    PerfCountersBlock,
} from '../../types/execution/perf-counters.interfaces.js';
import {ArtifactType} from '../../types/tool.interfaces.js';
import * as exec from '../exec.js';
import {logger} from '../logger.js';
import {PropertyGetter} from '../properties.interfaces.js';
import type {PerfSettings} from './perf.js';

// Beside perf.data, in the program's home directory, so that the read-back can run jailed like the annotation does.
export const PerfCountersDataFilename = 'perf-counters.data';

const MAX_SCRIPT_OUTPUT = 32 * 1024 * 1024;

// A benchmark with less timed CPU time than this has too few events to say anything about.
const MIN_TIMED_NS = 20e6;

// Below this share of the wall time, the group was not on the PMU for much of the time it was meant to count.
const MIN_ACTIVE_FRACTION = 0.9;

// The group's software leader: it makes the group sample every period of CPU time, and its own value is that time.
const TIMER_EVENT = 'task-clock';
const TIMER_MEMBER = 'timer';

export type PerfCounter = PerfCounterInfo & {
    // The event as perf names it, without modifiers: instructions, or cpu/l1d.replacement,period=0/. An event from
    // perf's tables for the CPU comes with a sampling period of its own, which perf keeps for a member of a group, so
    // that the event would interrupt the program every so many events as well as being counted. Naming it through its
    // PMU with period=0 leaves it only counted.
    event: string;
};

// The event, counted in user space only. A modifier goes straight after the closing slash of an event that is named
// through its PMU, and after a colon otherwise.
function inUserSpace(event: string): string {
    return event.endsWith('/') ? `${event}u` : `${event}:u`;
}

export function getPerfCounters(ceProps: PropertyGetter): PerfCounter[] {
    return ceProps<string>('perfCounters', '')
        .split(':')
        .filter(id => id)
        .map(id => ({
            id,
            event: ceProps<string>(`perfCounter.${id}.event`, ''),
            name: ceProps<string>(`perfCounter.${id}.name`, ''),
            description: ceProps<string>(`perfCounter.${id}.description`, ''),
        }));
}

/**
 * The arguments of the outer perf, which counts the counters' group and then runs whatever follows it. They end with
 * the perf that records the annotation, so the caller's own arguments for that perf come right after them.
 */
export function countersWrapperArgs(perf: PerfSettings, homeDir: string): string[] {
    if (perf.counters.length === 0) return [];
    const members = [
        `${TIMER_EVENT}/period=${perf.countersPeriodNs}/u`,
        ...perf.counters.map(counter => inUserSpace(counter.event)),
    ];
    // The :S makes every sample of the leader carry the value of each member, so the counts are exact, per thread.
    return [
        'record',
        '-q',
        '-k',
        'CLOCK_MONOTONIC',
        '--no-buildid',
        '--no-buildid-cache',
        '-o',
        path.join(homeDir, PerfCountersDataFilename),
        '-e',
        `{${members.join(',')}}:S`,
        '--',
        perf.recordPath,
    ];
}

// The patch that infra applies to Google Benchmark names each thread that it times with this and the thread's index in
// its benchmark. perf records the names, which tells those threads from the program's own.
const TIMED_THREAD_PREFIX = 'ce-timer-';

// When Google Benchmark's timer was running in one thread of a benchmark, as the same patch writes it at the end of the
// results. Each stretch is a start and a stop in ns, on the same clock that perf stamps its samples with.
export type TimedStretches = {
    run_name: string;
    thread: number;
    // The total length of the stretches that were too short to list.
    short_ns: number;
    stretches: [number, number][];
};

function isTimedStretches(entry: any): entry is TimedStretches {
    return (
        typeof entry?.run_name === 'string' &&
        Number.isFinite(entry.thread) &&
        Number.isFinite(entry.short_ns) &&
        Array.isArray(entry.stretches) &&
        entry.stretches.every((s: any) => Array.isArray(s) && Number.isFinite(s[0]) && Number.isFinite(s[1]))
    );
}

// One line of `perf script` is one member of the group at one sample: the thread, the time, the member's count since
// its last sample, and the event.
export type CounterSample = {
    tid: string;
    timeNs: number;
    // Counts since the thread's previous sample, by TIMER_MEMBER or a counter's id.
    deltas: Map<string, number>;
};

export type PerfScript = {
    samples: CounterSample[];
    // The index in its benchmark of each thread that Google Benchmark timed, by tid.
    timedThreads: Map<string, number>;
};

export function parseTimeNs(token: string): number {
    const [seconds, fraction = ''] = token.split('.');
    return Number(seconds) * 1e9 + Number(fraction.padEnd(9, '0').slice(0, 9));
}

// perf prints the event with its modifiers, or inside a PMU name, so only what it is called is compared. An event
// that is named through its PMU ends with a slash, and its modifiers follow that.
function eventMatches(printed: string, event: string): boolean {
    return (
        printed === event ||
        printed.startsWith(`${event}:`) ||
        printed.startsWith(`${event}/`) ||
        printed.includes(`/${event}/`) ||
        (event.endsWith('/') && printed.startsWith(event))
    );
}

/**
 * Reads the output of `perf script --show-task-events -F tid,time,period,event`. Perf leaves out the line of a member
 * whose count did not change since the previous sample, so a member that a sample has no line for counted nothing, and
 * its delta is zero. Returns undefined if the output is not in that form, or names an event that is not one of the
 * group's.
 */
export function parsePerfScript(text: string, counters: PerfCounter[]): PerfScript | undefined {
    const members = [
        {key: TIMER_MEMBER, event: TIMER_EVENT},
        ...counters.map(counter => ({key: counter.id, event: counter.event})),
    ];
    const samples: CounterSample[] = [];
    const timedThreads = new Map<string, number>();
    let current: CounterSample | undefined;
    for (const line of text.split('\n')) {
        if (!line.trim()) continue;
        const [tid, time, period, printedEvent] = line.trim().split(/\s+/);
        // A task event has its name where a sample has its count. The one for a thread's new name ends with that name.
        if (period?.startsWith('PERF_RECORD_')) {
            if (period === 'PERF_RECORD_COMM:' && printedEvent?.startsWith(TIMED_THREAD_PREFIX)) {
                timedThreads.set(tid, Number.parseInt(printedEvent.slice(TIMED_THREAD_PREFIX.length), 10));
            }
            continue;
        }
        if (printedEvent === undefined || !time.endsWith(':') || !printedEvent.endsWith(':')) return undefined;
        const delta = Number(period);
        const member = members.find(m => eventMatches(printedEvent.slice(0, -1), m.event));
        const timeNs = parseTimeNs(time.slice(0, -1));
        if (!Number.isFinite(delta) || !Number.isFinite(timeNs) || !member) return undefined;
        if (!current || current.tid !== tid || current.timeNs !== timeNs) {
            current = {tid, timeNs, deltas: new Map(members.map(m => [m.key, 0]))};
            samples.push(current);
        }
        current.deltas.set(member.key, delta);
    }
    return {samples, timedThreads};
}

type Totals = {
    // Time in the stretches, and in those that were too short to list, over all of the benchmark's timed threads.
    stretchNs: number;
    shortNs: number;
    // The CPU and wall time of the slices, and what was counted in them.
    cpuNs: number;
    wallNs: number;
    counts: Record<string, number>;
};

/**
 * Sums the samples of each benchmark. A sample covers the slice of time since its thread's previous one, and counts
 * for a benchmark only if all of that slice was in a stretch that the benchmark timed in that thread. So the slices
 * that the timer started or stopped in are left out, and so is a thread's first sample, whose slice has no known start.
 */
export function countBenchmarks(
    {samples, timedThreads}: PerfScript,
    timed: TimedStretches[],
    counters: PerfCounter[],
): PerfCountersBlock {
    const info = counters.map(({id, name, description}) => ({id, name, description}));
    if (samples.length === 0) return {counters: info, unavailable: 'not-counted'};

    const totals = new Map<string, Totals>();
    const byThread = new Map<number, {startNs: number; endNs: number; benchmark: Totals}[]>();
    for (const entry of timed) {
        let benchmark = totals.get(entry.run_name);
        if (!benchmark) {
            benchmark = {stretchNs: 0, shortNs: 0, cpuNs: 0, wallNs: 0, counts: {}};
            for (const {id} of counters) benchmark.counts[id] = 0;
            totals.set(entry.run_name, benchmark);
        }
        benchmark.shortNs += entry.short_ns;
        let stretches = byThread.get(entry.thread);
        if (!stretches) {
            stretches = [];
            byThread.set(entry.thread, stretches);
        }
        for (const [startNs, endNs] of entry.stretches) {
            benchmark.stretchNs += endNs - startNs;
            stretches.push({startNs, endNs, benchmark});
        }
    }

    for (const stretches of byThread.values()) stretches.sort((a, b) => a.startNs - b.startNs);

    const lastSampleNs = new Map<string, number>();
    // The first stretch of each thread index that had not ended by the last sample.
    const next = new Map<number, number>();
    for (const {tid, timeNs, deltas} of [...samples].sort((a, b) => a.timeNs - b.timeNs)) {
        const startNs = lastSampleNs.get(tid);
        lastSampleNs.set(tid, timeNs);
        const thread = timedThreads.get(tid);
        if (startNs === undefined || thread === undefined) continue;
        const stretches = byThread.get(thread) ?? [];
        let i = next.get(thread) ?? 0;
        while (i < stretches.length && stretches[i].endNs < timeNs) i++;
        next.set(thread, i);
        if (i === stretches.length || startNs < stretches[i].startNs) continue;
        const {benchmark} = stretches[i];
        benchmark.cpuNs += deltas.get(TIMER_MEMBER) ?? 0;
        benchmark.wallNs += timeNs - startNs;
        for (const {id} of counters) benchmark.counts[id] += deltas.get(id) ?? 0;
    }

    // No prototype, so that a benchmark called "__proto__" is just a benchmark.
    const benchmarks: Record<string, BenchmarkCounts | {unavailable: BenchmarkUnavailableReason}> = Object.create(null);
    for (const [name, benchmark] of totals) benchmarks[name] = countsOf(benchmark);
    return {counters: info, benchmarks};
}

function countsOf({
    stretchNs,
    shortNs,
    cpuNs,
    wallNs,
    counts,
}: Totals): BenchmarkCounts | {unavailable: BenchmarkUnavailableReason} {
    // Counting only the longer stretches of a benchmark that is mostly timed in short ones would misrepresent it.
    if (shortNs >= MIN_TIMED_NS && shortNs > stretchNs) return {unavailable: 'timing-unclear'};
    if (cpuNs < MIN_TIMED_NS) return {unavailable: 'too-short'};
    const activeFraction = cpuNs / wallNs;
    return {cpuNs, activeFraction, approximate: activeFraction < MIN_ACTIVE_FRACTION, counts};
}

// A stretch of time that the thread with an index spent inside a benchmark's timing loops.
export type TimedSpan = {thread: number; startNs: number; endNs: number};

/** When each counted benchmark's timing loops ran, with the benchmark that ran first at the front. */
export type TimedSpans = {
    // The index of each benchmark thread, by its id. Every benchmark has a thread for each index, so several threads can
    // have the same one, but only one after another: at any time an index is one thread's.
    threads: ReadonlyMap<string, number>;
    benchmarks: ReadonlyMap<string, TimedSpan[]>;
};

/** What another recording of the same run, stamped with the same clock, can be told apart by benchmark with. */
export function timedSpansOf(
    {timedThreads}: PerfScript,
    timed: TimedStretches[],
    block: PerfCountersBlock,
): TimedSpans {
    const spans = new Map<string, TimedSpan[]>();
    for (const {run_name, thread, stretches} of timed) {
        const counted = block.benchmarks && Object.hasOwn(block.benchmarks, run_name) && block.benchmarks[run_name];
        if (!counted || 'unavailable' in counted) continue;
        const list = spans.get(run_name) ?? [];
        for (const [startNs, endNs] of stretches) list.push({thread, startNs, endNs});
        if (list.length > 0) spans.set(run_name, list);
    }
    const beganNs = (list: TimedSpan[]) => list.reduce((first, {startNs}) => Math.min(first, startNs), Infinity);
    const inOrder = [...spans]
        .map(([name, list]) => ({name, list, began: beganNs(list)}))
        .sort((a, b) => a.began - b.began);
    return {threads: timedThreads, benchmarks: new Map(inOrder.map(({name, list}) => [name, list]))};
}

/**
 * Adds the counts to the benchmark results, reading the outer perf's recording back jailed, like the annotation does.
 * The results are still good without them, so a failure marks the run as not worth caching and leaves the counts out
 * with the reason. Returns when each counted benchmark's timing loops ran, where that is known.
 */
export async function addPerfCounters(
    result: CompilationResult,
    homeDir: string,
    perf: PerfSettings,
    timeoutMs: number,
): Promise<TimedSpans | undefined> {
    const artifact = result.artifacts?.find(a => a.type === ArtifactType.googlebenchmarkjson);
    if (!artifact || perf.counters.length === 0) return undefined;
    let block: PerfCountersBlock;
    try {
        const {ce_timed_stretches: timed, ...benchmarkJson} = JSON.parse(
            Buffer.from(artifact.content, 'base64').toString('utf8'),
        );
        const read = await readBack(timed, homeDir, perf, timeoutMs);
        block = read.block;
        // A rerun might well count, so don't let the cache keep a result without when it could change.
        if (read.rerunMayDiffer) result.okToCache = false;
        artifact.content = Buffer.from(JSON.stringify({...benchmarkJson, ce_perf_counters: block})).toString('base64');
        return read.spans;
    } catch (e) {
        logger.error('Could not add the perf counters:', e);
        result.okToCache = false;
        return undefined;
    }
}

type ReadBack = {
    block: PerfCountersBlock;
    // When each counted benchmark's timing loops ran, for telling the annotation's samples apart by benchmark.
    spans?: TimedSpans;
    // Whether a rerun might give a different block: true for a timeout or a failure to run, and not for a decided outcome.
    rerunMayDiffer: boolean;
};

async function readBack(timed: unknown, homeDir: string, perf: PerfSettings, timeoutMs: number): Promise<ReadBack> {
    const info = perf.counters.map(({id, name, description}) => ({id, name, description}));
    const failed: ReadBack = {block: {counters: info, unavailable: 'failed'}, rerunMayDiffer: true};
    const decided = (unavailable: 'no-timings' | 'failed'): ReadBack => ({
        block: {counters: info, unavailable},
        rerunMayDiffer: false,
    });
    if (!Array.isArray(timed) || !timed.every(isTimedStretches)) return decided('no-timings');
    let script: Awaited<ReturnType<typeof exec.execute>>;
    try {
        script = await exec.execute(
            perf.annotatePath,
            [
                'script',
                '-i',
                path.join(homeDir, PerfCountersDataFilename),
                '--ns',
                '--show-task-events',
                '-F',
                'tid,time,period,event',
            ],
            {
                customCwd: homeDir,
                appHome: homeDir,
                timeoutMs: Math.max(1, Math.min(perf.countersTimeoutMs, timeoutMs)),
                maxOutput: MAX_SCRIPT_OUTPUT,
                // The program could have left a .perfconfig in its home directory, which is perf's HOME here too.
                env: {PERF_CONFIG_NOGLOBAL: '1', PERF_CONFIG_NOSYSTEM: '1'},
            },
        );
    } catch (e) {
        logger.error('Could not run perf script:', e);
        return failed;
    }
    if (script.timedOut) {
        logger.warn('perf script timed out');
        return failed;
    }
    // Too big to read is as big the next time.
    if (script.truncated) {
        logger.warn('perf script printed more than it may');
        return decided('failed');
    }
    if (script.code !== 0) {
        logger.warn(`perf script failed with code ${script.code}: ${script.stderr.trim()}`);
        return failed;
    }
    const recorded = parsePerfScript(script.stdout, perf.counters);
    if (!recorded) {
        logger.warn('Could not read the output of perf script');
        return failed;
    }
    const block = countBenchmarks(recorded, timed, perf.counters);
    return {
        block,
        spans: timedSpansOf(recorded, timed, block),
        rerunMayDiffer: block.unavailable === 'not-counted',
    };
}
