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
import {readOutputFile} from '../utils.js';
import {BenchmarkOutputFilename, MAX_BENCHMARK_OUTPUT, parseJson} from './google-benchmark.js';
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

// Google Benchmark's timer reads the thread's CPU clock with a real system call at each start and stop, unlike the
// clocks it uses for wall time, which the vDSO answers without one. Counting these calls tells timed code from the rest.
const CLOCK_EVENT = 'syscalls:sys_enter_clock_gettime';
const CLOCK_MEMBER = 'clock';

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
        // A system call's tracepoint fires on the program's behalf, so :u still counts it. Without the :u, perf would
        // also record the kernel's symbols, which an unprivileged user can't read, and warn about it in the program's
        // stderr.
        `${CLOCK_EVENT}:u`,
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

// No real Google Benchmark program writes its results file this often, but a program that rewrites it in a loop can
// raise any number of events, and each one costs time to note and to attribute.
export const MAX_FLUSHES = 10000;

// The size of the results file after the program wrote to it. The times are on the clock that perf stamps its samples
// with. The write was noted at timeNs, which is later than the write itself by however long this process was busy with
// something else. It happened at writtenNs or up to a few milliseconds after, because the file's modification time is
// only as fine as the kernel's tick.
export type Flush = {timeNs: bigint; writtenNs: bigint; size: number};

/** Notes when the program writes to its results file, and how big the file then is. */
export class FlushWatcher {
    readonly flushes: Flush[] = [];
    failed = false;
    // Set when the program wrote more often than a benchmark run can, after which nothing more is recorded.
    overflowed = false;
    private events = 0;
    private readonly watcher?: fs.FSWatcher;

    constructor(
        homeDir: string,
        private readonly maxFlushes = MAX_FLUSHES,
    ) {
        try {
            // Only writes: creating the file raises a 'rename', well before the header is written.
            this.watcher = fs.watch(homeDir, (event, filename) => {
                if (event !== 'change' || filename !== BenchmarkOutputFilename || this.overflowed) return;
                try {
                    const {size, mtimeNs} = fs.lstatSync(path.join(homeDir, BenchmarkOutputFilename), {bigint: true});
                    // The time after the size, so that every benchmark the size counts had finished by then.
                    const timeNs = process.hrtime.bigint();
                    // Date.now() is cut to a whole millisecond, so the next one makes sure this is not too short.
                    const sinceWriteNs = BigInt(Date.now() + 1) * 1_000_000n - mtimeNs;
                    this.note({timeNs, writtenNs: timeNs - sinceWriteNs, size: Number(size)});
                } catch {
                    // The program removed the file, which leaves nothing to note.
                }
            });
            // An error event nobody listens for would be thrown out of the event loop.
            this.watcher.on('error', e => {
                logger.error('Could not watch the benchmark results file:', e);
                this.failed = true;
            });
        } catch (e) {
            logger.error('Could not start watching the benchmark results file:', e);
            this.failed = true;
        }
    }

    note(flush: Flush): void {
        if (this.overflowed) return;
        if (++this.events > this.maxFlushes) {
            this.overflowed = true;
            this.close();
            return;
        }
        // The kernel can raise one write's event more than once, and a later event can cover several writes.
        if (flush.size !== this.flushes[this.flushes.length - 1]?.size) this.flushes.push(flush);
    }

    close(): void {
        this.watcher?.close();
    }
}

// A write that stopped part way through an entry is read again with the next, so a program that writes its results file
// a little at a time could make this read much more than the file.
const MAX_PARSED_BYTES = 32 * 1024 * 1024;

// By this time, the first `finished` benchmarks had finished. If that is none, the time is no later than the first
// benchmark's start.
export type Progress = {timeNs: bigint; finished: number};

/**
 * How many benchmarks had finished at each flush. Google Benchmark writes a benchmark's entries to the results file
 * only once it has finished, so the file as it was at a flush lists those that had: the header, closed off, and after
 * that, what each flush added. A write that stopped part way through an entry is not a flush, and what it added
 * doesn't parse until a later one finishes the entry. Several flushes can come in one event, which then counts them
 * all, and so a benchmark too quick to have an event of its own shows up as finishing along with the one before it.
 *
 * The first benchmark starts its timer straight after the header is written, and can run for some milliseconds before
 * the header is noted. So the header's time is when it was written, not when it was noted.
 * That time can be a few milliseconds early, so if the program times code of its own just before the header, up to that
 * much of it is counted as the first benchmark's.
 *
 * Returns undefined if the file was not written the way Google Benchmark writes it.
 */
export function progressOf(text: Buffer, flushes: Flush[], runNames: string[]): Progress[] | undefined {
    const progress: Progress[] = [];
    const finished: string[] = [];
    let readTo = 0;
    let parsedBytes = 0;
    for (const {timeNs, writtenNs, size} of flushes) {
        // Google Benchmark only adds to the file.
        if (size < readTo || size > text.length) return undefined;
        parsedBytes += size - readTo;
        if (parsedBytes > MAX_PARSED_BYTES) return undefined;
        const added = text.subarray(readTo, size).toString('utf8').trimStart();
        // Each report but the first starts with the comma that separates it from the one before.
        const entries = added.startsWith(',') ? added.slice(1) : added;
        const parsed = parseJson(readTo === 0 ? `${added}]}` : `{"benchmarks": [${entries}]}`);
        if (typeof parsed !== 'object' || parsed === null) continue;
        const before = finished.length;
        for (const name of runNamesOf(parsed).all) {
            // A second run of a benchmark under the same name can't be told from the rest of a report that was written
            // in two parts, which is rare.
            if (name !== runNames[finished.length]) return undefined;
            finished.push(name);
        }
        readTo = size;
        // A write part way through a report finishes nothing, and the benchmark's slices go on to the next.
        if (progress.length === 0 || finished.length > before) {
            progress.push({timeNs: finished.length === 0 ? writtenNs : timeNs, finished: finished.length});
        }
    }
    return progress;
}

// One line of `perf script` is one member of the group at one sample: the thread, the time, the member's count since
// its last sample, and the event.
export type CounterSample = {
    tid: string;
    timeNs: bigint;
    // Counts since the thread's previous sample, by TIMER_MEMBER, CLOCK_MEMBER or a counter's id.
    deltas: Map<string, number>;
};

function parseTimeNs(token: string): bigint {
    const [seconds, fraction = ''] = token.split('.');
    return BigInt(seconds) * 1_000_000_000n + BigInt(fraction.padEnd(9, '0').slice(0, 9));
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
 * Reads the output of `perf script -F tid,time,period,event`. Perf leaves out the line of a member whose count did not
 * change since the previous sample, so a member that a sample has no line for counted nothing, and its delta is zero.
 * Returns undefined if the output is not in that form, or names an event that is not one of the group's.
 */
export function parsePerfScript(text: string, counters: PerfCounter[]): CounterSample[] | undefined {
    const members = [
        {key: TIMER_MEMBER, event: TIMER_EVENT},
        {key: CLOCK_MEMBER, event: CLOCK_EVENT},
        ...counters.map(counter => ({key: counter.id, event: counter.event})),
    ];
    const samples: CounterSample[] = [];
    let current: CounterSample | undefined;
    try {
        for (const line of text.split('\n')) {
            if (!line.trim()) continue;
            const [tid, time, period, printedEvent] = line.trim().split(/\s+/);
            if (printedEvent === undefined || !time.endsWith(':') || !printedEvent.endsWith(':')) return undefined;
            const delta = Number(period);
            const member = members.find(m => eventMatches(printedEvent.slice(0, -1), m.event));
            if (!Number.isFinite(delta) || !member) return undefined;
            const timeNs = parseTimeNs(time.slice(0, -1));
            if (!current || current.tid !== tid || current.timeNs !== timeNs) {
                current = {tid, timeNs, deltas: new Map(members.map(m => [m.key, 0]))};
                samples.push(current);
            }
            current.deltas.set(member.key, delta);
        }
    } catch {
        // BigInt refuses a time that is not a number.
        return undefined;
    }
    return samples;
}

export type Slice = {
    timeNs: bigint;
    // When the slice began: the thread's previous sample, or for its first sample, the sample itself.
    startNs: bigint;
    // Timed: inside a timing loop for all of the slice. Boundary: the timer started or stopped during it, so only part
    // of it was timed and none of it is used. Idle: outside a timing loop.
    kind: 'timed' | 'boundary' | 'idle';
    cpuNs: number;
    // Time since the thread's previous sample, which a thread's first sample does not have.
    wallNs: number | undefined;
    deltas: Map<string, number>;
};

/**
 * Tells each thread's slices apart by counting its timer's system calls: the timer makes one when it starts and one
 * when it stops, so an odd running count, unchanged during the slice, means the slice was all inside a timing loop.
 * The samples are in time order, as perf script prints them.
 */
export function sliceSamples(samples: CounterSample[]): Slice[] {
    const threads = new Map<string, {calls: number; lastTimeNs?: bigint}>();
    return samples.map(sample => {
        let thread = threads.get(sample.tid);
        if (!thread) {
            thread = {calls: 0};
            threads.set(sample.tid, thread);
        }
        const newCalls = sample.deltas.get(CLOCK_MEMBER) ?? 0;
        thread.calls += newCalls;
        const kind = newCalls > 0 ? 'boundary' : thread.calls % 2 === 1 ? 'timed' : 'idle';
        const wallNs = thread.lastTimeNs === undefined ? undefined : Number(sample.timeNs - thread.lastTimeNs);
        const startNs = thread.lastTimeNs ?? sample.timeNs;
        thread.lastTimeNs = sample.timeNs;
        return {
            timeNs: sample.timeNs,
            startNs,
            kind,
            cpuNs: sample.deltas.get(TIMER_MEMBER) ?? 0,
            wallNs,
            deltas: sample.deltas,
        };
    });
}

type Window = {
    timed: number;
    boundary: number;
    cpuNs: number;
    // The CPU and wall time of the slices whose wall time is known, which the active fraction is taken over.
    measuredCpuNs: number;
    measuredWallNs: number;
    counts: Record<string, number>;
};

// The window's CPU time against that of the benchmark's final runs, which the window has too, along with the runs that
// calibrated how many iterations to make. So it should be at least about as much, and not many times more. The upper
// bound is generous because Google Benchmark's warm-up (--benchmark_min_warmup_time) is timed and so lands in the window
// too, but not in the final runs, and a long warm-up would otherwise make a sound benchmark look unclear.
const MIN_CPU_RATIO = 0.5;
const MAX_CPU_RATIO = 10;

/**
 * The run names of a benchmark results file, in the order Google Benchmark ran them. A benchmark that errored or was
 * skipped is in `all` and in `failed`, and has no counts.
 */
export type RunNames = {all: string[]; failed: ReadonlySet<string>};

// A benchmark whose final runs took less CPU time than this, such as one whose loop the compiler emptied or one that
// sleeps, adds a slice or two at most to a window, so it is no reason not to give the window to another benchmark.
const NEGLIGIBLE_NS = 1e6;

/**
 * Sums each benchmark's timed slices. A window ends at each point that the progress was noted at, and the last one runs
 * to the end. The slices in a window belong to the benchmarks that finished in it: none in the window before the first
 * benchmark, which is the program starting up, and in the last window, those that finished after the last event,
 * which may not have been delivered before the watcher was closed. A window that more than one benchmark finished in
 * is that of the only one among them that took more than a negligible time; if there are more, they can't be told
 * apart.
 *
 * A slice belongs to the window it started in, not the one it ended in: the slice that holds the last timer stop is
 * sampled after the last flush, and would make a window of its own. The windows and the slices, ordered by their start,
 * are both in time order, so one pass over the two gives every slice its window.
 *
 * Each benchmark's CPU time in its final runs, where Google Benchmark's results say, is checked against the window's, to
 * catch a program that calls the CPU clock itself and so turns the timer's system calls odd where they are even.
 */
export function attributeSlices(
    slices: Slice[],
    progress: Progress[],
    runNames: RunNames,
    counters: PerfCounter[],
    finalCpuNs: ReadonlyMap<string, number>,
): PerfCountersBlock {
    const info = counters.map(({id, name, description}) => ({id, name, description}));
    if (slices.length === 0) return {counters: info, unavailable: 'not-counted'};

    const windows: Window[] = [...progress, undefined].map(() => ({
        timed: 0,
        boundary: 0,
        cpuNs: 0,
        measuredCpuNs: 0,
        measuredWallNs: 0,
        counts: {},
    }));
    const byStart = [...slices].sort((a, b) => (a.startNs < b.startNs ? -1 : a.startNs > b.startNs ? 1 : 0));
    let windowIndex = 0;
    for (const slice of byStart) {
        while (windowIndex < progress.length && progress[windowIndex].timeNs < slice.startNs) windowIndex++;
        const window = windows[windowIndex];
        if (slice.kind === 'idle') continue;
        if (slice.kind === 'boundary') {
            window.boundary++;
            continue;
        }
        window.timed++;
        window.cpuNs += slice.cpuNs;
        if (slice.wallNs !== undefined) {
            window.measuredCpuNs += slice.cpuNs;
            window.measuredWallNs += slice.wallNs;
        }
        for (const counter of counters) {
            window.counts[counter.id] = (window.counts[counter.id] ?? 0) + (slice.deltas.get(counter.id) ?? 0);
        }
    }

    // No prototype, so that a benchmark called "__proto__" is just a benchmark.
    const benchmarks: Record<string, BenchmarkCounts | {unavailable: BenchmarkUnavailableReason}> = Object.create(null);
    const named = windows.map((window, i) => {
        const finished = i < progress.length ? progress[i].finished : runNames.all.length;
        return {window, names: runNames.all.slice(i === 0 ? 0 : progress[i - 1].finished, finished)};
    });
    // Timed code that no benchmark finished after, before the first or after the last, means the events came too late
    // or the program's timing is not Google Benchmark's.
    if (named.some(({window, names}) => names.length === 0 && window.timed > 0)) {
        return {counters: info, unavailable: 'unmatched'};
    }
    for (const {window, names} of named) {
        const owners = names.filter(name => !isNegligible(finalCpuNs.get(name)));
        for (const name of names) {
            if (runNames.failed.has(name)) continue;
            if (isNegligible(finalCpuNs.get(name))) benchmarks[name] = {unavailable: 'too-short'};
            else if (owners.length > 1) benchmarks[name] = {unavailable: 'timing-unclear'};
            else benchmarks[name] = countsOf(window, finalCpuNs.get(name));
        }
    }
    return {counters: info, benchmarks};
}

function countsOf(
    window: Window,
    finalNs: number | undefined,
): BenchmarkCounts | {unavailable: BenchmarkUnavailableReason} {
    if (window.boundary > window.timed || isImplausible(window.cpuNs, finalNs)) return {unavailable: 'timing-unclear'};
    if (window.cpuNs < MIN_TIMED_NS || window.measuredWallNs === 0) return {unavailable: 'too-short'};
    const activeFraction = window.measuredCpuNs / window.measuredWallNs;
    return {
        cpuNs: window.cpuNs,
        activeFraction,
        approximate: activeFraction < MIN_ACTIVE_FRACTION,
        counts: window.counts,
    };
}

function isNegligible(finalNs: number | undefined): boolean {
    return finalNs !== undefined && finalNs < NEGLIGIBLE_NS;
}

// A benchmark too short to count says nothing about its timing, and its window is expected to be much like its runs.
function isImplausible(windowCpuNs: number, finalNs: number | undefined): boolean {
    if (finalNs === undefined || finalNs < MIN_TIMED_NS) return false;
    const ratio = windowCpuNs / finalNs;
    return ratio < MIN_CPU_RATIO || ratio > MAX_CPU_RATIO;
}

const NS_PER_UNIT: Record<string, number> = {ns: 1, us: 1e3, ms: 1e6, s: 1e9};

// Google Benchmark's complexity analysis adds BigO and RMS entries, under the name without the arguments. They are
// not benchmarks that ran, and have no window.
function isComplexityEntry(entry: any): boolean {
    return entry.aggregate_name === 'BigO' || entry.aggregate_name === 'RMS' || 'big_o' in entry || 'rms' in entry;
}

// A benchmark that failed or was skipped has no results of its own, and the client leaves it out.
function isFailed(entry: any): boolean {
    return entry.error_occurred === true || entry.skipped === true;
}

function resultEntries(benchmarkJson: {benchmarks?: unknown}): any[] {
    if (!Array.isArray(benchmarkJson.benchmarks)) return [];
    return benchmarkJson.benchmarks.filter(
        entry => typeof entry === 'object' && entry !== null && !isComplexityEntry(entry),
    );
}

// The benchmarks in the order Google Benchmark ran them: each run_name once, however many repetitions it had.
export function runNamesOf(benchmarkJson: {benchmarks?: unknown}): RunNames {
    const all = new Set<string>();
    const failed = new Set<string>();
    for (const entry of resultEntries(benchmarkJson)) {
        const name = entry.run_name ?? entry.name;
        if (typeof name !== 'string') continue;
        all.add(name);
        if (isFailed(entry)) failed.add(name);
    }
    return {all: [...all], failed};
}

/**
 * The CPU time, in ns, of each benchmark's final runs: iterations times the CPU time of one, summed over its
 * repetitions. A benchmark with threads is left out, and so is one whose entries lack a figure, because Google
 * Benchmark's CPU time for several threads is not the time that the timer's slices add up to.
 */
export function finalCpuNsOf(benchmarkJson: {benchmarks?: unknown}): Map<string, number> {
    const totals = new Map<string, number>();
    const unknown = new Set<string>();
    for (const entry of resultEntries(benchmarkJson)) {
        if (entry.run_type === 'aggregate') continue;
        const name = entry.run_name ?? entry.name;
        if (typeof name !== 'string') continue;
        // One that failed before its loop ran no timed code, and says so with no iterations.
        if (isFailed(entry)) {
            if (entry.iterations === 0) totals.set(name, totals.get(name) ?? 0);
            continue;
        }
        const unit = NS_PER_UNIT[entry.time_unit ?? 'ns'];
        const threads = entry.threads ?? 1;
        if (
            threads !== 1 ||
            unit === undefined ||
            !Number.isFinite(entry.iterations) ||
            !Number.isFinite(entry.cpu_time)
        ) {
            unknown.add(name);
            continue;
        }
        totals.set(name, (totals.get(name) ?? 0) + entry.iterations * entry.cpu_time * unit);
    }
    for (const name of unknown) totals.delete(name);
    return totals;
}

/**
 * Adds the counts to the benchmark results, reading the outer perf's recording back jailed, like the annotation does.
 * The results are still good without them, so a failure marks the run as not worth caching and leaves the counts out
 * with the reason.
 */
export async function addPerfCounters(
    result: CompilationResult,
    homeDir: string,
    perf: PerfSettings,
    timeoutMs: number,
    watcher: FlushWatcher,
    programArgs: string[],
): Promise<void> {
    const artifact = result.artifacts?.find(a => a.type === ArtifactType.googlebenchmarkjson);
    if (!artifact || perf.counters.length === 0) return;
    let block: PerfCountersBlock;
    try {
        const benchmarkJson = JSON.parse(Buffer.from(artifact.content, 'base64').toString('utf8'));
        const read = await readBack(benchmarkJson, homeDir, perf, timeoutMs, watcher, programArgs);
        block = read.block;
        // A rerun might well count, so don't let the cache keep a result without when it could change.
        if (read.rerunMayDiffer) result.okToCache = false;
        artifact.content = Buffer.from(JSON.stringify({...benchmarkJson, ce_perf_counters: block})).toString('base64');
    } catch (e) {
        logger.error('Could not add the perf counters:', e);
        result.okToCache = false;
        return;
    }
}

/**
 * Whether the program's arguments turn on Google Benchmark's random interleaving. The last of the flag's occurrences
 * wins, as it does for Google Benchmark, and the flag alone means true.
 */
export function enablesInterleaving(args: string[]): boolean {
    const flag = '--benchmark_enable_random_interleaving';
    let enabled = false;
    for (const arg of args) {
        if (arg === flag) {
            enabled = true;
        } else if (arg.startsWith(`${flag}=`)) {
            const value = arg.slice(flag.length + 1).toLowerCase();
            enabled = !['false', '0', 'no', 'off'].includes(value);
        }
    }
    return enabled;
}

type ReadBack = {
    block: PerfCountersBlock;
    // Whether a rerun might give a different block: true for a timeout or a failure to run, and not for a decided outcome.
    rerunMayDiffer: boolean;
};

async function readBack(
    benchmarkJson: {benchmarks?: unknown},
    homeDir: string,
    perf: PerfSettings,
    timeoutMs: number,
    watcher: FlushWatcher,
    programArgs: string[],
): Promise<ReadBack> {
    const info = perf.counters.map(({id, name, description}) => ({id, name, description}));
    const failed: ReadBack = {block: {counters: info, unavailable: 'failed'}, rerunMayDiffer: true};
    const decided = (unavailable: 'unmatched' | 'interleaved' | 'failed'): ReadBack => ({
        block: {counters: info, unavailable},
        rerunMayDiffer: false,
    });
    // Repetitions of different benchmarks are mixed, so the windows are not one for each benchmark.
    if (enablesInterleaving(programArgs)) return decided('interleaved');
    if (watcher.failed) return failed;
    // The flushes after the bound were not recorded, so they can't be told from the benchmarks.
    if (watcher.overflowed) return decided('unmatched');
    const runNames = runNamesOf(benchmarkJson);
    let text: Buffer;
    try {
        text = await readOutputFile(path.join(homeDir, BenchmarkOutputFilename), MAX_BENCHMARK_OUTPUT);
    } catch (e) {
        logger.error('Could not read the benchmark results file back:', e);
        return failed;
    }
    const progress = progressOf(text, watcher.flushes, runNames.all);
    if (!progress) return decided('unmatched');
    let script: Awaited<ReturnType<typeof exec.execute>>;
    try {
        script = await exec.execute(
            perf.annotatePath,
            ['script', '-i', path.join(homeDir, PerfCountersDataFilename), '--ns', '-F', 'tid,time,period,event'],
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
    const samples = parsePerfScript(script.stdout, perf.counters);
    if (!samples) {
        logger.warn('Could not read the output of perf script');
        return failed;
    }
    const block = attributeSlices(
        sliceSamples(samples),
        progress,
        runNames,
        perf.counters,
        finalCpuNsOf(benchmarkJson),
    );
    // Events that came late, which is what usually leaves the benchmarks unmatched here, might come in time on a rerun.
    return {block, rerunMayDiffer: block.unavailable === 'not-counted' || block.unavailable === 'unmatched'};
}
