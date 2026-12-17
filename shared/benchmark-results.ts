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

import type {CompilationResult} from '../types/compilation/compilation.interfaces.js';
import {isString} from './common-utils.js';

// Turns Google Benchmark's JSON (written by the user's program, so untrusted) into what the benchmark pane draws, and
// what the MCP compile tool returns in benchmark mode.

export const DEFAULT_BENCHMARK_LIB = {name: 'benchmark', ver: '162'};

// Google Benchmark's defaults run each benchmark once for ~0.5s. Several shorter repetitions give a median and a
// spread in about the same time. They're ordinary execution arguments, visible and editable in the Arguments panel.
export const DEFAULT_BENCHMARK_ARGS =
    '--benchmark_repetitions=5 --benchmark_min_time=0.1 --benchmark_report_aggregates_only=true';

export type Normalisation = 'absolute' | 'baseline' | 'noop';

// CPU time by default: on a shared host real time includes time spent descheduled, and is far noisier. Real time is
// the honest measure for a multithreaded or blocking benchmark.
export type TimeMetric = 'cpu' | 'real';

export type BenchmarkRow = {
    name: string;
    // Family and argument, for `name/N` benchmarks. Only the last path component counts as the argument.
    family: string;
    arg?: number;
    iterations?: number;
    // Nanoseconds. With repetitions these are the medians.
    cpuTime: number;
    realTime: number;
    // Standard deviations over repetitions, if there were any.
    cpuStddev?: number;
    realStddev?: number;
    counters: Record<string, number>;
    // What the hardware counted over this benchmark's timed loops, or why it couldn't, if the server counted at all.
    hardware?: RowHardware;
};

export type HardwareCounter = {id: string; name: string; description: string};

export type RowHardware =
    | {kind: 'counts'; cpuNs: number; activeFraction: number; approximate: boolean; counts: Map<string, number>}
    | {kind: 'unavailable'; reason: BenchmarkUnavailable};

export type BenchmarkUnavailable = 'too-short' | 'timing-unclear';
export type RunUnavailable = 'not-counted' | 'unmatched' | 'interleaved' | 'failed';

export type RunHardware = {
    counters: HardwareCounter[];
    // Set when no benchmark has counts, and then says why.
    unavailable?: RunUnavailable;
};

export type BenchmarkContext = {
    cpuModel?: string;
    numCpus?: number;
    libraryBuildType?: string;
};

export type ParsedBenchmarks = {
    context: BenchmarkContext;
    rows: BenchmarkRow[];
    // Absent for results the server didn't count hardware events for, such as Quick Bench's.
    hardware?: RunHardware;
};

// A Map, so a unit like "constructor" can't find anything on Object.prototype.
const NS_PER_UNIT = new Map([
    ['ns', 1],
    ['us', 1e3],
    ['ms', 1e6],
    ['s', 1e9],
]);

// Keys Google Benchmark puts on every entry; anything else numeric is a user counter.
const STANDARD_KEYS = new Set([
    'name',
    'family_index',
    'per_family_instance_index',
    'run_name',
    'run_type',
    'repetitions',
    'repetition_index',
    'threads',
    'iterations',
    'real_time',
    'cpu_time',
    'time_unit',
    'aggregate_name',
    'aggregate_unit',
    'error_occurred',
    'error_message',
    'label',
]);

function asNumber(v: unknown): number | undefined {
    return typeof v === 'number' && Number.isFinite(v) ? v : undefined;
}

function asString(v: unknown): string | undefined {
    return isString(v) ? v : undefined;
}

// Google Benchmark appends what it was asked to vary after the function name: each argument (`/64`, or `/n:64` with
// ->ArgName), then modifiers such as `/real_time`, `/min_time:1.000`, `/threads:4` or `/iterations:100`. The JSON has
// no field for the arguments, so they can only come from the name, as they did in Quick Bench. The last argument is
// the one plotted along x; earlier arguments (->Args({8, 64})) and the modifiers stay in the family, so each
// combination of them gets its own line.
const MODIFIER_NAMES = ['real_time', 'process_time', 'manual_time'];
const MODIFIER_PREFIXES = ['threads:', 'iterations:', 'repeats:', 'min_time:', 'min_warmup_time:'];

function isModifier(segment: string): boolean {
    return MODIFIER_NAMES.includes(segment) || MODIFIER_PREFIXES.some(prefix => segment.startsWith(prefix));
}

// The number in an argument segment (`64`, `-5` or `n:64`), or undefined if it isn't one.
function argumentOf(segment: string): number | undefined {
    const text = segment.substring(segment.indexOf(':') + 1);
    const value = Number(text);
    return Number.isInteger(value) && String(value) === text ? value : undefined;
}

export function splitFamily(name: string): {family: string; arg?: number} {
    const slash = name.indexOf('/');
    if (slash <= 0) return {family: name};
    const segments = name.substring(slash + 1).split('/');
    for (let i = segments.length - 1; i >= 0; i--) {
        if (isModifier(segments[i])) continue;
        const arg = argumentOf(segments[i]);
        if (arg === undefined) continue;
        const rest = segments.filter((_, index) => index !== i);
        return {family: [name.substring(0, slash), ...rest].join('/'), arg};
    }
    return {family: name};
}

function toNs(value: number, unit: string | undefined): number {
    return value * (NS_PER_UNIT.get(unit ?? 'ns') ?? 1);
}

function countersOf(entry: Record<string, unknown>): Record<string, number> {
    // No prototype, so a counter called "__proto__" is just a counter.
    const counters: Record<string, number> = Object.create(null);
    for (const [key, value] of Object.entries(entry)) {
        const n = asNumber(value);
        if (!STANDARD_KEYS.has(key) && n !== undefined) counters[key] = n;
    }
    return counters;
}

export function parseBenchmarkJson(text: string): ParsedBenchmarks | undefined {
    try {
        return parseBenchmarkResults(JSON.parse(text));
    } catch {
        return undefined;
    }
}

export type ArchivedBenchmarks = {
    parsed: ParsedBenchmarks;
    // Quick Bench's own name for the compiler, such as "clang-6.0".
    compiler?: string;
    // When Quick Bench last ran it, in UTC: "14 Oct 2018" and "2018".
    date?: string;
    year?: string;
    // Whether Quick Bench kept a perf annotation of the run, which /api/qb/:id/perf serves.
    hasPerf: boolean;
};

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

/** Reads a Quick Bench archive record (as served by /api/qb/:id) into its results and where they came from. */
export function parseArchivedQuickBench(record: any): ArchivedBenchmarks | undefined {
    if (typeof record !== 'object' || record === null) return undefined;
    const parsed = parseBenchmarkResults(record.result);
    if (!parsed?.rows.length) return undefined;
    const archive: ArchivedBenchmarks = {
        parsed,
        compiler: asString(record.options?.compiler),
        hasPerf: record.hasPerf === true,
    };
    const ranAt = /^(\d{4})-(\d{2})-(\d{2})/.exec(asString(record.ranAt) ?? '');
    const month = ranAt ? MONTHS[Number(ranAt[2]) - 1] : undefined;
    if (ranAt && month) {
        archive.date = `${Number(ranAt[3])} ${month} ${ranAt[1]}`;
        archive.year = ranAt[1];
    }
    return archive;
}

/** Says what the archived results are: Quick Bench's run of this code, when, and with what. */
export function describeArchive(archive: ArchivedBenchmarks, options: string): string {
    const when = archive.date ? `, ${archive.date}` : '';
    const what = [archive.compiler, options.trim()].filter(Boolean).join(' ');
    return `Quick Bench's run${when}${what ? `: ${what}` : ''}.`;
}

// Only line endings are allowed to differ: they depend on the platform, not on what the user wrote.
function withoutLayout(text: string): string {
    return text.replace(/\r\n?/g, '\n');
}

export function sameSource(a: string, b: string): boolean {
    return withoutLayout(a) === withoutLayout(b);
}

/** A short fingerprint of the source, ignoring line endings as sameSource does, to save in place of the code itself. */
export function sourceFingerprint(text: string): string {
    // FNV-1a, 32 bits: enough to tell edited code from the original, which is all it's for.
    let hash = 0x811c9dc5;
    for (const ch of withoutLayout(text)) {
        hash ^= ch.codePointAt(0)!;
        hash = Math.imul(hash, 0x01000193) >>> 0;
    }
    return hash.toString(16).padStart(8, '0');
}

function parseBenchmarkResults(json: any): ParsedBenchmarks | undefined {
    if (typeof json !== 'object' || json === null || !Array.isArray(json.benchmarks)) return undefined;

    const ctx = typeof json.context === 'object' && json.context !== null ? json.context : {};
    const context: BenchmarkContext = {
        cpuModel: asString(ctx.ce_cpu_model),
        numCpus: asNumber(ctx.num_cpus),
        libraryBuildType: asString(ctx.library_build_type),
    };

    // With repetitions there's one "iteration" entry per repetition plus aggregates (mean, median, stddev, cv), or only
    // the aggregates with --benchmark_report_aggregates_only. Prefer the median and stddev aggregates when present.
    const order: string[] = [];
    const byRun = new Map<
        string,
        {iterations: Record<string, unknown>[]; aggregates: Map<string, Record<string, unknown>>}
    >();
    for (const entry of json.benchmarks) {
        if (typeof entry !== 'object' || entry === null) continue;
        if (entry.error_occurred === true) continue;
        const runName = asString(entry.run_name) ?? asString(entry.name);
        if (runName === undefined) continue;
        let run = byRun.get(runName);
        if (!run) {
            run = {iterations: [], aggregates: new Map()};
            byRun.set(runName, run);
            order.push(runName);
        }
        if (entry.run_type === 'aggregate') {
            const agg = asString(entry.aggregate_name);
            if (agg) run.aggregates.set(agg, entry);
        } else {
            run.iterations.push(entry);
        }
    }

    const rows: BenchmarkRow[] = [];
    for (const name of order) {
        const run = byRun.get(name)!;
        const median = run.aggregates.get('median');
        const stddev = run.aggregates.get('stddev');
        const source = median ?? run.iterations[run.iterations.length - 1];
        if (!source) continue;
        const cpu = asNumber(source.cpu_time);
        const real = asNumber(source.real_time);
        if (cpu === undefined || real === undefined) continue;
        const unit = asString(source.time_unit);
        const stddevUnit = asString(stddev?.time_unit) ?? unit;
        const stddevCpu = stddev ? asNumber(stddev.cpu_time) : undefined;
        const stddevReal = stddev ? asNumber(stddev.real_time) : undefined;
        rows.push({
            name,
            ...splitFamily(name),
            // An aggregate's iterations field is the repetition count, so only an iteration entry knows the real one.
            iterations: run.iterations.length > 0 ? asNumber(run.iterations[0].iterations) : undefined,
            cpuTime: toNs(cpu, unit),
            realTime: toNs(real, unit),
            cpuStddev: stddevCpu === undefined ? undefined : toNs(stddevCpu, stddevUnit),
            realStddev: stddevReal === undefined ? undefined : toNs(stddevReal, stddevUnit),
            counters: countersOf(source),
        });
    }
    const hardware = parseHardware(json.ce_perf_counters, rows);
    return hardware ? {context, rows, hardware} : {context, rows};
}

const BENCHMARK_REASONS: BenchmarkUnavailable[] = ['too-short', 'timing-unclear'];
const RUN_REASONS: RunUnavailable[] = ['not-counted', 'unmatched', 'interleaved', 'failed'];

function isCounter(c: any): c is HardwareCounter {
    return typeof c === 'object' && c !== null && isString(c.id) && isString(c.name) && isString(c.description);
}

// The block the server adds to the results (see PerfCountersBlock): attaches each benchmark's counts to its row.
function parseHardware(block: any, rows: BenchmarkRow[]): RunHardware | undefined {
    if (typeof block !== 'object' || block === null || !Array.isArray(block.counters)) return undefined;
    const counters: HardwareCounter[] = block.counters.filter(isCounter);
    if (counters.length === 0) return undefined;
    const unavailable = RUN_REASONS.find(reason => reason === block.unavailable);
    if (unavailable) return {counters, unavailable};
    if (typeof block.benchmarks !== 'object' || block.benchmarks === null) return undefined;
    // Own entries only: a benchmark may be called "constructor", and one called "__proto__" is an own key after JSON.parse.
    const byName = new Map(Object.entries(block.benchmarks as Record<string, any>));
    for (const row of rows) {
        const entry = byName.get(row.name);
        if (typeof entry !== 'object' || entry === null) continue;
        const reason = BENCHMARK_REASONS.find(r => r === entry.unavailable);
        if (reason) {
            row.hardware = {kind: 'unavailable', reason};
            continue;
        }
        const cpuNs = asNumber(entry.cpuNs);
        const activeFraction = asNumber(entry.activeFraction);
        if (cpuNs === undefined || cpuNs <= 0 || activeFraction === undefined) continue;
        const counts = new Map<string, number>();
        for (const counter of counters) {
            const count = typeof entry.counts === 'object' ? asNumber(entry.counts?.[counter.id]) : undefined;
            if (count !== undefined) counts.set(counter.id, count);
        }
        row.hardware = {kind: 'counts', cpuNs, activeFraction, approximate: entry.approximate === true, counts};
    }
    return {counters};
}

export const HARDWARE_GROUP_TITLE =
    "Estimated from the CPU's hardware counters, read by perf while each benchmark's timing loop ran: events " +
    'counted, divided by the CPU time they were counted over, times the CPU time of one iteration. Set-up outside ' +
    'the timing loop is left out.';

const BENCHMARK_REASON_TEXT: Record<BenchmarkUnavailable, string> = {
    'too-short': 'The timed runs were too short to count. A longer --benchmark_min_time would fit.',
    'timing-unclear': 'This benchmark pauses and resumes timing too often to tell its timed code from the rest.',
};

const RUN_REASON_TEXT: Record<RunUnavailable, string> = {
    'not-counted': "No hardware counters for this run: the CPU's counters were not available.",
    unmatched: "Hardware counters could not be matched to this run's benchmarks.",
    interleaved: "Hardware counters can't be split between benchmarks when random interleaving is on.",
    failed: 'Hardware counters could not be read for this run.',
};

/** The line shown above the table when the whole run has no counts. */
export function hardwareNote(hardware: RunHardware | undefined): string | undefined {
    return hardware?.unavailable ? RUN_REASON_TEXT[hardware.unavailable] : undefined;
}

export type HardwareCell = {text: string; title: string; unavailable: boolean};

// The two counters the code knows by name. The others are compared with the instructions in the tooltip, and a run that
// counted both gets a column of instructions per cycle.
const INSTRUCTIONS_ID = 'instructions';
const CYCLES_ID = 'cycles';

function approximateSentence(hardware: {activeFraction: number}): string {
    const percent = Math.round(hardware.activeFraction * 100);
    return `The counters were active for only ${percent}% of that time, so this is approximate.`;
}

/** What a benchmark's row shows under one counter's column: per iteration, with the working in the tooltip. */
export function hardwareCell(row: BenchmarkRow, counter: HardwareCounter): HardwareCell | undefined {
    const hardware = row.hardware;
    if (!hardware) return undefined;
    if (hardware.kind === 'unavailable') {
        return {text: 'n/a', title: BENCHMARK_REASON_TEXT[hardware.reason], unavailable: true};
    }
    const count = hardware.counts.get(counter.id);
    if (count === undefined) return undefined;
    const perIteration = (count / hardware.cpuNs) * row.cpuTime;
    const instructions = hardware.counts.get(INSTRUCTIONS_ID);
    const sentences: string[] = [];
    if (counter.id !== INSTRUCTIONS_ID && instructions) {
        sentences.push(`${formatNumber((count / instructions) * 1000)} per 1,000 instructions.`);
    }
    sentences.push(`Counted ${formatNumber(count)} over ${formatNs(hardware.cpuNs)} of timed runs.`);
    if (hardware.approximate) sentences.push(approximateSentence(hardware));
    return {
        text: `${hardware.approximate ? '~' : ''}${formatNumber(perIteration)}`,
        title: sentences.join(' '),
        unavailable: false,
    };
}

export const IPC_TITLE = 'IPC';
export const IPC_HINT =
    'Instructions executed per CPU cycle across the timed runs: a ratio, not a count per iteration.';

/** Whether the instructions-per-cycle column goes after this counter's: after the cycles, in a run that counted both. */
export function ipcFollows(counter: HardwareCounter, counters: HardwareCounter[]): boolean {
    return counter.id === CYCLES_ID && counters.some(other => other.id === INSTRUCTIONS_ID);
}

// Three significant figures and at most four decimals: 1.5, 0.686, 0.0084. Rounded once: rounding to three figures and
// then to four decimals would turn 0.007149 into 0.00715 and that into 0.0072.
function formatIpc(value: number): string {
    if (value > 0 && value < 0.00005) return '<0.0001';
    return String(Number(value < 0.01 ? value.toFixed(4) : value.toPrecision(3)));
}

/** What a benchmark's row shows as its instructions per cycle, with the working in the tooltip. */
export function ipcCell(row: BenchmarkRow): HardwareCell | undefined {
    const hardware = row.hardware;
    if (!hardware) return undefined;
    if (hardware.kind === 'unavailable') {
        return {text: 'n/a', title: BENCHMARK_REASON_TEXT[hardware.reason], unavailable: true};
    }
    const instructions = hardware.counts.get(INSTRUCTIONS_ID);
    const cycles = hardware.counts.get(CYCLES_ID);
    if (instructions === undefined || !cycles) return undefined;
    const sentences = [
        `Counted ${formatNumber(instructions)} instructions and ${formatNumber(cycles)} cycles over ` +
            `${formatNs(hardware.cpuNs)} of timed runs.`,
    ];
    if (hardware.approximate) sentences.push(approximateSentence(hardware));
    return {
        text: `${hardware.approximate ? '~' : ''}${formatIpc(instructions / cycles)}`,
        title: sentences.join(' '),
        unavailable: false,
    };
}

// A line chart plots the rows that take an argument. It is only worth drawing if some family has at least two.
// Benchmarks without an argument aren't plotted (the table and the bar chart still show them), so at least half the
// rows must take one, or the chart would hide most of the results.
export function suitsLineChart(rows: BenchmarkRow[]): boolean {
    const withArg = rows.filter(row => row.arg !== undefined);
    if (withArg.length * 2 < rows.length) return false;
    const counts = new Map<string, number>();
    for (const row of withArg) counts.set(row.family, (counts.get(row.family) ?? 0) + 1);
    return [...counts.values()].some(c => c > 1);
}

// Quick Bench's line chart had a linear x axis, which spreads out arguments that are not powers of each other (random
// or hand-picked ones) and has room for 0. A log axis only pays off for a geometric sweep like ->Range(8, 8<<10),
// where it spaces the points evenly and a linear axis would squash all but the last into the left edge.
// Each argument is at least about 1.8 times the one before, for most of them.
const MIN_LOG_STEP = 0.6;

export function useLogArgAxis(args: number[]): boolean {
    const sorted = [...new Set(args)].sort((a, b) => a - b);
    if (sorted.length < 3 || sorted[0] <= 0 || sorted[sorted.length - 1] / sorted[0] < 16) return false;
    // Every step but the last must be close to the typical one: ->Range(8, 4200) ends on an odd value, which is no reason
    // to give up the log axis, but a scatter of arguments is not a sweep.
    const gaps = sorted.slice(1).map((value, i) => Math.log(value / sorted[i]));
    const typical = [...gaps].sort((a, b) => a - b)[Math.floor(gaps.length / 2)];
    return typical >= MIN_LOG_STEP && gaps.slice(0, -1).every(gap => gap >= typical / 2 && gap <= typical * 2);
}

export function timeOf(row: BenchmarkRow, metric: TimeMetric): number {
    return metric === 'real' ? row.realTime : row.cpuTime;
}

export function stddevOf(row: BenchmarkRow, metric: TimeMetric): number | undefined {
    return metric === 'real' ? row.realStddev : row.cpuStddev;
}

// A Noop given arguments (->Arg(512)) is reported as Noop/512 and so on, so the whole family counts.
export function isNoop(row: BenchmarkRow): boolean {
    return row.family === 'Noop' || row.family.startsWith('Noop/');
}

// An empty loop doesn't depend on its argument, so with several Noops the one with the smallest argument stands for all.
export function findNoop(rows: BenchmarkRow[]): BenchmarkRow | undefined {
    let best: BenchmarkRow | undefined;
    for (const row of rows) {
        if (isNoop(row) && (!best || (row.arg ?? -1) < (best.arg ?? -1))) best = row;
    }
    return best;
}

// The divisor for each normalisation, or undefined when the chosen mode can't apply (e.g. no Noop benchmark). An
// unusable mode falls back to absolute times rather than showing nothing.
export function divisorFor(
    rows: BenchmarkRow[],
    mode: Normalisation,
    baseline: string | undefined,
    metric: TimeMetric = 'cpu',
): {mode: Normalisation; divisor: number; against?: string} {
    if (mode === 'noop') {
        const noop = findNoop(rows);
        if (noop && timeOf(noop, metric) > 0) return {mode, divisor: timeOf(noop, metric), against: noop.name};
    } else if (mode === 'baseline') {
        const base = rows.find(r => r.name === baseline) ?? rows.find(r => !isNoop(r));
        if (base && timeOf(base, metric) > 0) return {mode, divisor: timeOf(base, metric), against: base.name};
    }
    return {mode: 'absolute', divisor: 1};
}

export function pickTimeUnit(maxNs: number): {unit: string; scale: number} {
    if (maxNs >= 1e9) return {unit: 's', scale: 1e9};
    if (maxNs >= 1e6) return {unit: 'ms', scale: 1e6};
    if (maxNs >= 1e3) return {unit: 'µs', scale: 1e3};
    return {unit: 'ns', scale: 1};
}

// Three significant figures, with SI prefixes for big numbers (counters like items_per_second run to 1e10).
export function formatNumber(value: number): string {
    if (!Number.isFinite(value)) return String(value);
    const abs = Math.abs(value);
    if (abs !== 0 && abs < 0.001) return value < 0 ? '>-0.001' : '<0.001';
    // Plain digits up to 9999, so a ratio like 1234 isn't shown as 1.23k.
    for (const [threshold, divisor, suffix] of [
        [1e12, 1e12, 'T'],
        [1e9, 1e9, 'G'],
        [1e6, 1e6, 'M'],
        [1e4, 1e3, 'k'],
    ] as const) {
        if (abs >= threshold) return `${Number((value / divisor).toPrecision(3))}${suffix}`;
    }
    if (abs >= 1000) return String(Math.round(value));
    return String(Number(value.toPrecision(3)));
}

export function formatNs(ns: number): string {
    const {unit, scale} = pickTimeUnit(ns);
    return `${formatNumber(ns / scale)} ${unit}`;
}

// Faster reads as the bigger number, but "1.4x faster" alone is read as both 1.4 and 2.4 times the speed (#9900).
// Showing the other benchmark's time beside it settles which. Three significant figures tell 1.38x from 1.44x.
export function describeRatio(value: number, other: number, otherName: string): string {
    if (!(value > 0) || !(other > 0)) return '';
    const ratio = Math.max(value, other) / Math.min(value, other);
    // toPrecision would switch to exponents (1.00e+3) for big ratios, which Noop comparisons easily reach.
    const shown = ratio.toLocaleString('en-US', {
        minimumSignificantDigits: 3,
        maximumSignificantDigits: 3,
        useGrouping: false,
    });
    const otherTime = formatNs(other);
    if (shown === '1.00') return `same time as ${otherName} (${otherTime})`;
    return `${shown}x ${value < other ? 'faster' : 'slower'} than ${otherName} (${otherTime})`;
}

// Google Benchmark can't measure much below a few CPU cycles; a benchmark that close to Noop has probably been
// optimised away.
export function looksOptimisedAway(row: BenchmarkRow, noop: BenchmarkRow | undefined): boolean {
    return !!noop && !isNoop(row) && row.cpuTime < noop.cpuTime * 1.5;
}

// A Release request quietly falls back to a Debug package when a compiler has no Release one. Google Benchmark's timing
// loop is inline in its header, so most results barely change, but calls into the library (PauseTiming and the like)
// are slower.
export function linkedDebugLibrary(context: BenchmarkContext): boolean {
    return context.libraryBuildType?.toLowerCase() === 'debug';
}

// Shown above the results, or in place of them when there are none.
export function resultsNotice(result: CompilationResult, hadArtifact: boolean, rowCount: number): string | undefined {
    if (rowCount > 0) {
        // A crash, or being killed for too much output, can also leave only the first benchmarks' results.
        if (!result.timedOut) {
            return result.code === 0
                ? undefined
                : 'The program failed part way through, so these results may be incomplete.';
        }
        return (
            `The program ran out of time, so only ${rowCount} of the benchmarks finished. ` +
            "Google Benchmark shows a benchmark's results only once all of its repetitions have run. " +
            'Fewer benchmarks, fewer repetitions or a shorter minimum time would fit.'
        );
    }
    if (result.timedOut) {
        return (
            'The program ran out of time before any benchmark finished. ' +
            "Google Benchmark shows a benchmark's results only once all of its repetitions have run. " +
            'Fewer benchmarks, fewer repetitions or a shorter minimum time would fit.'
        );
    }
    // A program that crashed already explains itself in the output below.
    if (result.code !== 0) return undefined;
    if (hadArtifact) return 'Google Benchmark wrote results, but none of them could be read.';
    return 'No benchmark results: is this a Google Benchmark program (BENCHMARK(...) and BENCHMARK_MAIN())?';
}

/**
 * The event a pane asks perf to sample on: the user's choice while the site still offers that event. Otherwise none,
 * which leaves the event to the host that runs the benchmark. The first event the site offers is that host's own, so
 * choosing it asks for nothing either, and the request is the same one a pane with no picker sends.
 */
export function offeredPerfEvent(choice: unknown, offered: string[]): string | undefined {
    return typeof choice === 'string' && offered.indexOf(choice) > 0 ? choice : undefined;
}

// On a virtual machine, sampling on a timer slows a benchmark less than sampling on a hardware counter.
const PERF_EVENT_HINTS = new Map([
    ['cpu-clock', 'lower overhead'],
    ['task-clock', 'lower overhead'],
]);

/** How the picker names an event: `perf: cycles (default)`, `perf: cpu-clock (lower overhead)`. */
export function perfEventLabel(event: string, isDefault: boolean): string {
    const hint = isDefault ? 'default' : PERF_EVENT_HINTS.get(event);
    return hint ? `perf: ${event} (${hint})` : `perf: ${event}`;
}

// The last -O flag is the one that counts; -O0 and -Og are the usual ways to ask for an unoptimised build.
export function looksOptimised(options: string): boolean {
    const last = options
        .split(/\s+/)
        .filter(arg => /^[-/]O/.test(arg))
        .at(-1);
    return last !== undefined && /^(?:-O(?:[1-4sz]|fast)?|\/O[12xt])$/.test(last);
}
