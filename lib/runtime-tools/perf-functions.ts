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
    BenchmarkFunctions,
    PerfFunctionRow,
    PerfFunctionsBlock,
} from '../../types/execution/perf-functions.interfaces.js';
import {ArtifactType} from '../../types/tool.interfaces.js';
import * as exec from '../exec.js';
import {logger} from '../logger.js';
import {PerfDataFilename, PerfSettings} from './perf.js';
import {parseTimeNs, TimedSpan, TimedSpans} from './perf-counters.js';
import {lineSamples, sourceLinesOf} from './perf-lines.js';

const MAX_REPORT_OUTPUT = 2 * 1024 * 1024;
// A line for each sample, with the function's whole name on it. More than this and the run goes without the split.
const MAX_SCRIPT_OUTPUT = 64 * 1024 * 1024;

// Rows with less than this share of the samples are left out, and so are all but the biggest rows.
export const MIN_FUNCTION_SHARE = 0.005;
export const MAX_FUNCTION_ROWS = 50;
// Each benchmark has a table of its own, so they are shorter, and one with too few samples to say much has none.
export const MAX_BENCHMARK_ROWS = 25;
export const MIN_BENCHMARK_SAMPLES = 50;

// perf pads its columns even when asked to separate them, and a C++ name can hold any other separator.
const SEPARATOR = '\t';

// `# Samples: 10K of event 'cycles:u'`
const EVENT = /^# Samples:.* of event '(.+)'/m;
// The privilege level perf prints before a symbol, e.g. `[.]` for user space.
const LEVEL = /^\[.\]\s+/;

type ReportRow = {samples: number; dso: string; symbol: string};

function reportRows(text: string, columns: number): ReportRow[] | undefined {
    const rows: ReportRow[] = [];
    for (const line of text.split(/\r?\n/)) {
        if (line.startsWith('#') || line.trim() === '') continue;
        const fields = line.split(SEPARATOR);
        const samples = Number(fields[0]);
        if (fields.length !== columns || !Number.isInteger(samples) || samples < 0) return undefined;
        rows.push({samples, dso: fields[1].trim(), symbol: (fields[2] ?? '').trim().replace(LEVEL, '')});
    }
    return rows;
}

// The rows worth sending, of all of them with the biggest first. A run spread thin over many functions still has one.
function listedRows(rows: PerfFunctionRow[], samples: number, limit: number): PerfFunctionRow[] {
    return rows.filter((row, i) => i === 0 || row.samples >= samples * MIN_FUNCTION_SHARE).slice(0, limit);
}

/**
 * Where the samples were taken, from two of perf's reports: the samples in each object, and the samples in each
 * function perf can name. What is left of an object is code with no name, which gets one row for the whole object:
 * a library without its symbol table (as distributions ship libc) would otherwise have a row for each address.
 * Returns undefined for a recording with no samples, or for output that isn't perf's.
 */
export function parsePerfReports(byObject: string, byFunction: string, ownDso: string): PerfFunctionsBlock | undefined {
    const objects = reportRows(byObject, 2);
    const named = reportRows(byFunction, 3);
    const event = EVENT.exec(byObject)?.[1];
    if (!objects || !named || !event) return undefined;
    const samples = objects.reduce((sum, row) => sum + row.samples, 0);
    if (samples === 0) return undefined;

    const unnamed = new Map(objects.map(row => [row.dso, row.samples]));
    const functions: PerfFunctionRow[] = [];
    for (const row of named) {
        const left = unnamed.get(row.dso);
        // The two reports are of one recording, so a function can't have samples its object doesn't.
        if (left === undefined || left < row.samples) return undefined;
        unnamed.set(row.dso, left - row.samples);
        functions.push({dso: row.dso, name: row.symbol, samples: row.samples, own: row.dso === ownDso});
    }
    for (const [dso, left] of unnamed) {
        if (left > 0) functions.push({dso, name: '', samples: left, own: dso === ownDso});
    }
    functions.sort((a, b) => b.samples - a.samples || a.dso.localeCompare(b.dso) || a.name.localeCompare(b.name));
    return {
        event,
        samples,
        functions: listedRows(functions, samples, MAX_FUNCTION_ROWS),
    };
}

// With the sample's offset in the object's file, if perf knows it.
export type FunctionSample = {tid: string; timeNs: number; dso: string; name: string; offset?: number};

// `  12345 4018452.613080724:      7360a6997de5 mix(double) (/tmp/home/bench+0x5de5)`: the thread, the time, the
// address, the function ([unknown] if it has no name) and, in the last brackets, the object and the offset in it.
// A path can have brackets itself: that of a file which is gone, as a JIT compiler's can be, has ` (deleted)` after it.
const SAMPLE = /^\s*(\d+)\s+(\d+\.\d+):\s+[0-9a-f]+\s+(.*) \((\/.*?|[^()]*?)(?:\+0x([0-9a-f]+))?\)$/;

/**
 * Reads the output of `perf script --ns -F tid,time,ip,sym,dso,dsoff`. The object is named as the report names it: by its
 * file name. Returns undefined if a line is not in that form.
 */
export function parseFunctionSamples(text: string): FunctionSample[] | undefined {
    const samples: FunctionSample[] = [];
    for (const line of text.split(/\r?\n/)) {
        if (line.trim() === '') continue;
        // The end is looked at first, since the pattern is slow on a very long line that has another.
        const match = line.endsWith(')') ? SAMPLE.exec(line) : null;
        if (!match) return undefined;
        const [, tid, time, symbol, object, offset] = match;
        samples.push({
            tid,
            timeNs: parseTimeNs(time),
            dso: object.startsWith('/') ? path.basename(object) : object,
            name: symbol === '[unknown]' ? '' : symbol,
            ...(offset !== undefined && {offset: Number.parseInt(offset, 16)}),
        });
    }
    return samples;
}

function countLine<K>(lines: Map<K, Map<number, number>>, key: K, line: number | undefined): void {
    if (line === undefined) return;
    let counts = lines.get(key);
    if (!counts) {
        counts = new Map();
        lines.set(key, counts);
    }
    counts.set(line, (counts.get(line) ?? 0) + 1);
}

/**
 * The samples taken inside each benchmark's timing loops, by function. A sample belongs to a benchmark if its thread
 * was in one of the benchmark's timed spans when it was taken, so set-up, calibration's own set-up and anything
 * between benchmarks belong to none. Benchmarks are in the order their spans were given, which is the order they ran.
 */
export function splitByBenchmark(
    samples: FunctionSample[],
    spans: TimedSpans,
    ownDso: string,
    lineOf: (sample: FunctionSample) => number | undefined = () => undefined,
): BenchmarkFunctions[] {
    type Owned = TimedSpan & {benchmark: string};
    const byThread = new Map<number, Owned[]>();
    for (const [benchmark, list] of spans.benchmarks) {
        for (const span of list) {
            const owned = {...span, benchmark};
            const thread = byThread.get(span.thread);
            if (thread) thread.push(owned);
            else byThread.set(span.thread, [owned]);
        }
    }
    for (const thread of byThread.values()) thread.sort((a, b) => a.startNs - b.startNs);

    const counts = new Map<string, Map<string, PerfFunctionRow>>();
    const lines = new Map<string, Map<number, number>>();
    for (const sample of samples) {
        const index = spans.threads.get(sample.tid);
        const thread = index === undefined ? undefined : byThread.get(index);
        if (!thread) continue;
        // The last span that started before the sample was taken.
        let low = 0;
        let high = thread.length;
        while (low < high) {
            const middle = (low + high) >> 1;
            if (thread[middle].startNs < sample.timeNs) low = middle + 1;
            else high = middle;
        }
        const span = thread[low - 1];
        if (!span || sample.timeNs > span.endNs) continue;
        let rows = counts.get(span.benchmark);
        if (!rows) {
            rows = new Map();
            counts.set(span.benchmark, rows);
        }
        // No function's name holds a tab, so the two can't run together.
        const key = `${sample.dso}\t${sample.name}`;
        const row = rows.get(key);
        if (row) row.samples++;
        else rows.set(key, {dso: sample.dso, name: sample.name, samples: 1, own: sample.dso === ownDso});
        countLine(lines, span.benchmark, lineOf(sample));
    }

    const benchmarks: BenchmarkFunctions[] = [];
    for (const name of spans.benchmarks.keys()) {
        const rows = [...(counts.get(name)?.values() ?? [])];
        const total = rows.reduce((sum, row) => sum + row.samples, 0);
        if (total < MIN_BENCHMARK_SAMPLES) continue;
        rows.sort((a, b) => b.samples - a.samples || a.dso.localeCompare(b.dso) || a.name.localeCompare(b.name));
        benchmarks.push({
            name,
            samples: total,
            functions: listedRows(rows, total, MAX_BENCHMARK_ROWS),
            ...(lines.has(name) && {lines: lineSamples(lines.get(name)!)}),
        });
    }
    return benchmarks;
}

// Every sample, or nothing if perf's list of them could not be had. The table goes back without the split.
async function samplesFrom(
    script: Promise<Awaited<ReturnType<typeof exec.execute>>>,
    result: CompilationResult,
): Promise<FunctionSample[] | undefined> {
    let listed: Awaited<ReturnType<typeof exec.execute>>;
    try {
        listed = await script;
    } catch (e) {
        logger.error('Could not run perf script:', e);
        result.okToCache = false;
        return undefined;
    }
    // Too big to read is as big the next time, so that result is still worth caching.
    if (listed.truncated && !listed.timedOut) {
        logger.warn('perf script printed more than it may');
        return undefined;
    }
    if (listed.timedOut || listed.code !== 0) {
        logger.warn(`perf script failed with code ${listed.code}: ${listed.stderr.trim()}`);
        result.okToCache = false;
        return undefined;
    }
    const samples = parseFunctionSamples(listed.stdout);
    if (!samples) {
        logger.warn('Could not read the output of perf script');
        return undefined;
    }
    return samples;
}

/**
 * Adds where the run's samples were taken, by function, in the program's own binary and in the libraries it called:
 * the annotation shows only the program's own code, and a benchmark can spend most of its time outside it. Where the
 * hardware counters found when each benchmark's timing loops ran (`spans`), the samples are also told apart by
 * benchmark, and with perf's annotation, by line of the source.
 */
export async function addPerfFunctions(
    result: CompilationResult,
    executable: string,
    homeDir: string,
    perf: PerfSettings,
    timeoutMs: number,
    spans?: Promise<TimedSpans | undefined>,
    annotation?: Promise<string | undefined>,
): Promise<void> {
    const report = (sort: string, fields: string, ...more: string[]) =>
        exec.execute(
            perf.annotatePath,
            [
                'report',
                '-i',
                path.join(homeDir, PerfDataFilename),
                '--stdio',
                '--sort',
                sort,
                '-F',
                fields,
                '-t',
                SEPARATOR,
                ...more,
            ],
            {
                customCwd: homeDir,
                appHome: homeDir,
                timeoutMs,
                maxOutput: MAX_REPORT_OUTPUT,
                // As for the annotation: the program could have left a .perfconfig in its home directory.
                env: {PERF_CONFIG_NOGLOBAL: '1', PERF_CONFIG_NOSYSTEM: '1'},
            },
        );
    const options = {
        customCwd: homeDir,
        appHome: homeDir,
        timeoutMs,
        maxOutput: MAX_SCRIPT_OUTPUT,
        env: {PERF_CONFIG_NOGLOBAL: '1', PERF_CONFIG_NOSYSTEM: '1'},
    };
    const data = path.join(homeDir, PerfDataFilename);
    // Started along with the reports, though it is only of use if the counters turn out to have the spans.
    const script = spans
        ? exec.execute(perf.annotatePath, ['script', '-i', data, '--ns', '-F', 'tid,time,ip,sym,dso,dsoff'], options)
        : undefined;
    // Its failure is dealt with where it is awaited, which a failed report never gets to.
    script?.catch(() => {});
    let block: PerfFunctionsBlock | undefined;
    try {
        const [byObject, byFunction] = await Promise.all([
            report('dso', 'sample,dso'),
            report('dso,sym', 'sample,dso,sym', '--hide-unresolved'),
        ]);
        const failed = [byObject, byFunction].find(r => r.code !== 0 || r.truncated);
        if (failed) {
            logger.warn(`perf report failed with code ${failed.code}: ${failed.stderr.trim()}`);
            // A rerun might well report, so don't let the cache keep this result without the table. Too big to read is as
            // big the next time.
            if (!failed.truncated || failed.timedOut) result.okToCache = false;
            return;
        }
        block = parsePerfReports(byObject.stdout, byFunction.stdout, path.basename(executable));
    } catch (e) {
        // The benchmark's own results are still good, so they go back without the table.
        logger.error('Could not run perf report:', e);
        result.okToCache = false;
        return;
    }
    // No samples, e.g. because the program stopped before it got going.
    if (!block) return;
    const timed = await spans;
    if (script && timed && timed.benchmarks.size > 0) {
        const ownDso = path.basename(executable);
        const samples = (await samplesFrom(script, result)) ?? [];
        const offsets = samples.flatMap(({dso, offset}) => (dso === ownDso && offset !== undefined ? [offset] : []));
        const annotated = await annotation;
        const lines =
            annotated && offsets.length > 0
                ? await sourceLinesOf(offsets, annotated, executable, homeDir, perf, timeoutMs)
                : undefined;
        const lineOf = (sample: FunctionSample) =>
            sample.dso === ownDso && sample.offset !== undefined ? lines?.get(sample.offset) : undefined;
        const wholeRun = new Map<string, Map<number, number>>();
        for (const sample of samples) countLine(wholeRun, ownDso, lineOf(sample));
        if (wholeRun.size > 0) block.lines = lineSamples(wholeRun.get(ownDso)!);
        const benchmarks = splitByBenchmark(samples, timed, ownDso, lineOf);
        if (benchmarks.length > 0) block.benchmarks = benchmarks;
    }
    if (!result.artifacts) result.artifacts = [];
    result.artifacts.push({
        content: Buffer.from(JSON.stringify(block)).toString('base64'),
        type: ArtifactType.perffunctions,
        name: 'perf-functions.json',
        title: 'perf functions',
    });
}
