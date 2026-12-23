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

import type {
    BenchmarkFunctions,
    LineSamples,
    PerfFunctionRow,
    PerfFunctionsBlock,
} from '../types/execution/perf-functions.interfaces.js';
import {formatNs} from './benchmark-results.js';

function isRow(row: any): row is PerfFunctionRow {
    return (
        typeof row === 'object' &&
        row !== null &&
        typeof row.dso === 'string' &&
        typeof row.name === 'string' &&
        Number.isInteger(row.samples) &&
        row.samples > 0 &&
        typeof row.own === 'boolean'
    );
}

function linesOf(lines: any): {lines?: LineSamples[]} {
    if (!Array.isArray(lines)) return {};
    const valid = lines.filter(
        entry =>
            typeof entry === 'object' &&
            entry !== null &&
            Number.isInteger(entry.line) &&
            entry.line > 0 &&
            Number.isInteger(entry.samples) &&
            entry.samples > 0,
    );
    return valid.length > 0 ? {lines: valid} : {};
}

/** The server's table of where a run's samples were taken (see PerfFunctionsBlock), or nothing if it isn't one. */
export function parsePerfFunctions(text: string): PerfFunctionsBlock | undefined {
    let block: any;
    try {
        block = JSON.parse(text);
    } catch {
        return undefined;
    }
    if (typeof block !== 'object' || block === null || typeof block.event !== 'string') return undefined;
    if (!Number.isInteger(block.samples) || block.samples <= 0 || !Array.isArray(block.functions)) return undefined;
    const functions: PerfFunctionRow[] = block.functions.filter(isRow);
    if (functions.length === 0) return undefined;
    const benchmarks: BenchmarkFunctions[] = (Array.isArray(block.benchmarks) ? block.benchmarks : []).flatMap(
        (entry: any): BenchmarkFunctions[] => {
            if (typeof entry !== 'object' || entry === null || typeof entry.name !== 'string') return [];
            if (!Number.isInteger(entry.samples) || entry.samples <= 0 || !Array.isArray(entry.functions)) return [];
            const rows: PerfFunctionRow[] = entry.functions.filter(isRow);
            if (rows.length === 0) return [];
            return [{name: entry.name, samples: entry.samples, functions: rows, ...linesOf(entry.lines)}];
        },
    );
    return {
        event: block.event,
        samples: block.samples,
        functions,
        ...linesOf(block.lines),
        ...(benchmarks.length > 0 && {benchmarks}),
    };
}

export const UNNAMED_LABEL = '(code with no symbol names)';
export const UNNAMED_TITLE =
    'perf has no function names for this code, so all of it is counted together. Libraries often come without ' +
    'their symbol tables.';
export const OWN_LABEL = 'this program';
export const REST_LABEL = '(everything else)';
export const REST_TITLE = 'Functions with too few samples to list.';

export const SHARE_TITLE_RUN =
    'Share of every sample perf took over the whole run: all of its benchmarks, their calibration runs and ' +
    'their set-up.';
export const SHARE_TITLE_BENCHMARK =
    "Share of the samples perf took inside this benchmark's timing loops, which leaves out its set-up.";
export const TIME_TITLE =
    "An estimate of the time per iteration spent in the function: its share of the samples times the benchmark's " +
    'CPU time per iteration.';

// One benchmark's samples instead of the whole run's, with its CPU time per iteration (in ns) if the results have it.
export type FunctionTableScope = {name: string; cpuNs?: number};

export type FunctionTableRow = {
    share: string;
    // Per iteration, for one benchmark whose CPU time is known.
    time?: string;
    samples: string;
    // The program itself, or the library the code is in.
    where: string;
    label: string;
    // The whole name, since the label can be cut short, or what a row that isn't one function stands for.
    title: string;
    // The index of this function in the annotation, if the annotation has its disassembly.
    annotated?: number;
};

function shareOf(samples: number, total: number): string {
    return `${((100 * samples) / total).toFixed(1)}%`;
}

// The annotation covers only the hotter of the program's own functions. A name is usually one function's; where
// several share it (static functions in different files), the whole run's sample count tells which one a row is.
function annotatedIndex(
    row: PerfFunctionRow,
    annotated: {name: string; samples?: number}[],
    wholeRun: boolean,
): number | undefined {
    if (!row.own || !row.name) return undefined;
    const all = annotated.flatMap((fn, index) => (fn.name === row.name ? [{index, samples: fn.samples}] : []));
    const sampled = all.filter(fn => fn.samples !== 0);
    const named = sampled.length > 0 ? sampled : all;
    if (named.length === 1) return named[0].index;
    return wholeRun ? named.find(fn => fn.samples === row.samples)?.index : undefined;
}

export function functionTableRows(
    block: PerfFunctionsBlock,
    annotated: {name: string; samples?: number}[],
    scope?: FunctionTableScope,
): FunctionTableRow[] {
    const benchmark = scope && block.benchmarks?.find(entry => entry.name === scope.name);
    const {samples, functions} = benchmark ?? block;
    const cpuNs = benchmark ? scope?.cpuNs : undefined;
    const timeOf = (count: number) => (cpuNs === undefined ? {} : {time: formatNs((count / samples) * cpuNs)});
    const rows = functions.map((row): FunctionTableRow => {
        const index = annotatedIndex(row, annotated, !benchmark);
        return {
            share: shareOf(row.samples, samples),
            ...timeOf(row.samples),
            samples: row.samples.toLocaleString('en-US'),
            where: row.own ? OWN_LABEL : row.dso,
            label: row.name || UNNAMED_LABEL,
            title: row.name || UNNAMED_TITLE,
            ...(index !== undefined && {annotated: index}),
        };
    });
    const rest = samples - functions.reduce((sum, row) => sum + row.samples, 0);
    if (rest > 0) {
        rows.push({
            share: shareOf(rest, samples),
            ...timeOf(rest),
            samples: rest.toLocaleString('en-US'),
            where: '',
            label: REST_LABEL,
            title: REST_TITLE,
        });
    }
    return rows;
}

export type SourceLineCost = {
    line: number;
    // Of the samples of the run or the benchmark.
    percent: number;
    // Time per iteration for a benchmark whose CPU time is known, the share otherwise.
    amount: string;
    // How much of that is not in calls, if there are any.
    detail: string;
    title: string;
};

export type SourceLineCosts = {
    lines: SourceLineCost[];
    // How much of the whole is on these lines.
    summary: string;
};

// A line with less than this share of the samples has too few to say anything about.
const MIN_LINE_PERCENT = 0.5;

/** What each line of the source cost, in the whole run or in one benchmark. Nothing if the server couldn't tell. */
export function sourceLineCosts(block: PerfFunctionsBlock, scope?: FunctionTableScope): SourceLineCosts | undefined {
    const benchmark = scope && block.benchmarks?.find(entry => entry.name === scope.name);
    if (!block.lines) return undefined;
    // A benchmark can have none of its samples on the source's lines, when the rest of the run has some.
    const {samples, lines = []} = benchmark ?? block;
    const cpuNs = benchmark ? scope?.cpuNs : undefined;
    const amount = (count: number) =>
        cpuNs === undefined ? shareOf(count, samples) : formatNs((count / samples) * cpuNs);
    const of = benchmark ? benchmark.name : 'the whole run';
    const onLines = lines.reduce((sum, entry) => sum + entry.samples, 0);
    return {
        lines: lines.flatMap(({line, samples: count}) => {
            const percent = (100 * count) / samples;
            if (percent < MIN_LINE_PERCENT) return [];
            const time = cpuNs === undefined ? '' : `, about ${amount(count)} per iteration`;
            const title = `${shareOf(count, samples)} of the samples of ${of}${time}. Functions called from here are not included.`;
            return [{line, percent, amount: amount(count), detail: '', title}];
        }),
        summary:
            `The lines of the source account for ${shareOf(onLines, samples)} of ${of}.` +
            (onLines < samples * 0.995 ? ' The rest was in functions that were called rather than inlined.' : ''),
    };
}

export const COMPARE_NONE_LABEL = 'Compare with...';
export const COMPARE_TITLE =
    'Put the time per iteration of each function in this benchmark beside its time in another one, biggest ' +
    'difference first. It says where the difference between two benchmarks that do the same work comes from.';
export const CHANGE_TITLE =
    "This benchmark's time per iteration in the function less the other benchmark's. The rows add up to the " +
    "difference between the two benchmarks' CPU times.";
export const UNLISTED_TIME = '–';
export const UNLISTED_TITLE =
    'Not among the functions listed for this benchmark: it had too few of its samples, or none. It counts as no ' +
    'time here, and whatever it had is in the last row.';
export const TOTAL_LABEL = '(total)';
export const TOTAL_TITLE = "Each benchmark's CPU time per iteration.";

export type FunctionCompareRow = {
    // Set on the row of the two benchmarks' totals.
    total?: true;
    // Per iteration, in the benchmark shown and in the one it is compared with; UNLISTED_TIME where not listed.
    time: string;
    otherTime: string;
    // The first less the second, signed.
    change: string;
    where: string;
    label: string;
    title: string;
    annotated?: number;
};

// Sums of shares of a time leave rounding errors far below anything shown.
function settled(ns: number, ofNs: number): number {
    return Math.abs(ns) < ofNs * 1e-9 ? 0 : ns;
}

// GCC marks the specialised copies it makes of a function, as in `sort() [clone .isra.0]`.
function withoutClone(name: string): string {
    return name.replace(/(?: \[clone [^\]]*\])+$/, '');
}

function signedNs(ns: number): string {
    if (ns === 0) return formatNs(0);
    return `${ns > 0 ? '+' : '\u2212'}${formatNs(Math.abs(ns))}`;
}

/**
 * The rows of the table that compares two benchmarks, of one run or of two: each function either lists, with the time
 * per iteration in each and the difference, biggest difference first. Before them the totals, and after them what
 * neither lists by name.
 * Nothing if the blocks don't tell the samples apart for both, or either has no CPU time.
 */
export function functionCompareRows(
    block: PerfFunctionsBlock,
    annotated: {name: string; samples?: number}[],
    scope: FunctionTableScope,
    other: FunctionTableScope,
    // The other benchmark's run, if it isn't this one.
    otherBlock: PerfFunctionsBlock = block,
): FunctionCompareRow[] | undefined {
    const shown = block.benchmarks?.find(entry => entry.name === scope.name);
    const base = otherBlock.benchmarks?.find(entry => entry.name === other.name);
    if (!shown || !base || shown === base || scope.cpuNs === undefined || other.cpuNs === undefined) return undefined;
    const shownNs = scope.cpuNs;
    const baseNs = other.cpuNs;

    // With the other run's name for the function, where it isn't the same.
    type Pair = {row: PerfFunctionRow; ns?: number; otherNs?: number; otherName?: string};
    const pairs = new Map<string, Pair>();
    // The program's own code is matched whatever each run called the binary.
    const keyOf = (row: PerfFunctionRow) => `${row.own ? '' : row.dso}\0${row.name}`;
    for (const row of shown.functions) pairs.set(keyOf(row), {row, ns: (row.samples / shown.samples) * shownNs});
    for (const row of base.functions) {
        const otherNs = (row.samples / base.samples) * baseNs;
        const pair = pairs.get(keyOf(row));
        if (pair) pair.otherNs = otherNs;
        else pairs.set(keyOf(row), {row, otherNs});
    }
    // Two compilers can give one function different clone suffixes, so what is left on each side is matched without them,
    // unless that would be a guess between several.
    if (otherBlock !== block) {
        const unmatched = new Map<string, {mine: string[]; theirs: string[]}>();
        for (const [key, {ns, otherNs}] of pairs) {
            if (ns !== undefined && otherNs !== undefined) continue;
            const names = unmatched.get(withoutClone(key)) ?? {mine: [], theirs: []};
            (ns === undefined ? names.theirs : names.mine).push(key);
            unmatched.set(withoutClone(key), names);
        }
        for (const {mine, theirs} of unmatched.values()) {
            if (mine.length !== 1 || theirs.length !== 1) continue;
            const other = pairs.get(theirs[0])!;
            Object.assign(pairs.get(mine[0])!, {otherNs: other.otherNs, otherName: other.row.name});
            pairs.delete(theirs[0]);
        }
    }
    const differenceOf = (pair: Pair) => (pair.ns ?? 0) - (pair.otherNs ?? 0);
    const timeOf = (ns: number | undefined) => (ns === undefined ? UNLISTED_TIME : formatNs(ns));
    const rows = [...pairs.values()]
        .sort((a, b) => Math.abs(differenceOf(b)) - Math.abs(differenceOf(a)))
        .map(({row, ns, otherNs, otherName}): FunctionCompareRow => {
            const index = annotatedIndex(row, annotated, false);
            return {
                time: timeOf(ns),
                otherTime: timeOf(otherNs),
                change: signedNs(settled((ns ?? 0) - (otherNs ?? 0), shownNs + baseNs)),
                where: row.own ? OWN_LABEL : row.dso,
                label: row.name || UNNAMED_LABEL,
                title: otherName ? `${row.name}\nIn the other run: ${otherName}` : row.name || UNNAMED_TITLE,
                ...(index !== undefined && {annotated: index}),
            };
        });
    // What is left of each benchmark's time once its listed functions are taken out.
    const listed = [...pairs.values()];
    const restNs = settled(shownNs - listed.reduce((sum, pair) => sum + (pair.ns ?? 0), 0), shownNs);
    const otherRestNs = settled(baseNs - listed.reduce((sum, pair) => sum + (pair.otherNs ?? 0), 0), baseNs);
    if (restNs > 0 || otherRestNs > 0) {
        rows.push({
            time: formatNs(Math.max(0, restNs)),
            otherTime: formatNs(Math.max(0, otherRestNs)),
            change: signedNs(restNs - otherRestNs),
            where: '',
            label: REST_LABEL,
            title: REST_TITLE,
        });
    }
    // First, though it is no function: it is the figure the other rows account for, and the table scrolls.
    const total: FunctionCompareRow = {
        time: formatNs(shownNs),
        otherTime: formatNs(baseNs),
        change: signedNs(shownNs - baseNs),
        where: '',
        total: true,
        label: TOTAL_LABEL,
        title: TOTAL_TITLE,
    };
    return [total, ...rows];
}
