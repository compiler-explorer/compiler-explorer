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
            return rows.length > 0 ? [{name: entry.name, samples: entry.samples, functions: rows}] : [];
        },
    );
    return {
        event: block.event,
        samples: block.samples,
        functions,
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
