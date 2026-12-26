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

import type {PerfFunctionsBlock} from '../types/execution/perf-functions.interfaces.js';
import {filteredAlike, filterSees} from './benchmark-call-stacks.js';
import {unclearNote} from './benchmark-perf-functions.js';
import type {BenchmarkRow} from './benchmark-results.js';

// Which benchmark the one on show is compared with, function by function. It can be another of the same run, or one of
// the run in the pane that this pane is compared with.

/** A benchmark by name, of this pane's run or of the other pane's. */
export type BenchmarkRef = {run: 'this' | 'other'; name: string};

/**
 * What the reader has picked to compare with. Until they pick, it is 'same-name': the benchmark in the other pane that is
 * called the same as the one on show, whichever that is, or nothing if there is none.
 */
export type ComparePick = 'same-name' | 'nothing' | BenchmarkRef;

/** The value of the menu's entry for a benchmark. The entry for nothing has an empty one. */
export function menuValue({run, name}: BenchmarkRef): string {
    return `${run}:${name}`;
}

/** What picking an entry of the menu means, with the benchmark that is on show. */
export function pickFromMenu(value: string, shown: string | undefined): ComparePick {
    if (value === '') return 'nothing';
    const colon = value.indexOf(':');
    const picked: BenchmarkRef = {run: value.startsWith('this:') ? 'this' : 'other', name: value.slice(colon + 1)};
    // So that it goes on to follow the benchmark on show.
    return picked.run === 'other' && picked.name === shown ? 'same-name' : picked;
}

/** The pick once another benchmark is on show. Going over to the one it was compared with turns the comparison around. */
export function pickAfterScopeChange(
    pick: ComparePick,
    before: string | undefined,
    now: string | undefined,
): ComparePick {
    if (typeof pick === 'string' || pick.run !== 'this' || pick.name !== now || !before) return pick;
    return {run: 'this', name: before};
}

/** The time of a benchmark. Two with one name have their samples counted together, so no one time is that of them all. */
export function cpuNsOf(name: string, rows: BenchmarkRow[]): number | undefined {
    const named = rows.filter(row => row.name === name);
    return named.length === 1 && !named[0].sharedName ? named[0].cpuTime : undefined;
}

/** A run's functions, with the filter applied, and its results. */
export type ProfiledRun = {functions?: PerfFunctionsBlock; rows: BenchmarkRow[]};

export type CompareOption = BenchmarkRef & {title: string; cpuNs: number; functions: PerfFunctionsBlock};

export type CompareOptions = {
    thisRun: CompareOption[];
    otherRun: CompareOption[];
    // The titles of benchmarks that would be here if the filter could see enough of their call stacks.
    excludedByFilter: string[];
};

/** What a benchmark can be compared with: any other whose time is known and whose samples the filter treated alike. */
export function compareOptions(
    shown: string | undefined,
    thisRun: ProfiledRun,
    otherRun?: ProfiledRun & {label: string},
): CompareOptions {
    const shownBenchmark = thisRun.functions?.benchmarks?.find(entry => entry.name === shown);
    if (!shownBenchmark || cpuNsOf(shownBenchmark.name, thisRun.rows) === undefined)
        return {thisRun: [], otherRun: [], excludedByFilter: []};
    const excludedByFilter = new Set(filterSees(shownBenchmark) ? [] : [shownBenchmark.name]);
    const optionsOf = (run: BenchmarkRef['run'], {functions, rows}: ProfiledRun, label?: string) => {
        const options: CompareOption[] = [];
        for (const entry of functions?.benchmarks ?? []) {
            const {name} = entry;
            const cpuNs = cpuNsOf(name, rows);
            if (!functions || cpuNs === undefined || (run === 'this' && name === shown)) continue;
            const title = label ? `${name} in ${label}` : name;
            if (filteredAlike(shownBenchmark, entry)) {
                options.push({run, name, title, cpuNs, functions});
            } else if (entry.kept !== undefined && shownBenchmark.kept !== undefined) {
                excludedByFilter.add(title);
            }
        }
        return options;
    };
    return {
        thisRun: optionsOf('this', thisRun),
        otherRun: otherRun ? optionsOf('other', otherRun, otherRun.label) : [],
        excludedByFilter: [...excludedByFilter],
    };
}

/**
 * The option to show. A picked benchmark that isn't offered any more, as after another run, gives way to the one of the same
 * name in the other pane.
 */
export function pickedOption(
    {thisRun, otherRun}: CompareOptions,
    pick: ComparePick,
    shown: string | undefined,
): CompareOption | undefined {
    if (pick === 'nothing') return undefined;
    const sameName = otherRun.find(option => option.name === shown);
    if (pick === 'same-name') return sameName;
    return (pick.run === 'this' ? thisRun : otherRun).find(option => option.name === pick.name) ?? sameName;
}

/** What to say about a filter that can't see enough of the call stacks to compare them, or to do so exactly. */
export function filterCompareNote(
    {excludedByFilter}: CompareOptions,
    option: CompareOption | undefined,
): string | undefined {
    const excluded =
        excludedByFilter.length > 0 &&
        `With this filter on, ${excludedByFilter.join(', ')} can't be compared: too many of the call stacks are too rare to be listed.`;
    const compared = option?.functions.benchmarks?.find(entry => entry.name === option.name);
    const inexact =
        option && compared?.kept !== undefined && unclearNote(compared, 'The filter', ` of ${option.title}`);
    return [excluded, inexact].filter(Boolean).join(' ') || undefined;
}
