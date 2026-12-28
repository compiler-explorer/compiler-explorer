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

import {type BenchmarkContext, type BenchmarkRow} from './benchmark-results.js';

// Puts the results of two benchmark panes side by side: the same benchmarks built by two compilers, or with two sets of
// options. "Mine" is the pane that shows the comparison, "theirs" the pane it is compared with.

/** One benchmark in both runs, or in only one of them. */
export type BenchmarkPair = {name: string; mine?: BenchmarkRow; theirs?: BenchmarkRow};

// A row of a name that several benchmarks have holds the time of only one of them.
function sharedNames(mine: BenchmarkRow[], theirs: BenchmarkRow[]): Set<string> {
    return new Set([...mine, ...theirs].filter(row => row.sharedName).map(row => row.name));
}

/** What to say about the benchmarks that aren't compared because others have their name. */
export function sharedNamesNote(mine: BenchmarkRow[], theirs: BenchmarkRow[]): string | undefined {
    const shared = [...sharedNames(mine, theirs)];
    if (shared.length === 0) return undefined;
    if (shared.length === 1) return `Several benchmarks are called ${shared[0]}, so it isn't compared.`;
    return `Several benchmarks share each of these names, so they aren't compared: ${shared.join(', ')}.`;
}

/**
 * Matches two runs' benchmarks by name: this pane's in their own order, then those only the other run has. A name that
 * several of a run's benchmarks have is matched with nothing.
 */
export function pairRows(mine: BenchmarkRow[], theirs: BenchmarkRow[]): BenchmarkPair[] {
    const shared = sharedNames(mine, theirs);
    const byName = new Map(theirs.filter(row => !shared.has(row.name)).map(row => [row.name, row]));
    const names = new Set(mine.filter(row => !shared.has(row.name)).map(row => row.name));
    return [
        ...mine.map((row): BenchmarkPair => ({name: row.name, mine: row, theirs: byName.get(row.name)})),
        ...theirs.filter(row => !names.has(row.name)).map((row): BenchmarkPair => ({name: row.name, theirs: row})),
    ];
}

export type PaneDescription = {id: number; compiler?: string; options?: string; paneName?: string};

function describePane(pane: PaneDescription): string {
    if (pane.paneName) return pane.paneName;
    return [pane.compiler ?? 'No compiler', (pane.options ?? '').trim()].filter(Boolean).join(' ');
}

/** What to call each pane: the name the user gave it or its compiler and options, and its number if two are the same. */
export function paneLabels(panes: PaneDescription[]): Map<number, string> {
    const names = panes.map(describePane);
    return new Map(
        panes.map((pane, i) => {
            const shared = names.some((name, j) => j !== i && name === names[i]);
            return [pane.id, shared ? `${names[i]} (#${pane.id})` : names[i]];
        }),
    );
}

/** A warning if the two runs can't be shown to have been on the same kind of CPU. */
export function hostWarning(mine: BenchmarkContext, theirs: BenchmarkContext): string | undefined {
    if (mine.cpuModel && mine.cpuModel === theirs.cpuModel) return undefined;
    if (mine.cpuModel && theirs.cpuModel) {
        return (
            `The two runs were on different CPUs, this one on ${mine.cpuModel} and the other on ${theirs.cpuModel}, ` +
            'so part of the difference may be the machine.'
        );
    }
    return "The two runs may have been on different CPUs: at least one didn't record which it used.";
}
