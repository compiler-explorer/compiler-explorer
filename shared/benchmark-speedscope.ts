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

import type {PerfFunctionsBlock, StackFunction} from '../types/execution/perf-functions.interfaces.js';
import {type CallNode, mergeCalls, type StackFilter, stacksOf, UNKNOWN_CALLERS_LABEL} from './benchmark-call-stacks.js';
import {UNNAMED_LABEL} from './benchmark-perf-functions.js';

// Writes a benchmark's call stacks as a file for Speedscope: https://www.speedscope.app/file-format-schema.json

export type StackFrame = {name: string; file?: string};

type SpeedscopeProfile = {
    type: 'evented';
    name: string;
    unit: 'none' | 'nanoseconds';
    startValue: number;
    endValue: number;
    events: {type: 'O' | 'C'; frame: number; at: number}[];
};

export type SpeedscopeFile = {
    $schema: 'https://www.speedscope.app/file-format-schema.json';
    exporter: string;
    name: string;
    activeProfileIndex: number;
    shared: {frames: StackFrame[]};
    profiles: SpeedscopeProfile[];
};

const WHOLE_RUN = 'Whole run';
export const OWN_FILE = 'This program';
// Speedscope takes what a call's own calls don't account for as the call's own code, so what isn't known gets a name.
const LEFT_OUT = -1;
export const LEFT_OUT_LABEL = '(rare calls, or filtered out)';

/** How a function is named outside of our own views, and the file it is from. */
export function frameOf({dso, name, own, inlined}: StackFunction): StackFrame {
    if (!name && !dso) return {name: UNKNOWN_CALLERS_LABEL};
    const label = name || `${dso} ${UNNAMED_LABEL}`;
    return {name: inlined ? `${label} (inlined)` : label, file: own ? OWN_FILE : dso};
}

/**
 * The stacks of the whole run and of each benchmark, with the filter, opening on `shown`: a benchmark, or the whole run
 * if undefined. `cpuNsOf` gives a benchmark's CPU time per iteration, which its samples are then shown as shares of.
 * With `alone`, only what is shown. Undefined if what is shown has no stacks.
 */
export function speedscopeFile(
    block: PerfFunctionsBlock,
    shown: string | undefined,
    filter: StackFilter,
    cpuNsOf: (benchmark: string) => number | undefined,
    alone = false,
): SpeedscopeFile | undefined {
    const frames: StackFrame[] = [];
    const indexes = new Map<number, number>();
    // Only the functions that are in a stack that is written.
    const indexOf = (fn: number): number => {
        let index = indexes.get(fn);
        if (index === undefined) {
            index = frames.push(fn === LEFT_OUT ? {name: LEFT_OUT_LABEL} : frameOf(block.stackFunctions![fn])) - 1;
            indexes.set(fn, index);
        }
        return index;
    };
    const profiles: SpeedscopeProfile[] = [];
    let activeProfileIndex: number | undefined;
    const all = [undefined, ...(block.benchmarks ?? []).map(entry => entry.name)];
    for (const benchmark of alone ? [shown] : all) {
        const stacks = stacksOf(block, benchmark, filter);
        // One that the filter leaves nothing of is only worth opening if it is what is shown.
        if (!stacks || stacks.samples === 0 || (stacks.roots.length === 0 && benchmark !== shown)) continue;
        const time = benchmark === undefined ? undefined : cpuNsOf(benchmark);
        const cpuNs = time !== undefined && time > 0 && Number.isFinite(time) ? time : undefined;
        const at = (samples: number) =>
            cpuNs === undefined ? samples : Number(((samples / stacks.samples) * cpuNs).toPrecision(9));
        const events: SpeedscopeProfile['events'] = [];
        const add = (fn: number, start: number, end: number, inside: () => void) => {
            const frame = indexOf(fn);
            events.push({type: 'O', frame, at: at(start)});
            inside();
            events.push({type: 'C', frame, at: at(end)});
        };
        // Lays out the calls from `start` on, of which there are `samples` with the ones left out.
        const lay = (calls: CallNode[], start: number, samples: number) => {
            let position = start;
            for (const {fn, samples: inCall, self, children} of mergeCalls(calls)) {
                const from = position;
                position += inCall;
                add(fn, from, position, () => lay(children, from, inCall - self));
            }
            if (position < start + samples) add(LEFT_OUT, position, start + samples, () => {});
        };
        lay(stacks.roots, 0, stacks.samples);
        if (benchmark === shown) activeProfileIndex = profiles.length;
        profiles.push({
            type: 'evented',
            // Speedscope can show it as a timeline too, which it isn't.
            name: `${benchmark ?? WHOLE_RUN} (${cpuNs === undefined ? '' : 'CPU time per iteration, '}not in time order)`,
            unit: cpuNs === undefined ? 'none' : 'nanoseconds',
            startValue: 0,
            endValue: at(stacks.samples),
            events,
        });
    }
    if (activeProfileIndex === undefined) return undefined;
    return {
        $schema: 'https://www.speedscope.app/file-format-schema.json',
        exporter: 'Compiler Explorer',
        name: 'Benchmark',
        activeProfileIndex,
        shared: {frames},
        profiles,
    };
}
