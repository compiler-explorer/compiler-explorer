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

import {describe, expect, it} from 'vitest';

import {speedscopeFile} from '../../../shared/benchmark-speedscope.js';
import type {PerfFunctionsBlock} from '../../../types/execution/perf-functions.interfaces.js';
import {speedscopeJsonUrl, speedscopeUrl} from '../../speedscope.js';

const NONE = {focus: '', ignore: ''};
const BLOCK: PerfFunctionsBlock = {
    event: 'cycles:u',
    samples: 100,
    functions: [],
    stackFunctions: [
        {dso: 'bench', name: 'BM_Sort', own: true},
        {dso: 'bench', name: 'std::sort', own: true, inlined: true},
        {dso: 'libc.so.6', name: '', own: false},
        {dso: '', name: '', own: false},
    ],
    // BM_Sort calls the sort from two lines, and a few functions too rare to be listed.
    stacks: [
        [-1, 0, 0, 80, 10],
        [0, 1, 40, 20, 20],
        [0, 1, 41, 30, 30],
        [0, 2, 0, 15, 15],
        [-1, 3, 0, 20, 20],
    ],
    benchmarks: [{name: 'BM_Sort', samples: 50, functions: [], stacks: [[-1, 0, 0, 50, 50]]}],
};

// The stacks as Speedscope reads them, with the length of each, checking that the calls nest.
function stacksIn(file: ReturnType<typeof speedscopeFile>, index: number): Record<string, number> {
    const {events, endValue} = file!.profiles[index];
    const own: Record<string, number> = {};
    const open: number[] = [];
    let last = 0;
    for (const {type, frame, at} of events) {
        expect(at).toBeGreaterThanOrEqual(last);
        const stack = open.map(entry => file!.shared.frames[entry].name).join(' > ');
        if (at > last) own[stack] = (own[stack] ?? 0) + at - last;
        last = at;
        if (type === 'O') open.push(frame);
        else expect(open.pop()).toBe(frame);
    }
    expect(open).toEqual([]);
    expect(last).toBe(endValue);
    return own;
}

describe('Call stacks for Speedscope', () => {
    it('keeps the samples of every stack, and names those that are not known', () => {
        const file = speedscopeFile(BLOCK, undefined, NONE, () => undefined);
        expect(stacksIn(file, 0)).toEqual({
            BM_Sort: 10,
            'BM_Sort > std::sort (inlined)': 50,
            'BM_Sort > libc.so.6 (code with no symbol names)': 15,
            'BM_Sort > (rare calls, or filtered out)': 5,
            '(callers unknown)': 20,
        });
        expect(file!.shared.frames.map(frame => frame.file)).toEqual([
            'This program',
            'This program',
            'libc.so.6',
            undefined,
            undefined,
        ]);
    });

    it('opens on the benchmark that is shown, in CPU time per iteration', () => {
        const file = speedscopeFile(BLOCK, 'BM_Sort', NONE, () => 12.5)!;
        expect(file.activeProfileIndex).toBe(1);
        expect(file.profiles.map(({name, unit, endValue}) => [name, unit, endValue])).toEqual([
            ['Whole run (not in time order)', 'none', 100],
            ['BM_Sort (CPU time per iteration, not in time order)', 'nanoseconds', 12.5],
        ]);
        expect(stacksIn(file, 1)).toEqual({BM_Sort: 12.5});
    });

    it('can write one benchmark alone, with only its functions', () => {
        const file = speedscopeFile(BLOCK, 'BM_Sort', NONE, () => undefined, true)!;
        expect(file.activeProfileIndex).toBe(0);
        expect(file.profiles.map(profile => profile.name)).toEqual(['BM_Sort (not in time order)']);
        expect(file.shared.frames).toEqual([{name: 'BM_Sort', file: 'This program'}]);
    });

    it('applies the filter, and keeps the shares of all the samples', () => {
        const file = speedscopeFile(BLOCK, undefined, {focus: 'std::sort', ignore: ''}, () => undefined);
        expect(stacksIn(file, 0)).toEqual({
            'BM_Sort > std::sort (inlined)': 50,
            '(rare calls, or filtered out)': 50,
        });
        expect(file!.profiles.map(profile => profile.name)).toEqual(['Whole run (not in time order)']);
    });

    it('has nothing to open without stacks', () => {
        const {stacks, stackFunctions, benchmarks, ...plain} = BLOCK;
        expect(speedscopeFile(plain, undefined, NONE, () => undefined)).toBeUndefined();
        // Nor does it open on something else than what is shown.
        const other = {name: 'BM_Other', samples: 10, functions: []};
        const block = {...BLOCK, benchmarks: [...BLOCK.benchmarks!, other]};
        expect(speedscopeFile(block, 'BM_Other', NONE, () => undefined)).toBeUndefined();
        expect(speedscopeFile(block, undefined, NONE, () => undefined)!.profiles).toHaveLength(2);
    });

    it('counts samples when the CPU time makes no sense', () => {
        for (const time of [0, -7, Number.NaN, Number.POSITIVE_INFINITY]) {
            const file = speedscopeFile(BLOCK, 'BM_Sort', NONE, () => time, true);
            expect(file!.profiles[0].unit).toBe('none');
            expect(stacksIn(file, 0)).toEqual({BM_Sort: 50});
        }
    });

    it('goes in the address whole, whatever the names have in them', () => {
        const content = {name: 'größe<"a+b">::🚀'};
        const parameters = new URLSearchParams(speedscopeJsonUrl('a b.json', content)!.split('#')[1]);
        expect(parameters.get('customFilename')).toBe('a b.json');
        expect(parameters.get('view')).toBe('left-heavy');
        expect(JSON.parse(atob(parameters.get('b64data')!))).toEqual(content);
        expect(speedscopeUrl('a', 'b')).toMatch(/^https:\/\/static\.ce-cdn\.net\/speedscope\/index\.html\?\d+#/);
    });

    it('is not opened if the address would be too long', () => {
        expect(speedscopeJsonUrl('a', {name: 'x'.repeat(1_000_000)})).toBeUndefined();
    });
});
