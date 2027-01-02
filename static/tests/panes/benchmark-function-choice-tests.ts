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

import {
    compareOptions,
    filterCompareNote,
    pickAfterScopeChange,
    pickedOption,
    pickFromMenu,
} from '../../../shared/benchmark-function-choice.js';
import type {BenchmarkRow} from '../../../shared/benchmark-results.js';
import type {BenchmarkFunctions, PerfFunctionsBlock} from '../../../types/execution/perf-functions.interfaces.js';

const run = (names: string[], parts: Record<string, Partial<BenchmarkFunctions>> = {}) => ({
    rows: names.map((name): BenchmarkRow => ({name, family: name, cpuTime: 1, realTime: 1, counters: {}})),
    functions: {
        event: 'cycles',
        samples: 100,
        functions: [],
        benchmarks: names.map(name => ({name, samples: 100, functions: [], ...parts[name]})),
    } as PerfFunctionsBlock,
});

describe('What the functions of a benchmark are compared with', () => {
    const options = compareOptions('A', run(['A', 'B']), {...run(['A', 'C']), label: 'clang'});
    const picked = (pick: Parameters<typeof pickedOption>[1]) => pickedOption(options, pick, 'A')?.title;

    it('is any other of this run and all of the other, if the time is known', () => {
        expect([...options.thisRun, ...options.otherRun].map(option => option.title)).toEqual([
            'B',
            'A in clang',
            'C in clang',
        ]);
        const twice = run(['A', 'B', 'B']);
        expect(compareOptions('A', twice).thisRun).toEqual([]);
        expect(compareOptions('B', twice)).toEqual({thisRun: [], otherRun: [], excludedByFilter: []});
    });

    it('is the one of the same name in the other pane, until another or nothing is picked', () => {
        expect(picked('same-name')).toBe('A in clang');
        expect(picked('nothing')).toBeUndefined();
        expect(picked({run: 'this', name: 'B'})).toBe('B');
        // As when a new run no longer has it.
        expect(picked({run: 'this', name: 'gone'})).toBe('A in clang');
    });

    it('follows the benchmark on show if that is what the menu was set to', () => {
        expect(pickFromMenu('other:A', 'A')).toBe('same-name');
        expect(pickFromMenu('other:ns::C/8', 'A')).toEqual({run: 'other', name: 'ns::C/8'});
        expect(pickFromMenu('this:B', 'A')).toEqual({run: 'this', name: 'B'});
        expect(pickFromMenu('', 'A')).toBe('nothing');
    });

    it('turns around on going over to the one compared with', () => {
        expect(pickAfterScopeChange({run: 'this', name: 'B'}, 'A', 'B')).toEqual({run: 'this', name: 'A'});
        expect(pickAfterScopeChange({run: 'this', name: 'B'}, 'A', 'C')).toEqual({run: 'this', name: 'B'});
        expect(pickAfterScopeChange({run: 'other', name: 'B'}, 'A', 'B')).toEqual({run: 'other', name: 'B'});
        expect(pickAfterScopeChange({run: 'this', name: 'B'}, undefined, 'B')).toEqual({run: 'this', name: 'B'});
    });

    it('leaves out, and names, those that the filter sees too little of', () => {
        const filtered = run(['A', 'B', 'C'], {A: {kept: 50}, B: {kept: 50, unclear: 90}, C: {kept: 50, unclear: 5}});
        const some = compareOptions('A', filtered, {...filtered, label: 'clang'});
        expect(some.thisRun.map(option => option.name)).toEqual(['C']);
        // Also that what it does compare is a little uncertain.
        const note = filterCompareNote(some, some.thisRun[0]);
        expect(note).toContain("B, B in clang can't be compared");
        expect(note).toContain(' of C');
        expect(filterCompareNote(options, options.thisRun[0])).toBeUndefined();
    });
});
