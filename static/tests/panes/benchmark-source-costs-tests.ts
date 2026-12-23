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

import {parsePerfFunctions, sourceLineCosts} from '../../../shared/benchmark-perf-functions.js';
import type {PerfFunctionsBlock} from '../../../types/execution/perf-functions.interfaces.js';

const functions = [{dso: 'output.s', name: 'f()', samples: 900, own: true}];
const BLOCK: PerfFunctionsBlock = {
    event: 'cpu-clock:u',
    samples: 1000,
    functions,
    lines: [
        {line: 10, samples: 4},
        {line: 39, samples: 500},
    ],
    benchmarks: [{name: 'BM_Count', samples: 400, functions, lines: [{line: 39, samples: 100}]}],
};

describe('What each line of the source cost', () => {
    it('is read from what the server sends, without lines that are no lines', () => {
        expect(parsePerfFunctions(JSON.stringify(BLOCK))).toEqual(BLOCK);
        const odd = {...BLOCK, lines: [...BLOCK.lines!, {line: 0, samples: 5}, {line: 2}, null]};
        expect(parsePerfFunctions(JSON.stringify(odd))).toEqual(BLOCK);
        expect(parsePerfFunctions(JSON.stringify({...BLOCK, lines: 'none'}))?.lines).toBeUndefined();
    });

    it('is a share of the whole run, leaving out lines with next to nothing', () => {
        const costs = sourceLineCosts(BLOCK)!;
        expect(costs.lines.map(({line, percent, amount}) => [line, percent, amount])).toEqual([[39, 50, '50.0%']]);
        expect(costs.summary).toContain('50.4% of the whole run');
    });

    it('is a time per iteration for one benchmark, and says how much is elsewhere', () => {
        const costs = sourceLineCosts(BLOCK, {name: 'BM_Count', cpuNs: 2000})!;
        expect(costs.lines.map(({line, amount}) => [line, amount])).toEqual([[39, '500 ns']]);
        expect(costs.lines[0].title).toContain('25.0% of the samples of BM_Count, about 500 ns per iteration');
        expect(costs.summary).toBe(
            'The lines of the source account for 25.0% of BM_Count. ' +
                'The rest was in functions that were called rather than inlined.',
        );
        const all = {...BLOCK, lines: [{line: 39, samples: 1000}]};
        expect(sourceLineCosts(all)?.summary).toBe('The lines of the source account for 100.0% of the whole run.');
    });

    it('is none of a benchmark that spent all its time in functions it called', () => {
        const block = {...BLOCK, benchmarks: [{name: 'BM_Sort', samples: 400, functions}]};
        const costs = sourceLineCosts(block, {name: 'BM_Sort', cpuNs: 2000})!;
        expect(costs.lines).toEqual([]);
        expect(costs.summary).toContain('0.0% of BM_Sort');
    });

    it('is nothing where the server could not tell', () => {
        expect(sourceLineCosts({...BLOCK, lines: undefined})).toBeUndefined();
    });
});
