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

import {describePerfFunction, formatPercent, heatLevel, parseQuickBenchPerf} from '../../panes/quick-bench-perf.js';

// Trimmed from the stored annotation of quick-bench.com/q/_FdZTABI5oHQ4a1sHHVtEd15SPE.
const MEYERS = `----------- BM_LocalStatic
 Percent |\tSource code & Disassembly of bench for cpu-clock:pppH (2521 samples, percent: local period)
-----------------------------------------------------------------------------------------------------------
         :
         :
         : 3     Disassembly of section .text:
         :
         : 5     0000000000013840 <BM_LocalStatic(benchmark::State&)>:
         : 6     BM_LocalStatic(benchmark::State&):
    0.00 :   13840:  push   %rbp
   12.85 :   13890:  movzbl 0x3b689(%rip),%eax        # 4ef20 <guard variable for LocalStatic::GetInst()::inst>
    5.47 :   13897:  test   %al,%al
   33.56 :   138b1:  dec    %rbp
    0.00 :   138f2:  ret
----------- BM_ManualLifetime
 Percent |\tSource code & Disassembly of bench for cpu-clock:pppH (1670 samples, percent: local period)
-----------------------------------------------------------------------------------------------------------
         :
         :            Disassembly of section .text:
         :            0000000000013950 <BM_ManualLifetime(benchmark::State&)>:
         :            _ZL17BM_ManualLifetimeRN9benchmark5StateE():
    8.50 :\t  13990:       mov    0x3b551(%rip),%rax
   31.74 :\t  139a7:       dec    %r14
`;

describe('parseQuickBenchPerf', () => {
    const functions = parseQuickBenchPerf(MEYERS);

    it('splits the text into its benchmark functions', () => {
        expect(functions.map(f => f.name)).toEqual(['BM_LocalStatic', 'BM_ManualLifetime']);
        expect(functions[0].samples).toBe(2521);
        expect(functions[0].event).toBe('cpu-clock:pppH');
    });

    it('reads each instruction with its address and percentage', () => {
        const movzbl = functions[0].lines.find(line => line.text.startsWith('movzbl'));
        expect(movzbl).toEqual({
            address: '13890',
            percent: 12.85,
            text: 'movzbl 0x3b689(%rip),%eax        # 4ef20 <guard variable for LocalStatic::GetInst()::inst>',
        });
        // Tab-separated, as older versions of perf wrote it.
        expect(functions[1].lines.at(-1)).toEqual({address: '139a7', percent: 31.74, text: 'dec    %r14'});
    });

    it("keeps the function's label but drops perf's boilerplate and line numbers", () => {
        expect(functions[0].lines.filter(line => line.address === undefined).map(line => line.text)).toEqual([
            '0000000000013840 <BM_LocalStatic(benchmark::State&)>:',
        ]);
        expect(functions[1].lines[0].text).toBe('0000000000013950 <BM_ManualLifetime(benchmark::State&)>:');
    });

    it('finds the hottest instruction', () => {
        expect(functions[0].lines[functions[0].hottest!].text).toBe('dec    %rbp');
        expect(functions[1].lines[functions[1].hottest!].address).toBe('139a7');
    });

    it('leaves out functions with no instructions, and finds nothing in an empty annotation', () => {
        expect(parseQuickBenchPerf('----------- BM_Empty\n---------\n\n----------- BM_Other\n')).toEqual([]);
        expect(parseQuickBenchPerf('')).toEqual([]);
        expect(parseQuickBenchPerf('not an annotation at all\n')).toEqual([]);
    });

    it('has no hottest line when no instruction has samples', () => {
        const [fn] = parseQuickBenchPerf('----------- BM_Cold\n    0.00 :   1000:  ret\n');
        expect(fn.hottest).toBeUndefined();
    });

    it('copes with Windows line endings', () => {
        const [fn] = parseQuickBenchPerf('----------- BM_A\r\n    1.50 :   1000:  ret\r\n');
        expect(fn.lines).toEqual([{address: '1000', percent: 1.5, text: 'ret'}]);
    });
});

describe('heatLevel', () => {
    it('buckets percentages', () => {
        expect([undefined, 0, 0.5, 1, 4.9, 5, 12.85, 20, 33.56].map(heatLevel)).toEqual([0, 0, 1, 2, 2, 3, 4, 5, 5]);
    });
});

describe('formatPercent', () => {
    it('pads to a fixed width and leaves cold lines blank', () => {
        expect(formatPercent(12.85)).toBe(' 12.85%');
        expect(formatPercent(100)).toBe('100.00%');
        expect(formatPercent(0)).toBe('       ');
    });
});

describe('describePerfFunction', () => {
    it('names the function and its samples', () => {
        expect(describePerfFunction({name: 'BM_A', samples: 2521, lines: []})).toBe('BM_A (2,521 samples)');
        expect(describePerfFunction({name: 'BM_A', lines: []})).toBe('BM_A');
    });
});
