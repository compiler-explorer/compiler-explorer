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
    describePerfFunction,
    formatPercent,
    functionOnShow,
    heatLevel,
    inBenchmark,
    lineOfInstruction,
    parsePerfAnnotation,
} from '../../panes/quick-bench-perf.js';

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

describe('parsePerfAnnotation', () => {
    const functions = parsePerfAnnotation(MEYERS);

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
        expect(parsePerfAnnotation('----------- BM_Empty\n---------\n\n----------- BM_Other\n')).toEqual([]);
        expect(parsePerfAnnotation('')).toEqual([]);
        expect(parsePerfAnnotation('not an annotation at all\n')).toEqual([]);
    });

    it('has no hottest line when no instruction has samples', () => {
        const [fn] = parsePerfAnnotation('----------- BM_Cold\n    0.00 :   1000:  ret\n');
        expect(fn.hottest).toBeUndefined();
    });

    it('copes with Windows line endings', () => {
        const [fn] = parsePerfAnnotation('----------- BM_A\r\n    1.50 :   1000:  ret\r\n');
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
        const fn = {name: 'int f(int)', samples: 12, lines: []};
        expect(describePerfFunction(fn, 'f', ' in the whole run')).toBe('f (12 samples in the whole run)');
    });
});

// perf annotate's own output for two functions, as Compiler Explorer's runs return it: no section lines.
const LIVE = ` Percent |\tSource code & Disassembly of bench for cycles:u (2118 samples, percent: local period)
----------------------------------------------------------------------------------------------------------
         :
         : 3    Disassembly of section .text:
         :
         : 5    00000000000017f0 <SumVec(benchmark::State&)>:
    0.00 :   17f0:   endbr64
   15.39 :   1880:   paddq  xmm1,xmm0
    8.78 :   1884:   cmp    rbx,rax
 Percent |\tSource code & Disassembly of bench for cycles:u (1926 samples, percent: local period)
----------------------------------------------------------------------------------------------------------
         :
         : 5    0000000000001760 <void Tmpl<int>(benchmark::State&)>:
    3.84 :   17b8:   lea    eax,[rax+rax*2+0x1]
   96.11 :   17bc:   sub    rdx,0x1
`;

describe('parsePerfAnnotation on a live run', () => {
    const functions = parsePerfAnnotation(LIVE);

    it('starts a function at each header and names it by its label', () => {
        expect(functions.map(f => f.name)).toEqual(['SumVec(benchmark::State&)', 'void Tmpl<int>(benchmark::State&)']);
        expect(functions.map(f => f.samples)).toEqual([2118, 1926]);
        expect(functions[0].event).toBe('cycles:u');
    });

    it('keeps the label and the instructions', () => {
        expect(functions[1].lines.map(line => line.text)).toEqual([
            '0000000000001760 <void Tmpl<int>(benchmark::State&)>:',
            'lea    eax,[rax+rax*2+0x1]',
            'sub    rdx,0x1',
        ]);
        expect(functions[1].hottest).toBe(2);
    });
});

// Newer perfs disassemble with their own (LLVM) disassembler, which prints the label differently.
const LIVE_LLVM = ` Percent |\tSource code & Disassembly of output.s for cycles:u (2113 samples, percent: local period)
--------------------------------------------------------------------------------------------------------
         : 0      0x409370 <StrCat(benchmark::State&)>:
    0.00 :   409370:        push    r12
   11.54 :   4093c3:        mov     byte ptr [rbp + 0x4], 0x6f
`;

describe('parsePerfAnnotation on a newer perf', () => {
    it('names the function by its label', () => {
        const functions = parsePerfAnnotation(LIVE_LLVM);
        expect(functions.map(f => f.name)).toEqual(['StrCat(benchmark::State&)']);
        expect(functions[0].lines[0].text).toEqual('0x409370 <StrCat(benchmark::State&)>:');
        expect(functions[0].hottest).toBe(2);
    });
});

describe('The instructions of one benchmark', () => {
    const functions = [
        {name: 'hot', samples: 90, hottest: 1, lines: [{text: 'f:'}, {address: 'a0', percent: 100, text: 'nop'}]},
        {
            name: 'both',
            samples: 10,
            hottest: 0,
            lines: [
                {address: 'c4', percent: 70, text: 'div'},
                {address: 'c8', percent: 30, text: 'mov'},
            ],
        },
    ];

    it('have the shares of that benchmark, in the same places', () => {
        const [hot, both] = inBenchmark(functions, [
            [0xc4, 1],
            [0xc8, 3],
        ]);
        expect(hot).toMatchObject({samples: 0, lines: [{text: 'f:'}, {percent: 0}]});
        expect(hot.hottest).toBeUndefined();
        expect(both).toMatchObject({samples: 4, hottest: 1, lines: [{percent: 25}, {percent: 75}]});
        // The one that isn't in this benchmark is passed over, even if it was picked.
        expect(functionOnShow([hot, both], 0, undefined)).toBe(1);
        expect(functionOnShow([hot, both], 0, 'hot')).toBe(1);
    });

    it('are for the line where the last change before them is', () => {
        const lines: [number, number][] = [
            [0xa0, 5],
            [0xc4, 0],
            [0xc8, 7],
        ];
        expect(['90', 'a0', 'b2', 'c4', 'c8', 'ffff'].map(at => lineOfInstruction(lines, at))).toEqual([
            undefined,
            5,
            5,
            undefined,
            7,
            7,
        ]);
    });
});

describe('functionOnShow', () => {
    const named = (...names: string[]) => names.map(name => ({...parsePerfAnnotation(MEYERS)[0], name}));

    it('is the first, which took the most time, until another is picked', () => {
        expect(functionOnShow(named('hot', 'count'), 1, undefined)).toBe(0);
    });

    it('is the one that was picked, wherever each run has it', () => {
        let index = functionOnShow(named('hot', 'count'), 1, 'count');
        expect(index).toBe(1);
        index = functionOnShow(named('count', 'hot'), index, 'count');
        expect(index).toBe(0);
        // Having been the hottest makes no difference.
        expect(functionOnShow(named('hot', 'split', 'count'), index, 'count')).toBe(2);
    });

    it('is the first in a run without the one that was picked', () => {
        expect(functionOnShow(named('hot', 'split'), 1, 'count')).toBe(0);
        expect(functionOnShow([], 1, 'count')).toBe(0);
    });

    it('is one without samples only where it was picked', () => {
        const [hot, cold] = named('hot', 'cold');
        const functions = [hot, {...cold, samples: 0}];
        expect(functionOnShow(functions, 1, 'cold')).toBe(0);
        expect(functionOnShow(functions, 1, 'cold', true)).toBe(1);
        expect(functionOnShow(functions, 0, 'cold', true)).toBe(1);
        expect(functionOnShow([...functions, cold], 0, 'cold', true)).toBe(2);
    });

    it('is the one picked of two with the same name', () => {
        expect(functionOnShow(named('hot', 'cmp', 'cmp'), 2, 'cmp')).toBe(2);
    });
});
