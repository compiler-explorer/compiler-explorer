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
    lineSamples,
    parseInlinedFrames,
    parseSegments,
    precedingInstructions,
    sourceLineOf,
} from '../../lib/runtime-tools/perf-lines.js';

describe('The source lines of samples', () => {
    it('takes the first line in the source that the code was inlined into', () => {
        const text = [
            '0x000000000000ca3e',
            'f<int>(int)',
            '/app/example.cpp:39 (discriminator 3)',
            '0x000000000000ca50',
            'f<int>(int)',
            '/usr/include/c++/15/bits/stl_algobase.h:426',
            'f<int>(int)',
            '/app/example.cpp:19',
            'f<int>(int)',
            '/app/example.cpp:52',
            // Library code that was not inlined, a line that isn't known, and code of no line.
            '0x000000000000cb00',
            'f<int>(int)',
            '/usr/include/c++/15/bits/stl_algo.h:1890 (discriminator 1)',
            '0x000000000000cc00',
            'f<int>(int)',
            '??:?',
            '0x000000000000cd00',
            'f<int>(int)',
            '/app/example.cpp:0',
            '0x000000000000ce00',
            'f<int>(int)',
            '/app/myexample.cpp:7',
            'f<int>(int)',
            '',
        ].join('\n');
        const lines = [...parseInlinedFrames(text)].map(([address, frames]) => [address, sourceLineOf(frames)]);
        expect(lines.filter(([, line]) => line !== undefined)).toEqual([
            [0xca3e, 39],
            [0xca50, 19],
        ]);
        expect(parseInlinedFrames(text).get(0xca50)).toEqual([
            {name: 'f<int>(int)'},
            {name: 'f<int>(int)', line: 19},
            {name: 'f<int>(int)', line: 52},
        ]);
        expect(parseInlinedFrames('not what addr2line prints').size).toBe(0);
    });

    it('counts a sample on the instruction that ran before the one it names', () => {
        const row = (percent: string, address: string, text: string) => `  ${percent} :   ${address}:   ${text}`;
        const annotation = [
            ' Percent |\tSource code & Disassembly of output.s for cpu-clock:u (2601 samples, percent: local period)',
            '-----',
            '         : 5    000000000000ca00 <f()>:',
            row('0.00', 'ca7e', 'xor    esi,esi'),
            row('0.50', 'ca80', 'mov    ecx,DWORD PTR [rsi]'),
            row('0.46', 'ca9a', 'ja     cb03 <f()+0x1a3>'),
            row('0.04', 'ca9c', 'sqrtsd xmm0,xmm0'),
            row('71.20', 'caa0', 'add    rsi,0x4'),
            row('15.69', 'caa8', 'cmp    rsi,rdi'),
            row('0.00', 'caab', 'jne    ca80 <f()+0x120>'),
            row('0.00', 'caad', 'ret'),
            ...Array.from({length: 8}, (_, i) => row('0.00', `cb${10 + i}`, 'nop')),
            row('0.00', 'cb40', 'jmp    caa0 <f()+0x140>'),
            ' Percent |\tSource code & Disassembly of output.s for cpu-clock:u (10 samples, percent: local period)',
            row('9.00', 'd000', 'push   rbx'),
        ].join('\n');
        const preceding = precedingInstructions(annotation);
        // The square root, though a rarely taken path jumps here too.
        expect(preceding.get(0xcaa0)).toBe(0xca9c);
        // The end of the loop, not what comes before the loop.
        expect(preceding.get(0xca80)).toBe(0xcaab);
        // After a return, and at the start of a function, nothing is known to have run before.
        expect(preceding.has(0xcb10)).toBe(false);
        expect(preceding.has(0xd000)).toBe(false);
    });

    it('does not count a sample on padding that a jump goes past', () => {
        const row = (percent: string, address: string, text: string) => `  ${percent} :   ${address}:   ${text}`;
        for (const prefix of ['', '0x']) {
            const preceding = precedingInstructions(
                [
                    row('1.00', '100', `jmp    ${prefix}110 <f()+0x10>`),
                    row('0.00', '105', 'data16 cs nop WORD PTR [rax+rax*1+0x0]'),
                    row('0.00', '10f', 'nop'),
                    row('99.00', '110', 'add    rax,rdx'),
                    // Padding in the middle of code does run.
                    row('0.00', '113', 'nop'),
                    row('0.00', '114', 'ret'),
                ].join('\n'),
            );
            expect(preceding.get(0x110)).toBe(0x100);
            expect(preceding.get(0x114)).toBe(0x113);
        }
    });

    it('finds what ran before in AArch64 code', () => {
        const code = [
            ['0.00', '8', 'b.lt\t0x2c <f+0x2c>'],
            ['5.00', 'c', 'ldr\td1, [x0], #0x8'],
            ['1.00', '10', 'fsqrt\td2, d1'],
            ['60.00', '14', 'fneg\td3, d1'],
            ['1.00', '20', 'subs\tx1, x1, #0x1'],
            ['1.00', '28', 'b.ne\tc <f+0xc>  // b.any'],
            ['0.00', '2c', 'ret'],
            ['0.00', '30', 'mov\tx0, x1'],
            ['0.00', '34', 'b\t3c <f+0x3c>'],
            ['0.00', '38', 'brk\t#0x1'],
            ['0.00', '3c', 'ret'],
        ];
        const preceding = precedingInstructions(code.map(row => `  ${row[0]} :   ${row[1]}:   ${row[2]}`).join('\n'));
        expect(preceding.get(0x14)).toBe(0x10);
        // The end of the loop.
        expect(preceding.get(0xc)).toBe(0x28);
        expect(preceding.has(0x30)).toBe(false);
        expect(preceding.has(0x38)).toBe(false);
        expect(preceding.get(0x3c)).toBe(0x34);
    });

    it('reads where the file is loaded, which need not be where it is in the file', () => {
        const head = Buffer.alloc(64 + 2 * 56);
        Buffer.from([0x7f, 0x45, 0x4c, 0x46, 2, 1]).copy(head);
        head.writeBigUInt64LE(64n, 32);
        head.writeUInt16LE(56, 54);
        head.writeUInt16LE(2, 56);
        head.writeUInt32LE(6, 64);
        head.writeUInt32LE(1, 120);
        head.writeBigUInt64LE(0x6000n, 128);
        head.writeBigUInt64LE(0x7000n, 136);
        head.writeBigUInt64LE(0x500n, 152);
        expect(parseSegments(head)).toEqual([{offset: 0x6000, address: 0x7000, size: 0x500}]);
        expect(parseSegments(head.subarray(0, 130))).toBeUndefined();
        expect(parseSegments(Buffer.from('#!/bin/sh'))).toBeUndefined();
    });

    it('lists them in line order', () => {
        const counts = new Map([
            [29, 5],
            [3, 1],
        ]);
        expect(lineSamples(counts)).toEqual([
            {line: 3, samples: 1},
            {line: 29, samples: 5},
        ]);
    });
});
