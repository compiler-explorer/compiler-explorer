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
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

import {describe, expect, it} from 'vitest';

import {MadsAsmParser} from '../lib/parsers/asm-parser-mads.js';
import {fakeProps} from '../lib/properties.js';

// Trimmed from the output of Mad Pascal for a program with a function and a main block
const madPascalOutput = `
.local\tSQ\t\t\t\t\t; FUNCTION

\tsta X

; optimize OK (output.pas), line = 7

\tlda :eax
\tsta RESULT
@exit

; ---------------------------------------------------------------

X\t= DATAORIGIN+$000E

\trts\t\t\t\t\t; ret
.endl
l_0004

; optimize OK (output.pas), line = 12

\tlda #$01
\tsta I

l_0099
; --- ForToDoCondition
\tlda I
\tcmp #$06

; optimize FAIL (1, output.pas), line = 13

\tjsr SQ

; optimize FAIL ('@print', output.pas), line = 14

\tldy S+1
.endl

\tjsr MAIN.SYSTEM.@UnitInit
`;

describe('MadsAsmParser', () => {
    const parser = new MadsAsmParser(fakeProps({}));

    it('should link instructions to source lines', () => {
        const result = parser.processAsm(madPascalOutput, {trim: true, commentOnly: true});
        const lines = result.asm.filter(line => line.text.startsWith(' ')).map(line => [line.text.trim(), line.source]);

        expect(lines).toEqual([
            ['sta X', null],
            ['lda :eax', {file: null, line: 7}],
            ['sta RESULT', {file: null, line: 7}],
            ['rts ; ret', null],
            ['lda #$01', {file: null, line: 12}],
            ['sta I', {file: null, line: 12}],
            ['lda I', {file: null, line: 12}],
            ['cmp #$06', {file: null, line: 12}],
            ['jsr SQ', {file: null, line: 13}],
            ['ldy S+1', {file: null, line: 14}],
            ['jsr MAIN.SYSTEM.@UnitInit', null],
        ]);
    });

    it('should leave the failure reason out of the file name', () => {
        const result = parser.processAsm("; optimize FAIL ('@print', output.pas), line = 14\n\tldy S+1", {
            dontMaskFilenames: true,
        });

        expect(result.asm[1].source).toEqual({file: 'output.pas', line: 14, mainsource: true});
    });
});

// Lines in the format of a MADS listing: line number, address, opcodes, label and instruction
const MADS_LISTING = [
    '     1 \t\t\t\t\topt l+',
    '     2 \t; ---------------',
    '     3 = 0192\t\t\tD_PI_2\t= $0192',
    '     4 215B\t\t\t.var N\t= $215B',
    '     5 20C5\t\t\t\tSTART',
    '     6 20C5 BA\t\t\ttsx',
    '     7 20E9 4C 08 21\t\t\tjmp l_0004',
    '     8 20F3 8D 5B 21\tSQ\t\tsta N',
].join('\n');

function parse(filters: {commentOnly?: boolean; directives?: boolean}) {
    return new MadsAsmParser(fakeProps({})).process(MADS_LISTING, {binary: true, ...filters});
}

describe('Mad Pascal asm parser', () => {
    it('reads instructions, labels and assignments', () => {
        const {asm, labelDefinitions} = parse({commentOnly: true, directives: true});
        expect(asm).toEqual([
            {text: 'D_PI_2 = $0192'},
            {address: 0x215b, text: '.var N = $215B'},
            {address: 0x20c5, text: 'START:'},
            {address: 0x20c5, opcodes: ['BA'], text: '   tsx', source: null, labels: []},
            {address: 0x20e9, opcodes: ['4C', '08', '21'], text: '   jmp l_0004', source: null, labels: []},
            {address: 0x20f3, opcodes: ['8D', '5B', '21'], text: 'SQ:  sta N', source: null, labels: []},
        ]);
        expect(labelDefinitions).toEqual({D_PI_2: 0, N: 1, START: 2, SQ: 5});
    });

    it('shows comments and directives unless they are filtered', () => {
        const first = (filters: Parameters<typeof parse>[0]) =>
            parse(filters)
                .asm.slice(0, 2)
                .map(({text}) => text.trim());
        expect(first({})).toEqual(['opt l+', '; ---------------']);
        expect(first({commentOnly: true})[0]).toEqual('opt l+');
        expect(first({directives: true})[0]).toEqual('; ---------------');
    });
});
