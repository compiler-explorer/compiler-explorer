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

import {AsmParserZ88dk} from '../lib/parsers/asm-parser-z88dk.js';
import {fakeProps} from '../lib/properties.js';

// Trimmed z88dk 2.2 output for `+zx`
const Z88DK_ASM = `
        MODULE  X_app_example_c
        INCLUDE "z80_crt0.hdr"
        C_LINE  1,"/app/example.c"
        SECTION code_compiler
; Function f flags 0x00000200 __smallc
        C_LINE  1,"/app/example.c::f::0::0"
._f
        ld      hl,0        ;const
        push    hl
.i_2
        ld      a,h
        or      l
        jp      z,i_3       ;
        jp      i_2 ;EOS
.i_3
        pop     hl
.i_4
        ret
        GLOBAL  _f
`;

describe('z88dk asm parser', () => {
    const parser = new AsmParserZ88dk(fakeProps({}));

    it('keeps used labels and links jumps to them when filtering unused labels', () => {
        const result = parser.processAsm(Z88DK_ASM, {labels: true, directives: true, commentOnly: true});
        const lines = result.asm.map(line => line.text);

        expect(lines.filter(line => line.startsWith('.'))).toEqual(['._f', '.i_2', '.i_3']);
        expect(result.labelDefinitions).toEqual({
            _f: lines.indexOf('._f') + 1,
            i_2: lines.indexOf('.i_2') + 1,
            i_3: lines.indexOf('.i_3') + 1,
        });
        const jumpTargets = result.asm.filter(line => line.text.includes('jp ')).map(line => line.labels![0].name);
        expect(jumpTargets).toEqual(['i_3', 'i_2']);
    });

    it('keeps unused labels when they are not filtered', () => {
        const result = parser.processAsm(Z88DK_ASM, {labels: false});
        expect(result.asm.map(line => line.text)).toContain('.i_4');
    });

    it('links lines from an included file to that file', () => {
        const asm = `
        C_LINE  1,"helper.h"
        C_LINE  1,"helper.h::g::0::0"
._g
        ld      hl,2    ;const
        C_LINE  2,"example.c::f::0::1"
._f
        call    _g
`;
        const result = parser.processAsm(asm, {directives: true});
        const sources = result.asm.filter(line => line.source).map(line => line.source);
        expect(sources).toEqual([
            {file: 'helper.h', line: 1},
            {file: null, line: 2},
        ]);
    });
});
