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

import {CC65AsmParser} from '../lib/parsers/asm-parser-cc65.js';
import * as properties from '../lib/properties.js';

describe('CC65AsmParser', () => {
    const parser = new CC65AsmParser(properties.fakeProps({}));
    const da65Output = [
        '; da65 V2.19 - Git 71d64a3',
        'L0034           := $0034',
        '        lda     L0034',
        'L6000:  sei',
        '        jmp     L6000',
        'L6004:  .byte   $A2',
        '        jsr     L6004',
    ].join('\n');

    it('points label definitions at the line that shows the label', () => {
        const {asm, labelDefinitions} = parser.processBinaryAsm(da65Output, {});

        expect(asm[labelDefinitions!['L0034'] - 1].text).toEqual('L0034 := $0034');
        expect(asm[labelDefinitions!['L6000'] - 1].text).toEqual('L6000:');
        expect(asm.find(line => line.text.includes('jmp'))!.labels!.map(label => label.name)).toEqual(['L6000']);
    });

    it('does not link to a label that was filtered out', () => {
        const {asm, labelDefinitions} = parser.processBinaryAsm(da65Output, {directives: true});

        expect(labelDefinitions).not.toHaveProperty('L6004');
        expect(asm.find(line => line.text.includes('jsr'))!.labels).toEqual([]);
    });
});
