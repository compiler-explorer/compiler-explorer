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

import {findOpcode} from '../opcode-at-position.js';

describe('opcode at a position', () => {
    const at = (lineContent: string, column: number) => {
        const offset = lineContent.search(/\S/);
        const end = lineContent.indexOf(' ', offset);
        const tokens = [
            {offset: 0, type: 'white.asm'},
            {offset, type: 'keyword.asm'},
            {offset: end, type: 'white.asm'},
            {offset: end + 1, type: 'variable.predefined.asm'},
        ];
        return findOpcode(tokens, lineContent, column, ['keyword.asm']);
    };

    it('takes the whole of an opcode with a dot in it, wherever in it the position is', () => {
        const sext = {word: 'sext.w', startColumn: 9, endColumn: 15};
        for (const column of [9, 13, 14, 15]) expect(at('        sext.w  a5,a5', column)).toEqual(sext);
    });

    it('finds nothing outside the opcode', () => {
        expect(at('        sext.w  a5,a5', 3)).toBeNull();
        expect(at('        sext.w  a5,a5', 17)).toBeNull();
    });

    it('ignores directives', () => {
        expect(at('        .word 1', 10)).toBeNull();
    });
});
