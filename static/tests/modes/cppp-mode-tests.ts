// Copyright (c) 2026, Compiler Explorer Authors
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     Redistributions of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//     Redistributions in binary form must reproduce the above copyright
//     notice, this list of conditions and the following disclaimer in the
//     documentation and/or other materials provided with the distribution.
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

import * as monaco from 'monaco-editor';
import {describe, expect, it} from 'vitest';

import '../../modes/cppp-mode.js';
import '../../modes/nc-mode.js';

/** A line's tokens as [text, type], with the language suffix and whitespace-only tokens dropped. */
function tokens(line: string, language = 'cppp'): [string, string][] {
    const [row] = monaco.editor.tokenize(line, language);
    return row
        .map((token, i): [string, string] => [
            line.slice(token.offset, row[i + 1]?.offset),
            token.type.replace(/\.cpp$/, ''),
        ])
        .filter(([text]) => text.trim() !== '');
}

describe('cppp mode attributes', () => {
    it.each(['"is the word using highlighted?"', '"see https://example.com"', '"a[b[0]] is slow"'])(
        'reads %s as a string',
        text => {
            expect(tokens(`[[nodiscard(${text})]] int test();`)).toEqual([
                ['[[nodiscard', 'annotation'],
                ['(', 'delimiter.parenthesis'],
                [text, 'string'],
                [')', 'delimiter.parenthesis'],
                [']]', 'annotation'],
                ['int', 'keyword.int'],
                ['test', 'identifier'],
                ['()', 'delimiter.parenthesis'],
                [';', 'delimiter'],
            ]);
        },
    );

    it('does not end a string at an escaped quote', () => {
        expect(tokens(String.raw`[[deprecated("a \" using")]]`).slice(2, 5)).toEqual([
            ['"a ', 'string'],
            [String.raw`\"`, 'string.escape'],
            [' using"', 'string'],
        ]);
    });

    it('reads strings in C attributes too, with C keywords', () => {
        const row = tokens('[[deprecated("see https://example.com")]] int class;', 'nc');
        expect(row).toContainEqual(['"see https://example.com"', 'string']);
        expect(row).toContainEqual(['int', 'keyword.int']);
        expect(row).toContainEqual(['class', 'identifier']);
    });

    it('still highlights keywords outside strings', () => {
        expect(tokens('[[using gnu: hot]]')).toContainEqual(['using', 'keyword']);
        expect(tokens('[[alignas(8)]]')).toContainEqual(['alignas', 'keyword']);
    });
});
