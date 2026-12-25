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

import {isCompletionTrigger, type LspCompletionItem, toMonacoCompletion} from '../clangd-client.js';

const wordRange = {startLineNumber: 4, startColumn: 3, endLineNumber: 4, endColumn: 3};

function edit(startCharacter: number, newText: string): LspCompletionItem {
    const range = {start: {line: 3, character: startCharacter}, end: {line: 3, character: 2}};
    return {label: ' px', filterText: 'px', textEdit: {range, newText}};
}

describe('clangd completions', () => {
    it('uses the range that clangd gives', () => {
        const item = toMonacoCompletion(edit(2, 'px'), wordRange, 's.');
        expect(item).toMatchObject({label: 'px', insertText: 'px', filterText: 'px', range: wordRange});
    });

    it('can replace the dot after a pointer', () => {
        const item = toMonacoCompletion(edit(1, '->px'), wordRange, 'p.');
        expect(item).toMatchObject({
            insertText: '->px',
            filterText: '.px',
            range: {startLineNumber: 4, startColumn: 2, endLineNumber: 4, endColumn: 3},
        });
    });

    it('falls back to the label and the current word', () => {
        const item = toMonacoCompletion({label: 'size'}, wordRange, 's.');
        expect(item).toMatchObject({insertText: 'size', filterText: 'size', range: wordRange});
    });
});

describe('clangd completion triggers', () => {
    it.each([
        ['std:', ':', false],
        ['std::', ':', true],
        ['a >', '>', false],
        ['p->', '>', true],
        ['v.', '.', true],
        ['ve', undefined, true],
    ])('%s typed with %s', (text, character, expected) => {
        expect(isCompletionTrigger(text, character)).toBe(expected);
    });
});
