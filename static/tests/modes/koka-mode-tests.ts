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

import * as monaco from 'monaco-editor';
import {describe, expect, it} from 'vitest';

import '../../modes/koka-mode.js';

function tokens(source: string): [string, string][] {
    const lines = source.split('\n');
    return monaco.editor
        .tokenize(source, 'koka')
        .flatMap((row, lineNo) =>
            row.map((token, i): [string, string] => [
                lines[lineNo].slice(token.offset, row[i + 1]?.offset),
                token.type.replace(/\.koka$/, ''),
            ]),
        )
        .filter(([text]) => text.trim() !== '');
}

describe('koka mode', () => {
    it('tokenizes keywords and dashed identifiers', () => {
        expect(tokens('pub fun sum-squares(xs : list<int>) : int')).toEqual([
            ['pub', 'keyword'],
            ['fun', 'keyword'],
            ['sum-squares', 'identifier'],
            ['(', 'delimiter.parenthesis'],
            ['xs', 'identifier'],
            [':', 'operator'],
            ['list', 'identifier'],
            ['<', 'operator'],
            ['int', 'identifier'],
            ['>', 'operator'],
            [')', 'delimiter.parenthesis'],
            [':', 'operator'],
            ['int', 'identifier'],
        ]);
    });

    it('keeps a minus between spaced operands as an operator', () => {
        expect(tokens('a - b')).toEqual([
            ['a', 'identifier'],
            ['-', 'operator'],
            ['b', 'identifier'],
        ]);
    });

    it('treats a trailing prime as part of the identifier', () => {
        expect(tokens("val x' = 'c'")).toEqual([
            ['val', 'keyword'],
            ["x'", 'identifier'],
            ['=', 'operator'],
            ["'c'", 'string'],
        ]);
    });

    it('marks constructors and types', () => {
        expect(tokens('Cons(x, Nil)')).toContainEqual(['Cons', 'constant']);
        expect(tokens('effect ask')).toEqual([
            ['effect', 'keyword'],
            ['ask', 'identifier'],
        ]);
        expect(tokens('Maybe')).toEqual([['Maybe', 'type.identifier']]);
    });

    it('nests block comments', () => {
        const kinds = tokens('/* a /* b */ c */ fun').map(([, type]) => type);
        expect(kinds.at(-1)).toEqual('keyword');
        expect(kinds.slice(0, -1).every(type => type === 'comment')).toBe(true);
    });

    it('ends a raw string only at the matching number of hashes', () => {
        expect(tokens('r#"say "hi""# fun').at(-1)).toEqual(['fun', 'keyword']);
        expect(tokens('r"no hashes" fun').at(-1)).toEqual(['fun', 'keyword']);
        expect(tokens('r##"a "# b"## fun').at(-1)).toEqual(['fun', 'keyword']);
        expect(tokens('r##"a "# fun').map(([, type]) => type)).not.toContain('keyword');
    });
});
