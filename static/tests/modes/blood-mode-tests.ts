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

import '../../modes/blood-mode.js';

function tokenLines(source: string): [string, string][][] {
    const lines = source.split('\n');
    return monaco.editor
        .tokenize(source, 'blood')
        .map((row, lineIndex) =>
            row
                .map((token, i): [string, string] => [
                    lines[lineIndex].slice(token.offset, row[i + 1]?.offset),
                    token.type.replace(/\.blood$/, ''),
                ])
                .filter(([text]) => text.trim() !== ''),
        );
}

describe('blood mode', () => {
    it('tokenizes a function', () => {
        expect(tokenLines('pub fn square(num: u64) -> u64 {')[0]).toEqual([
            ['pub', 'keyword'],
            ['fn', 'keyword'],
            ['square', 'entity.name.function'],
            ['(', 'delimiter.parenthesis'],
            ['num', 'identifier'],
            [':', 'delimiter'],
            ['u64', 'keyword.type'],
            [')', 'delimiter.parenthesis'],
            ['->', 'operator'],
            ['u64', 'keyword.type'],
            ['{', 'delimiter.curly'],
        ]);
    });

    it('returns to the string after an interpolation with braces and strings of its own', () => {
        const [line] = tokenLines(`"a \${f("b", { x => x })} c" + d`);
        expect(line).toContainEqual(['f', 'identifier']);
        expect(line).toContainEqual([' c"', 'string']);
        expect(line.at(-1)).toEqual(['d', 'identifier']);
    });

    it('ends a raw string only at its own number of hashes', () => {
        const [line] = tokenLines('r##"a "# $b"## c');
        expect(line).toEqual([
            ['r##"a "# $b"##', 'string'],
            ['c', 'identifier'],
        ]);
    });

    it('takes the block words for names elsewhere', () => {
        expect(tokenLines('race { }')[0][0]).toEqual(['race', 'keyword']);
        expect(tokenLines('race + 1')[0][0]).toEqual(['race', 'identifier']);
    });

    it('ends a block string at a line that starts with its quotes', () => {
        const lines = tokenLines('x = """\n  "hi" $name\n  """\nlet');
        expect(lines[1]).toContainEqual(['$name', 'variable']);
        expect(lines[3]).toEqual([['let', 'keyword']]);
    });
});
