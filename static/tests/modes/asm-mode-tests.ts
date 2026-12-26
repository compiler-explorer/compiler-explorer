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

import '../../modes/asm-mode.js';

/** Each line's tokens as [text, type], with the language suffix and whitespace-only tokens dropped. */
function tokens(source: string): [string, string][][] {
    const lines = source.split('\n');
    return monaco.editor
        .tokenize(source, 'asm')
        .map((row, index) =>
            row
                .map((token, i): [string, string] => [
                    lines[index].slice(token.offset, row[i + 1]?.offset),
                    token.type.replace(/\.asm$/, ''),
                ])
                .filter(([text]) => text.trim() !== ''),
        );
}

describe('asm mode', () => {
    it('does not open a string at a lone backtick in a SASS label reference', () => {
        const rows = tokens(
            [' EXIT ', '.L_x_0:', ' BRA `(.L_x_0) ', '.L_x_2:', 'add(int*, int):', ' MOV R1, c[0x0][0x20] '].join('\n'),
        );
        expect(rows[2]).toEqual([
            ['BRA', 'keyword'],
            ['`', 'operator'],
            ['(', 'delimiter.parenthesis'],
            ['.L_x_0', 'type.identifier'],
            [')', 'delimiter.parenthesis'],
        ]);
        expect(rows[3]).toEqual([['.L_x_2:', 'type.identifier']]);
        expect(rows[4]).toEqual([['add(int*, int):', 'type.identifier']]);
        expect(rows[5][0]).toEqual(['MOV', 'keyword']);
    });

    it("does not count an escaped '' as the closing quote of a backtick string", () => {
        const rows = tokens([" BRA `(.L_x_0) ; ''", '\tret\t0'].join('\n'));
        expect(rows[0][1]).toEqual(['`', 'operator']);
        expect(rows[1][0]).toEqual(['ret', 'keyword']);
    });

    it('still reads an MSVC backtick string after an opcode', () => {
        const rows = tokens(["\tlea\trcx, OFFSET FLAT:`string'", '\tret\t0'].join('\n'));
        expect(rows[0].slice(-3)).toEqual([
            ['`', 'string.backtick'],
            ['string', 'string'],
            ["'", 'string.backtick'],
        ]);
        expect(rows[1][0]).toEqual(['ret', 'keyword']);
    });

    it('still reads an MSVC backtick string at the start of a line', () => {
        const rows = tokens(["`string', 00H", '\tret\t0'].join('\n'));
        expect(rows[0].slice(0, 3)).toEqual([
            ['`', 'string.backtick'],
            ['string', 'string'],
            ["'", 'string.backtick'],
        ]);
        expect(rows[1][0]).toEqual(['ret', 'keyword']);
    });

    it('does not let an unterminated backtick at the start of a line swallow the next line', () => {
        const rows = tokens(['`(.L_x_0)', '\tret\t0'].join('\n'));
        expect(rows[0][0]).toEqual(['`', 'operator']);
        expect(rows[0].some(([, type]) => type.startsWith('string'))).toBe(false);
        expect(rows[1][0]).toEqual(['ret', 'keyword']);
    });

    it('reads an ARM relocation operator after a # as an operand, not a comment', () => {
        const rows = tokens(['\tldr\tx26, [x21, #:lo12:.LANCHOR0]', '\tmovw\tr3, #:lower16:.LC0'].join('\n'));
        expect(rows[0].slice(-5)).toEqual([
            ['#:', 'operator'],
            ['lo12', 'type.identifier'],
            [':', 'operator'],
            ['.LANCHOR0', 'type.identifier'],
            [']', 'delimiter.square'],
        ]);
        expect(rows[1].slice(-4)).toEqual([
            ['#:', 'operator'],
            ['lower16', 'type.identifier'],
            [':', 'operator'],
            ['.LC0', 'type.identifier'],
        ]);
    });

    it('still reads a # at the end of a line as a comment', () => {
        const rows = tokens('\tmov\tx0, 1 # set x0');
        expect(rows[0].slice(-1)).toEqual([['# set x0', 'comment']]);
    });

    it('reads backslashes and doubled quotes in MASM data definitions literally', () => {
        const rows = tokens(
            ["$SG1 DB        'C', 00H, '\\', 0aH, 'it''s'", "        DB      '\\', 00H", '\tret\t0'].join('\n'),
        );
        expect(rows).toEqual([
            [
                ['$SG1', 'type.identifier'],
                ['DB', 'keyword'],
                ["'C'", 'string'],
                [',', 'operator'],
                ['00H', 'number.hex'],
                [',', 'operator'],
                ["'\\'", 'string'],
                [',', 'operator'],
                ['0aH', 'number.hex'],
                [',', 'operator'],
                ["'it''s'", 'string'],
            ],
            [
                ['DB', 'keyword'],
                ["'\\'", 'string'],
                [',', 'operator'],
                ['00H', 'number.hex'],
            ],
            [
                ['ret', 'keyword'],
                ['0', 'number'],
            ],
        ]);
    });

    it('does not take a colon in an MSVC string for the end of a label', () => {
        const rows = tokens(["$SG1 DB        'Value: %d', 0aH, 00H", '\tret\t0'].join('\n'));
        expect(rows[0].slice(0, 3)).toEqual([
            ['$SG1', 'type.identifier'],
            ['DB', 'keyword'],
            ["'Value: %d'", 'string'],
        ]);
        expect(rows[1][0]).toEqual(['ret', 'keyword']);
    });

    it('does not take a comment that mentions DB or PROC for a definition', () => {
        for (const line of ["; note DB 'x'", '; foo PROC', '# note DB 1', '// note DB 1']) {
            expect(tokens(line)).toEqual([[[line, 'comment']]]);
        }
        expect(tokens('foo PROC ; note DB 1')[0]).toEqual([
            ['foo', 'type.identifier'],
            ['PROC', 'keyword'],
            ['; note DB 1', 'comment'],
        ]);
    });
});
