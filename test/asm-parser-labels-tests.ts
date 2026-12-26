// Copyright (c) 2025, Compiler Explorer Authors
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

import {AsmParser} from '../lib/parsers/asm-parser.js';
import {ParsedAsmResultLine} from '../types/asmresult/asmresult.interfaces.js';

describe('AsmParser labels', () => {
    const parser = new AsmParser();

    describe('findUsedLabels', () => {
        it('should accept labels that start with $ in MIPS assembly', () => {
            expect(parser.findUsedLabels(['$label1:', '    b $label1'])).toContain('$label1');
        });

        it('should not take $ as part of a label in other assembly', () => {
            const labels = parser.findUsedLabels(['label1:', '    mov $label1, %eax']);
            expect(labels).toContain('label1');
            expect(labels).not.toContain('$label1');
        });
    });

    describe('getUsedLabelsInLine', () => {
        it('should extract labels from instruction line', () => {
            const line = '    mov rax, label1';
            const result = parser.getUsedLabelsInLine(line);
            expect(result).toHaveLength(2);
            expect(result[0].name).toBe('rax');
            expect(result[1].name).toBe('label1');
        });

        it('should handle lines with comments', () => {
            const line = '    mov rax, label1 ; comment';
            const result = parser.getUsedLabelsInLine(line);
            expect(result).toHaveLength(2);
            expect(result[0].name).toBe('rax');
            expect(result[1].name).toBe('label1');
        });

        it('should return empty array for label definition', () => {
            const line = 'label1:';
            const result = parser.getUsedLabelsInLine(line);
            expect(result).toHaveLength(0);
        });
    });

    describe('removeLabelsWithoutDefinition', () => {
        it('should remove labels without definitions', () => {
            const asm: ParsedAsmResultLine[] = [
                {
                    text: 'mov rax, label1',
                    source: null,
                    labels: [
                        {name: 'label1', range: {startCol: 10, endCol: 16}},
                        {name: 'undefined_label', range: {startCol: 18, endCol: 32}},
                    ],
                },
            ];
            const labelDefinitions = {label1: 1};

            parser.removeLabelsWithoutDefinition(asm, labelDefinitions);

            expect(asm[0].labels).toHaveLength(1);
            expect(asm[0].labels![0].name).toBe('label1');
        });
    });
});
