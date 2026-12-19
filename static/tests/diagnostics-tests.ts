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

import {CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import {DiagnosticSeverity} from '../../types/diagnostics/diagnostics.interfaces.js';
import {collectCompilationDiagnostics, countDiagnostics, sanitizeDiagnosticUrl} from '../diagnostics.js';

describe('Frontend diagnostics helpers', () => {
    it('enforces https-only diagnostic documentation URLs', () => {
        expect(sanitizeDiagnosticUrl('https://gcc.gnu.org/onlinedocs/')).toBe('https://gcc.gnu.org/onlinedocs/');
        expect(sanitizeDiagnosticUrl('http://example.com')).toBeUndefined();
        expect(sanitizeDiagnosticUrl('javascript:alert(1)')).toBeUndefined();
        expect(sanitizeDiagnosticUrl('data:text/html,x')).toBeUndefined();
    });

    it('unifies structured diagnostics with legacy ResultLine.tag fallback and deduplicates', () => {
        const result: CompilationResult = {
            code: 1,
            timedOut: false,
            stdout: [],
            stderr: [
                {
                    text: '<source>:4:5: error: bad assignment',
                    tag: {
                        file: 'example.cpp',
                        line: 4,
                        column: 5,
                        text: 'error: bad assignment',
                        severity: DiagnosticSeverity.Error,
                    },
                },
                {
                    text: '  --> <source>:4:5',
                    tag: {
                        file: 'example.cpp',
                        line: 4,
                        column: 5,
                        text: '',
                        severity: DiagnosticSeverity.Error,
                    },
                },
                {
                    text: '<source>:9:1: note: legacy note without structured entry',
                    tag: {
                        file: 'example.cpp',
                        line: 9,
                        column: 1,
                        text: 'note: legacy note without structured entry',
                        severity: DiagnosticSeverity.Note,
                    },
                },
            ],
            diagnostics: [
                {
                    severity: DiagnosticSeverity.Error,
                    message: 'bad assignment',
                    location: {file: 'example.cpp', line: 4, column: 5},
                    code: {value: '-fpermissive', url: 'javascript:alert(1)'},
                    origin: 'sarif',
                },
            ],
            tools: [
                {
                    id: 'clang-tidy',
                    name: 'clang-tidy',
                    code: 0,
                    stdout: [],
                    stderr: [],
                    diagnostics: [
                        {
                            severity: DiagnosticSeverity.Warning,
                            message: 'use auto',
                            location: {file: 'example.cpp', line: 2, column: 3},
                            code: {value: 'modernize-use-auto'},
                            origin: 'problem-matcher',
                        },
                    ],
                },
            ],
        };

        const collected = collectCompilationDiagnostics(result, 'g++ 16');
        expect(collected).toHaveLength(3);
        expect(collected[0]).toMatchObject({
            severity: DiagnosticSeverity.Error,
            message: 'bad assignment',
            code: {value: '-fpermissive'},
            source: 'g++ 16',
        });
        expect(collected[0].code?.url).toBeUndefined();
        expect(collected[1]).toMatchObject({
            severity: DiagnosticSeverity.Warning,
            source: 'clang-tidy',
        });
        expect(collected[2]).toMatchObject({
            severity: DiagnosticSeverity.Note,
            origin: 'legacy',
            location: {file: 'example.cpp', line: 9, column: 1},
        });

        expect(countDiagnostics(collected)).toEqual({errors: 1, warnings: 1, notes: 1, total: 3});
    });

    it('preserves distinct same-line errors and tool legacy tags when compiler diagnostics share the same line', () => {
        const result: CompilationResult = {
            code: 1,
            timedOut: false,
            stdout: [],
            stderr: [],
            diagnostics: [
                {
                    severity: DiagnosticSeverity.Error,
                    message: 'compiler error on line 4',
                    location: {file: 'example.cpp', line: 4, column: 2},
                    origin: 'problem-matcher',
                },
            ],
            tools: [
                {
                    id: 'sonar',
                    name: 'Sonar',
                    code: 0,
                    stdout: [
                        {
                            text: '4:2 sonar issue',
                            tag: {
                                file: 'example.cpp',
                                line: 4,
                                column: 2,
                                text: 'sonar issue',
                                severity: DiagnosticSeverity.Error,
                            },
                        },
                    ],
                    stderr: [],
                },
            ],
        };

        const collected = collectCompilationDiagnostics(result, 'g++ 16');
        expect(collected).toHaveLength(2);
        expect(collected.map(d => [d.source, d.message])).toEqual([
            ['g++ 16', 'compiler error on line 4'],
            ['Sonar', 'sonar issue'],
        ]);
    });
});
