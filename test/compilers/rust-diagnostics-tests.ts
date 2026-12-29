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

import {
    createRustcJsonExtractor,
    RUSTC_PROBLEM_MATCHER,
    rustcJsonDiagnosticStream,
} from '../../lib/compilers/rust-diagnostics.js';
import {
    canonicalizeProblemMatcherName,
    createProblemMatcherExtractor,
    DiagnosticStream,
    getProblemMatcherByName,
} from '../../lib/diagnostics/index.js';
import {Diagnostic, DiagnosticSeverity} from '../../types/diagnostics/diagnostics.interfaces.js';

describe('Rust diagnostics', () => {
    it('registers $rustc and rustc alias in the problem-matcher registry', () => {
        expect(canonicalizeProblemMatcherName('$rustc')).toBe('$rustc');
        expect(canonicalizeProblemMatcherName('rustc')).toBe('$rustc');
        expect(getProblemMatcherByName('$rustc')).toEqual([RUSTC_PROBLEM_MATCHER]);
        expect(getProblemMatcherByName('rustc')).toEqual([RUSTC_PROBLEM_MATCHER]);
    });

    it('extracts multi-line rustc diagnostics across chunk boundaries', () => {
        const extractor = createProblemMatcherExtractor(RUSTC_PROBLEM_MATCHER, {
            inputFilename: '/app/example.rs',
        });
        const chunks = [
            'error[E0382]: borrow of mo',
            'ved value: `x`\n  --> /app/exa',
            'mple.rs:5:20\nwarning: unused var\n  --> /app/example.rs:2:9\n',
        ];
        const out: Diagnostic[] = [];
        for (const c of chunks) out.push(...extractor.push(c));
        out.push(...extractor.flush());

        expect(out).toHaveLength(2);
        expect(out[0]).toMatchObject({
            severity: DiagnosticSeverity.Error,
            code: {value: 'E0382'},
            message: 'borrow of moved value: `x`',
            location: {file: 'example.rs', line: 5, column: 20},
        });
        expect(out[1]).toMatchObject({
            severity: DiagnosticSeverity.Warning,
            message: 'unused var',
            location: {file: 'example.rs', line: 2, column: 9},
        });
    });

    it('yields rustc --error-format=json diagnostics incrementally across chunks with related spans and fixes', () => {
        const record = JSON.stringify({
            $message_type: 'diagnostic',
            message: 'cannot find value `y` in this scope',
            code: {code: 'E0425', explanation: null},
            level: 'error',
            spans: [
                {
                    file_name: '/app/example.rs',
                    line_start: 3,
                    line_end: 3,
                    column_start: 13,
                    column_end: 14,
                    is_primary: true,
                    label: 'not found in this scope',
                },
                {
                    file_name: '/app/example.rs',
                    line_start: 2,
                    line_end: 2,
                    column_start: 9,
                    column_end: 10,
                    is_primary: false,
                    label: 'similarly named local `x` defined here',
                },
            ],
            children: [
                {
                    message: 'a local variable with a similar name exists',
                    level: 'help',
                    spans: [
                        {
                            file_name: '/app/example.rs',
                            line_start: 3,
                            line_end: 3,
                            column_start: 13,
                            column_end: 14,
                            suggested_replacement: 'x',
                        },
                    ],
                },
            ],
        });
        const summary = JSON.stringify({
            $message_type: 'diagnostic',
            message: 'aborting due to 1 previous error',
            code: null,
            level: 'error',
            spans: [],
            children: [],
        });

        const stream = new DiagnosticStream(
            {kind: 'stream-fn', parse: rustcJsonDiagnosticStream},
            {inputFilename: '/app/example.rs'},
        );
        const chunks = [record.slice(0, 80), `${record.slice(80)}\n${summary}\n`];
        const diags = Array.from(stream.parseChunks(chunks));

        expect(diags).toHaveLength(1);
        expect(diags[0]).toEqual({
            severity: DiagnosticSeverity.Error,
            message: 'cannot find value `y` in this scope',
            location: {file: 'example.rs', line: 3, column: 13, endLine: 3, endColumn: 14},
            code: {
                value: 'E0425',
                url: 'https://doc.rust-lang.org/error_codes/E0425.html',
            },
            source: 'rustc',
            origin: 'stream',
            related: [
                {
                    file: 'example.rs',
                    line: 2,
                    column: 9,
                    endLine: 2,
                    endColumn: 10,
                    message: 'similarly named local `x` defined here',
                },
            ],
            fixes: [
                {
                    title: 'a local variable with a similar name exists',
                    edits: [
                        {
                            file: 'example.rs',
                            line: 3,
                            column: 13,
                            endLine: 3,
                            endColumn: 14,
                            replacement: 'x',
                        },
                    ],
                },
            ],
            lineIndex: 0,
        });
    });

    it('emits rustc JSON records immediately on push without waiting for flush', () => {
        const extractor = createRustcJsonExtractor({inputFilename: '/app/example.rs'}, 'rustc 1.85');
        const line = JSON.stringify({
            $message_type: 'diagnostic',
            message: 'unused variable',
            level: 'warning',
            spans: [{file_name: '/app/example.rs', line_start: 1, column_start: 5, is_primary: true}],
        });

        expect(extractor.push(line.slice(0, 20))).toEqual([]);
        const emitted = extractor.push(`${line.slice(20)}\n`);
        expect(emitted).toHaveLength(1);
        expect(emitted[0]).toMatchObject({
            severity: DiagnosticSeverity.Warning,
            message: 'unused variable',
            source: 'rustc 1.85',
            location: {file: 'example.rs', line: 1, column: 5},
        });
        expect(extractor.flush()).toEqual([]);
    });
});
