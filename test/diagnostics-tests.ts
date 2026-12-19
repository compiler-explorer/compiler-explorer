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

import {Readable} from 'node:stream';

import {describe, expect, it} from 'vitest';

import {
    CE_DEFAULT_PROBLEM_MATCHERS,
    createDiagnosticExtractor,
    createProblemMatcherExtractor,
    createSarifExtractor,
    DEFAULT_DIAGNOSTIC_EXTRACTOR_SPEC,
    DiagnosticStream,
    defineJsonToSarifMapper,
    diagnosticToResultLineTag,
    enrichResultLinesWithDiagnostics,
    GCC_PROBLEM_MATCHER,
    isSarifLog,
    MSVC_PROBLEM_MATCHER,
    parseProblemLocation,
    parseSarifDocument,
    RUSTC_PROBLEM_MATCHER,
    readJsonField,
    rustcJsonDiagnosticStream,
    sanitizeHttpsUrl,
    TSC_PROBLEM_MATCHER,
} from '../lib/diagnostics/index.js';
import {Diagnostic, DiagnosticSeverity, ProblemMatcher} from '../types/diagnostics/diagnostics.interfaces.js';

describe('Diagnostics streaming & extractors', () => {
    describe('SARIF 2.1.0 extractor', () => {
        const sampleSarif = {
            version: '2.1.0',
            runs: [
                {
                    tool: {
                        driver: {
                            name: 'GNU C++',
                            rules: [
                                {
                                    id: '-Wunused-variable',
                                    helpUri: 'https://gcc.gnu.org/onlinedocs/gcc/Warning-Options.html',
                                    defaultConfiguration: {level: 'warning'},
                                },
                                {
                                    id: 'E001',
                                    helpUri: 'javascript:alert(1)',
                                    messageStrings: {
                                        default: {text: "undeclared identifier '{0}'"},
                                    },
                                },
                            ],
                        },
                    },
                    originalUriBaseIds: {
                        SRCROOT: {uri: 'file:///tmp/ce/'},
                    },
                    results: [
                        {
                            ruleId: '-Wunused-variable',
                            level: 'warning',
                            message: {text: "unused variable 'x'"},
                            locations: [
                                {
                                    physicalLocation: {
                                        artifactLocation: {uri: 'example.cpp', uriBaseId: 'SRCROOT'},
                                        region: {startLine: 4, startColumn: 9, endLine: 4, endColumn: 10},
                                    },
                                },
                            ],
                            relatedLocations: [
                                {
                                    physicalLocation: {
                                        artifactLocation: {uri: 'example.cpp', uriBaseId: 'SRCROOT'},
                                        region: {startLine: 2, startColumn: 5},
                                    },
                                    message: {text: 'in function foo'},
                                },
                            ],
                            fixes: [
                                {
                                    description: {text: 'Remove unused variable'},
                                    artifactChanges: [
                                        {
                                            artifactLocation: {uri: 'example.cpp', uriBaseId: 'SRCROOT'},
                                            replacements: [
                                                {
                                                    deletedRegion: {
                                                        startLine: 4,
                                                        startColumn: 5,
                                                        endLine: 4,
                                                        endColumn: 15,
                                                    },
                                                    insertedContent: {text: ''},
                                                },
                                            ],
                                        },
                                    ],
                                },
                            ],
                        },
                        {
                            ruleId: 'E001',
                            level: 'error',
                            message: {id: 'default', arguments: ['bar']},
                            locations: [
                                {
                                    physicalLocation: {
                                        artifactLocation: {uri: 'file:///tmp/ce/example.cpp'},
                                        region: {startLine: 7, startColumn: 12},
                                    },
                                },
                            ],
                        },
                        {
                            ruleId: 'SUPPRESSED',
                            level: 'error',
                            message: {text: 'suppressed error'},
                            suppressions: [{status: 'accepted'}],
                        },
                    ],
                },
            ],
        };

        it('parses SARIF 2.1.0 runs, spans, related locations, fixes, and enforces https-only helpUri', () => {
            const diagnostics = parseSarifDocument(sampleSarif, {inputFilename: '/tmp/ce/example.cpp'});
            expect(diagnostics).toHaveLength(2);

            expect(diagnostics[0]).toEqual({
                severity: DiagnosticSeverity.Warning,
                message: "unused variable 'x'",
                location: {file: 'example.cpp', line: 4, column: 9, endLine: 4, endColumn: 10},
                code: {
                    value: '-Wunused-variable',
                    url: 'https://gcc.gnu.org/onlinedocs/gcc/Warning-Options.html',
                },
                source: 'GNU C++',
                origin: 'sarif',
                related: [{file: 'example.cpp', line: 2, column: 5, message: 'in function foo'}],
                fixes: [
                    {
                        title: 'Remove unused variable',
                        edits: [{file: 'example.cpp', line: 4, column: 5, endLine: 4, endColumn: 15, replacement: ''}],
                    },
                ],
            });

            // Rejects javascript: URL while preserving code value and interpolated message
            expect(diagnostics[1]).toEqual({
                severity: DiagnosticSeverity.Error,
                message: "undeclared identifier 'bar'",
                location: {file: 'example.cpp', line: 7, column: 12},
                code: {value: 'E001'},
                source: 'GNU C++',
                origin: 'sarif',
            });
        });

        it('streams SARIF split across arbitrary chunks and ignores surrounding C++ snippets', () => {
            const payload = `    {\n        int unclosed = 1;\n${JSON.stringify(sampleSarif, null, 2)}\ntrailing stderr line\n`;
            const extractor = createSarifExtractor({inputFilename: '/tmp/ce/example.cpp'});
            const emitted: Diagnostic[] = [];

            for (let i = 0; i < payload.length; i += 17) {
                emitted.push(...extractor.push(payload.slice(i, i + 17)));
            }
            emitted.push(...extractor.flush());

            expect(emitted).toHaveLength(2);
            expect(emitted[0].code?.value).toBe('-Wunused-variable');
            expect(emitted[1].code?.value).toBe('E001');
        });

        it('rejects non-https URLs in sanitizeHttpsUrl', () => {
            expect(sanitizeHttpsUrl('https://example.com/docs')).toBe('https://example.com/docs');
            expect(sanitizeHttpsUrl('http://example.com/docs')).toBeUndefined();
            expect(sanitizeHttpsUrl('javascript:alert(1)')).toBeUndefined();
            expect(sanitizeHttpsUrl('data:text/html,hi')).toBeUndefined();
            expect(sanitizeHttpsUrl('file:///etc/passwd')).toBeUndefined();
        });
    });

    describe('VS Code Problem Matcher extractor', () => {
        it('parses VS Code location capture group variants', () => {
            expect(parseProblemLocation('12')).toEqual({line: 12});
            expect(parseProblemLocation('12,5')).toEqual({line: 12, column: 5});
            expect(parseProblemLocation('(12,5)')).toEqual({line: 12, column: 5});
            expect(parseProblemLocation('12:5-18')).toEqual({line: 12, column: 5, endLine: 12, endColumn: 18});
            expect(parseProblemLocation('12,5,14,9')).toEqual({line: 12, column: 5, endLine: 14, endColumn: 9});
            expect(parseProblemLocation('12:5-14:9')).toEqual({line: 12, column: 5, endLine: 14, endColumn: 9});
        });

        it('matches GCC, Clang, MSVC, and TypeScript diagnostics including ANSI escape codes', () => {
            const stream = new DiagnosticStream(
                {
                    kind: 'problem-matcher',
                    matcher: [GCC_PROBLEM_MATCHER, MSVC_PROBLEM_MATCHER, TSC_PROBLEM_MATCHER],
                },
                {inputFilename: '/app/example.cpp'},
            );
            const raw = [
                '\x1b[1m/app/example.cpp:10:5:\x1b[0m \x1b[35mwarning:\x1b[0m unused variable [-Wunused-variable]',
                '/app/example.cpp:12:1: error: expected ; before }',
                '/app/example.cpp(15,8): error C2065: undeclared identifier',
                '/app/example.cpp(20,3): note: see previous definition',
                'index.ts(4,12): error TS2322: Type string is not assignable to number.',
            ].join('\n');

            const diags = stream.parseText(raw);
            expect(diags).toHaveLength(5);
            expect(diags[0]).toMatchObject({
                severity: DiagnosticSeverity.Warning,
                message: 'unused variable',
                code: {value: '-Wunused-variable'},
                location: {file: 'example.cpp', line: 10, column: 5},
                origin: 'problem-matcher',
            });
            expect(diags[1]).toMatchObject({
                severity: DiagnosticSeverity.Error,
                location: {file: 'example.cpp', line: 12, column: 1},
            });
            expect(diags[2]).toMatchObject({
                severity: DiagnosticSeverity.Error,
                code: {value: 'C2065'},
                location: {file: 'example.cpp', line: 15, column: 8},
            });
            expect(diags[3]).toMatchObject({
                severity: DiagnosticSeverity.Note,
                location: {file: 'example.cpp', line: 20, column: 3},
            });
            expect(diags[4]).toMatchObject({
                severity: DiagnosticSeverity.Error,
                code: {value: 'TS2322'},
                location: {file: 'index.ts', line: 4, column: 12},
            });
        });

        it('supports multi-line patterns across chunk boundaries ($rustc)', () => {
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

        it('supports multi-line looping patterns (loop: true)', () => {
            const eslintLikeMatcher: ProblemMatcher = {
                owner: 'linter',
                pattern: [
                    {regexp: '^([^\\s].*\\.ts)$', file: 1},
                    {
                        regexp: '^\\s+(\\d+):(\\d+)\\s+(error|warning)\\s+(.+?)\\s{2,}(\\S+)$',
                        line: 1,
                        column: 2,
                        severity: 3,
                        message: 4,
                        code: 5,
                        loop: true,
                    },
                ],
            };
            const text = [
                'src/foo.ts',
                '  12:4  error  Unexpected var  no-var',
                '  18:1  warning  Missing semi  semi',
                'src/bar.ts',
                '   3:7  error  Unused x  no-unused-vars',
            ].join('\n');

            const diags = new DiagnosticStream({kind: 'problem-matcher', matcher: eslintLikeMatcher}).parseText(text);
            expect(diags).toHaveLength(3);
            expect(diags[0]).toMatchObject({
                source: 'linter',
                severity: DiagnosticSeverity.Error,
                location: {file: 'src/foo.ts', line: 12, column: 4},
                code: {value: 'no-var'},
                message: 'Unexpected var',
            });
            expect(diags[1]).toMatchObject({
                severity: DiagnosticSeverity.Warning,
                location: {file: 'src/foo.ts', line: 18, column: 1},
                code: {value: 'semi'},
            });
            expect(diags[2]).toMatchObject({
                severity: DiagnosticSeverity.Error,
                location: {file: 'src/bar.ts', line: 3, column: 7},
                code: {value: 'no-unused-vars'},
            });
        });
    });

    describe('Stream function extractors', () => {
        it('yields rustc --error-format=json diagnostics incrementally across chunks', () => {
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

        it('supports arbitrary custom stream functions and async chunk streams', async () => {
            async function* asyncChunks(): AsyncGenerator<string> {
                yield '<source>:2:3: warning: unused [-Wunused]\n';
                yield '<source>:5:1: error: boom\n';
            }

            const stream = new DiagnosticStream(DEFAULT_DIAGNOSTIC_EXTRACTOR_SPEC);
            const collected: Diagnostic[] = [];
            for await (const d of stream.parseAsyncChunks(asyncChunks())) {
                collected.push(d);
            }
            expect(collected).toHaveLength(2);
            expect(collected[0].severity).toBe(DiagnosticSeverity.Warning);
            expect(collected[1].severity).toBe(DiagnosticSeverity.Error);

            const customStream = new DiagnosticStream({
                kind: 'stream-fn',
                source: 'my-tool',
                parse: function* (chunks) {
                    const text = Array.from(chunks).join('');
                    for (const line of text.split('\n')) {
                        if (line.startsWith('ERR ')) {
                            yield {
                                severity: DiagnosticSeverity.Error,
                                message: line.slice(4),
                                location: {line: 1},
                            };
                        }
                    }
                },
            });
            const customDiags = customStream.parseText('OK\nERR bad token\n');
            expect(customDiags).toEqual([
                {
                    severity: DiagnosticSeverity.Error,
                    message: 'bad token',
                    location: {line: 1},
                    source: 'my-tool',
                    origin: 'stream',
                },
            ]);
        });
    });

    describe('Composite extractor & ResultLine bridge', () => {
        it('deduplicates diagnostics across extractors and bridges cleanly to ResultLineTag', () => {
            const extractor = createDiagnosticExtractor(
                {
                    kind: 'composite',
                    extractors: [
                        {kind: 'problem-matcher', matcher: CE_DEFAULT_PROBLEM_MATCHERS},
                        {kind: 'problem-matcher', matcher: GCC_PROBLEM_MATCHER},
                    ],
                },
                {inputFilename: '/app/example.cpp'},
            );
            const diags = [
                ...extractor.push('/app/example.cpp:3:4: error: invalid conversion [-fpermissive]\n'),
                ...extractor.flush(),
            ];
            expect(diags).toHaveLength(1);

            const tag = diagnosticToResultLineTag(diags[0]);
            expect(tag).toEqual({
                severity: DiagnosticSeverity.Error,
                text: 'invalid conversion [-fpermissive]',
                line: 3,
                column: 4,
                file: 'example.cpp',
            });

            const enriched = enrichResultLinesWithDiagnostics([{text: 'raw line'}], diags);
            expect(enriched[0].tag).toEqual(tag);
        });
    });

    describe('JsonToSarifMapper declarative field-mapping trait', () => {
        it('maps nested JSON object records (e.g. static analyser output) directly to SARIF 2.1.0 and Diagnostics', () => {
            const mapper = defineJsonToSarifMapper({
                toolName: 'my-analyser',
                records: 'issues',
                message: ['message', 'text'],
                severity: 'sev',
                severityMap: {critical: 'error', minor: 'warning'},
                code: 'ruleKey',
                codeUrlTemplate: 'https://rules.example.com/{code}',
                location: {
                    file: 'file',
                    line: 'startLine',
                    column: 'startCol',
                    endLine: 'endLine',
                    endColumn: 'endCol',
                },
                related: {
                    items: 'parts',
                    file: 'file',
                    line: 'line',
                    column: 'col',
                    message: 'note',
                },
                fixes: {
                    items: 'quickfixes',
                    title: 'label',
                    edits: 'changes',
                    edit: {
                        file: 'file',
                        line: 'line',
                        column: 'col',
                        endLine: 'endLine',
                        endColumn: 'endCol',
                        replacement: 'replace',
                    },
                },
            });

            const payload = {
                issues: [
                    {
                        ruleKey: 'S100',
                        sev: 'critical',
                        text: 'null dereference',
                        file: '/app/example.cpp',
                        startLine: 8,
                        startCol: 5,
                        endLine: 8,
                        endCol: 10,
                        parts: [{file: '/app/example.cpp', line: 4, col: 3, note: 'assigned null here'}],
                        quickfixes: [
                            {
                                label: 'Guard pointer',
                                changes: [
                                    {
                                        file: '/app/example.cpp',
                                        line: 8,
                                        col: 5,
                                        endLine: 8,
                                        endCol: 10,
                                        replace: 'if (p) *p',
                                    },
                                ],
                            },
                        ],
                    },
                ],
            };

            const sarif = mapper.toSarif(payload);
            expect(isSarifLog(sarif)).toBe(true);
            expect(sarif.runs?.[0]?.tool?.driver?.name).toBe('my-analyser');
            expect(sarif.runs?.[0]?.tool?.driver?.rules).toEqual([
                {id: 'S100', helpUri: 'https://rules.example.com/S100'},
            ]);

            const stream = new DiagnosticStream(mapper.toExtractorSpec(), {inputFilename: '/app/example.cpp'});
            const diags = stream.parseText(JSON.stringify(payload));
            expect(diags).toHaveLength(1);
            expect(diags[0]).toEqual({
                severity: DiagnosticSeverity.Error,
                message: 'null dereference',
                location: {file: 'example.cpp', line: 8, column: 5, endLine: 8, endColumn: 10},
                code: {value: 'S100', url: 'https://rules.example.com/S100'},
                source: 'my-analyser',
                origin: 'sarif',
                related: [{file: 'example.cpp', line: 4, column: 3, message: 'assigned null here'}],
                fixes: [
                    {
                        title: 'Guard pointer',
                        edits: [
                            {
                                file: 'example.cpp',
                                line: 8,
                                column: 5,
                                endLine: 8,
                                endColumn: 10,
                                replacement: 'if (p) *p',
                            },
                        ],
                    },
                ],
            });
        });

        it('streams NDJSON records with predicate filtering (`when`) and `primaryWhen` span selection across chunks', () => {
            const mapper = defineJsonToSarifMapper({
                toolName: 'json-compiler',
                when: {field: 'kind', equals: 'diag'},
                message: 'msg',
                severity: 'level',
                code: 'code.id',
                location: {
                    from: 'spans',
                    primaryWhen: 'primary',
                    file: 'path',
                    line: 'line',
                    column: 'col',
                },
            });

            const raw = [
                JSON.stringify({kind: 'phase', name: 'parse'}),
                JSON.stringify({
                    kind: 'diag',
                    level: 'warning',
                    code: {id: 'W42'},
                    msg: 'shadowed binding',
                    spans: [
                        {path: '/app/example.rs', line: 1, col: 5, primary: false},
                        {path: '/app/example.rs', line: 6, col: 9, primary: true},
                    ],
                }),
            ].join('\n');

            const extractor = createDiagnosticExtractor(
                {kind: 'json-sarif', mapper},
                {inputFilename: '/app/example.rs'},
            );
            const emitted: Diagnostic[] = [];
            for (let i = 0; i < raw.length; i += 23) {
                emitted.push(...extractor.push(raw.slice(i, i + 23)));
            }
            emitted.push(...extractor.flush());

            expect(emitted).toHaveLength(1);
            expect(emitted[0]).toMatchObject({
                severity: DiagnosticSeverity.Warning,
                message: 'shadowed binding',
                code: {value: 'W42'},
                source: 'json-compiler',
                origin: 'sarif',
                location: {file: 'example.rs', line: 6, column: 9},
            });
        });

        it('blocks prototype traversal in readJsonField', () => {
            expect(readJsonField({a: 1}, '__proto__.toString')).toBeUndefined();
            expect(readJsonField({a: 1}, 'constructor.name')).toBeUndefined();
            expect(readJsonField({a: 1}, 'prototype')).toBeUndefined();
        });

        it('recovers from non-JSON bracket/quote lines and rejects non-numeric line strings', () => {
            const mapper = defineJsonToSarifMapper({
                toolName: 'tool',
                message: 'msg',
                location: {file: 'file', line: 'line'},
            });
            const raw = [
                '[note] compiler banner with "unclosed quote',
                '    {',
                '        int x = "also unclosed;',
                JSON.stringify({file: 'a.cpp', line: '12abc', msg: 'bad line int'}),
                JSON.stringify({file: 'a.cpp', line: 9, msg: 'recovered diagnostic'}),
            ].join('\n');

            const diags = new DiagnosticStream(mapper.toExtractorSpec()).parseText(raw);
            expect(diags).toHaveLength(2);
            expect(diags[0].location).toBeUndefined();
            expect(diags[1]).toMatchObject({
                message: 'recovered diagnostic',
                location: {file: 'a.cpp', line: 9},
            });
        });
    });

    describe('Node & Web streaming APIs', () => {
        it('streams diagnostics through Node Transform and fromReadable across split UTF-8 Buffer boundaries', async () => {
            const line = Buffer.from('<source>:4:2: error: invalid token “λ” [-Winvalid]\n', 'utf8');
            // Split right inside a multi-byte UTF-8 sequence
            const splitPoint = line.indexOf(0xce);
            const chunks = [line.subarray(0, splitPoint + 1), line.subarray(splitPoint + 1)];

            const stream = new DiagnosticStream(DEFAULT_DIAGNOSTIC_EXTRACTOR_SPEC);

            // Node Transform (objectMode)
            const viaTransform: Diagnostic[] = [];
            const transform = stream.createNodeTransform();
            Readable.from(chunks).pipe(transform);
            for await (const diag of transform) {
                viaTransform.push(diag as Diagnostic);
            }
            expect(viaTransform).toHaveLength(1);
            expect(viaTransform[0].message).toBe('invalid token “λ”');
            expect(viaTransform[0].code).toEqual({value: '-Winvalid'});

            // fromReadable AsyncGenerator
            const viaReadable: Diagnostic[] = [];
            for await (const diag of stream.fromReadable(Readable.from(chunks))) {
                viaReadable.push(diag);
            }
            expect(viaReadable).toEqual(viaTransform);
        });

        it('streams diagnostics through Web TransformStream and async-stream-fn', async () => {
            const stream = new DiagnosticStream(DEFAULT_DIAGNOSTIC_EXTRACTOR_SPEC);
            const source = new ReadableStream<string>({
                start(controller) {
                    controller.enqueue('<source>:1:1: warning: first ');
                    controller.enqueue('warning [-Wfirst]\n<source>:2:3: error: second\n');
                    controller.close();
                },
            });

            const received: Diagnostic[] = [];
            const reader = source.pipeThrough(stream.createWebTransform()).getReader();
            while (true) {
                const {done, value} = await reader.read();
                if (done) break;
                received.push(value);
            }
            expect(received).toHaveLength(2);
            expect(received[0].severity).toBe(DiagnosticSeverity.Warning);
            expect(received[1].severity).toBe(DiagnosticSeverity.Error);

            const asyncStream = new DiagnosticStream({
                kind: 'async-stream-fn',
                source: 'async-tool',
                parse: async function* (chunks) {
                    for await (const chunk of chunks) {
                        if (chunk.trim()) {
                            yield {severity: DiagnosticSeverity.Error, message: chunk.trim(), location: {line: 1}};
                        }
                    }
                },
            });
            async function* gen() {
                yield 'first failure\n';
                yield 'second failure\n';
            }
            const asyncOut: Diagnostic[] = [];
            for await (const d of asyncStream.parseAsyncChunks(gen())) {
                asyncOut.push(d);
            }
            expect(asyncOut.map(d => [d.source, d.message])).toEqual([
                ['async-tool', 'first failure'],
                ['async-tool', 'second failure'],
            ]);
        });
    });
});
