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

import {BaseCompiler} from '../lib/base-compiler.js';
import {CompilationEnvironment} from '../lib/compilation-env.js';
import {RustCompiler} from '../lib/compilers/rust.js';
import {DiagnosticExtractorSpec, parseProblemMatcherProperty} from '../lib/diagnostics/index.js';
import {executeDirect} from '../lib/exec.js';
import {ToolEnv} from '../lib/tooling/base-tool.interface.js';
import {BaseTool} from '../lib/tooling/base-tool.js';
import {DiagnosticSeverity} from '../types/diagnostics/diagnostics.interfaces.js';
import {UnprocessedExecResult} from '../types/execution/execution.interfaces.js';
import {ToolInfo} from '../types/tool.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from './utils.js';

class TestableCompiler extends BaseCompiler {
    customSpec?: DiagnosticExtractorSpec;

    protected override getDiagnosticExtractor(): DiagnosticExtractorSpec | undefined {
        return this.customSpec ?? super.getDiagnosticExtractor();
    }

    public runProcessExecutionResult(input: UnprocessedExecResult, inputFilename?: string) {
        return this.processExecutionResult(input, inputFilename);
    }
}

function makeExec(stderr: string, stdout = '', code = 1): UnprocessedExecResult {
    return {
        code,
        okToCache: true,
        filenameTransform: f => f,
        stdout,
        stderr,
        execTime: 10,
        timedOut: false,
        truncated: false,
    };
}

describe('Compiler & Tool diagnostic extraction integration', () => {
    const languages = {'c++': {id: 'c++'}, rust: {id: 'rust'}} as any;

    it('extracts SARIF 2.1.0 diagnostics when compiler.supportsSarif is true', () => {
        const ce = makeCompilationEnvironment({languages}) as unknown as CompilationEnvironment;
        const compiler = new TestableCompiler(
            makeFakeCompilerInfo({lang: 'c++', exe: '/usr/bin/g++', name: 'g++ 16', supportsSarif: true}),
            ce,
        );
        const sarif = JSON.stringify({
            version: '2.1.0',
            runs: [
                {
                    tool: {driver: {name: 'GNU C++'}},
                    results: [
                        {
                            ruleId: '-Wreturn-type',
                            level: 'error',
                            message: {text: 'no return statement in function returning non-void'},
                            locations: [
                                {
                                    physicalLocation: {
                                        artifactLocation: {uri: '/app/example.cpp'},
                                        region: {startLine: 3, startColumn: 1},
                                    },
                                },
                            ],
                        },
                    ],
                },
            ],
        });

        const result = compiler.runProcessExecutionResult(makeExec(sarif), '/app/example.cpp');
        expect(result.diagnostics).toHaveLength(1);
        expect(result.diagnostics?.[0]).toMatchObject({
            severity: DiagnosticSeverity.Error,
            message: 'no return statement in function returning non-void',
            code: {value: '-Wreturn-type'},
            origin: 'sarif',
            location: {file: 'example.cpp', line: 3, column: 1},
        });
    });

    it('skips SARIF parsing when supportsSarif is false and still extracts VS Code matcher diagnostics', () => {
        const ce = makeCompilationEnvironment({languages}) as unknown as CompilationEnvironment;
        const compiler = new TestableCompiler(
            makeFakeCompilerInfo({lang: 'c++', exe: '/usr/bin/g++', name: 'g++ 11', supportsSarif: false}),
            ce,
        );

        const result = compiler.runProcessExecutionResult(
            makeExec('/app/example.cpp:4:9: warning: unused variable [-Wunused-variable]\n'),
            '/app/example.cpp',
        );
        expect(compiler.compiler.supportsSarif).toBe(false);
        expect(result.diagnostics).toHaveLength(1);
        expect(result.diagnostics?.[0]).toMatchObject({
            severity: DiagnosticSeverity.Warning,
            code: {value: '-Wunused-variable'},
            origin: 'problem-matcher',
            location: {file: 'example.cpp', line: 4, column: 9},
        });
    });

    it('supports custom stream-fn extractor overrides on BaseCompiler', () => {
        const ce = makeCompilationEnvironment({languages}) as unknown as CompilationEnvironment;
        const compiler = new TestableCompiler(
            makeFakeCompilerInfo({lang: 'c++', exe: '/usr/bin/g++', name: 'custom'}),
            ce,
        );
        compiler.customSpec = {
            kind: 'stream-fn',
            parse: function* (chunks) {
                for (const line of Array.from(chunks).join('').split('\n')) {
                    const m = line.match(/^DIAG:(\d+):(.+)$/);
                    if (m) {
                        yield {
                            severity: DiagnosticSeverity.Error,
                            message: m[2],
                            location: {file: 'example.cpp', line: Number.parseInt(m[1], 10)},
                        };
                    }
                }
            },
        };

        const result = compiler.runProcessExecutionResult(makeExec('DIAG:9:custom failure\n'), '/app/example.cpp');
        expect(result.diagnostics).toHaveLength(1);
        expect(result.diagnostics?.[0]).toMatchObject({
            severity: DiagnosticSeverity.Error,
            message: 'custom failure',
            origin: 'stream',
            location: {file: 'example.cpp', line: 9},
        });
    });

    it('extracts structured diagnostics from RustCompiler for both JSON and human-readable output', () => {
        const ce = makeCompilationEnvironment({languages}) as unknown as CompilationEnvironment;
        const rustc = new RustCompiler(
            makeFakeCompilerInfo({lang: 'rust', exe: '/usr/bin/rustc', name: 'rustc 1.85', semver: '1.85.0'}),
            ce,
        );

        const jsonErr = JSON.stringify({
            $message_type: 'diagnostic',
            message: 'mismatched types',
            code: {code: 'E0308'},
            level: 'error',
            spans: [{file_name: '/app/example.rs', line_start: 2, column_start: 5, is_primary: true}],
        });
        const jsonResult = rustc.processExecutionResult(makeExec(`${jsonErr}\n`), '/app/example.rs');
        expect(jsonResult.diagnostics).toHaveLength(1);
        expect(jsonResult.diagnostics?.[0]).toMatchObject({
            severity: DiagnosticSeverity.Error,
            code: {value: 'E0308'},
            origin: 'stream',
            location: {file: 'example.rs', line: 2, column: 5},
        });

        const textResult = rustc.processExecutionResult(
            makeExec('warning[W001]: unused item\n  --> /app/example.rs:6:4\n'),
            '/app/example.rs',
        );
        expect(textResult.diagnostics).toHaveLength(1);
        expect(textResult.diagnostics?.[0]).toMatchObject({
            severity: DiagnosticSeverity.Warning,
            code: {value: 'W001'},
            origin: 'problem-matcher',
            location: {file: 'example.rs', line: 6, column: 4},
        });
    });

    it('extracts tool diagnostics without misparsing non-stderr source stdout', () => {
        const tool = new BaseTool(
            {
                id: 'clang-tidy',
                name: 'clang-tidy',
                exe: '/usr/bin/clang-tidy',
                options: [],
                exclude: [],
                compilerLanguage: 'c++',
            } as ToolInfo,
            {} as ToolEnv,
        );
        const res = tool.convertResult(
            makeExec('', 'example.cpp:5:3: warning: use auto [modernize-use-auto]\n', 0),
            '/app/example.cpp',
        );
        expect(res.diagnostics).toHaveLength(1);
        expect(res.diagnostics?.[0]).toMatchObject({
            severity: DiagnosticSeverity.Warning,
            code: {value: 'modernize-use-auto'},
            source: 'clang-tidy',
            location: {file: 'example.cpp', line: 5, column: 3},
        });
    });

    it('streams diagnostics live during executeDirect child process execution and via streamDiagnosticsFromReadable', async () => {
        const chunks: string[] = [];
        const execRes = await executeDirect(
            process.execPath,
            ['-e', 'process.stderr.write("<source>:7:3: error: live streamed failure\\n")'],
            {
                onStderrChunk: chunk => chunks.push(chunk),
            },
        );
        expect(execRes.code).toBe(0);
        expect(chunks.join('')).toContain('live streamed failure');

        const ce = makeCompilationEnvironment({languages}) as unknown as CompilationEnvironment;
        const compiler = new TestableCompiler(
            makeFakeCompilerInfo({lang: 'c++', exe: '/usr/bin/g++', name: 'g++ 16', supportsSarif: true}),
            ce,
        );
        const readable = Readable.from(['<source>:7:3: error: ', 'live streamed failure\n']);
        const streamed: unknown[] = [];
        for await (const d of compiler.streamDiagnosticsFromReadable(readable, '/app/example.cpp')) {
            streamed.push(d);
        }
        expect(streamed).toHaveLength(1);
        expect(streamed[0]).toMatchObject({
            severity: DiagnosticSeverity.Error,
            message: 'live streamed failure',
            location: {file: 'example.cpp', line: 7, column: 3},
        });
    });

    it('remaps sandboxed filenameTransform paths and enriches stdout/stderr independently without lineIndex collision', () => {
        const ce = makeCompilationEnvironment({languages}) as unknown as CompilationEnvironment;
        const compiler = new TestableCompiler(
            makeFakeCompilerInfo({lang: 'c++', exe: '/usr/bin/g++', name: 'g++ 16', supportsSarif: true}),
            ce,
        );

        const execInput = makeExec('plain stderr banner\n', '/app/example.cpp:5:2: warning: stdout warning [-Wfoo]\n');
        execInput.streamedDiagnostics = {
            stderr: [],
            stdout: [
                {
                    severity: DiagnosticSeverity.Warning,
                    message: 'stdout warning',
                    location: {file: '/app/example.cpp', line: 5, column: 2},
                    code: {value: '-Wfoo'},
                    origin: 'problem-matcher',
                    lineIndex: 0,
                },
            ],
        };

        const result = compiler.runProcessExecutionResult(execInput, '/app/example.cpp');
        // Stderr line 0 must NOT be corrupted by stdout diagnostic lineIndex 0
        expect(result.stderr[0].tag).toBeUndefined();
        expect(result.diagnostics).toHaveLength(1);
        expect(result.diagnostics?.[0].location?.file).toBe('example.cpp');
    });

    it('wires named and custom problemMatcher config from CompilerInfo through BaseCompiler', () => {
        const ce = makeCompilationEnvironment({languages}) as unknown as CompilationEnvironment;

        const msvcCompiler = new TestableCompiler(
            makeFakeCompilerInfo({
                lang: 'c++',
                exe: '/usr/bin/cl',
                name: 'MSVC',
                problemMatcher: parseProblemMatcherProperty('msvc', 'msvc'),
            }),
            ce,
        );
        const msvcRes = msvcCompiler.runProcessExecutionResult(
            makeExec('example.cpp(12,5): error C2065: undeclared identifier\nexample.cpp:9:1: error: gcc-style\n'),
            '/app/example.cpp',
        );
        // Only MSVC output matches; GCC output is ignored because problemMatcher narrowed matchers to $msCompile
        expect(msvcRes.diagnostics).toHaveLength(1);
        expect(msvcRes.diagnostics?.[0]).toMatchObject({
            severity: DiagnosticSeverity.Error,
            code: {value: 'C2065'},
            location: {file: 'example.cpp', line: 12, column: 5},
        });

        const customMatcher = parseProblemMatcherProperty(
            JSON.stringify({
                owner: 'mycc',
                pattern: [
                    {regexp: '^(ERROR|WARN) \\[(\\w+)\\]: (.+)$', severity: 1, code: 2, message: 3},
                    {regexp: '^  @ (.+):(\\d+):(\\d+)$', file: 1, line: 2, column: 3},
                ],
            }),
            'mycc',
        );
        const customCompiler = new TestableCompiler(
            makeFakeCompilerInfo({
                lang: 'c++',
                exe: '/usr/bin/mycc',
                name: 'MyCC',
                supportsSarif: true,
                problemMatcher: customMatcher,
            }),
            ce,
        );
        const customRes = customCompiler.runProcessExecutionResult(
            makeExec('WARN [W42]: shady cast\n  @ /app/example.cpp:8:3\n'),
            '/app/example.cpp',
        );
        expect(customRes.diagnostics).toHaveLength(1);
        expect(customRes.diagnostics?.[0]).toMatchObject({
            severity: DiagnosticSeverity.Warning,
            code: {value: 'W42'},
            message: 'shady cast',
            source: 'mycc',
            origin: 'problem-matcher',
            location: {file: 'example.cpp', line: 8, column: 3},
        });
    });

    it('honours configured problemMatcher on RustCompiler while keeping rustc JSON extraction', () => {
        const ce = makeCompilationEnvironment({languages}) as unknown as CompilationEnvironment;
        const rustc = new RustCompiler(
            makeFakeCompilerInfo({
                lang: 'rust',
                exe: '/usr/bin/rustc',
                name: 'rustc 1.85',
                semver: '1.85.0',
                problemMatcher: parseProblemMatcherProperty('$rustc', 'r1850'),
            }),
            ce,
        );
        const textRes = rustc.processExecutionResult(
            makeExec('error[E0382]: borrow of moved value\n  --> /app/example.rs:4:10\n'),
            '/app/example.rs',
        );
        expect(textRes.diagnostics).toHaveLength(1);
        expect(textRes.diagnostics?.[0]).toMatchObject({
            severity: DiagnosticSeverity.Error,
            code: {value: 'E0382'},
            location: {file: 'example.rs', line: 4, column: 10},
        });
    });
});
