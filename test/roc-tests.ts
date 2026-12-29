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

import path from 'node:path';

import {afterEach, describe, expect, it, vi} from 'vitest';

import {getCompilerTypeByKey} from '../lib/compilers/index.js';
import {RocCompiler} from '../lib/compilers/roc.js';
import type {ExecutionOptionsWithEnv} from '../types/compilation/compilation.interfaces.js';
import type {UnprocessedExecResult} from '../types/execution/execution.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../types/features/filters.interfaces.js';
import {DiagnosticSeverity} from '../types/resultline/resultline.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, newTempDir} from './utils.js';

function makeCompiler() {
    const environment = makeCompilationEnvironment({languages: {roc: {id: 'roc'}}});
    return new RocCompiler(
        makeFakeCompilerInfo({
            id: 'roc',
            lang: 'roc',
            compilerType: 'roc',
            exe: '/opt/compiler-explorer/roc/roc',
            supportsBinary: true,
        }),
        environment,
    );
}

function makeExecResult(code = 0, stdout = '', stderr = ''): UnprocessedExecResult {
    return {
        code,
        okToCache: true,
        filenameTransform: filename => filename,
        stdout,
        stderr,
        execTime: 0,
        timedOut: false,
        truncated: false,
    };
}

afterEach(() => vi.restoreAllMocks());

describe('Roc compiler', () => {
    it('is registered as the roc compiler type', () => {
        expect(getCompilerTypeByKey('roc')).toBe(RocCompiler);
    });

    it('forces binary mode and builds with --no-cache and --output', () => {
        const compiler = makeCompiler();
        const filters: ParseFiltersAndOutputOptions = {};
        compiler.fixFiltersForCompiler(filters, [], [], {});
        expect(filters.binary).toBe(true);

        const outputPath = compiler.getOutputFilename('/tmp/ce-roc', 'output');
        expect(outputPath).toBe(path.join('/tmp/ce-roc', 'output.s'));

        const filterOpts: ParseFiltersAndOutputOptions = {};
        expect(compiler.optionsForFilter(filterOpts, outputPath)).toEqual([
            'build',
            '--no-cache',
            `--output=${outputPath}`,
        ]);
        expect(filterOpts.binary).toBe(true);
    });

    it('filters unsafe CLI arguments while preserving build flags', () => {
        const compiler = makeCompiler();
        expect(
            compiler.filterUserOptions(['--opt=dev', '--watch', '--no-cache', '--output=/tmp/evil', '--specialize=no']),
        ).toEqual(['--opt=dev', '--no-cache', '--specialize=no']);
    });

    it('sets writable HOME inside the build directory', async () => {
        const compiler = makeCompiler();
        const workDir = newTempDir();
        const inputFilename = path.join(workDir, 'example.roc');
        const callerEnv = {PATH: '/usr/bin'};
        const execSpy = vi.spyOn(compiler, 'exec').mockImplementation(async (_exe, _args, execOptions) => {
            expect(execOptions.customCwd).toBe(workDir);
            expect(execOptions.env?.HOME).toBe(workDir);
            return makeExecResult(0, '0 errors and 0 warnings found');
        });

        const result = await compiler.runCompiler(
            '/opt/compiler-explorer/roc/roc',
            ['build', '--no-cache', `--output=${path.join(workDir, 'output')}`, inputFilename],
            inputFilename,
            {env: callerEnv} as ExecutionOptionsWithEnv,
        );

        expect(result.code).toBe(0);
        expect(execSpy).toHaveBeenCalledOnce();
        expect(callerEnv).toEqual({PATH: '/usr/bin'});
    });

    it('tags diagnostic headers with their position', () => {
        const stderr = [
            '── ✗ type mismatch ──────────────────── example.roc:5:18',
            '',
            'This string literal is being used where a non-string type is needed.',
            '── ● unused variable ────────────────── example.roc:2:5',
            '── ✗ missing method ─────────────────── Foo.roc:3:11',
            '── 2 errors and 1 warning ───────────── example.roc',
        ].join('\n');

        const result = makeCompiler().processExecutionResult(makeExecResult(1, '', stderr), '/tmp/ce-roc/example.roc');

        expect(result.stderr.map(line => line.tag)).toEqual([
            {file: 'example.roc', line: 5, column: 18, text: 'type mismatch', severity: DiagnosticSeverity.Error},
            undefined,
            undefined,
            {file: 'example.roc', line: 2, column: 5, text: 'unused variable', severity: DiagnosticSeverity.Warning},
            {file: 'Foo.roc', line: 3, column: 11, text: 'missing method', severity: DiagnosticSeverity.Error},
            undefined,
        ]);
    });

    it.each([
        {exitCode: 0, expected: 0},
        {exitCode: 1, expected: 1},
        {exitCode: 2, expected: 0},
    ])('reports exit code $exitCode as $expected', async ({exitCode, expected}) => {
        const compiler = makeCompiler();
        vi.spyOn(compiler, 'exec').mockResolvedValue(makeExecResult(exitCode));

        const result = await compiler.runCompiler(
            '/opt/compiler-explorer/roc/roc',
            ['build'],
            path.join(newTempDir(), 'example.roc'),
            {env: {}} as ExecutionOptionsWithEnv,
        );

        expect(result.code).toBe(expected);
    });
});
