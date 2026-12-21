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

import fs from 'node:fs/promises';
import path from 'node:path';

import {beforeAll, describe, expect, it} from 'vitest';

import {UpstreamCompile} from '../lib/base-compiler.js';
import {KokaCompiler} from '../lib/compilers/koka.js';
import {UnprocessedExecResult} from '../types/execution/execution.interfaces.js';
import {LanguageKey} from '../types/languages.interfaces.js';
import {
    makeCompilationEnvironment,
    makeFakeCompilerInfo,
    makeFakeParseFiltersAndOutputOptions,
    newTempDir,
} from './utils.js';

describe('Koka compiler', () => {
    let koka: KokaCompiler;
    const dirPath = path.join('tmp', 'compiler-explorer-compiler-xyz');

    beforeAll(() => {
        const ce = makeCompilationEnvironment({languages: {koka: {id: 'koka', extensions: ['.kk']}}});
        koka = new KokaCompiler(makeFakeCompilerInfo({exe: '/dev/null', lang: 'koka' as LanguageKey}), ce);
    });

    it('runs its probes outside the Compiler Explorer directory', () => {
        expect(koka.getDefaultExecOptions().createAndUseTempDir).toBe(true);
    });

    it('reads the assembly Koka writes for the example module', () => {
        expect(koka.getOutputFilename(dirPath)).toEqual(path.join(dirPath, 'example.s'));
    });

    it('builds the executable under the output base name', () => {
        expect(koka.getExecutableFilename(dirPath, 'output')).toEqual(path.join(dirPath, 'output'));
    });

    it('compiles a library and keeps the assembly when not linking', () => {
        const outputFilename = koka.getOutputFilename(dirPath);
        expect(koka.optionsForFilter(makeFakeParseFiltersAndOutputOptions({}), outputFilename)).toEqual([
            '-v0',
            '--builddir=' + dirPath,
            '--outputdir=' + dirPath,
            '--library',
            '--ccopts=-save-temps=obj',
            '--ccopts=-g0',
        ]);
    });

    it('links an executable for a binary build', () => {
        const outputFilename = koka.getExecutableFilename(dirPath, 'output');
        expect(koka.optionsForFilter(makeFakeParseFiltersAndOutputOptions({binary: true}), outputFilename)).toEqual([
            '-v0',
            '--builddir=' + dirPath,
            '--outputdir=' + dirPath,
            '-o',
            outputFilename,
        ]);
    });

    describe('diagnostics', () => {
        const inputFilename = path.join(dirPath, 'example.kk');

        function parse(stdout: string) {
            const result = {code: 1, stdout, stderr: ''} as UnprocessedExecResult;
            return koka.processExecutionResult(result, inputFilename).stdout;
        }

        it('finds the line and column of an error', () => {
            const [line] = parse(inputFilename + '(2, 7): type error: identifier nn cannot be found');
            expect(line.tag).toMatchObject({
                line: 2,
                column: 7,
                text: 'type error: identifier nn cannot be found',
            });
        });

        it('finds the line and column when the file name is relative', () => {
            const [line] = parse('example.kk(12, 3): warning: unused variable');
            expect(line.tag).toMatchObject({file: 'example.kk', line: 12, column: 3, text: 'warning: unused variable'});
        });

        it('leaves other output alone', () => {
            const [line] = parse('println(1, 2)');
            expect(line.text).toEqual('println(1, 2)');
            expect(line.tag).toBeUndefined();
        });
    });

    it("hands on the module's C and header, with the other modules' C as extra units and their headers unseen", async () => {
        const ce = makeCompilationEnvironment({languages: {koka: {id: 'koka', extensions: ['.kk']}}});
        const info = {exe: '/dev/null', lang: 'koka' as LanguageKey, handoffLanguage: 'c'};
        const upstream = new KokaCompiler(makeFakeCompilerInfo(info), ce);
        const dir = newTempDir();
        for (const file of ['example.c', 'example.h', 'example.s', 'std_core.c', 'std_core.h'])
            await fs.writeFile(path.join(dir, file), file);
        const asUpstream: UpstreamCompile = {};
        const handoff = await (upstream as any).getHandoff(
            {code: 0, dirPath: dir},
            path.join(dir, 'example.s'),
            {},
            asUpstream,
        );
        expect(handoff).toEqual({
            lang: 'c',
            mainFile: 'example.c',
            files: [
                {filename: 'example.c', contents: 'example.c'},
                {filename: 'example.h', contents: 'example.h'},
            ],
            extraUnits: ['std_core.c'],
            extraUnitsDigest: expect.any(String),
        });
        expect(asUpstream.extraUnits?.map(unit => unit.filename)).toEqual(['std_core.c', 'std_core.h']);
    });
});
