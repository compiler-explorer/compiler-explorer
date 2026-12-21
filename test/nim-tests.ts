// Copyright (c) 2019, Bastien Penavayre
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

import {unwrap} from '../lib/assert.js';
import {UpstreamCompile} from '../lib/base-compiler.js';
import {CompilationEnvironment} from '../lib/compilation-env.js';
import {NimCompiler} from '../lib/compilers/nim.js';
import {LanguageKey} from '../types/languages.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, newTempDir} from './utils.js';

const languages = {
    nim: {id: 'nim' as LanguageKey},
};

describe('Nim', () => {
    let ce: CompilationEnvironment;
    const info = {
        exe: '/dev/null',
        remote: {
            target: 'foo',
            path: 'bar',
            cmakePath: 'cmake',
            basePath: '/',
        },
        lang: languages.nim.id,
    };

    beforeAll(() => {
        ce = makeCompilationEnvironment({languages});
    });

    it('Nim should not allow --run/-r parameter', () => {
        const compiler = new NimCompiler(makeFakeCompilerInfo(info), ce);
        expect(compiler.filterUserOptions(['c', '--run', '--something'])).toEqual(['c', '--something']);
        expect(compiler.filterUserOptions(['cpp', '-r', '--something'])).toEqual(['cpp', '--something']);
    });

    it('Nim compile to Cpp if not asked otherwise', () => {
        const compiler = new NimCompiler(makeFakeCompilerInfo(info), ce);
        expect(compiler.filterUserOptions([])).toEqual(['compile']);
        expect(compiler.filterUserOptions(['badoption'])).toEqual(['compile', 'badoption']);
        expect(compiler.filterUserOptions(['js'])).toEqual(['js']);
    });

    it("hands on its C files, and maps the main file's lines through nim's file macros", async () => {
        const compiler = new NimCompiler(makeFakeCompilerInfo({...info, handoffLanguage: 'c'}), ce);
        const dir = newTempDir();
        const output = path.join(dir, 'output.s');
        await fs.mkdir(`${output}.cache`);
        const source = path.join(dir, 'example.nim');
        await fs.writeFile(
            `${output}.cache/@mexample.nim.c`,
            `#define FX_0 "/opt/nim/lib/system.nim"\n#define FX_1 "${source}"\n#line 3 FX_1\nx;\n#line 9 FX_0\ny;\n`,
        );
        await fs.writeFile(`${output}.cache/@psystem.nim.c`, 'int s;\n');
        await fs.writeFile(`${output}.cache/@mexample.nim.c.o`, '');
        const asUpstream: UpstreamCompile = {};
        const handoff = await (compiler as any).getHandoff(
            {code: 0, dirPath: dir, compilationOptions: ['compile'], inputFilename: source},
            output,
            {binary: true},
            asUpstream,
        );
        expect(handoff).toEqual({
            lang: 'c',
            mainFile: '@mexample.nim.c',
            files: [
                {
                    filename: '@mexample.nim.c',
                    contents:
                        '#define FX_0 "/opt/nim/lib/system.nim"\n#define FX_1 "example.nim"\n#line 3 FX_1\nx;\n#line 9 FX_0\ny;\n',
                },
            ],
            extraUnits: ['@psystem.nim.c'],
            extraUnitsDigest: expect.any(String),
            lineSources: {file: 'example.nim', lines: [null, null, 3, 3, null, null]},
        });
        // Not in the result, but a chain's compile of it can have them.
        expect(asUpstream.extraUnits).toEqual([{filename: '@psystem.nim.c', contents: 'int s;\n'}]);
        expect(
            await (compiler as any).getHandoff(
                {code: 0, dirPath: dir, compilationOptions: ['js'], inputFilename: source},
                output,
                {},
            ),
        ).toEqual({error: 'Only C output can be handed on'});
    });

    it('links only when building an executable', () => {
        const compiler = new NimCompiler(makeFakeCompilerInfo(info), ce);
        const compileOptions = compiler.optionsForFilter({binary: true, execute: false}, 'output.s');
        expect(compileOptions).toContain('--nolinking');
        expect(compileOptions).toContain('-o:output.s');

        const buildOptions = compiler.optionsForFilter({binary: true, execute: true}, 'output.s');
        expect(buildOptions).not.toContain('--nolinking');
        expect(buildOptions).toContain('-o:output.s');
        expect(buildOptions).toContain('--nimcache:output.s.cache');
    });

    it('test getCacheFile from possible user-options', () => {
        const compiler = new NimCompiler(makeFakeCompilerInfo(info), ce);
        const input = 'test.min';
        const folder = path.join('/', 'tmp/');
        const expected = {
            cpp: folder + '@m' + input + '.cpp.o',
            c: folder + '@m' + input + '.c.o',
            objc: folder + '@m' + input + '.m.o',
        };

        for (const lang of ['cpp', 'c', 'objc']) {
            expect(unwrap(compiler.getCacheFile([lang], input, folder))).toEqual(expected[lang]);
        }

        expect(compiler.getCacheFile([], input, folder)).toBeNull();
        expect(compiler.getCacheFile(['js'], input, folder)).toBeNull();
    });
});
