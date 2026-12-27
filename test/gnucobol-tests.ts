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

import {beforeAll, describe, expect, it, vi} from 'vitest';

import {CompilationEnvironment} from '../lib/compilation-env.js';
import {GnuCobolCompiler} from '../lib/compilers/gnucobol.js';
import type {CompilationResult} from '../types/compilation/compilation.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, newTempDir} from './utils.js';

const languages = {
    cobol: {id: 'cobol'},
} as const;

describe('GnuCOBOL control flow graph function order', () => {
    let ce: CompilationEnvironment;
    let compiler: GnuCobolCompiler;

    beforeAll(() => {
        ce = makeCompilationEnvironment({languages});
        compiler = new GnuCobolCompiler(makeFakeCompilerInfo({exe: '/opt/gnucobol/bin/cobc', lang: 'cobol'}), ce);
    });

    function orderFor(names: string[]) {
        const cfg = Object.fromEntries(names.map(name => [name, {nodes: [], edges: []}]));
        const result = {code: 0, cfg} as unknown as CompilationResult;
        return Object.keys(compiler.postCompilationPreCacheHook(result).cfg!);
    }

    it('should put the program body before the entry wrapper', () => {
        expect(orderFor(['hello:', 'hello_:', 'hello_module_init:'])).toEqual([
            'hello_:',
            'hello:',
            'hello_module_init:',
        ]);
    });

    it('should put the program body before main when building an executable', () => {
        expect(orderFor(['main:', 'hello:', 'hello_:', 'hello_module_init:'])).toEqual([
            'hello_:',
            'main:',
            'hello:',
            'hello_module_init:',
        ]);
    });

    it('should keep the relative order of several program bodies', () => {
        expect(
            orderFor(['my__prog:', 'my__prog_:', 'my__prog_module_init:', 'sub1:', 'sub1_:', 'sub1_module_init:']),
        ).toEqual(['my__prog_:', 'sub1_:', 'my__prog:', 'my__prog_module_init:', 'sub1:', 'sub1_module_init:']);
    });

    it('should leave an already correct order unchanged', () => {
        expect(orderFor(['hello_:', 'hello:'])).toEqual(['hello_:', 'hello:']);
    });

    it('should not move a trailing underscore function without a matching wrapper', () => {
        expect(orderFor(['bar:', 'foo_:'])).toEqual(['bar:', 'foo_:']);
    });

    it('should accept a result without a control flow graph', () => {
        const result = {code: 0} as unknown as CompilationResult;
        expect(compiler.postCompilationPreCacheHook(result)).toBe(result);
    });
});

describe('GnuCOBOL hand-off', () => {
    it('has cobc write its C again, apart, and hands it on with its two headers', async () => {
        const info = {exe: '/opt/gnucobol/bin/cobc', lang: 'cobol' as const, handoffLanguage: 'c'};
        const compiler = new GnuCobolCompiler(makeFakeCompilerInfo(info), makeCompilationEnvironment({languages}));
        const dir = newTempDir();
        const outputFilename = path.join(dir, 'output.s');
        const exec = vi.spyOn(compiler, 'exec').mockImplementation(async (_exe, args) => {
            const main = args[args.indexOf('-o') + 1];
            for (const file of [main, `${main}.h`, `${main}.l.h`]) await fs.writeFile(file, path.basename(file));
            return {code: 0} as any;
        });
        const compilationOptions = ['-o', outputFilename, '-S', '-free', 'example.cob'];
        const handoff = await (compiler as any).getHandoff(
            {code: 0, dirPath: dir, compilationOptions},
            outputFilename,
            {},
        );
        const main = path.join(dir, 'handoff', 'example.c');
        expect(exec.mock.calls[0][1]).toEqual(['-o', main, '-C', '-free', 'example.cob']);
        expect(handoff.files.map((file: {filename: string}) => file.filename)).toEqual([
            'example.c',
            'example.c.h',
            'example.c.l.h',
        ]);
    });
});
