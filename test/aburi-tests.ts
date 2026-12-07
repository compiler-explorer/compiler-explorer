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

import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {BaseCompiler} from '../lib/base-compiler.js';
import {AburiCompiler} from '../lib/compilers/aburi.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, makeFakeParseFiltersAndOutputOptions} from './utils.js';

const languages = {'c++': {id: 'c++'}};

describe('Aburi IR generation', () => {
    let compiler: AburiCompiler;
    let superGenerateIR: ReturnType<typeof vi.spyOn>;

    beforeEach(() => {
        const ce = makeCompilationEnvironment({languages, doCache: false});
        compiler = new AburiCompiler(makeFakeCompilerInfo({exe: 'aburi', lang: 'c++', ldPath: [], libPath: []}), ce);
        superGenerateIR = vi.spyOn(BaseCompiler.prototype, 'generateIR').mockResolvedValue({code: 0, asm: []});
    });

    afterEach(() => vi.restoreAllMocks());

    async function irOptionsFor(options: string[]): Promise<string[]> {
        await compiler.generateIR(
            '/tmp/example.ab',
            options,
            {} as any,
            false,
            makeFakeParseFiltersAndOutputOptions({}),
        );
        return superGenerateIR.mock.calls[0][1] as string[];
    }

    it('sends the IR to its own path and drops -S', async () => {
        expect(await irOptionsFor(['-S', '-g', '-o', '/tmp/output.s', '/tmp/example.ab'])).toEqual([
            '-g',
            '-o',
            '/tmp/example.ll',
            '/tmp/example.ab',
        ]);
    });

    it('removes a user -o and its value', async () => {
        expect(await irOptionsFor(['-S', '-g', '-o', '/tmp/output.s', '-O2', '-o', 'mine', '/tmp/example.ab'])).toEqual(
            ['-g', '-o', '/tmp/example.ll', '-O2', '/tmp/example.ab'],
        );
    });

    it('does not modify the caller options', async () => {
        const options = ['-S', '-o', '/tmp/output.s', '-o', 'mine'];
        await irOptionsFor(options);
        expect(options).toEqual(['-S', '-o', '/tmp/output.s', '-o', 'mine']);
    });
});
