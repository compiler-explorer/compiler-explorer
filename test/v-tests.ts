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

import {describe, expect, it} from 'vitest';

import {VCompiler} from '../lib/compilers/v.js';
import {CacheKey} from '../types/compilation/compilation.interfaces.js';
import {ParseFiltersAndOutputOptions} from '../types/features/filters.interfaces.js';
import {LanguageKey} from '../types/languages.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from './utils.js';

describe('VCompiler', () => {
    const languages = {v: {id: 'v' as LanguageKey}};
    const compiler = new VCompiler(
        makeFakeCompilerInfo({exe: '/fake/v', lang: languages.v.id, handoffLanguage: 'c'}),
        makeCompilationEnvironment({languages}),
    );
    const keyFor = (options: string[]) => ({options, backendOptions: {}}) as unknown as CacheKey;

    it("names each request's output file after its own backend", () => {
        expect(compiler.getOutputFilename('/tmp/x', 'output', keyFor(['-b', 'js']))).toEqual(
            path.join('/tmp/x', 'output.js'),
        );
        expect(compiler.getOutputFilename('/tmp/x', 'output', keyFor([]))).toEqual(path.join('/tmp/x', 'output.c'));
        expect(compiler.getOutputFilename('/tmp/x', 'output', keyFor(['-native']))).toEqual(
            path.join('/tmp/x', 'output'),
        );
    });

    it('hands on only C output', async () => {
        const handoff = await (compiler as any).getHandoff(
            {code: 0, compilationOptions: ['-b', 'js']},
            'output.js',
            {},
        );
        expect(handoff).toEqual({error: 'Only C output (the default -b c) can be handed on'});
    });

    it('disassembles wasm and native output', () => {
        const filters = {libraryCode: true} as ParseFiltersAndOutputOptions;
        compiler.fixFiltersForCompiler(filters, ['-b', 'wasm'], [], {});
        expect(filters).toEqual({binaryObject: true, libraryCode: false});
        expect(compiler.optionsForFilter({labels: true}, 'output.wasm', ['-b', 'wasm'])).toContain('-g');

        for (const native of [['-b', 'native'], ['-native']]) {
            const nativeFilters = {libraryCode: true} as ParseFiltersAndOutputOptions;
            compiler.fixFiltersForCompiler(nativeFilters, native, [], {});
            expect(nativeFilters).toEqual({binaryObject: true, libraryCode: false});
        }

        const cFilters = {libraryCode: true} as ParseFiltersAndOutputOptions;
        compiler.fixFiltersForCompiler(cFilters, [], [], {});
        expect(cFilters).toEqual({libraryCode: true});
    });
});
