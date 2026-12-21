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

import {H0Compiler} from '../lib/compilers/h0.js';
import type {LanguageKey} from '../types/languages.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, makeFakeParseFiltersAndOutputOptions} from './utils.js';

function makeCompiler() {
    const lang = 'h0' as LanguageKey;
    const env = makeCompilationEnvironment({languages: {h0: {id: lang}}});
    return new H0Compiler(makeFakeCompilerInfo({exe: '/dev/null', lang}), env);
}

describe('H0', () => {
    it('builds the source to the output file with user options last', () => {
        const compiler = makeCompiler();
        const args = compiler.prepareArguments(
            ['--with', 'std/num.h0'],
            makeFakeParseFiltersAndOutputOptions({}),
            {},
            '/tmp/x/example.h0',
            '/tmp/x/output',
            [],
            [],
        );
        expect(args).toEqual(['build', '/tmp/x/example.h0', '-o', '/tmp/x/output', '--with', 'std/num.h0']);
    });

    it('only accepts the Linux target', () => {
        const compiler = makeCompiler();
        for (const opts of [[], ['--target', 'linux']]) expect(compiler.checkOptions(opts)).toBeNull();
        for (const opts of [['--target', 'win'], ['--target'], ['--target', 'linux', '--target', 'win']])
            expect(compiler.checkOptions(opts)).toBeTruthy();
    });
});
