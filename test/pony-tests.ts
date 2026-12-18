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

import {PonyCompiler} from '../lib/compilers/pony.js';
import {LanguageKey} from '../types/languages.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from './utils.js';

describe('PonyCompiler', () => {
    const ce = makeCompilationEnvironment({languages: {pony: {id: 'pony' as LanguageKey}}});
    const makePony = (semver: string, supportsBinary = true) =>
        new PonyCompiler(makeFakeCompilerInfo({exe: '/dev/null', lang: 'pony', semver, supportsBinary}), ce);

    it('emits --pass asm for versions before 0.73', () => {
        const pony = makePony('0.67.0');
        const filters = {};
        pony.fixFiltersForCompiler(filters, [], [], {});
        expect(filters).toEqual({});
        expect(pony.optionsForFilter(filters, '/tmp/x/output.s')).toEqual(['-b', 'output', '--pass', 'asm']);
    });

    it('forces binary mode once --pass asm is gone', () => {
        for (const semver of ['0.73.0', 'nightly']) {
            const pony = makePony(semver);
            const filters = {};
            pony.fixFiltersForCompiler(filters, [], [], {});
            expect(filters).toEqual({binary: true});
            expect(pony.optionsForFilter(filters, '/tmp/x/output.s')).toEqual(['-b', 'output.s']);
            expect(pony.optionsForFilter(filters, '/tmp/x/output.s')).not.toContain('asm');
        }
    });

    it('names the linked binary with the CE .s path', () => {
        const pony = makePony('0.67.0');
        expect(pony.optionsForFilter({binary: true}, '/tmp/x/output.s')).toEqual(['-b', 'output.s']);
    });

    it('passes no library path flags, which ponyc rejects', () => {
        expect(makePony('0.78.2').getSharedLibraryPathsAsArguments()).toEqual([]);
    });
});
