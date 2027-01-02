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

import {beforeAll, describe, expect, it} from 'vitest';

import {BadcCompiler} from '../lib/compilers/index.js';
import type {ParseFiltersAndOutputOptions} from '../types/features/filters.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from './utils.js';

const languages = {c: {id: 'c'}} as const;

describe('badc', () => {
    let compiler: BadcCompiler;

    beforeAll(() => {
        const info = makeFakeCompilerInfo({
            exe: '/opt/compiler-explorer/badc/badx',
            lang: languages.c.id,
            remote: {target: 'foo', path: 'bar', cmakePath: 'cmake', basePath: '/'},
            supportsBinary: true,
            supportsBinaryObject: true,
        });
        compiler = new BadcCompiler(info, makeCompilationEnvironment({languages}));
    });

    function fixedFilters(filters: Partial<ParseFiltersAndOutputOptions>, options: string[] = []) {
        const fixed = {...filters} as ParseFiltersAndOutputOptions;
        compiler.fixFiltersForCompiler(fixed, options, [], {});
        return fixed;
    }

    it('shows assembly from an object file', () => {
        expect(fixedFilters({}, ['-O'])).toMatchObject({binaryObject: true});
    });

    it('links when asked for a binary', () => {
        expect(fixedFilters({binary: true}).binaryObject).toBeFalsy();
    });

    it('does not disassemble preprocessed source', () => {
        expect(fixedFilters({}, ['-E']).binaryObject).toBeFalsy();
    });
});
