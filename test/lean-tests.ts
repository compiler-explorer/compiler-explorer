// Copyright (c) 2018, Compiler Explorer Authors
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

import {CompilationEnvironment} from '../lib/compilation-env.js';
import {LeanCompiler} from '../lib/compilers/lean.js';
import {LanguageKey} from '../types/languages.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from './utils.js';

type Partition = {leanOptions: string[]; leancOptions: string[]};

describe('Lean option routing', () => {
    let compiler: LeanCompiler;

    beforeAll(() => {
        const env: CompilationEnvironment = makeCompilationEnvironment({
            languages: {lean: {id: 'lean' as LanguageKey}},
        });
        compiler = new LeanCompiler(makeFakeCompilerInfo({exe: '/dev/null', lang: 'lean' as LanguageKey}), env);
    });

    function partition(options: string[]): Partition {
        const partitionOptions = (compiler as any).partitionOptionsForSteps.bind(compiler);
        return partitionOptions(options, '/tmp/example.lean');
    }

    it('sends -D with a separate value to lean', () => {
        const result = partition(['--c=/tmp/out.c', '-D', 'maxRecDepth=2000', '/tmp/example.lean']);
        expect(result.leanOptions).toEqual(['--c=/tmp/out.c', '-D', 'maxRecDepth=2000', '/tmp/example.lean']);
        expect(result.leancOptions).toEqual([]);
    });

    it('sends joined -Dname=value to lean', () => {
        const result = partition(['-Dpp.all=true', '/tmp/example.lean']);
        expect(result.leanOptions).toEqual(['-Dpp.all=true', '/tmp/example.lean']);
        expect(result.leancOptions).toEqual([]);
    });

    it('keeps separate-value long options together with their value', () => {
        const result = partition(['--threads', '2', '--memory=512', '-j', '4', '--error', 'warning', '--json']);
        expect(result.leanOptions).toEqual([
            '--threads',
            '2',
            '--memory=512',
            '-j',
            '4',
            '--error',
            'warning',
            '--json',
        ]);
        expect(result.leancOptions).toEqual([]);
    });

    it('does not take a following argument for --timeout', () => {
        const result = partition(['--timeout', '-O3']);
        expect(result.leanOptions).toEqual(['--timeout']);
        expect(result.leancOptions).toEqual(['-O3']);
    });

    it('still sends C compiler flags to leanc', () => {
        const result = partition(['-O3', '-march=native', '-MD', '-lm', '-D', 'x=1', '--stats']);
        expect(result.leanOptions).toEqual(['-D', 'x=1', '--stats']);
        expect(result.leancOptions).toEqual(['-O3', '-march=native', '-MD', '-lm']);
    });
});
