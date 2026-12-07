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

    // Real requests look like: --c=<out>, user options, input file.
    function partition(userOptions: string[]): Partition {
        const partitionOptions = (compiler as any).partitionOptionsForSteps.bind(compiler);
        return partitionOptions(['--c=/tmp/out.c', ...userOptions, '/tmp/example.lean'], '/tmp/example.lean');
    }

    const cOut = '--c=/tmp/out.c';
    const input = '/tmp/example.lean';

    it('sends -D with a separate value to lean', () => {
        const result = partition(['-D', 'maxRecDepth=2000']);
        expect(result.leanOptions).toEqual([cOut, '-D', 'maxRecDepth=2000', input]);
        expect(result.leancOptions).toEqual([]);
    });

    it('sends joined -Dname=value to lean', () => {
        const result = partition(['-Dpp.all=true']);
        expect(result.leanOptions).toEqual([cOut, '-Dpp.all=true', input]);
        expect(result.leancOptions).toEqual([]);
    });

    it('keeps separate-value long options together with their value', () => {
        const result = partition(['--threads', '2', '--memory=512', '-j', '4', '--error', 'warning', '--json']);
        expect(result.leanOptions).toEqual([
            cOut,
            '--threads',
            '2',
            '--memory=512',
            '-j',
            '4',
            '--error',
            'warning',
            '--json',
            input,
        ]);
        expect(result.leancOptions).toEqual([]);
    });

    it('does not take a following argument for --timeout', () => {
        const result = partition(['--timeout', '-O3']);
        expect(result.leanOptions).toEqual([cOut, '--timeout', input]);
        expect(result.leancOptions).toEqual(['-O3']);
    });

    it('still sends C compiler flags to leanc', () => {
        const result = partition(['-O3', '-march=native', '-MD', '-lm', '-D', 'x=1', '--stats']);
        expect(result.leanOptions).toEqual([cOut, '-D', 'x=1', '--stats', input]);
        expect(result.leancOptions).toEqual(['-O3', '-march=native', '-MD', '-lm']);
    });

    it('sends the clang short options -E and -M to leanc without consuming the next option', () => {
        const result = partition(['-M', '-O3', '-E', '-g']);
        expect(result.leanOptions).toEqual([cOut, input]);
        expect(result.leancOptions).toEqual(['-M', '-O3', '-E', '-g']);
    });

    it('still sends the long forms of --memory and --error to lean', () => {
        const result = partition(['--memory', '512', '--error=warning']);
        expect(result.leanOptions).toEqual([cOut, '--memory', '512', '--error=warning', input]);
        expect(result.leancOptions).toEqual([]);
    });

    it('sends incremental and dependency options to lean with their values', () => {
        const result = partition(['--incr-save', 'a.inc', '--incr-load=b.inc', '--incr-header-save', 'h', '--deps']);
        expect(result.leanOptions).toEqual([
            cOut,
            '--incr-save',
            'a.inc',
            '--incr-load=b.inc',
            '--incr-header-save',
            'h',
            '--deps',
            input,
        ]);
        expect(result.leancOptions).toEqual([]);
    });
});
