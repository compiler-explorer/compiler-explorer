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

import {afterEach, describe, expect, it, vi} from 'vitest';

import {BaseCompiler} from '../../lib/base-compiler.js';
import {AburiCompiler} from '../../lib/compilers/aburi.js';
import {Cc65Compiler} from '../../lib/compilers/cc65.js';
import {CoccinelleCCompiler} from '../../lib/compilers/coccinelle.js';
import {LeanCompiler} from '../../lib/compilers/lean.js';
import {Win32Compiler} from '../../lib/compilers/win32.js';
import {CompilerInfo} from '../../types/compiler.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from '../utils.js';

// Small option-handling fixes from #9780, one case each.

function makeCompiler<T>(
    Compiler: new (info: CompilerInfo, env: any) => T,
    lang: string,
    props: Partial<CompilerInfo> = {},
): T {
    const info = makeFakeCompilerInfo({exe: '/dev/null', lang: lang as any, ldPath: [], libPath: [], ...props});
    return new Compiler(info, makeCompilationEnvironment({languages: {[lang]: {id: lang}}}));
}

describe('Compiler option handling', () => {
    afterEach(() => vi.restoreAllMocks());

    it('Coccinelle permits --very-quiet', () => {
        expect(makeCompiler(CoccinelleCCompiler, 'c').filterUserOptions(['--very-quiet'])).toEqual(['--very-quiet']);
    });

    it('cc65 passes the configured options to CMake once', async () => {
        const compiler = makeCompiler(Cc65Compiler, 'c', {options: '-t c64'});
        const params = await compiler.createCmakeExecParams(
            {env: {}} as any,
            '/tmp',
            {libraries: [], options: ['-O']},
            '',
        );
        expect(params.env.CFLAGS).toEqual('-t c64 -O');
    });

    it('MSVC drops /utf-8 for a dash-spelled charset option', () => {
        const compiler = makeCompiler(Win32Compiler, 'c++');
        const [options] = compiler.fixIncompatibleOptions(['/utf-8'], ['-source-charset:windows-1252'], []);
        expect(options).toEqual([]);
    });

    it('Aburi IR drops a user -o', async () => {
        const superIR = vi.spyOn(BaseCompiler.prototype, 'generateIR').mockResolvedValue({code: 0, asm: []});
        const options = ['-S', '-o', '/tmp/output.s', '-o', 'mine', '/tmp/example.ab'];
        await makeCompiler(AburiCompiler, 'c++').generateIR('/tmp/example.ab', options, {} as any, false, {});
        expect(superIR.mock.calls[0][1]).toEqual(['-o', '/tmp/example.ll', '/tmp/example.ab']);
    });

    it('Lean sends its own options to lean and C flags to leanc', () => {
        const compiler = makeCompiler(LeanCompiler, 'lean') as any;
        const input = '/tmp/example.lean';
        const {leanOptions, leancOptions} = compiler.partitionOptionsForSteps(
            ['--c=/tmp/out.c', '-D', 'maxRecDepth=2000', '-q', '-M', '-O3', input],
            input,
        );
        expect(leanOptions).toEqual(['--c=/tmp/out.c', '-D', 'maxRecDepth=2000', '-q', input]);
        expect(leancOptions).toEqual(['-M', '-O3']);
    });
});
