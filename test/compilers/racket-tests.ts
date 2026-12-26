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

import {expect, it, vi} from 'vitest';

import {RacketCompiler} from '../../lib/compilers/index.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from '../utils.js';

it.each([
    {code: 0, stdout: '(module example ....)', asm: '(module example ....)'},
    {code: 1, stdout: '', asm: '<No output: `raco decompile` returned 1>'},
    {code: -1, truncated: true, stdout: '(module\n[Truncated]', asm: '(module\n[Truncated]'},
])('racket shows the result of a decompile that returns $code', async ({asm, ...decompiled}) => {
    const env = makeCompilationEnvironment({languages: {racket: {id: 'racket'}}});
    const compiler = new RacketCompiler(makeFakeCompilerInfo({exe: 'racket', lang: 'racket', remote: {} as any}), env);
    vi.spyOn(compiler, 'exec').mockResolvedValue({...decompiled, stderr: '', execTime: 5} as any);

    const result = await compiler.objdump('/tmp/example_rkt.zo', {}, 1000, false, false, false, false, {} as any);

    expect(result).toEqual({asm, objdumpTime: 5});
});
