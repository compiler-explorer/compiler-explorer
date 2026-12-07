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

import {Cc65Compiler} from '../../lib/compilers/cc65.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from '../utils.js';

describe('cc65 build environment', () => {
    const languages = {c: {id: 'c'}};
    const info = makeFakeCompilerInfo({
        exe: '/opt/cc65/bin/cc65',
        lang: 'c',
        options: '-t c64 -I /opt/inc',
        ldPath: [],
        libPath: [],
    });
    const compiler = new Cc65Compiler(info, makeCompilationEnvironment({languages}));

    it('passes the configured options to CMake once', () => {
        const env = compiler.createCmakeExecParams(
            {env: {}} as any,
            '/tmp/dir',
            {libraries: [], options: ['-O']},
            undefined,
        );
        expect(env.env.CFLAGS).toEqual('-t c64 -I /opt/inc -O');
    });
});
