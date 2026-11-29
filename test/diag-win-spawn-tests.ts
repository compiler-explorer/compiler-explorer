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

// Temporary diagnostic for #9709; not for merging.
import child_process from 'node:child_process';

import {describe, it} from 'vitest';

import {BaseCompiler} from '../lib/base-compiler.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from './utils.js';

function time(label: string, fn: () => unknown) {
    const start = performance.now();
    let result: unknown;
    try {
        result = fn();
    } catch (e) {
        result = `threw: ${e}`;
    }
    const ms = (performance.now() - start).toFixed(1);
    process.stderr.write(`DIAG ${label}: ${ms}ms -> ${String(result).trim().slice(0, 200)}\n`);
}

describe('diag', () => {
    it('times process spawning and environment construction', () => {
        time('spawn#1 cmd echo', () => child_process.execSync('echo hi').toString());
        time('spawn#2 cmd echo', () => child_process.execSync('echo hi').toString());
        time('where gcc', () =>
            child_process.execSync(process.platform === 'win32' ? 'where gcc' : 'which gcc').toString(),
        );
        time('gcc -print-multiarch #1', () => child_process.execSync('gcc -print-multiarch').toString());
        time('gcc -print-multiarch #2', () => child_process.execSync('gcc -print-multiarch').toString());
        time('gcc -print-multiarch #3', () => child_process.execSync('gcc -print-multiarch').toString());
        time('env #1', () => makeCompilationEnvironment({languages: {'c++': {id: 'c++'}}}));
        time('env #2', () => makeCompilationEnvironment({languages: {'c++': {id: 'c++'}}}));
        const env = makeCompilationEnvironment({languages: {'c++': {id: 'c++'}}});
        time(
            'compiler #1',
            () =>
                new BaseCompiler(
                    makeFakeCompilerInfo({exe: '/usr/bin/g++', lang: 'c++', ldPath: [], libPath: []}),
                    env,
                ),
        );
        time(
            'compiler #2',
            () =>
                new BaseCompiler(
                    makeFakeCompilerInfo({exe: '/usr/bin/g++', lang: 'c++', ldPath: [], libPath: []}),
                    env,
                ),
        );
    }, 60_000);
});
