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

import fs from 'node:fs/promises';
import path from 'node:path';

import {describe, expect, it, vi} from 'vitest';

import {WasiClangCompiler} from '../lib/compilers/wasi-clang.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, newTempDir} from './utils.js';

describe('WASI SDK clang hand-off', () => {
    it('links a module, and hands on the WAT that wasm-tools prints', async () => {
        const languages = {c: {id: 'c'}} as const;
        const env = makeCompilationEnvironment({languages, props: {wasmTools: '/opt/wasm-tools'}});
        const compiler = new WasiClangCompiler(makeFakeCompilerInfo({exe: '/opt/wasi/bin/clang', lang: 'c'}), env);
        const dir = newTempDir();
        const outputFilename = path.join(dir, 'output.s');
        const exec = vi.spyOn(compiler, 'exec').mockImplementation(async (_exe, args) => {
            if (args[0] === 'print') await fs.writeFile(args[args.indexOf('-o') + 1], '(module)');
            return {code: 0} as any;
        });
        const compilationOptions = ['-g', '-o', outputFilename, '-S', 'example.c'];
        const handoff = await (compiler as any).getHandoff(
            {code: 0, dirPath: dir, compilationOptions},
            outputFilename,
            {},
        );
        const module = path.join(dir, 'handoff', 'handoff.wasm');
        expect(exec.mock.calls.map(call => [call[0], call[1]])).toEqual([
            [
                '/opt/wasi/bin/clang',
                [
                    '-g',
                    '-o',
                    module,
                    'example.c',
                    '-nostdlib',
                    '-Wl,--no-entry',
                    '-Wl,--export-all',
                    '-Wl,--allow-undefined',
                    '-Wl,--strip-debug',
                ],
            ],
            ['/opt/wasm-tools', ['print', module, '-o', path.join(dir, 'handoff', 'handoff.wat')]],
        ]);
        expect(handoff.lang).toEqual('wasm');
        expect(handoff.files).toEqual([{filename: 'handoff.wat', contents: '(module)'}]);
    });
});
