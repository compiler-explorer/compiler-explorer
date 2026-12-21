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

import {PhormCompiler} from '../lib/compilers/phorm.js';
import type {LanguageKey} from '../types/languages.interfaces.js';
import {
    makeCompilationEnvironment,
    makeFakeCompilerInfo,
    makeFakeParseFiltersAndOutputOptions,
    newTempDir,
} from './utils.js';

function makeCompiler() {
    const lang = 'phorm' as LanguageKey;
    const env = makeCompilationEnvironment({languages: {phorm: {id: lang}}});
    return new PhormCompiler(makeFakeCompilerInfo({exe: '/dev/null', lang}), env);
}

describe('Phorm', () => {
    it('always requests assembly and only accepts one optimisation level', () => {
        const compiler = makeCompiler();
        expect(compiler.optionsForFilter()).toEqual([
            '--flag',
            'dump-code=asm',
            '--flag',
            'module-cache-dir=.phorm-cache',
            '--flag',
            'parallel-threads=1',
        ]);
        for (const opts of [[], ['-O0'], ['-O1'], ['-O2']]) expect(compiler.checkOptions(opts)).toBeNull();
        for (const opts of [['-O3'], ['-O1', '-O2'], ['-e'], ['--flag', 'dump-code=bytes']]) {
            expect(compiler.checkOptions(opts)).toBeTruthy();
        }
    });

    it('preserves function names and moves the listing out of stdout', async () => {
        const compiler = makeCompiler();
        const dir = newTempDir();
        const file = path.join(dir, 'example.phorm');
        vi.spyOn(compiler, 'exec').mockResolvedValue({
            code: 0,
            stdout: '; ===== square@int =====\nentry.b0:\n  ret\n',
            stderr: '',
            filenameTransform: (name: string) => name,
        } as any);
        const result = await compiler.runCompiler(
            'phorm',
            [...compiler.optionsForFilter(), file],
            file,
            compiler.getDefaultExecOptions(),
        );
        expect(result.stdout).toEqual([]);
        expect(await fs.readFile(path.join(dir, 'output.s'), 'utf8')).toEqual('square@int:\nentry.b0:\n  ret\n');
    });
    it('retains unreferenced function labels in the default view', async () => {
        const compiler = makeCompiler();
        const result = await compiler.processAsm(
            {asm: 'square@int:\nentry.b0:\n  imul eax, edi\n  ret\n'},
            makeFakeParseFiltersAndOutputOptions({labels: true}),
            [],
        );
        expect(result.asm[0].text).toBe('square@int:');
    });
});
