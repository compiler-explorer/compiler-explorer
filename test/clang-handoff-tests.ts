// Copyright (c) 2026, Filipe Cabecinhas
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

import {beforeAll, describe, expect, it} from 'vitest';

import {ClangCompiler} from '../lib/compilers/clang.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, newTempDir} from './utils.js';

describe('clang hand-off', () => {
    let dir: string;
    let compiler: ClangCompiler;

    beforeAll(async () => {
        dir = newTempDir();
        const languages = {'c++': {id: 'c++', extensions: ['.cpp']}};
        compiler = new ClangCompiler(
            makeFakeCompilerInfo({exe: 'clang++', lang: 'c++'}),
            makeCompilationEnvironment({languages}),
        );
        await fs.writeFile(
            path.join(dir, 'output.s'),
            '# 1 "/usr/include/x.h" 1 3\nint x;\n# 2 "example.cpp" 2\nint square(int n);\n',
        );
    });

    it('hands on preprocessed output as C++, with the lines from the source', async () => {
        const result = {code: 0, dirPath: dir, compilationOptions: ['-E', '-o', 'output.s']};
        const handoff = await (compiler as any).getHandoff(result, path.join(dir, 'output.s'), {});
        expect(handoff.lang).toEqual('c++');
        // Not example.cpp, which a compiler of the hand-off calls its own input.
        expect(handoff.files[0].contents).toContain('# 2 "upstream.cpp" 2\n');
        expect(handoff.lineSources).toEqual({file: 'upstream.cpp', lines: [null, null, 2, 2]});
    });

    it('hands on LLVM IR, and preprocessed C or C++ as -x says, and nothing else', () => {
        expect(compiler.getHandoffLanguage(['-emit-llvm', '-S'])).toEqual('llvm');
        expect(compiler.getHandoffLanguage(['-x', 'c', '-E'])).toEqual('c');
        expect(compiler.getHandoffLanguage(['-xc++-header', '-E'])).toEqual('c++');
        expect(compiler.getHandoffLanguage(['-xcuda', '-E'])).toHaveProperty('error');
        expect(compiler.getHandoffLanguage(['-S'])).toHaveProperty('error');
    });
});
