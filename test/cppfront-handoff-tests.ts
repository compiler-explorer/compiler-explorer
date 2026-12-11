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

import {CppFrontCompiler} from '../lib/compilers/cppfront.js';
import {CompilationResult, Handoff} from '../types/compilation/compilation.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, newTempDir} from './utils.js';

describe('cppfront hand-off', () => {
    let dir: string;
    let compiler: CppFrontCompiler;
    const getHandoff = (result: Partial<CompilationResult>, filters = {}): Promise<Handoff> =>
        (compiler as any).getHandoff({code: 0, dirPath: dir, ...result}, path.join(dir, 'example.cpp'), filters);

    beforeAll(async () => {
        dir = newTempDir();
        await fs.writeFile(path.join(dir, 'cpp2util.h'), '// util');
        const languages = {cpp2_cppfront: {id: 'cpp2_cppfront', extensions: ['.cpp2']}};
        compiler = new CppFrontCompiler(
            makeFakeCompilerInfo({
                exe: 'cppfront',
                lang: 'cpp2_cppfront',
                handoffLanguage: 'c++',
                handoffFiles: [path.join(dir, 'cpp2util.h')],
            }),
            makeCompilationEnvironment({languages}),
        );
        const source = path.join(dir, 'example.cpp2');
        await fs.writeFile(
            path.join(dir, 'example.cpp'),
            `#include "cpp2util.h"\n#line 1 "${source}"\nauto main() -> int{\n#line 3 "${source}"\n}\n`,
        );
    });

    it('hands on the output and support files, with the temp dir masked and the source lines', async () => {
        expect(await getHandoff({})).toEqual({
            language: 'c++',
            mainFile: 'example.cpp',
            files: [
                {
                    filename: 'example.cpp',
                    contents:
                        '#include "cpp2util.h"\n#line 1 "/app/example.cpp2"\nauto main() -> int{\n' +
                        '#line 3 "/app/example.cpp2"\n}\n',
                },
                {filename: 'cpp2util.h', contents: '// util'},
            ],
            lineSources: [null, 1, 1, 3, 3],
        });
    });

    it("marks the user's lines in the displayed output as the main source", async () => {
        const asm = `#line 2 "${path.join(dir, 'example.cpp2')}"\nx;\n#include "cpp2util.h"`;
        const processed = await compiler.processAsm({asm}, {directives: true}, []);
        expect(processed.asm.map(line => line.source)).toEqual([
            {file: null, line: 2},
            {file: null, line: 3},
        ]);
    });

    it('explains why there is nothing to hand on', async () => {
        expect(await getHandoff({code: 1})).toEqual({error: 'The compilation failed'});
        expect(await getHandoff({}, {binary: true})).toEqual({error: 'Binary output cannot be handed on'});
        expect(await (compiler as any).getHandoff({code: 0, dirPath: dir}, path.join(dir, 'missing.cpp'), {})).toEqual({
            error: 'The compiler wrote no output file',
        });
    });
});
