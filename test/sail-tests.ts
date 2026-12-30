// Copyright (c) 2019, Bastien Penavayre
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

import {describe, expect, it} from 'vitest';

import {UpstreamCompile} from '../lib/base-compiler.js';
import {SailCompiler} from '../lib/compilers/sail.js';
import {LanguageKey} from '../types/languages.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, newTempDir} from './utils.js';

describe('Sail hand-off', () => {
    it('hands on the C with its header beside it and its runtime as extra units', async () => {
        const install = newTempDir();
        const lib = path.join(install, 'share/sail/lib');
        await fs.mkdir(lib, {recursive: true});
        for (const unit of ['elf.c', 'rts.c', 'sail.c', 'sail_failure.c'])
            await fs.writeFile(path.join(lib, unit), unit);
        const ce = makeCompilationEnvironment({languages: {sail: {id: 'sail' as LanguageKey}}});
        const info = {exe: path.join(install, 'bin/sail'), lang: 'sail' as LanguageKey, handoffLanguage: 'c'};
        const sail = new SailCompiler(makeFakeCompilerInfo(info), ce);
        const dir = newTempDir();
        await fs.writeFile(path.join(dir, 'model.c'), '#include "model.h"\n');
        await fs.writeFile(path.join(dir, 'model.h'), 'struct z;\n');
        const asUpstream: UpstreamCompile = {};
        const handoff = await (sail as any).getHandoff(
            {code: 0, dirPath: dir},
            path.join(dir, 'model.c'),
            {},
            asUpstream,
        );
        expect(handoff).toEqual({
            lang: 'c',
            mainFile: 'model.c',
            files: [
                {filename: 'model.c', contents: '#include "model.h"\n'},
                {filename: 'model.h', contents: 'struct z;\n'},
            ],
            extraUnits: ['elf.c', 'rts.c', 'sail.c', 'sail_failure.c'],
            extraUnitsDigest: expect.any(String),
        });
        expect(asUpstream.extraUnits?.map(unit => unit.contents)).toEqual([
            'elf.c',
            'rts.c',
            'sail.c',
            'sail_failure.c',
        ]);
    });
});
