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

import {describe, expect, it} from 'vitest';

import {ValaCompiler} from '../lib/compilers/vala.js';
import {LanguageKey} from '../types/languages.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, newTempDir} from './utils.js';

describe('Vala hand-off', () => {
    it("maps the C's lines to the user's source through valac's #line directives", async () => {
        const ce = makeCompilationEnvironment({languages: {vala: {id: 'vala' as LanguageKey}}});
        const vala = new ValaCompiler(makeFakeCompilerInfo({exe: '/dev/null', lang: 'vala', handoffLanguage: 'c'}), ce);
        const dir = newTempDir();
        const output = path.join(dir, 'example.c');
        await fs.writeFile(output, `#include <glib.h>\n#line 2 "${path.join(dir, 'example.vala')}"\nx;\n`);
        const handoff = await (vala as any).getHandoff({code: 0, dirPath: dir}, output, {});
        expect(handoff.files[0].contents).toEqual('#include <glib.h>\n#line 2 "example.vala"\nx;\n');
        expect(handoff.lineSources).toEqual({file: 'example.vala', lines: [null, 2, 2]});
    });
});
