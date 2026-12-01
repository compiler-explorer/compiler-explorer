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

import {beforeAll, describe, expect, it} from 'vitest';

import {CompilationEnvironment} from '../lib/compilation-env.js';
import {PtxAssembler} from '../lib/compilers/ptxas.js';
import {LanguageKey} from '../types/languages.interfaces.js';
import {DiagnosticSeverity} from '../types/resultline/resultline.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from './utils.js';

const languages = {
    ptx: {id: 'ptx' as LanguageKey},
};

describe('ptxas output', () => {
    let ce: CompilationEnvironment;

    beforeAll(() => {
        ce = makeCompilationEnvironment({languages});
    });

    it('marks errors and warnings at their own severity', () => {
        const compiler = new PtxAssembler(makeFakeCompilerInfo({exe: '/dev/null', lang: languages.ptx.id}), ce);
        const output = [
            "ptxas ./example.ptxas, line 12; error   : Unknown symbol 'foo'",
            "ptxas ./example.ptxas, line 3; warning : Unused variable 'bar'",
            'ptxas fatal   : Ptx assembly aborted due to errors',
        ].join('\n');

        const tags = compiler.parsePtxOutput(output, './example.ptxas', '').map(line => line.tag);

        expect(tags).toEqual([
            {line: 12, column: 0, text: "error   : Unknown symbol 'foo'", severity: DiagnosticSeverity.Error},
            {line: 3, column: 0, text: "warning : Unused variable 'bar'", severity: DiagnosticSeverity.Warning},
            undefined,
        ]);
    });
});
