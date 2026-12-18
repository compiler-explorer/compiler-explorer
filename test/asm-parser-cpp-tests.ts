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

import {AsmParserCpp} from '../lib/parsers/asm-parser-cpp.js';

const asm = '#line 3 "/tmp/x/example.vala"\nint a;\nint b;\n#line 7 "/usr/include/glib.h"\nint c;\n';

describe('AsmParserCpp', () => {
    it('marks lines from the main source file as the user source', () => {
        const sources = new AsmParserCpp('example.vala').process(asm, {directives: true}).asm.map(l => l.source);
        expect(sources).toEqual([
            {file: null, line: 3},
            {file: null, line: 4},
            {file: '/usr/include/glib.h', line: 7},
        ]);
    });

    it('keeps the file name when no main source file is given', () => {
        const sources = new AsmParserCpp().process(asm, {directives: true}).asm.map(l => l.source);
        expect(sources[0]).toEqual({file: '/tmp/x/example.vala', line: 3});
    });
});
