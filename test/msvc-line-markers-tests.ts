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

import {gnuLineMarkersToLineDirectives} from '../lib/compilers/msvc-line-markers.js';

describe('GNU line markers for MSVC', () => {
    it('turns line markers into #line directives, dropping the flags', () => {
        const source =
            '# 0 "example.cpp"\n# 0 "<built-in>"\r\n# 1 "C:\\\\a \\"b\\".h" 1 3 4\nint x;\n# 7 "example.cpp" 2\n';
        expect(gnuLineMarkersToLineDirectives(source)).toEqual(
            '#line 1 "example.cpp"\n#line 1 "<built-in>"\r\n#line 1 "C:\\\\a \\"b\\".h"\nint x;\n#line 7 "example.cpp"\n',
        );
    });

    it('leaves other source alone', () => {
        const source = '#define N 7\n#line 3 "a.h"\n  # 1 "indented"\n# 1 "file" trailing\nchar *s = "# 1 \\"x\\"";\n';
        expect(gnuLineMarkersToLineDirectives(source)).toEqual(source);
    });
});
