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
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

import {describe, expect, it} from 'vitest';

import {acceptsStdlibFlag, sameFlags, stdlibFlagFor} from '../../panes/benchmark-stdlib.js';

describe('acceptsStdlibFlag', () => {
    it('accepts compilers in the clang category', () => {
        expect(acceptsStdlibFlag(['clang'])).toBe(true);
        expect(acceptsStdlibFlag(['clang', 'trunk'])).toBe(true);
    });
    it('rejects everything else', () => {
        expect(acceptsStdlibFlag(['gcc'])).toBe(false);
        expect(acceptsStdlibFlag([])).toBe(false);
        expect(acceptsStdlibFlag(undefined)).toBe(false);
    });
});

describe('stdlibFlagFor', () => {
    it('gives the flag only for a chosen libc++ on a compiler that takes it', () => {
        expect(stdlibFlagFor('libc++', ['clang'])).toBe('-stdlib=libc++');
        expect(stdlibFlagFor('libc++', ['gcc'])).toBeUndefined();
        expect(stdlibFlagFor(undefined, ['clang'])).toBeUndefined();
    });
});

describe('sameFlags', () => {
    it('ignores order and spacing only', () => {
        expect(sameFlags('-std=c++17 -O2 -stdlib=libc++ -ftest', '-ftest  -std=c++17 -O2 -stdlib=libc++')).toBe(true);
        expect(sameFlags('-std=c++17 -O2', '-std=c++17 -O2 -stdlib=libc++')).toBe(false);
    });
});
