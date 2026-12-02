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

import {acceptsStdlibFlag, withoutStdlibFlag} from '../../panes/benchmark-stdlib.js';

describe('withoutStdlibFlag', () => {
    it('drops -stdlib=libc++ and keeps the rest', () => {
        expect(withoutStdlibFlag('-std=c++20 -O2 -stdlib=libc++ -DFOO')).toBe('-std=c++20 -O2 -DFOO');
    });
    it('handles the other spellings', () => {
        expect(withoutStdlibFlag('--stdlib=libc++ -O2')).toBe('-O2');
        expect(withoutStdlibFlag('-O2 --stdlib libc++')).toBe('-O2');
        expect(withoutStdlibFlag('-stdlib=libstdc++')).toBe('');
    });
    it('does not touch spacing when there is no stdlib flag', () => {
        expect(withoutStdlibFlag('-DMSG="a  b" -O2')).toBe('-DMSG="a  b" -O2');
    });
    it('leaves unrelated options alone', () => {
        expect(withoutStdlibFlag('-std=c++20 -O2')).toBe('-std=c++20 -O2');
        expect(withoutStdlibFlag('-fno-stdlib-foo -nostdlib')).toBe('-fno-stdlib-foo -nostdlib');
    });
});

describe('acceptsStdlibFlag', () => {
    it('is false for compilers that are not clang based', () => {
        expect(acceptsStdlibFlag('m68k')).toBe(false);
        expect(acceptsStdlibFlag('qnx')).toBe(false);
        expect(acceptsStdlibFlag('')).toBe(false);
        expect(acceptsStdlibFlag(undefined)).toBe(false);
        expect(acceptsStdlibFlag('gcc')).toBe(false);
    });
    it('is true for clang', () => {
        expect(acceptsStdlibFlag('clang')).toBe(true);
        expect(acceptsStdlibFlag('clang-intel')).toBe(true);
    });
});
