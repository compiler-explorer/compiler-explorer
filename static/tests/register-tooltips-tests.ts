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

import {getRegisterToolTip, shouldShowRegisterToolTip} from '../../static/register-tooltips.js';

describe('register tooltips', () => {
    it('describes amd64 general purpose registers', () => {
        expect(getRegisterToolTip('rax', 'amd64')).toContain('64-bit');
        expect(getRegisterToolTip('eax', 'amd64')).toContain('zeroes the upper 32 bits of rax');
        expect(getRegisterToolTip('ax', 'amd64')).toContain('bits 0-15 of rax');
        expect(getRegisterToolTip('al', 'amd64')).toContain('bits 0-7 of rax');
        expect(getRegisterToolTip('ah', 'amd64')).toContain('bits 8-15 of rax');
        expect(getRegisterToolTip('sil', 'amd64')).toContain('bits 0-7 of rsi');
        expect(getRegisterToolTip('r9d', 'amd64')).toContain('zeroes the upper 32 bits of r9');
        expect(getRegisterToolTip('r15b', 'amd64')).toContain('bits 0-7 of r15');
        expect(getRegisterToolTip('rsp', 'amd64')).toContain('stack pointer');
        expect(getRegisterToolTip('spl', 'amd64')).toContain('stack pointer');
        expect(getRegisterToolTip('rip', 'amd64')).toContain('instruction pointer');
    });

    it('describes amd64 vector and mask registers', () => {
        expect(getRegisterToolTip('xmm0', 'amd64')).toContain('lower 128 bits of ymm0');
        expect(getRegisterToolTip('ymm3', 'amd64')).toContain('lower 256 bits of zmm3');
        expect(getRegisterToolTip('zmm1', 'amd64')).toContain('512-bit');
        expect(getRegisterToolTip('xmm16', 'amd64')).toContain('AVX-512');
        expect(getRegisterToolTip('xmm1', 'amd64')).not.toContain('AVX-512');
        expect(getRegisterToolTip('mm0', 'amd64')).toContain('x87');
        expect(getRegisterToolTip('k1', 'amd64')).toContain('opmask');
    });

    it('is case insensitive and ignores the AT&T percent sign', () => {
        expect(getRegisterToolTip('%EAX', 'amd64')).toBe(getRegisterToolTip('eax', 'amd64'));
        expect(getRegisterToolTip('RAX', 'amd64')).toBe(getRegisterToolTip('rax', 'amd64'));
    });

    it('describes 32-bit x86 registers', () => {
        expect(getRegisterToolTip('eax', 'x86')).toContain('32-bit');
        expect(getRegisterToolTip('ax', 'x86')).toContain('bits 0-15 of eax');
        expect(getRegisterToolTip('eip', 'x86')).toContain('instruction pointer');
        expect(getRegisterToolTip('rax', 'x86')).toBeNull();
        expect(getRegisterToolTip('r8d', 'x86')).toBeNull();
        expect(getRegisterToolTip('sil', 'x86')).toBeNull();
        expect(getRegisterToolTip('xmm8', 'x86')).toBeNull();
    });

    it('describes aarch64 registers', () => {
        expect(getRegisterToolTip('w1', 'aarch64')).toContain('lower half of the 64-bit register x1');
        expect(getRegisterToolTip('x0', 'aarch64')).toContain('64-bit');
        expect(getRegisterToolTip('fp', 'aarch64')).toContain('frame pointer');
        expect(getRegisterToolTip('x29', 'aarch64')).toContain('frame pointer');
        expect(getRegisterToolTip('lr', 'aarch64')).toContain('link register');
        expect(getRegisterToolTip('sp', 'aarch64')).toContain('stack pointer');
        expect(getRegisterToolTip('wzr', 'aarch64')).toContain('zero');
        expect(getRegisterToolTip('v0', 'aarch64')).toContain('128-bit');
        expect(getRegisterToolTip('q2', 'aarch64')).toContain('v2');
        expect(getRegisterToolTip('d5', 'aarch64')).toContain('lower 64 bits of the SIMD register v5');
        expect(getRegisterToolTip('b31', 'aarch64')).toContain('lower 8 bits');
    });

    it('returns null for unknown names and other instruction sets', () => {
        expect(getRegisterToolTip('eax', 'aarch64')).toBeNull();
        expect(getRegisterToolTip('r0', 'arm32')).toBeNull();
        expect(getRegisterToolTip('x31', 'aarch64')).toBeNull();
        expect(getRegisterToolTip('w31', 'aarch64')).toBeNull();
        expect(getRegisterToolTip('v32', 'aarch64')).toBeNull();
        expect(getRegisterToolTip('r16', 'amd64')).toBeNull();
        expect(getRegisterToolTip('ymm32', 'amd64')).toBeNull();
        expect(getRegisterToolTip('mov', 'amd64')).toBeNull();
    });
});

describe('register tooltip token check', () => {
    const tokens = [
        {offset: 0, type: 'keyword.asm'},
        {offset: 4, type: 'variable.predefined.asm'},
        {offset: 8, type: 'comment.asm'},
    ];
    it('allows registers', () => {
        expect(shouldShowRegisterToolTip(tokens, 5, 'mov eax, 1', 8, 'asm')).toBe(true);
    });
    it('rejects opcodes and comments', () => {
        expect(shouldShowRegisterToolTip(tokens, 1, 'mov eax, 1', 4, 'asm')).toBe(false);
        expect(shouldShowRegisterToolTip(tokens, 9, 'mov eax ; x1', 12, 'asm')).toBe(false);
    });
    it('rejects non-assembly output', () => {
        expect(shouldShowRegisterToolTip(tokens, 5, 'mov eax, 1', 8, 'llvm-ir')).toBe(false);
        expect(shouldShowRegisterToolTip(tokens, 5, 'mov eax, 1', 8, 'cppp')).toBe(false);
        expect(shouldShowRegisterToolTip(tokens, 5, 'mov eax, 1', 8)).toBe(false);
    });
    it('rejects label definitions', () => {
        expect(shouldShowRegisterToolTip([{offset: 0, type: 'type.identifier.asm'}], 1, 'x1:', 3, 'asm')).toBe(false);
        expect(shouldShowRegisterToolTip([{offset: 3, type: 'type.identifier.asm'}], 5, 'bl x1', 6, 'asm')).toBe(true);
    });
});
