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

import {WasmtimeCompiler} from '../../lib/compilers/index.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from '../utils.js';

describe('Wasmtime disassembly', () => {
    function disassembly(objdump: string) {
        const env = makeCompilationEnvironment({languages: {wasm: {id: 'wasm'}}});
        const compiler = new WasmtimeCompiler(makeFakeCompilerInfo({lang: 'wasm', remote: {} as any}), env);
        const {asm} = compiler['asm'].process(objdump, {binary: true});
        return asm.map(({text}) => text.trim().replace(/\s+/g, ' '));
    }

    it('hides the padding between functions', () => {
        const objdump = `
a-x86_64.cwasm:	file format elf64-x86-64

Disassembly of section .text:

0000000000000000 <wasm[0]::function[0]>:
; wasm[0]::function[0]():
       0: 55                           	push	rbp
       1: 48 89 e5                     	mov	rbp, rsp
; /<wasm-module>/<gen-0>.wasm:41
       4: 48 89 ec                     	mov	rsp, rbp
       7: 5d                           	pop	rbp
       8: c3                           	ret
		...
      1d: 00 00                        	add	byte ptr [rax], al
      1f: 00 55 48                     	add	byte ptr [rbp + 0x48], dl

0000000000000020 <wasm[0]::function[1]>:
; wasm[0]::function[1]():
      20: 55                           	push	rbp
      21: 48 89 e5                     	mov	rbp, rsp
`;
        expect(disassembly(objdump)).toEqual([
            'wasm[0]::function[0]:',
            'push rbp',
            'mov rbp, rsp',
            'mov rsp, rbp',
            'pop rbp',
            'ret',
            'wasm[0]::function[1]:',
            'push rbp',
            'mov rbp, rsp',
        ]);
    });

    it('hides the padding in AT&T syntax', () => {
        const objdump = `
a-x86_64.cwasm:	file format elf64-x86-64

Disassembly of section .text:

0000000000000000 <wasm[0]::function[0]>:
       8: c3                           	retq
		...
      1d: 00 00                        	addb	%al, (%rax)
      1f: 00 55 48                     	addb	%dl, 0x48(%rbp)

0000000000000020 <wasm[0]::function[1]>:
      20: 55                           	pushq	%rbp
`;
        expect(disassembly(objdump)).toEqual(['wasm[0]::function[0]:', 'retq', 'wasm[0]::function[1]:', 'pushq %rbp']);
    });

    it('keeps an AArch64 trap at the end of a function', () => {
        const objdump = `
b-aarch64.cwasm:	file format elf64-littleaarch64

Disassembly of section .text:

0000000000000000 <wasm[0]::function[0]>:
; wasm[0]::function[0]():
       0: a9bf7bfd     	stp	x29, x30, [sp, #-0x10]!
       4: 910003fd     	mov	x29, sp
; /<wasm-module>/<gen-0>.wasm:84
       8: 0000c11f     	udf	#0xc11f
		...

0000000000000020 <wasm[0]::function[1]>:
; wasm[0]::function[1]():
      20: a9bf7bfd     	stp	x29, x30, [sp, #-0x10]!
`;
        expect(disassembly(objdump)).toEqual([
            'wasm[0]::function[0]:',
            'stp x29, x30, [sp, #-0x10]!',
            'mov x29, sp',
            'udf #0xc11f',
            'wasm[0]::function[1]:',
            'stp x29, x30, [sp, #-0x10]!',
        ]);
    });

    it('keeps a RISC-V trap, which is all zeros, at the end of a function', () => {
        const objdump = `
t-riscv64gc.cwasm:	file format elf64-littleriscv

Disassembly of section .text:

0000000000000020 <wasm[0]::function[1]>:
; wasm[0]::function[1]():
      20: 13 01 01 ff  	addi	sp, sp, -0x10
      24: 23 34 11 00  	sd	ra, 0x8(sp)
      28: 23 30 81 00  	sd	s0, 0x0(sp)
      2c: 13 04 01 00  	mv	s0, sp
; /<wasm-module>/<gen-0>.wasm:49
      30: 00 00        	unimp
      32: 00 00        	unimp

0000000000000034 <wasm[0]::function[2]>:
; wasm[0]::function[2]():
      34: 13 01 01 ff  	addi	sp, sp, -0x10
`;
        expect(disassembly(objdump)).toEqual([
            'wasm[0]::function[1]:',
            'addi sp, sp, -0x10',
            'sd ra, 0x8(sp)',
            'sd s0, 0x0(sp)',
            'mv s0, sp',
            'unimp',
            'unimp',
            'wasm[0]::function[2]:',
            'addi sp, sp, -0x10',
        ]);
    });
});
