// Copyright (c) 2017, Najjar Chedy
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

import * as fsSync from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';

import {describe, expect, it} from 'vitest';

import {BaseCompiler} from '../lib/base-compiler.js';
import {generateStructure} from '../lib/cfg/cfg.js';
import type {AssemblyLine} from '../lib/cfg/cfg-parsers/index.js';
import {GolangInstructionSetInfo} from '../lib/cfg/instruction-sets/golang.js';
import {
    InstructionType,
    LoongArchInstructionSetInfo,
    MipsInstructionSetInfo,
    RiscvInstructionSetInfo,
} from '../lib/cfg/instruction-sets/index.js';
import {findJumpTables, resolveIndirectJumps} from '../lib/cfg/jump-tables.js';
import {AsmParser} from '../lib/parsers/asm-parser.js';
import {CompilerInfo} from '../types/compiler.interfaces.js';
import {ParseFiltersAndOutputOptions} from '../types/features/filters.interfaces.js';
import {InstructionSet} from '../types/instructionsets.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, resolvePathFromTestRoot} from './utils.js';

async function DoCfgTest(cfgArg: string, filename: string, isLlvmIr = false, compilerInfo?: CompilerInfo) {
    const contents = JSON.parse(await fs.readFile(filename, 'utf8'));
    if (!compilerInfo) {
        compilerInfo = makeFakeCompilerInfo({
            compilerType: '',
            version: cfgArg,
        });
    }
    const structure = await generateStructure(compilerInfo, contents.asm, isLlvmIr);
    expect(structure).toEqual(contents.cfg);
}

describe('Cfg support', () => {
    const env = makeCompilationEnvironment({languages: {'c++': {id: 'c++'}}});

    it.each<[InstructionSet, boolean]>([
        ['amd64', true],
        ['powerpc', true],
        ['6502', true],
        ['python', true],
        ['java', false],
        ['spirv', false],
    ])('is offered for %s: %s', (instructionSet, expected) => {
        const compiler = new BaseCompiler(makeFakeCompilerInfo({exe: 'cc', instructionSet, lang: 'c++'}), env);
        expect(compiler.isCfgCompiler()).toBe(expected);
    });
});

describe('Cfg test cases', () => {
    const testcasespath = resolvePathFromTestRoot('cfg-cases');

    // For backwards compatability reasons, we have a sync readdir here. For details, see
    // the git blame of this file.
    // TODO: Consider replacing with https://github.com/vitest-dev/vitest/issues/703
    const files = fsSync.readdirSync(testcasespath);

    describe('base', () => {
        for (const filename of files.filter(x => x.includes('cfg-base'))) {
            it(filename, async () => {
                await DoCfgTest('', path.join(testcasespath, filename));
            });
        }
    });

    describe('gcc', () => {
        for (const filename of files.filter(x => x.startsWith('cfg-gcc'))) {
            it(filename, async () => {
                await DoCfgTest('g++', path.join(testcasespath, filename));
            });
        }
    });

    describe('clang', () => {
        for (const filename of files.filter(x => x.startsWith('cfg-clang'))) {
            it(filename, async () => {
                await DoCfgTest('clang', path.join(testcasespath, filename));
            });
        }
    });

    describe('arm', () => {
        const armCompilerInfo = makeFakeCompilerInfo({
            instructionSet: 'aarch64',
            group: 'gccarm',
            version: 'gcc',
            compilerType: '',
        });
        for (const filename of files.filter(x => x.startsWith('cfg-arm'))) {
            it(filename, async () => {
                await DoCfgTest('', path.join(testcasespath, filename), false, armCompilerInfo);
            });
        }
    });

    describe('dex2oat', () => {
        it('names every block after its first address, including those split off after a branch', async () => {
            const compilerInfo = makeFakeCompilerInfo({
                version: '',
                group: 'dex2oat',
                instructionSet: 'aarch64',
                compilerType: '',
            });
            const asm = [
                {text: 'Instruction set:          Arm64'},
                {text: ''},
                {text: 'int Square.f(int) [24 bytes]'},
                {text: '    0x00004010    mov w0, #0x0'},
                {text: '    0x00004014    cbz w1, #+0x10 (addr 0x00004024)'},
                {text: '    0x00004018    cmp w0, w1'},
                {text: '    0x0000401c    b.ge #+0x8 (addr 0x00004024)'},
                {text: '    0x00004020    b #+0x4 (addr 0x00004024)'},
                {text: '    0x00004024    ret'},
                {text: ''},
            ];
            const structure = await generateStructure(compilerInfo, asm, false);
            const {nodes, edges} = structure['int Square.f(int) [24 bytes]'];
            expect(nodes.map(node => node.id)).toEqual(['0x4010', '0x4018', '0x4020', '0x4024']);
            expect(edges.map(({from, to, color}) => `${from} ${color} ${to}`)).toEqual([
                '0x4010 green 0x4024',
                '0x4010 red 0x4018',
                '0x4018 green 0x4024',
                '0x4018 red 0x4020',
                '0x4020 blue 0x4024',
            ]);
        });

        const oatCompilerInfo = makeFakeCompilerInfo({
            group: 'dex2oat',
            instructionSet: 'aarch64',
            version: '',
            compilerType: '',
        });

        async function getOatCfg(instructions: string[]) {
            const name = 'int Square.f(int[], int) [44 bytes]';
            const asm = ['Instruction set:          Arm64', '', name, ...instructions, ''].map(text => ({text}));
            const {[name]: cfg} = await generateStructure(oatCompilerInfo, asm, false);
            return {
                blocks: cfg.nodes.map(node => node.label.split('\n')),
                edges: cfg.edges.map(({from, to, color}) => [from, to, color]),
            };
        }

        it('keeps the first instruction after a ret', async () => {
            const {blocks, edges} = await getOatCfg([
                '    0x00004028    cmp w2, w0',
                '    0x0000402c    b.hs #+0xc (addr 0x00004038)',
                '    0x00004030    ldr w0, [x0, x2, lsl #2]',
                '    0x00004034    ret',
                '    0x00004038    mov x0, x2',
                '    0x0000403c    ret',
            ]);
            expect(blocks).toEqual([
                ['0x4028:', '    0x00004028    cmp w2, w0', '    0x0000402c    b.hs #+0xc (addr 0x00004038)'],
                ['0x4030:', '    0x00004030    ldr w0, [x0, x2, lsl #2]', '    0x00004034    ret'],
                ['0x4038:', '    0x00004038    mov x0, x2', '    0x0000403c    ret'],
            ]);
            expect(edges).toEqual([
                ['0x4028', '0x4038', 'green'],
                ['0x4028', '0x4030', 'red'],
            ]);
        });

        it('starts a block at a branch that is itself a branch target', async () => {
            const {blocks, edges} = await getOatCfg([
                '    0x00004010    cbz w1, #+0xc (addr 0x0000401c)',
                '    0x00004014    cmp w0, w1',
                '    0x00004018    mov w0, #0x0',
                '    0x0000401c    b.ge #+0x8 (addr 0x00004024)',
                '    0x00004020    mov w0, #0x1',
                '    0x00004024    ret',
            ]);
            expect(blocks.map(([id]) => id)).toEqual(['0x4010:', '0x4014:', '0x401c:', '0x4020:', '0x4024:']);
            expect(edges).toEqual([
                ['0x4010', '0x401c', 'green'],
                ['0x4010', '0x4014', 'red'],
                ['0x4014', '0x401c', 'grey'],
                ['0x401c', '0x4024', 'green'],
                ['0x401c', '0x4020', 'red'],
                ['0x4020', '0x4024', 'grey'],
            ]);
        });

        it('makes one block for a loop back to the first instruction', async () => {
            const {blocks, edges} = await getOatCfg([
                '    0x00004010    subs w1, w1, #0x1 (1)',
                '    0x00004014    b.ne #-0x4 (addr 0x00004010)',
                '    0x00004018    ret',
            ]);
            expect(blocks.map(([id]) => id)).toEqual(['0x4010:', '0x4018:']);
            expect(edges).toEqual([
                ['0x4010', '0x4010', 'green'],
                ['0x4010', '0x4018', 'red'],
            ]);
        });
    });

    describe('disassembled binaries', () => {
        const compilerInfo = makeFakeCompilerInfo({version: 'g++', compilerType: ''});

        it('finds targets llvm-objdump writes with 0x', async () => {
            const asm = [
                {text: 'f():'},
                {text: ' test   edi,edi', address: 0x0},
                {text: ' je     0x6 <f()+0x6>', address: 0x2},
                {text: ' ret', address: 0x4},
                {text: ' xor    eax,eax', address: 0x6},
                {text: ' ret', address: 0x8},
            ];
            const {'f():': cfg} = await generateStructure(compilerInfo, asm, false);
            expect(cfg.nodes.map(node => node.id)).toEqual(['f():', '4', '6']);
            expect(cfg.edges.map(({from, to, color}) => [from, to, color])).toEqual([
                ['f():', '6', 'green'],
                ['f():', '4', 'red'],
            ]);
        });

        it('classifies an instruction without the symbol objdump names', async () => {
            const asm = [
                {text: 'f():'},
                {text: ' call   20 <g(int, b)>', address: 0x0},
                {text: ' jne    b <f()+0xb>', address: 0x5},
                {text: ' ret', address: 0x7},
                {text: ' xor    eax,eax', address: 0xb},
                {text: ' ret', address: 0xd},
            ];
            const {'f():': cfg} = await generateStructure(compilerInfo, asm, false);
            expect(cfg.nodes.map(node => node.id)).toEqual(['f():', '7', 'b']);
            expect(cfg.edges.map(({from, to, color}) => [from, to, color])).toEqual([
                ['f():', 'b', 'green'],
                ['f():', '7', 'red'],
            ]);
        });
    });

    describe('jump tables', () => {
        function parseAsm(asm: string, filters: ParseFiltersAndOutputOptions) {
            return new AsmParser().processAsm(asm, filters).asm as AssemblyLine[];
        }

        // Where each block that ends in an unconditional jump goes
        async function getJumps(asmText: string, version = 'g++', instructionSet: InstructionSet = 'amd64') {
            const asm = parseAsm(asmText, {directives: true});
            const compilerInfo = makeFakeCompilerInfo({version, instructionSet, compilerType: ''});
            const jumps: Record<string, string[]> = {};
            for (const {edges} of Object.values(await generateStructure(compilerInfo, asm, false))) {
                for (const {from, to, color} of edges) if (color === 'blue') (jumps[from] ??= []).push(to);
            }
            return jumps;
        }

        it('tells two tables apart whose addresses are loaded ahead of a loop', async () => {
            // `mul cl` writes ax only
            const jumps = await getJumps(`
f:
        lea     rdx, .L4[rip]
        lea     r13, .L9[rip]
.L2:
        mul     cl
        movsx   rax, DWORD PTR [rdx+rdi*4]
        add     rax, rdx
        jmp     rax
.L4:
        .long   .L5-.L4
        .long   .L6-.L4
.L5:
        inc     edi
.L6:
        movsx   rax, DWORD PTR [r13+rsi*4]
        add     rax, r13
        jmp     rax
.L9:
        .long   .L2-.L9
        .long   .L10-.L9
.L10:
        ret`);
            expect(jumps).toEqual({'.L2:': ['.L5:', '.L6:'], '.L6:': ['.L2:', '.L10:']});
        });

        it('leaves tail calls alone', async () => {
            const jumps = await getJumps(`
f:
        test    edi, edi
        je      .L11
        lea     rdx, .L4[rip]
        mov     r8, rdx
        movsx   rax, DWORD PTR [rdx+rdi*4]
        add     rax, rdx
        jmp     rax
.L4:
        .long   .L5-.L4
        .long   .L6-.L4
        .long   .L7-.L4
        .long   .L8-.L4
        .long   .L9-.L4
.L5:
        call    get_function
        jmp     rax
.L6:
        mov     eax, esi
        jmp     [QWORD PTR [rcx+rax*8]]
.L7:
        mov     r8d, esi
        jmp     [QWORD PTR [rcx+r8*8]]
.L8:
        xor     eax, eax
        jmp     [QWORD PTR [rcx+rax*8]]
.L9:
        mov     eax, esi
        cdq
        idiv    ecx
        jmp     [QWORD PTR [rcx+rdx*8]]
.L11:
        jmp     rdx`);
            expect(jumps).toEqual({
                'f:@3': ['.L5:', '.L6:', '.L7:', '.L8:', '.L9:'],
                '.L5:': ['null:'],
                '.L6:': ['null:'],
                '.L7:': ['null:'],
                '.L8:': ['null:'],
                '.L9:': ['null:'],
                '.L11:': ['null:'],
            });
        });

        it('follows an address through the stack, as computed gotos need without optimisation', async () => {
            const jumps = await getJumps(`
f:
        movq    ops.0(,%rdi,8), %rax
        movq    %rax, -8(%rbp)
        jmp     .L3
.L4:
        decl    %edi
        jmp     *-8(%rbp)
.L5:
        ret
.L3:
        movq    -8(%rbp), %rax
        jmp     *%rax
ops.0:
        .quad   .L4
        .quad   .L5`);
            expect(jumps).toEqual({'f:': ['.L3:'], '.L4:': ['.L4:', '.L5:'], '.L3:': ['.L4:', '.L5:']});
        });

        it('adds the offset in a table to the address of the GOT in 32-bit code, with comments', async () => {
            const jumps = await getJumps(`
f:
        movl    .L4@GOTOFF(%ebx,%eax,4), %eax   #* n, tmp87
        addl    %ebx, %eax      # tmp82, tmp88
        jmp     *%eax   # tmp88
.L4:
        .long   .L5@GOTOFF
        .long   .L6@GOTOFF
.L5:
        incl    %edx
.L6:
        ret`);
            expect(jumps).toEqual({'f:': ['.L5:', '.L6:']});
        });

        it('finds the table of a switch that only a jump it cannot resolve leads to', async () => {
            const jumps = await getJumps(`
f:
        jmp     [QWORD PTR [rsp+rdi*8]]
.L2:
        jmp     [QWORD PTR .L4[0+rsi*8]]
.L4:
        .quad   .L5
        .quad   .L6
.L5:
        inc     eax
.L6:
        ret`);
            expect(jumps).toEqual({'f:': ['null:'], '.L2:': ['.L5:', '.L6:']});
        });

        it('reads RISC-V code', async () => {
            const asm = `
f:
        lla     a5,.L4
        sd      a5,8(sp)
        call    g
        ld      a4,8(sp)
        slli    a0,a0,2
        add     a0,a0,a4
        lw      a0,0(a0)
        add     a0,a0,a4
        jr      a0
.L4:
        .word   .L5-.L4
        .word   .L6-.L4
.L5:
        call    get_function
        jr      a0
.L6:
        ret`;
            expect(await getJumps(asm, 'gcc', 'riscv64')).toEqual({'f:': ['.L5:', '.L6:'], '.L5:': ['null:']});
        });

        it('reads MIPS code, where a delay slot follows the jump', async () => {
            const asm = `
        .file 1 "example.c"
f:
        .loc 1 4 5
        lui     $3,%hi($L4)
        sll     $4,$4,2
        addiu   $3,$3,%lo($L4)
        addu    $4,$3,$4
        lw      $2,0($4)
        jr      $2
        nop
$L4:
        .word   $L5
        .word   $L6
$L5:
1:      jalr    $25
        nop
        jr      $2
        nop
$L6:
        jr      $31
        nop`;
            expect(await getJumps(asm, 'gcc', 'mips')).toEqual({'f:': ['$L5:', '$L6:'], '$L5:': ['null:']});
        });

        it('leaves a tail call in 32-bit Arm code alone', async () => {
            const asm = `
f:
        adr     r2, .LJTI0_0
        ldr     r0, [r2, r0, lsl #2]
        add     pc, r2, r0
.LJTI0_0:
        .long   .LBB0_1-.LJTI0_0
        .long   .LBB0_2-.LJTI0_0
.LBB0_1:
        bl      get_function
        bx      r0
.LBB0_2:
        bx      lr`;
            expect(await getJumps(asm, 'clang', 'arm32')).toMatchObject({'.LBB0_1:': ['null:']});
        });

        it('follows an address through AArch64 code', () => {
            const asm = parseAsm(
                `
f:
        adrp    x9, .LJTI0_0
        add     x9, x9, :lo12:.LJTI0_0
        str     x9, [sp, #8]
        bl      g
        ldr     x9, [sp, #8]
        adr     x10, .LBB0_1
        ldrb    w0, [x9, x8]
        add     x10, x10, x0, lsl #2
        br      x10
.LBB0_1:
        bl      get_function
        br      x0
.LBB0_2:
        ret
.LJTI0_0:
        .byte   (.LBB0_1-.LBB0_1)>>2
        .byte   (.LBB0_2-.LBB0_1)>>2`,
                {directives: true},
            );
            const blocks = [
                {nameId: 'f:', start: 1, end: 10, jump: 9},
                {nameId: '.LBB0_1:', start: 11, end: 13, jump: 12},
                {nameId: '.LBB0_2:', start: 14, end: 15, jump: 14},
            ];
            const edges = ['f:', '.LBB0_1:'].map(from => ({from, to: 'null:', arrows: 'to', color: 'blue' as const}));
            const jumps = resolveIndirectJumps(asm, blocks, edges, findJumpTables(asm, ['.']));
            expect([...jumps].map(([block, {targets}]) => [block, targets])).toEqual([['f:', ['.LBB0_1', '.LBB0_2']]]);
        });

        it('takes no other data for a table', async () => {
            // A function descriptor in PowerPC's ELFv1 ABI, an array of strings, and debug info
            const asm = `
f:
        .quad   .Lfunc_begin0
        .quad   .TOC.@tocbase
        .quad   0
.Lfunc_begin0:
        bl      f
.Ltmp0:
        nop
.Ltmp1:
        blr
names:
        .quad   .L.str
        .quad   .L.str.1
.L.str:
        .asciz  "zero"
.L.str.1:
        .asciz  "one"
g:
        ld      3, names@toc(2)
        blr
.Ldebug_loc0:
        .quad   .Ltmp0
        .quad   .Ltmp1`;
            const compilerInfo = makeFakeCompilerInfo({version: 'clang', compilerType: ''});
            const structure = await generateStructure(compilerInfo, parseAsm(asm, {}), false);
            expect(Object.values(structure).map(({nodes}) => nodes.map(node => node.id))).toEqual([['f:'], ['g:']]);
        });
    });

    describe('msvc', () => {
        const msvcCompilerInfo = makeFakeCompilerInfo({
            group: 'vc',
            version: 'vc2022',
            compilerType: 'vc',
        });
        for (const filename of files.filter(x => x.includes('msvc'))) {
            it(filename, async () => {
                await DoCfgTest('vc', path.join(testcasespath, filename), false, msvcCompilerInfo);
            });
        }
    });

    describe('llvmir', () => {
        for (const filename of files.filter(x => x.includes('llvmir'))) {
            it(filename, async () => {
                await DoCfgTest('clang', path.join(testcasespath, filename), true);
            });
        }
    });

    describe('python', () => {
        const pythonCompilerInfo = makeFakeCompilerInfo({
            instructionSet: 'python',
            group: 'python3',
            version: 'Python 3.12.1',
            compilerType: 'python',
        });

        for (const filename of files.filter(x => x.includes('python'))) {
            it(filename, async () => {
                await DoCfgTest('python', path.join(testcasespath, filename), false, pythonCompilerInfo);
            });
        }
    });

    describe('xtensa', () => {
        // instructionSet is a real value, group/version/compilerType just need to be distinct from others
        const xtensaCompilerInfo = makeFakeCompilerInfo({
            instructionSet: 'xtensa',
            group: 'xtensa',
            version: 'xtensa',
            compilerType: 'xtensa',
        });

        for (const filename of files.filter(x => x.includes('xtensa'))) {
            it(filename, async () => {
                await DoCfgTest('python', path.join(testcasespath, filename), false, xtensaCompilerInfo);
            });
        }
    });

    describe('riscv', () => {
        for (const filename of files.filter(x => x.startsWith('cfg-riscv'))) {
            // As configured on godbolt.org: clang is detected from its version, while the rv32gcc/rv64gcc
            // groups have no dedicated cfg parser and use the base one
            const isClang = filename.includes('clang');
            const riscvCompilerInfo = makeFakeCompilerInfo({
                instructionSet: 'riscv64',
                group: isClang ? 'rv64clang' : 'rv64gcc',
                version: isClang ? 'clang' : 'gcc',
                compilerType: '',
            });
            it(filename, async () => {
                await DoCfgTest('', path.join(testcasespath, filename), false, riscvCompilerInfo);
            });
        }

        it.each([
            ['bgeu    a0, a1, .LBB0_2', InstructionType.conditionalJmpInst],
            ['bltz    a0, .L3', InstructionType.conditionalJmpInst],
            ['c.bnez  a0, .L3', InstructionType.conditionalJmpInst],
            ['beq     a0, zero, .LBB0_2', InstructionType.conditionalJmpInst],
            ['j       .L3', InstructionType.jmp],
            ['c.j     .LBB0_3', InstructionType.jmp],
            ['jal     zero, .LBB0_3', InstructionType.jmp],
            ['jal     x0, .LBB0_3', InstructionType.jmp],
            ['jr      a5', InstructionType.jmp],
            ['jalr    zero, 0(a5)', InstructionType.jmp],
            ['jalr    zero, a5, 0', InstructionType.jmp],
            ['jr      ra', InstructionType.retInst],
            ['jr      x1', InstructionType.retInst],
            ['c.jr    ra', InstructionType.retInst],
            ['jalr    zero, 0(ra)', InstructionType.retInst],
            ['jalr    x0, 0(x1)', InstructionType.retInst],
            ['jalr    zero, ra, 0', InstructionType.retInst],
            ['ret', InstructionType.retInst],
            ['mret', InstructionType.retInst],
            ['tail    foo', InstructionType.retInst],
            ['call    foo', InstructionType.notRetInst],
            ['jal     foo', InstructionType.notRetInst],
            ['jal     ra, foo', InstructionType.notRetInst],
            ['jalr    a5', InstructionType.notRetInst],
            ['c.jalr  a2', InstructionType.notRetInst],
            ['jalr    ra, 0(a2)', InstructionType.notRetInst],
            ['jalr    x1, 0(x12)', InstructionType.notRetInst],
            ['sb      a0, 0(sp)', InstructionType.notRetInst],
        ])('classifies %s', (inst, expected) => {
            expect(new RiscvInstructionSetInfo().getInstructionType(`        ${inst}`)).toEqual(expected);
        });
    });

    describe('mips', () => {
        for (const filename of files.filter(x => x.startsWith('cfg-mips'))) {
            const isClang = filename.includes('clang');
            const mipsCompilerInfo = makeFakeCompilerInfo({
                instructionSet: 'mips',
                group: isClang ? 'mips-clang' : filename.includes('gcc64') ? 'mips64' : 'mips',
                version: isClang ? 'clang' : 'gcc',
                compilerType: '',
            });
            it(filename, async () => {
                await DoCfgTest('', path.join(testcasespath, filename), false, mipsCompilerInfo);
            });
        }

        it.each([
            ['beq     $2,$0,$L6', InstructionType.conditionalJmpInst],
            ['bnez    $1, $BB0_2', InstructionType.conditionalJmpInst],
            ['blez    $5,.L4', InstructionType.conditionalJmpInst],
            ['bnel    $4,$5,$L3', InstructionType.conditionalJmpInst],
            ['bltc    $2,$4,$L6', InstructionType.conditionalJmpInst],
            ['bgeiuc  $a0,6,.L20', InstructionType.conditionalJmpInst],
            ['bc1t    $L5', InstructionType.conditionalJmpInst],
            ['bc1eqz  $f0,$L5', InstructionType.conditionalJmpInst],
            ['bnz.w   $w0,$L5', InstructionType.conditionalJmpInst],
            ['bbit0   $4,3,.L5', InstructionType.conditionalJmpInst],
            ['bteqz   $L6', InstructionType.conditionalJmpInst],
            ['beqz16  $4,$L6', InstructionType.conditionalJmpInst],
            ['b       $BB0_3', InstructionType.jmp],
            ['bc      .L3', InstructionType.jmp],
            ['j       $L3', InstructionType.jmp],
            ['jr      $25', InstructionType.jmp],
            ['jrc     $2', InstructionType.jmp],
            ['brsc    $a3', InstructionType.jmp],
            ['jalr    $0,$25', InstructionType.jmp],
            ['jr      $31', InstructionType.retInst],
            ['jr      $ra', InstructionType.retInst],
            ['j       $31', InstructionType.retInst],
            ['jrc     $ra', InstructionType.retInst],
            ['jr16    $ra', InstructionType.retInst],
            ['jalr    $zero, $ra', InstructionType.retInst],
            ['jraddiusp 32', InstructionType.retInst],
            ['restore.jrc 16,$ra,$gp', InstructionType.retInst],
            ['jal     ext(int)', InstructionType.notRetInst],
            ['jalr    $25', InstructionType.notRetInst],
            ['1:      jalr        $25', InstructionType.notRetInst],
            ['jalr    $31,$25', InstructionType.notRetInst],
            ['jalrc   $a3', InstructionType.notRetInst],
            ['bal     $L5', InstructionType.notRetInst],
            ['balc    _Z4ext2i', InstructionType.notRetInst],
            ['bgezal  $4,$L5', InstructionType.notRetInst],
            ['beqzalc $4,$L5', InstructionType.notRetInst],
            ['bnegi.w $w0,$w1,3', InstructionType.notRetInst],
            ['addiu   $sp,$sp,-32', InstructionType.notRetInst],
        ])('classifies %s', (inst, expected) => {
            expect(new MipsInstructionSetInfo().getInstructionType(`        ${inst}`)).toEqual(expected);
        });

        it.each([
            ['beq     $2,$0,$L6', true],
            ['bnel    $4,$5,$L3', true],
            ['b       $BB0_3', true],
            ['jr      $31', true],
            ['jal     ext(int)', true],
            ['jalr    $25', true],
            ['bc1eqz  $f0,$L5', true],
            ['bltc    $2,$4,$L6', false],
            ['beqzc   $4,$L13', false],
            ['bc      .L3', false],
            ['balc    _Z4ext2i', false],
            ['jrc     $31', false],
            ['jalrc   $a3', false],
            ['jraddiusp 32', false],
            ['bteqz   $L6', false],
            ['addiu   $sp,$sp,-32', false],
        ])('knows whether %s has a delay slot', (inst, expected) => {
            expect(new MipsInstructionSetInfo().hasDelaySlot(`        ${inst}`)).toEqual(expected);
        });
    });

    describe('loongarch', () => {
        for (const filename of files.filter(x => x.startsWith('cfg-loongarch'))) {
            const isClang = filename.includes('clang');
            const loongarchCompilerInfo = makeFakeCompilerInfo({
                instructionSet: 'loongarch',
                group: isClang ? 'loongarch64clang' : 'gccloongarch64',
                version: isClang ? 'clang' : 'gcc',
                compilerType: '',
            });
            it(filename, async () => {
                await DoCfgTest('', path.join(testcasespath, filename), false, loongarchCompilerInfo);
            });
        }

        it.each([
            ['bgt     $r4,$r12,.L6', InstructionType.conditionalJmpInst],
            ['blt     $a0, $a1, .LBB0_2', InstructionType.conditionalJmpInst],
            ['bgeu    $a1, $a2, .LBB0_4', InstructionType.conditionalJmpInst],
            ['bnez    $r12,.L9', InstructionType.conditionalJmpInst],
            ['blez    $a1, .LBB0_3', InstructionType.conditionalJmpInst],
            ['bceqz   $fcc0, .L3', InstructionType.conditionalJmpInst],
            ['b       .L3', InstructionType.jmp],
            ['jr      $r12', InstructionType.jmp],
            ['jr      $t8', InstructionType.jmp],
            ['jirl    $zero, $a0, 0', InstructionType.jmp],
            ['jr      $r1', InstructionType.retInst],
            ['jr      $ra', InstructionType.retInst],
            ['jirl    $zero, $ra, 0', InstructionType.retInst],
            ['jirl    $r0, $r1, 0', InstructionType.retInst],
            ['ret', InstructionType.retInst],
            ['tail36  $t8, foo', InstructionType.retInst],
            ['bl      %plt(_Z4ext2i)', InstructionType.notRetInst],
            ['jirl    $ra, $ra, 0', InstructionType.notRetInst],
            ['call36  foo', InstructionType.notRetInst],
            ['bstrpick.d $r4,$r4,31,0', InstructionType.notRetInst],
            ['bytepick.d $a0, $a1, $a2, 3', InstructionType.notRetInst],
            ['bitrev.w $a0, $a1', InstructionType.notRetInst],
        ])('classifies %s', (inst, expected) => {
            expect(new LoongArchInstructionSetInfo().getInstructionType(`        ${inst}`)).toEqual(expected);
        });
    });

    describe('golang', () => {
        // As configured on godbolt.org
        const golangCompilerInfo = (group: string, instructionSet: string) =>
            makeFakeCompilerInfo({
                instructionSet: instructionSet as CompilerInfo['instructionSet'],
                group,
                version: 'go version go1.26.0 linux/amd64',
                compilerType: 'golang',
            });

        // The target a fixture was compiled for, by a word in its name; amd64 when none matches
        const targets = [
            ['mips', 'mips32legl', 'mips'],
            ['arm', 'arm32gl', 'arm32'],
            ['riscv64', 'riscvgl', 'riscv64'],
            ['s390x', 's390xgl', 's390x'],
        ];
        for (const filename of files.filter(x => x.startsWith('cfg-golang'))) {
            const [, group, isa] = targets.find(([word]) => filename.includes(word)) ?? ['', 'amd64gl', 'amd64'];
            const compilerInfo = golangCompilerInfo(group, isa);
            it(filename, async () => {
                await DoCfgTest('', path.join(testcasespath, filename), false, compilerInfo);
            });
        }

        it('leaves a disassembled binary to the base parser', async () => {
            const asm = [
                {text: 'main.main:'},
                {text: ' cmp    rsp,QWORD PTR [r14+0x10]'},
                {text: ' jbe    49822c <main.main+0x6c>'},
                {text: ' ret '},
            ];
            const golang = await generateStructure(golangCompilerInfo('amd64gl', 'amd64'), asm, false);
            const base = await generateStructure(makeFakeCompilerInfo({version: '', compilerType: ''}), asm, false);
            expect(golang).toEqual(base);
        });

        it.each([
            ['JLE     main_main_pc85', InstructionType.conditionalJmpInst],
            ['BEQ     R6, main_Sum_pc80', InstructionType.conditionalJmpInst],
            ['TBZ     $3, R1, main_f_pc12', InstructionType.conditionalJmpInst],
            ['CMPUBGE R1, $3, main_f_pc12', InstructionType.conditionalJmpInst],
            ['JGE     main_Max[go_shape_string,go_shape_int]_pc9', InstructionType.conditionalJmpInst],
            ['JMP     main_main_pc102', InstructionType.jmp],
            ['JMP     main_f_pc4_1', InstructionType.jmp],
            ['RET', InstructionType.retInst],
            ['RET     (R30)', InstructionType.retInst],
            ['JMP     (R31)', InstructionType.retInst],
            ['JMP     LR', InstructionType.retInst],
            ['JMP     runtime.morestack(SB)', InstructionType.retInst],
            ['JMP     (CX)(AX*8)', InstructionType.retInst],
            ['CALL    runtime.panicBounds(SB)', InstructionType.retInst],
            ['CALL    runtime.gopanic(SB)', InstructionType.retInst],
            ['CALL    runtime.block(SB)', InstructionType.retInst],
            ['CALL    os.Chdir(SB)', InstructionType.notRetInst],
            ['CALL    runtime.morestack_noctxt(SB)', InstructionType.notRetInst],
            ['CALL    runtime.blockevent(SB)', InstructionType.notRetInst],
            ['MOVW.P  28(R13), R15', InstructionType.notRetInst],
            ['MOVQ    main.xs_pc1+8(FP), AX', InstructionType.notRetInst],
            ['TEXT    main.main(SB), ABIInternal, $56-0', InstructionType.notRetInst],
        ])('classifies %s', (inst, expected) => {
            expect(new GolangInstructionSetInfo('amd64').getInstructionType(`        ${inst}`)).toEqual(expected);
        });

        it.each([
            ['JAL     X0, main_Sum_pc14', InstructionType.jmp],
            ['BLTU    X6, SP, main_Pair_pc36', InstructionType.conditionalJmpInst],
            ['BLEZ    X11, main_Sum_pc44', InstructionType.conditionalJmpInst],
            ['JALR    X0, X1', InstructionType.retInst],
            ['JAL     X0, runtime.morestack(SB)', InstructionType.retInst],
            ['JAL     X1, runtime.panicBounds(SB)', InstructionType.retInst],
            ['JAL     X1, runtime.printint(SB)', InstructionType.notRetInst],
            ['JAL     X5, runtime.morestack_noctxt(SB)', InstructionType.notRetInst],
            ['JALR    X1, X5', InstructionType.notRetInst],
        ])('classifies riscv64 %s', (inst, expected) => {
            expect(new GolangInstructionSetInfo('riscv64').getInstructionType(`        ${inst}`)).toEqual(expected);
        });

        it('takes a pop into arm32 R15 for a return', () => {
            expect(new GolangInstructionSetInfo('arm32').getInstructionType('        MOVW.P  28(R13), R15')).toEqual(
                InstructionType.retInst,
            );
        });

        it.each([
            ['mips', 'BEQ     R6, main_Sum_pc80', true],
            ['mips', 'JMP     (R31)', true],
            ['mips', 'CALL    runtime.morestack(SB)', false],
            ['mips', 'CALL    runtime.panicBounds(SB)', true],
            ['amd64', 'JLE     main_main_pc85', false],
            ['amd64', 'CALL    runtime.panicBounds(SB)', true],
            ['amd64', 'CALL    os.Chdir(SB)', false],
            ['riscv64', 'JAL     X1, runtime.gopanic(SB)', true],
            ['riscv64', 'JAL     X0, main_Sum_pc8', false],
        ])('knows whether %s %s has a delay slot', (isa, inst, expected) => {
            expect(new GolangInstructionSetInfo(isa).hasDelaySlot(`        ${inst}`)).toEqual(expected);
        });
    });
});
