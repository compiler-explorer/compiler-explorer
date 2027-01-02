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
import {GolangInstructionSetInfo} from '../lib/cfg/instruction-sets/golang.js';
import {
    InstructionType,
    LoongArchInstructionSetInfo,
    MipsInstructionSetInfo,
    RiscvInstructionSetInfo,
} from '../lib/cfg/instruction-sets/index.js';
import {ElixirCompiler} from '../lib/compilers/elixir.js';
import {AsmRegex} from '../lib/parsers/asmregex.js';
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

    it.each<InstructionSet>([
        'amd64',
        'powerpc',
        '6502',
        'python',
        'beam',
        'dex',
        'hook',
        'java',
        'mpy',
        'perl',
        'ptx',
        'spirv',
    ])('is offered for %s', instructionSet => {
        const compiler = new BaseCompiler(makeFakeCompilerInfo({exe: 'cc', instructionSet, lang: 'c++'}), env);
        expect(compiler.isCfgCompiler()).toBe(true);
    });

    it('is not offered for Elixir, whose listing is truncated', () => {
        const info = makeFakeCompilerInfo({exe: 'elixir', instructionSet: 'beam', lang: 'c++'});
        expect(new ElixirCompiler(info, env).isCfgCompiler()).toBe(false);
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

    describe('llvm', () => {
        // As configured on godbolt.org: nothing in the version or group says that these are built on LLVM
        const flangCompilerInfo = makeFakeCompilerInfo({
            instructionSet: 'amd64',
            group: 'clang_llvmflang',
            version: 'flang version 24.0.0git',
            compilerType: 'flang',
        });
        for (const filename of files.filter(x => x.startsWith('cfg-llvm.'))) {
            it(filename, async () => {
                await DoCfgTest('', path.join(testcasespath, filename), false, flangCompilerInfo);
            });
        }

        it('finds the blocks of targets whose local labels have no dot', async () => {
            const asm = [
                '_f:',
                '        test    edi, edi',
                '        je      LBB0_2',
                '        mov     eax, 1',
                '        ret',
                'LBB0_2:',
                '        xor     eax, eax',
                '        ret',
                '_g:',
                '        ret',
            ].map(text => ({text}));
            const structure = await generateStructure(
                makeFakeCompilerInfo({version: 'clang', compilerType: ''}),
                asm,
                false,
            );
            expect(Object.keys(structure)).toEqual(['_f:', '_g:']);
            const {nodes, edges} = structure['_f:'];
            expect(nodes.map(node => node.id)).toEqual(['_f:', '_f:@3', 'LBB0_2:']);
            expect(edges.map(({from, to, color}) => [from, to, color])).toEqual([
                ['_f:', 'LBB0_2:', 'green'],
                ['_f:', '_f:@3', 'red'],
            ]);
        });
    });

    describe('comments unfiltered', () => {
        it('ignores comment-only lines in GCC output without stripping inline comments', async () => {
            const info = makeFakeCompilerInfo({version: 'g++', compilerType: ''});
            const code = [
                {text: 'f(int):'},
                {text: '        test    edi, edi', source: {file: null, line: 2}},
                {text: '        jle     .L2', source: {file: null, line: 2}},
                {text: '        mov     eax, 1  # imm', source: {file: null, line: 3}},
                {text: '        ret', source: {file: null, line: 3}},
                {text: '.L2:'},
                {text: '        xor     eax, eax', source: {file: null, line: 5}},
                {text: '        ret', source: {file: null, line: 5}},
            ];
            const withComments = [
                {text: '# GNU C++17 (GCC) version 14.2.0 (x86_64-linux-gnu)'},
                {text: '# options passed: -O1'},
                code[0],
                {text: '# /app/example.cpp:1: int f(int n) {'},
                code[1],
                code[2],
                {text: '# /app/example.cpp:3: return 1;'},
                code[3],
                code[4],
                {text: '        @ args = 0, pretend = 0, frame = 0'},
                {text: '/* prologue: function */'},
                {text: '; trailing note: ok'},
                code[5],
                {text: '# /app/example.cpp:5: return 0;'},
                code[6],
                code[7],
            ];
            const expected = await generateStructure(info, code, false);
            const actual = await generateStructure(info, withComments, false);
            expect(Object.keys(actual)).toEqual(['f(int):']);
            expect(actual).toEqual(expected);
            expect(actual['f(int):'].nodes.map(node => node.label).join('\n')).toContain('mov     eax, 1  # imm');
        });

        it('strips semicolon comments in arm64 macOS clang output while keeping ARM immediates', async () => {
            const info = makeFakeCompilerInfo({version: 'clang', compilerType: '', instructionSet: 'aarch64'});
            const code = [
                {text: '_f:'},
                {text: '        cmp     w0, #0', source: {file: null, line: 2}},
                {text: '        b.le    LBB0_2', source: {file: null, line: 2}},
                {text: '        add     w0, w0, #0x10', source: {file: null, line: 3}},
                {text: '        ret', source: {file: null, line: 3}},
                {text: 'LBB0_2:'},
                {text: '        mov     w0, #0', source: {file: null, line: 5}},
                {text: '        ret', source: {file: null, line: 5}},
            ];
            const withComments = [
                {text: '_f:                                     ; @f'},
                {text: '; %bb.0:'},
                {text: '        cmp     w0, #0                  ; =0', source: {file: null, line: 2}},
                {text: '        b.le    LBB0_2', source: {file: null, line: 2}},
                {text: '; %bb.1:'},
                {text: '        add     w0, w0, #0x10           ; =16', source: {file: null, line: 3}},
                {text: '        ret', source: {file: null, line: 3}},
                {text: 'LBB0_2:                                 ; %bb.2'},
                {text: '; %bb.5:'},
                {text: '        mov     w0, #0                  ; =0', source: {file: null, line: 5}},
                {text: '        ret', source: {file: null, line: 5}},
            ];
            const expected = await generateStructure(info, code, false);
            const actual = await generateStructure(info, withComments, false);
            expect(Object.keys(actual)).toEqual(['_f:']);
            expect(actual).toEqual(expected);
            expect(actual['_f:'].nodes.map(node => node.id)).toEqual(['_f:', '_f:@3', 'LBB0_2:']);
            expect(actual['_f:'].edges.map(({from, to, color}) => [from, to, color])).toEqual([
                ['_f:', 'LBB0_2:', 'green'],
                ['_f:', '_f:@3', 'red'],
            ]);
            expect(actual['_f:'].nodes.map(node => node.label).join('\n')).toContain('#0x10');
        });

        it('strips ## and comment-only lines in x86_64 macOS clang output without leaving trailing #', async () => {
            const info = makeFakeCompilerInfo({version: 'clang', compilerType: ''});
            const code = [
                {text: '_f:'},
                {text: '        test    edi, edi', source: {file: null, line: 2}},
                {text: '        je      LBB0_2', source: {file: null, line: 2}},
                {text: '        mov     eax, 1', source: {file: null, line: 3}},
                {text: '        ret', source: {file: null, line: 3}},
                {text: 'LBB0_2:'},
                {text: '        xor     eax, eax', source: {file: null, line: 5}},
                {text: '        ret', source: {file: null, line: 5}},
            ];
            const withComments = [
                {text: '_f:                                     ## @f'},
                {text: '## %bb.0:'},
                {text: '        #DEBUG_VALUE: f:n <- $edi'},
                code[1],
                code[2],
                {text: '        mov     eax, 1                  ## imm = 0x1', source: {file: null, line: 3}},
                code[4],
                {text: 'LBB0_2:                                 ## %bb.2'},
                {text: '        // kill: def $eax'},
                code[6],
                code[7],
            ];
            const expected = await generateStructure(info, code, false);
            const actual = await generateStructure(info, withComments, false);
            expect(Object.keys(actual)).toEqual(['_f:']);
            expect(actual).toEqual(expected);
            expect(actual['_f:'].nodes.map(node => node.id)).toEqual(['_f:', '_f:@3', 'LBB0_2:']);
            expect(actual['_f:'].edges.map(({from, to, color}) => [from, to, color])).toEqual([
                ['_f:', 'LBB0_2:', 'green'],
                ['_f:', '_f:@3', 'red'],
            ]);
        });

        it('strips comments immediately after a label colon while preserving ARM immediates', async () => {
            const info = makeFakeCompilerInfo({version: 'clang', compilerType: '', instructionSet: 'aarch64'});
            const code = [
                {text: 'f:'},
                {text: '        cmp     w0, #0', source: {file: null, line: 2}},
                {text: '        b.eq    .LBB0_2', source: {file: null, line: 2}},
                {text: '        b.lt    .LBB0_3', source: {file: null, line: 3}},
                {text: '        b       .LBB0_4', source: {file: null, line: 4}},
                {text: '.LBB0_2:'},
                {text: '        mov     r0, #1', source: {file: null, line: 5}},
                {text: '        add     sp, sp, #16', source: {file: null, line: 5}},
                {text: '        ret', source: {file: null, line: 5}},
                {text: '.LBB0_3:'},
                {text: '        add     w0, w0, #-4', source: {file: null, line: 6}},
                {text: '        mov     r0, #$10', source: {file: null, line: 6}},
                {text: '        add     x0, x0, #:lo12:foo', source: {file: null, line: 6}},
                {text: '        ret', source: {file: null, line: 6}},
                {text: '.LBB0_4:'},
                {text: '        mov     x0, #1', source: {file: null, line: 7}},
                {text: '        ret', source: {file: null, line: 7}},
            ];
            const withComments = [
                {text: 'f:; @f'},
                code[1],
                code[2],
                code[3],
                code[4],
                {text: '.LBB0_2:# block'},
                code[6],
                code[7],
                code[8],
                {text: '.LBB0_3:// block'},
                code[10],
                code[11],
                code[12],
                code[13],
                {text: '.LBB0_4:## macOS comment'},
                {text: '        mov     x0, #1 ## macOS comment', source: {file: null, line: 7}},
                code[16],
            ];
            const expected = await generateStructure(info, code, false);
            const actual = await generateStructure(info, withComments, false);
            expect(Object.keys(actual)).toEqual(['f:']);
            expect(actual).toEqual(expected);
            expect(actual['f:'].nodes.map(node => node.id)).toEqual([
                'f:',
                'f:@3',
                'f:@4',
                '.LBB0_2:',
                '.LBB0_3:',
                '.LBB0_4:',
            ]);
            expect(actual['f:'].edges.map(({from, to, color}) => [from, to, color])).toEqual([
                ['f:', '.LBB0_2:', 'green'],
                ['f:', 'f:@3', 'red'],
                ['f:@3', '.LBB0_3:', 'green'],
                ['f:@3', 'f:@4', 'red'],
                ['f:@4', '.LBB0_4:', 'blue'],
            ]);
            const labels = actual['f:'].nodes.map(node => node.label).join('\n');
            expect(labels).toContain('mov     r0, #1');
            expect(labels).toContain('add     sp, sp, #16');
            expect(labels).toContain('add     w0, w0, #-4');
            expect(labels).toContain('mov     r0, #$10');
            expect(labels).toContain('add     x0, x0, #:lo12:foo');
            expect(labels).toContain('mov     x0, #1');
            expect(labels).not.toContain('macOS comment');
        });

        it('preserves Hexagon extended immediates (##) while stripping ## comments', async () => {
            const info = makeFakeCompilerInfo({
                version: 'clang',
                compilerType: '',
                instructionSet: 'hexagon',
            });
            const asm = [
                {text: 'f:                                      // @f'},
                {text: '## standalone comment'},
                {text: '        r0 = ##123456', source: {file: null, line: 2}},
                {text: '        r1 = ##-4                       // extended immediate', source: {file: null, line: 3}},
                {text: '        r2 = ##foo                      ## macOS comment', source: {file: null, line: 4}},
                {text: '        r3 = ##0x10                     ##', source: {file: null, line: 5}},
                {text: '        ret', source: {file: null, line: 6}},
            ];
            const actual = await generateStructure(info, asm, false);
            expect(Object.keys(actual)).toEqual(['f:']);
            expect(actual['f:'].nodes).toEqual([
                {
                    id: 'f:',
                    label: 'f:\n        r0 = ##123456\n        r1 = ##-4\n        r2 = ##foo\n        r3 = ##0x10\n        ret',
                },
            ]);
        });
    });

    describe('icc', () => {
        const iccCompilerInfo = makeFakeCompilerInfo({
            instructionSet: 'amd64',
            group: 'icc',
            version: 'icc (ICC) 2021.9.0 20230302',
            compilerType: '',
        });
        for (const filename of files.filter(x => x.startsWith('cfg-icc'))) {
            it(filename, async () => {
                await DoCfgTest('', path.join(testcasespath, filename), false, iccCompilerInfo);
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

    describe('bytecode', () => {
        function bytecodeCompilerInfo(instructionSet: InstructionSet) {
            // Several of these come from compilers based on clang, which mustn't select the clang parser
            return makeFakeCompilerInfo({instructionSet, group: '', version: 'clang version 21.1.0', compilerType: ''});
        }

        for (const filename of files.filter(x => x.startsWith('cfg-bytecode'))) {
            it(filename, async () => {
                const instructionSet = filename.split('.')[1] as InstructionSet;
                const compilerInfo = bytecodeCompilerInfo(instructionSet);
                await DoCfgTest('', path.join(testcasespath, filename), false, compilerInfo);
            });
        }

        async function getCfgs(instructionSet: InstructionSet, listing: string) {
            const asm = listing.split('\n').map(text => ({text}));
            const cfgs = await generateStructure(bytecodeCompilerInfo(instructionSet), asm, false);
            return Object.fromEntries(
                Object.entries(cfgs).map(([name, {nodes, edges}]) => [
                    name,
                    {
                        blocks: nodes.map(node => node.id),
                        edges: edges.map(({from, to, color}) => `${from} ${color} ${to}`),
                    },
                ]),
            );
        }

        it.each<InstructionSet>(['beam', 'dex', 'hook', 'java', 'mpy', 'perl', 'ptx', 'python', 'sass', 'spirv'])(
            'finds no functions in an error message for %s',
            async instructionSet => {
                expect(await getCfgs(instructionSet, '<Compilation failed>')).toEqual({});
                expect(await getCfgs(instructionSet, '')).toEqual({});
            },
        );

        describe('python', () => {
            async function getPythonCfg(name: string, body: string) {
                const header = `Disassembly of <code object ${name} at 0x7f3a5c0d2e10, file "example.py", line 1>:`;
                return getCfgs('python', `${header}\n${body}`);
            }

            it('names functions after their code objects', async () => {
                const body = '  1           0 RETURN_VALUE';
                const cfgs = await getCfgs(
                    'python',
                    [
                        '  1           0 LOAD_CONST               0 (<code object f at 0x7f3a5c0d2e10, file "example.py", line 1>)',
                        'Disassembly of <code object f at 0x7f3a5c0d2e10, file "example.py", line 1>:',
                        body,
                        'Disassembly of <code object <lambda> at 0x7f3a5c0d2e20, file "example.py", line 2>:',
                        body,
                        'Disassembly of <code object <lambda> at 0x7f3a5c0d2e30, file "example.py", line 3>:',
                        body,
                        "Disassembly of <code object g, file 'example.py', line 4>:",
                        body,
                    ].join('\n'),
                );
                expect(Object.keys(cfgs)).toEqual(['f', '<lambda>', '<lambda> (2)', 'g']);
            });

            it('follows absolute jumps, which older versions print without a comment', async () => {
                const cfgs = await getPythonCfg(
                    'f',
                    `  2           0 LOAD_FAST                0 (x)
              2 POP_JUMP_IF_FALSE        6
  3           4 JUMP_ABSOLUTE            0
  4     >>    6 LOAD_CONST               0 (None)
              8 RETURN_VALUE`,
                );
                expect(cfgs['f'].edges).toEqual(['f: green 6', 'f: red 4', '4 blue f:']);
            });

            it('takes a break to the end of its own loop', async () => {
                const cfgs = await getPythonCfg(
                    'f',
                    `  2           0 SETUP_LOOP              18 (to 20)
        >>    2 SETUP_LOOP               6 (to 10)
  3     >>    4 BREAK_LOOP
              6 JUMP_ABSOLUTE            4
              8 POP_BLOCK
  4     >>   10 LOAD_FAST                0 (x)
             12 POP_JUMP_IF_FALSE        2
  5          14 BREAK_LOOP
             16 JUMP_ABSOLUTE            2
             18 POP_BLOCK
  6     >>   20 LOAD_CONST               0 (None)
             22 RETURN_VALUE`,
                );
                expect(cfgs['f'].edges).toContain('4 blue 10');
                expect(cfgs['f'].edges).toContain('14 blue 20');
            });

            it('includes the last offset of an exception range', async () => {
                const cfgs = await getPythonCfg(
                    'f',
                    `  2           0 NOP
              2 POP_JUMP_IF_FALSE        1 (to 6)
              4 RETURN_VALUE
        >>    6 RETURN_VALUE
        >>    8 RERAISE                  0
ExceptionTable:
  4 to 6 -> 8 [0]`,
                );
                expect(cfgs['f'].edges).toEqual(['f: green 6', 'f: red 4', '4 grey 8', '6 grey 8']);
            });

            it('excludes the last label of an exception range', async () => {
                const cfgs = await getPythonCfg(
                    'f',
                    `  2            NOP
                POP_JUMP_IF_FALSE        1 (to L2)
        L1:     RETURN_VALUE
        L2:     RETURN_VALUE
        L3:     RERAISE                  0
ExceptionTable:
  L1 to L2 -> L3 [0]`,
                );
                expect(cfgs['f'].edges).toEqual(['f: green L2', 'f: red L1', 'L1 grey L3']);
            });

            it('runs a finally before a return or break it interrupts, up to 3.7', async () => {
                const {f} = await getPythonCfg(
                    'f',
                    `  2           0 SETUP_LOOP              24 (to 26)
        >>    2 LOAD_FAST                0 (n)
              4 SETUP_FINALLY           12 (to 18)
              6 POP_JUMP_IF_FALSE       10
              8 BREAK_LOOP
        >>   10 POP_JUMP_IF_FALSE       14
             12 RETURN_VALUE
        >>   14 POP_BLOCK
             16 LOAD_CONST               0 (None)
        >>   18 LOAD_GLOBAL              0 (g)
             20 END_FINALLY
             22 JUMP_ABSOLUTE            2
             24 POP_BLOCK
        >>   26 LOAD_CONST               0 (None)
             28 RETURN_VALUE`,
                );
                expect(f.edges.filter(edge => /^(8|12|16|18) /.test(edge))).toEqual([
                    '8 blue 18',
                    '12 blue 18',
                    '16 grey 18',
                    '18 blue 26',
                    '18 grey 22',
                ]);
            });

            it('does not leave an except that has no match for the code after it', async () => {
                const {f} = await getPythonCfg(
                    'f',
                    `  2           0 SETUP_EXCEPT             6 (to 8)
              2 CALL_FUNCTION            0
              4 POP_BLOCK
              6 JUMP_FORWARD            14 (to 22)
        >>    8 DUP_TOP
             10 COMPARE_OP              10 (exception match)
             12 POP_JUMP_IF_FALSE       20
             14 POP_TOP
             16 POP_EXCEPT
             18 JUMP_FORWARD             2 (to 22)
        >>   20 END_FINALLY
        >>   22 RETURN_VALUE`,
                );
                expect(f.edges).toEqual([
                    'f: grey 2',
                    '2 grey 6',
                    '2 grey 8',
                    '6 blue 22',
                    '8 green 20',
                    '8 red 14',
                    '14 blue 22',
                ]);
            });

            it('comes back from a finally to where 3.8 called it', async () => {
                const {f} = await getPythonCfg(
                    'f',
                    `  2           0 SETUP_FINALLY           12 (to 14)
              2 POP_JUMP_IF_FALSE       10
              4 POP_BLOCK
              6 CALL_FINALLY             6 (to 14)
              8 RETURN_VALUE
        >>   10 POP_BLOCK
             12 BEGIN_FINALLY
        >>   14 LOAD_GLOBAL              0 (g)
             16 POP_TOP
             18 END_FINALLY
             20 RETURN_VALUE`,
                );
                expect(f.edges).toEqual([
                    'f: grey 2',
                    '2 green 10',
                    '2 red 4',
                    '2 grey 14',
                    '4 grey 6',
                    '4 grey 14',
                    '6 blue 14',
                    '10 grey 12',
                    '10 grey 14',
                    '12 grey 14',
                    '14 blue 8',
                    '14 grey 20',
                ]);
            });

            it('keeps code outside an exception range apart from the code in it', async () => {
                const {f} = await getPythonCfg(
                    'f',
                    `  2           2 NOP
              4 CALL                     0
              6 POP_TOP
              8 RETURN_CONST             0 (None)
        >>   10 PUSH_EXC_INFO
             12 RERAISE                  0
ExceptionTable:
  4 to 4 -> 10 [0]`,
                );
                expect(f.edges).toEqual(['f: grey 4', '4 grey 6', '4 grey 10']);
            });

            it('carries on after a yield', async () => {
                const cfgs = await getPythonCfg(
                    'f',
                    '  2           0 LOAD_CONST               0 (1)\n              2 YIELD_VALUE\n              4 POP_TOP',
                );
                expect(cfgs['f']).toEqual({blocks: ['f:'], edges: []});
            });
        });

        it('leaves LLVM IR to its own parser', async () => {
            const asm = ['define void @f() {', 'entry:', '  ret void', '}'].map(text => ({text}));
            const cfgs = await generateStructure(bytecodeCompilerInfo('spirv'), asm, true);
            expect(cfgs).toHaveProperty('f');
        });

        it('tells apart methods of the same name in different Java classes', async () => {
            const cfgs = await getCfgs(
                'java',
                `class A {
  int f();
       0: iconst_0
       1: ireturn
}
final class B extends A {
  int f();
       0: iconst_1
       1: ireturn
}`,
            );
            expect(Object.keys(cfgs)).toEqual(['A: int f()', 'B: int f()']);
        });

        it('tells apart methods of the same name in different dex classes', async () => {
            const method = '.method public f()V\n    .registers 1\n    return-void\n.end method';
            const cfgs = await getCfgs('dex', `.class LA;\n${method}\n.class public LB;\n${method}`);
            expect(Object.keys(cfgs)).toEqual(['LA;->f()V', 'LB;->f()V']);
        });

        it('numbers MicroPython functions that share a name', async () => {
            const cfgs = await getCfgs(
                'mpy',
                ['simple_name: <lambda>', '  51          LOAD_CONST_NONE', '  63          RETURN_VALUE']
                    .flatMap((line, _, lines) => (line.startsWith('simple') ? [...lines, ...lines] : []))
                    .join('\n'),
            );
            expect(Object.keys(cfgs)).toEqual(['<lambda>', '<lambda> (2)']);
        });

        it('starts a BEAM function at its entry label', async () => {
            const cfgs = await getCfgs(
                'beam',
                `{function, f, 1, 2}.
  {label,1}.
    {func_info,{atom,m},{atom,f},1}.
  {label,2}.
    {test,is_nil,{f,1},[{x,0}]}.
    return.`,
            );
            expect(cfgs['f/1']).toEqual({
                blocks: ['f/1:', 'f/1@1', '{label,1}'],
                edges: ['f/1: green {label,1}', 'f/1: red f/1@1'],
            });
        });

        it('gives a BEAM listing the same graph with the trim filter on', async () => {
            const file = path.join(testcasespath, 'cfg-bytecode.beam.erlang.json');
            const lines: string[] = JSON.parse(await fs.readFile(file, 'utf8')).asm.map(({text}) => text);
            const filters = {trim: true} as ParseFiltersAndOutputOptions;
            const trimmed = lines.map(line => AsmRegex.filterAsmLine(line, filters));
            expect(trimmed).not.toEqual(lines);
            expect(await getCfgs('beam', trimmed.join('\n'))).toEqual(await getCfgs('beam', lines.join('\n')));
        });

        it('tells where a trimmed BEAM term ends despite comments and strings', async () => {
            const cfgs = await getCfgs(
                'beam',
                `{function, f, 1, 2}.
  {label,2}.
  {test,is_eq_exact,
  {f,3},
  [{x,0},{literal,"ends. % here
  {label,3}. "}]}.
  {call_only,1,{f,2}}. % f/1
  {label,3}.
  return.`,
            );
            expect(cfgs['f/1']).toEqual({
                blocks: ['f/1:', 'f/1@1', '{label,3}'],
                edges: ['f/1: green {label,3}', 'f/1: red f/1@1', 'f/1@1 blue f/1:'],
            });
        });

        it('follows branch tables and predicated returns in PTX, and skips declarations', async () => {
            const cfgs = await getCfgs(
                'ptx',
                `.extern .func (.param .b32 func_retval0) vprintf
(
	.param .b64 vprintf_param_0
)
;
.visible .func (.param .b32 func_retval0) f(
	.param .b32 f_param_0
)
{
	@!%p1 ret;
ts: .branchtargets
	L0,
	L1;
	brx.idx %r1, ts;
L0:
	bra.uni L1;
L1:
	ret;
}`,
            );
            expect(cfgs).toEqual({
                f: {
                    blocks: ['f:', 'f@1', 'L0', 'L1'],
                    edges: ['f: red f@1', 'f@1 blue L0', 'f@1 blue L1', 'L0 blue L1'],
                },
            });
        });

        it.each([
            ['BRA `(.L_x_1)', ['blue .L_x_1']],
            ['BRA PT, `(.L_x_1)', ['blue .L_x_1']],
            ['@!P0 BRA `(.L_x_1)', ['green .L_x_1', 'red f@1']],
            ['@UPT BRA `(.L_x_1)', ['blue .L_x_1']],
            ['BRA.U !UP0, `(.L_x_1)', ['green .L_x_1', 'red f@1']],
            ['BRA.DIV R2, ~URZ, `(.L_x_1)', ['green .L_x_1', 'red f@1']],
            ['@P0 EXIT', ['red f@1']],
            ['RET.REL.NODEC R2 `(.L_x_1)', []],
            ['@P0 SYNC (*"TARGET= .L_x_1 "*)', ['green .L_x_1', 'red f@1']],
            ['BRX R2 -0xa50 (*"BRANCH_TARGETS .L_x_1,.L_x_2"*)', ['blue .L_x_1', 'blue .L_x_2']],
        ])('follows SASS %s', async (instruction, expected) => {
            const {f} = await getCfgs('ptx', `f:\n ${instruction}\n NOP\n.L_x_1:\n EXIT\n.L_x_2:\n EXIT`);
            expect(f.edges.filter(edge => edge.startsWith('f: '))).toEqual(expected.map(edge => `f: ${edge}`));
        });

        it('keeps an infinite loop that SASS branches to, but not the padding after it', async () => {
            const {kern} = await getCfgs(
                'ptx',
                `kern:
 ISETP.GE.U32.AND P0, PT, R2, c[0x0][0x168], PT
 @!P0 BRA \`(.L_x_0)
 EXIT
.L_x_0:
 BRA \`(.L_x_0)
.L_x_1:
 BRA \`(.L_x_1)
 NOP
.L_x_2:`,
            );
            expect(kern).toEqual({
                blocks: ['kern:', 'kern@2', '.L_x_0'],
                edges: ['kern: green .L_x_0', 'kern: red kern@2', '.L_x_0 blue .L_x_0'],
            });
        });

        it('follows a SASS branch back to the label a function is named after', async () => {
            const asm = ['.L_x_0:', ' @P0 EXIT', ' BRA `(.L_x_0)', '.L_x_1:', ' BRA `(.L_x_1)'];
            const cfgs = await generateStructure(
                bytecodeCompilerInfo('ptx'),
                asm.map(text => ({text})),
                false,
            );
            const {nodes, edges} = cfgs['.L_x_0'];
            expect(nodes.map(node => node.label)).toEqual(['.L_x_0:\n@P0 EXIT', '.L_x_0@1:\nBRA `(.L_x_0)']);
            expect(edges.map(({from, to, color}) => `${from} ${color} ${to}`)).toEqual([
                '.L_x_0: red .L_x_0@1',
                '.L_x_0@1 blue .L_x_0:',
            ]);
        });

        it('names SPIR-V functions after their entry point rather than their debug name', async () => {
            const cfgs = await getCfgs(
                'spirv',
                `               OpEntryPoint GLCompute %main "computeMain"
               OpName %main "main"
               OpName %helper "helper"
       %main = OpFunction %void None %3
          %5 = OpLabel
               OpReturn
               OpFunctionEnd
     %helper = OpFunction %void None %3
          %6 = OpLabel
               OpReturn
               OpFunctionEnd
   %imported = OpFunction %void None %3
               OpFunctionEnd`,
            );
            expect(Object.keys(cfgs)).toEqual(['computeMain', 'helper']);
        });

        it('names Hook functions after their line when the dump does not name them', async () => {
            const cfgs = await getCfgs(
                'hook',
                `  1         0 Closure                   0
            2 ReturnNil

  4         0 GetLocal                  1
            2 Return`,
            );
            expect(Object.keys(cfgs)).toEqual(['main', 'function at line 4']);
        });
    });
});
