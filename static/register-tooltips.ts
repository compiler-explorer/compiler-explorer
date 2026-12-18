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

import type {InstructionSet} from '../types/instructionsets.js';

type RegisterTable = Map<string, string>;

function range(from: number, to: number): number[] {
    const result: number[] = [];
    for (let i = from; i <= to; i++) result.push(i);
    return result;
}

function buildX86(is64: boolean): RegisterTable {
    const table: RegisterTable = new Map();
    const bases = ['ax', 'bx', 'cx', 'dx', 'si', 'di', 'bp', 'sp'];
    const prefix = is64 ? 'r' : 'e';
    const stack = (name: string) => (name === 'sp' ? ' It is the stack pointer.' : '');
    const bitsOf = (full: string, what: string, bits: string, note: string) =>
        `${what}: ${bits} of ${full}. ${note}`.trim();
    const full64 = (name: string) => `${name}: 64-bit general purpose register.`;

    for (const base of bases) {
        const full = prefix + base;
        if (is64) {
            table.set(full, full64(full) + stack(base));
            table.set(
                'e' + base,
                bitsOf(
                    full,
                    'e' + base,
                    'bits 0-31 (the lower half)',
                    'Writing it zeroes the upper 32 bits of ' + full + '.',
                ) + stack(base),
            );
        } else {
            table.set(full, `${full}: 32-bit general purpose register.` + stack(base));
        }
        table.set(base, bitsOf(full, base, 'bits 0-15', 'Writing it leaves the other bits unchanged.') + stack(base));
    }
    for (const [base, low, high] of [
        ['ax', 'al', 'ah'],
        ['bx', 'bl', 'bh'],
        ['cx', 'cl', 'ch'],
        ['dx', 'dl', 'dh'],
    ]) {
        const full = prefix + base;
        table.set(low, bitsOf(full, low, 'bits 0-7', 'Writing it leaves the other bits unchanged.'));
        table.set(high, bitsOf(full, high, 'bits 8-15', 'Writing it leaves the other bits unchanged.'));
    }
    if (is64) {
        for (const [base, low] of [
            ['si', 'sil'],
            ['di', 'dil'],
            ['bp', 'bpl'],
            ['sp', 'spl'],
        ]) {
            table.set(
                low,
                bitsOf('r' + base, low, 'bits 0-7', 'Writing it leaves the other bits unchanged.') + stack(base),
            );
        }
        for (const n of range(8, 15)) {
            const full = `r${n}`;
            table.set(full, full64(full));
            table.set(
                full + 'd',
                bitsOf(
                    full,
                    full + 'd',
                    'bits 0-31 (the lower half)',
                    `Writing it zeroes the upper 32 bits of ${full}.`,
                ),
            );
            table.set(full + 'w', bitsOf(full, full + 'w', 'bits 0-15', 'Writing it leaves the other bits unchanged.'));
            table.set(full + 'b', bitsOf(full, full + 'b', 'bits 0-7', 'Writing it leaves the other bits unchanged.'));
        }
        table.set('rip', 'rip: 64-bit instruction pointer.');
    } else {
        table.set('eip', 'eip: 32-bit instruction pointer.');
    }

    const vectorCount = is64 ? 32 : 8;
    const avx512 = (n: number) => (n >= 16 ? ' Requires AVX-512.' : '');
    for (const n of range(0, vectorCount - 1)) {
        table.set(
            `xmm${n}`,
            `xmm${n}: 128-bit vector register, the lower 128 bits of ymm${n} and zmm${n}.${avx512(n)}`,
        );
        table.set(`ymm${n}`, `ymm${n}: 256-bit vector register, the lower 256 bits of zmm${n}.${avx512(n)}`);
        table.set(`zmm${n}`, `zmm${n}: 512-bit vector register (AVX-512).`);
    }
    for (const n of range(0, 7)) {
        table.set(`mm${n}`, `mm${n}: 64-bit MMX register. It overlaps the x87 FPU registers.`);
        table.set(`k${n}`, `k${n}: AVX-512 opmask register.`);
    }
    return table;
}

function buildAarch64(): RegisterTable {
    const table: RegisterTable = new Map();
    for (const n of range(0, 30)) {
        table.set(`x${n}`, `x${n}: 64-bit general purpose register.`);
        table.set(
            `w${n}`,
            `w${n}: 32-bit register, the lower half of the 64-bit register x${n}. Writing it zeroes the upper 32 bits of x${n}.`,
        );
    }
    table.set(
        'x29',
        'x29: 64-bit general purpose register, the frame pointer by convention (AAPCS64). Also called fp.',
    );
    table.set('fp', 'fp: alias of x29, the frame pointer by convention (AAPCS64).');
    table.set(
        'x30',
        'x30: 64-bit general purpose register, the link register. bl writes the return address here. Also called lr.',
    );
    table.set('lr', 'lr: alias of x30, the link register. bl writes the return address here.');
    table.set('sp', 'sp: 64-bit stack pointer.');
    table.set('wsp', 'wsp: the lower 32 bits of the stack pointer sp.');
    table.set('xzr', 'xzr: 64-bit zero register. Reads as 0 and writes are discarded.');
    table.set('wzr', 'wzr: 32-bit zero register. Reads as 0 and writes are discarded.');
    for (const n of range(0, 31)) {
        table.set(`v${n}`, `v${n}: 128-bit SIMD and floating point register.`);
        table.set(`q${n}`, `q${n}: the full 128 bits of the SIMD register v${n}.`);
        table.set(`d${n}`, `d${n}: the lower 64 bits of the SIMD register v${n}.`);
        table.set(`s${n}`, `s${n}: the lower 32 bits of the SIMD register v${n}.`);
        table.set(`h${n}`, `h${n}: the lower 16 bits of the SIMD register v${n}.`);
        table.set(`b${n}`, `b${n}: the lower 8 bits of the SIMD register v${n}.`);
    }
    return table;
}

let tables: Partial<Record<InstructionSet, RegisterTable>> | undefined;

function getTable(instructionSet: InstructionSet): RegisterTable | undefined {
    tables ??= {amd64: buildX86(true), x86: buildX86(false), aarch64: buildAarch64()};
    return tables[instructionSet];
}

/**
 * Returns a short description of a register for the given instruction set, or null if the word is not a known
 * register. A leading `%` (AT&T syntax) is ignored.
 */
export function getRegisterToolTip(word: string, instructionSet: InstructionSet): string | null {
    const table = getTable(instructionSet);
    if (!table) return null;
    return table.get(word.replace(/^%/, '').toLowerCase()) ?? null;
}

export type TokenLike = {offset: number; type: string};

/**
 * Decides whether the word starting at the (1-based) column should get a register tooltip, based on the Monaco
 * token that covers it. Only assembly output (language id `asm`) qualifies, not e.g. LLVM IR. Comments, strings and
 * opcodes (keywords) never do, and neither does a label definition (a word directly followed by a colon).
 */
export function shouldShowRegisterToolTip(
    tokens: TokenLike[],
    startColumn: number,
    lineContent: string,
    endColumn: number,
    languageId?: string,
): boolean {
    if (languageId !== 'asm') return false;
    let token: TokenLike | undefined;
    for (const t of tokens) {
        if (t.offset <= startColumn - 1) token = t;
    }
    if (!token) return false;
    if (token.type.startsWith('comment') || token.type.startsWith('string') || token.type.startsWith('keyword')) {
        return false;
    }
    return lineContent[endColumn - 1] !== ':';
}
