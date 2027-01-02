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

import fs from 'node:fs/promises';
import path from 'node:path';

import {describe, expect, it} from 'vitest';

import {V8Compiler} from '../lib/compilers/v8.js';
import {V8AsmParser} from '../lib/parsers/asm-parser-v8.js';
import type {CompilationResult} from '../types/compilation/compilation.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from './utils.js';

const SCRIPT = `const square = a => a * a;

function norm(x, y) {
    if (x > 9) x = 9; // ≤ 9
    return square(x) +
        square(y);
}
`;

// Trimmed output of d8 for the script above
const V8_OUTPUT = String.raw`--- FUNCTION SOURCE (/app/example.mjs:norm) id{0,-1} start{41} ---
(x, y) {
    if (x > 9) x = 9; // \u2264 9
    return square(x) +
        square(y);
}
--- END ---
--- FUNCTION SOURCE (/app/example.mjs:square) id{0,0} start{15} ---
a => a * a
--- END ---
INLINE (square) id{0,0} AS 0 AT <-1:90>
--- Raw source ---
(x, y) {
    if (x > 9) x = 9; // \u2264 9
    return square(x) +
        square(y);
}

--- Optimized code ---
optimization_id = 0
source_position = 41
kind = TURBOFAN
name = norm
stack_slots = 6
compiler = turbofan
address = 0x3e9400002315

Instructions (size = 400)
0x5c51dcfc4040     0  8b59f4               movl rbx,[rcx-0xc]
0x5c51dcfc406a    2a  0f86c2000000         jna 0x5c51dcfc4132  <+0xf2>
0x5c51dcfc4070    30  488b4d18             REX.W movq rcx,[rbp+0x18]
0x5c51dcfc408b    4b  f6c101               testb rcx,0x1
0x5c51dcfc408e    4e  0f851b010000         jnz 0x5c51dcfc41af  <+0x16f>
0x5c51dcfc40fd    bd  4d8bcb               REX.W movq r9,r11
0x5c51dcfc4103    c3  0f80be000000         jo 0x5c51dcfc41c7  <+0x187>
0x5c51dcfc4109    c9  498bc9               REX.W movq rcx,r9
0x5c51dcfc4132    f2  b900010000           movl rcx,0x100
0x5c51dcfc4156   116  e915ffffff           jmp 0x5c51dcfc4070  <+0x30>
0x5c51dcfc41af   16f  41ff55d0             call [r13-0x30]    ;; debug: deopt position, script offset '16'
0x5c51dcfc41c7   187  41ff55d0             call [r13-0x30]    ;; debug: deopt position, script offset '64'
0x5c51dcfc41cf   18f  90                   nop

Source positions:
 pc offset  position
         0        41
        30        60
        4b        22
        80        22
        bd       100
        c9       120
        f2        41
       11b       120

Inlined functions (count = 1)
 0x17cb0019acc5 <SharedFunctionInfo square>

Deoptimization Input Data (deopt points = 9)
 index  bytecode-offset    pc
     0                2    NA
     8               -1   116

--- End code ---
--- FUNCTION SOURCE (/app/example.mjs:square) id{1,-1} start{15} ---
a => a * a
--- END ---
--- Raw source ---
a => a * a;

--- Optimized code ---
optimization_id = 1
source_position = 15
kind = TURBOFAN
name = square
stack_slots = 6
compiler = turbofan
address = 0x3e94000023b9

Instructions (size = 284)
0x5c51dcfc4200     0  8b59f4               movl rbx,[rcx-0xc]
0x5c51dcfc422a    2a  0f8663000000         jna 0x5c51dcfc4293  <+0x93>
0x5c51dcfc4230    30  488b4d18             REX.W movq rcx,[rbp+0x18]
0x5c51dcfc4293    93  b930000000           movl rcx,0x30
0x5c51dcfc42b7    b7  e974ffffff           jmp 0x5c51dcfc4230  <+0x30>
0x5c51dcfc4318   118  41ff55d8             call [r13-0x28]    ;; debug: deopt position, script offset 'f'

Source positions:
 pc offset  position
         0        15
        30        22
        6a        25
        93        15
        bc        25

Inlined functions (count = 0)

--- End code ---
`;

const JUMP_TABLE_ENTRIES = `0x5c51dcfc41d0   190  5c51dcfc40fd       jump table entry  189    ;; internal reference
0x5c51dcfc41d8   198  5c51dcfc4070       jump table entry  48    ;; internal reference`;

const DEFAULT_FILTERS = {labels: true, directives: true, commentOnly: true, trim: true};

describe('V8 asm parser', () => {
    function parse(script: string, output: string, filters = {}) {
        const result = new V8AsmParser(undefined, 'example.mjs', script).process(output, filters);
        return {...result, texts: result.asm.map(line => line.text.trim())};
    }

    it('links code to where it was compiled from, also when that is in an inlined function', () => {
        const {asm} = parse(SCRIPT, V8_OUTPUT, DEFAULT_FILTERS);
        expect(asm.map(({text, source}) => [text, source && `${source.line}:${source.column}`])).toEqual([
            ['norm:', null],
            ['  movl rbx,[rcx-0xc]', '3:14'],
            ['  jna .L2', '3:14'],
            ['.L1:', null],
            ['  REX.W movq rcx,[rbp+0x18]', '4:11'],
            ['  testb rcx,0x1', '1:23'],
            ['  jnz .L3', '1:23'],
            ['  REX.W movq r9,r11', '5:22'],
            ['  jo .L4', '5:22'],
            ['  REX.W movq rcx,r9', '6:19'],
            ['.L2:', null],
            ['  movl rcx,0x100', '3:14'],
            ['  jmp .L1', '3:14'],
            ['.L3:', null],
            ["  call [r13-0x30] ;; debug: deopt position, script offset '16'", '1:23'],
            ['.L4:', null],
            ["  call [r13-0x30] ;; debug: deopt position, script offset '64'", '5:22'],
            ['  nop', null],
            ['square:', null],
            ['  movl rbx,[rcx-0xc]', '1:16'],
            ['  jna .L6', '1:16'],
            ['.L5:', null],
            ['  REX.W movq rcx,[rbp+0x18]', '1:23'],
            ['.L6:', null],
            ['  movl rcx,0x30', '1:16'],
            ['  jmp .L5', '1:16'],
            ["  call [r13-0x28] ;; debug: deopt position, script offset 'f'", '1:16'],
        ]);
    });

    it.each([
        ['', {}, null],
        [' of a project', {dontMaskFilenames: true}, 'example.mjs'],
    ])('links to the source file%s', async (_, filters, file) => {
        const env = makeCompilationEnvironment({languages: {javascript: {id: 'javascript'}}});
        const compiler = new V8Compiler(makeFakeCompilerInfo({lang: 'javascript', exe: 'd8'}), env);
        const inputFilename = path.join(await compiler.newTempDir(), 'example.mjs');
        await fs.writeFile(inputFilename, SCRIPT);
        const output = V8_OUTPUT.replaceAll('/app/example.mjs', inputFilename);
        const {asm} = await compiler.processAsm({inputFilename, asm: output} as CompilationResult, {
            ...DEFAULT_FILTERS,
            ...filters,
        });
        expect(asm[1].source).toEqual({file, line: 3, column: 14, mainsource: true});
    });

    it('links jumps to their labels', () => {
        const {asm, texts, labelDefinitions} = parse(SCRIPT, V8_OUTPUT, DEFAULT_FILTERS);
        const jumps = asm.filter(({labels}) => labels?.length);
        expect(jumps).toHaveLength(6);
        for (const {text, labels} of jumps) {
            const [{name, range}] = labels!;
            expect(text.substring(range.startCol - 1, range.endCol - 1)).toEqual(name);
            expect(texts[labelDefinitions![name] - 1]).toEqual(`${name}:`);
        }
    });

    it('labels the targets of a jump table', () => {
        const output = V8_OUTPUT.replace(/^.* 18f {2}90 +nop$/m, JUMP_TABLE_ENTRIES);
        const {asm, texts} = parse(SCRIPT, output, DEFAULT_FILTERS);
        const entries = asm.filter(({text}) => text.includes('jump table entry'));
        expect(entries.map(({labels}) => labels!.map(({name}) => name))).toEqual([['.L2'], ['.L1']]);
        expect(entries[0].text).toContain(';; internal reference');
        expect(texts[texts.indexOf('.L2:') + 1]).toEqual('REX.W movq r9,r11');
    });

    it('shows and links the whole output without the directives filter', () => {
        const {asm} = parse(SCRIPT, V8_OUTPUT);
        const lines = V8_OUTPUT.trimEnd().split('\n');
        expect(asm.map(({text}) => text)).toEqual(lines);
        const testb = lines.findIndex(line => line.includes('testb'));
        expect(asm[testb].source).toMatchObject({line: 1, column: 23});
    });

    it.each([
        ['code from another file', '(/app/example.mjs:square) id{0,0}', '(/app/lib/example.mjs:square) id{0,0}'],
        ['evaluated code', '(/app/example.mjs:square) id{0,0}', '(square) id{0,0}'],
        ['code without a complete source', '--- END ---\nINLINE', 'INLINE'],
    ])("doesn't link a function that has %s inlined", (_, text, replacement) => {
        const output = V8_OUTPUT.replace(text, replacement);
        const {asm, texts} = parse(SCRIPT, output, DEFAULT_FILTERS);
        const next = texts.indexOf('square:');
        expect(asm.slice(0, next).filter(({source}) => source)).toEqual([]);
        expect(asm[next + 1].source).toMatchObject({line: 1, column: 16});
    });

    it("doesn't link code if V8 counted from another start of the script", () => {
        const {asm} = parse(`\uFEFF${SCRIPT}`, V8_OUTPUT, DEFAULT_FILTERS);
        expect(asm).toHaveLength(27);
        expect(asm.filter(({source}) => source)).toEqual([]);
    });

    it("doesn't link a deopt exit that has no position", () => {
        const output = V8_OUTPUT.replace("script offset '64'", "script offset 'ffffffff'");
        const {asm} = parse(SCRIPT, output, DEFAULT_FILTERS);
        expect(asm.find(({text}) => text.includes('ffffffff'))?.source).toBeNull();
    });

    it('shows code without links when there is no position table', () => {
        const {asm} = parse(SCRIPT, V8_OUTPUT.replaceAll('Source positions:', 'Positions:'), DEFAULT_FILTERS);
        expect(asm).toHaveLength(27);
        expect(asm[1]).toMatchObject({text: '  movl rbx,[rcx-0xc]', source: null});
    });

    it('keeps the comments that belong to an instruction next to it', () => {
        const comment = ' '.repeat(61) + ";; debug: deopt reason 'not a Smi'";
        const output = V8_OUTPUT.replace("script offset '16'", match => `${match}\n${comment}`);
        const {asm, texts} = parse(SCRIPT, output, {directives: true});
        const index = texts.indexOf(comment.trim());
        expect(texts[index - 1]).toContain("script offset '16'");
        expect(asm[index].source?.line).toEqual(1);
        expect(parse(SCRIPT, output, DEFAULT_FILTERS).texts).not.toContain(comment.trim());
    });

    it('reads a function whose source looks like the output', () => {
        const body = String.raw`/*
--- Raw source ---
--- Optimized code ---
name = other
Instructions (size = 1)

\n */ a * a`;
        const script = SCRIPT.replace('a * a', () => body);
        const output = V8_OUTPUT.split('--- End code ---\n')[1].replaceAll('a * a', () =>
            body.replaceAll('\\', '\\x5c'),
        );
        const {asm} = parse(script, output, DEFAULT_FILTERS);
        expect(asm[0].text).toEqual('square:');
        expect(asm[1]).toMatchObject({text: '  movl rbx,[rcx-0xc]', source: {line: 1, column: 16}});
    });

    it('reads code outside a function, which starts at position 0 and has no name', () => {
        const output = V8_OUTPUT.split('--- End code ---\n')[1]
            .replace('start{15}', 'start{0}')
            .replace('a => a * a\n--- END', 'const square = a => a * a;\n--- END')
            .replace('name = square\n', '')
            .replace(/^ +0 +15$/m, '         0         0');
        const {asm} = parse(SCRIPT, output, DEFAULT_FILTERS);
        expect(asm[0].text).toEqual('<anonymous>:');
        expect(asm[1].source).toMatchObject({line: 1, column: 1});
    });

    it('keeps lines of an unknown form', () => {
        const entry = '0x125648088   5a8  jump table entry 000003fc';
        const output = V8_OUTPUT.replace(/^.* 18f {2}90 +nop$/m, entry);
        expect(parse(SCRIPT, output, DEFAULT_FILTERS).texts).toContain('0x125648088 5a8 jump table entry 000003fc');
    });

    it("keeps text that isn't optimised code", () => {
        const incomplete = V8_OUTPUT.slice(0, V8_OUTPUT.indexOf('\n\nSource positions'));
        const {asm} = parse(SCRIPT, `[marking norm]\n${V8_OUTPUT}[bailout]\n${incomplete}`, DEFAULT_FILTERS);
        const texts = asm.map(({text}) => text);
        expect(texts.slice(0, 2)).toEqual(['[marking norm]', 'norm:']);
        expect(texts.slice(texts.indexOf('[bailout]') + 1)).toEqual(incomplete.split('\n'));
    });
});
