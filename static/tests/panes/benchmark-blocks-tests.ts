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

import {basicBlocks, blockRows, briefly, foldBlocks} from '../../panes/benchmark-blocks.js';
import type {PerfFunction} from '../../panes/quick-bench-perf.js';

function fnOf(code: string): PerfFunction {
    const lines = code
        .trim()
        .split('\n')
        .map(line => {
            const [, percent, address, text] = /^\s*([\d.]+)\s+(\w+):\s*(.*)$/.exec(line)!;
            return {percent: Number(percent), address, text};
        });
    return {name: 'f', lines: [{text: '0000000000001000 <f>:'}, ...lines]};
}

const shape = (fn: PerfFunction) => {
    const {blocks, edges} = basicBlocks(fn);
    return {
        blocks: blocks.map(({id, instructions, percent}) => `${id} ${instructions.length} ${percent}`),
        edges: edges.map(({from, to, kind}) => `${from} ${to} ${kind}`),
    };
};

const LOOP = `
    0.00 1000: test   edi,edi
    0.00 1002: jle    1010 <f+0x10>
   40.00 1004: add    eax,edi
    5.00 1006: dec    edi
   55.00 1008: jne    1004 <f+0x4>
    0.00 100a: ret
    0.00 100b: nop    DWORD PTR [rax+rax*1+0x0]
    0.00 1010: xor    eax,eax
    0.00 1012: ret`;

describe('basicBlocks', () => {
    it('leaves out the padding at the end, but not where samples were taken or a jump goes', () => {
        const ending = (percent: string, target: string) =>
            shape(
                fnOf(`
   70.00 1000: jne    ${target} <f>
    0.00 1002: ret
   ${percent} 1010: nop`),
            ).blocks.map(block => block.split(' ')[0]);
        expect(ending('0.00', '1000')).toEqual(['1000', '1002']);
        expect(ending('0.00', '1010')).toEqual(['1000', '1002', '1010']);
        expect(ending('30.00', '1000')).toEqual(['1000', '1002', '1010']);
    });

    it('splits at jumps and at their targets, and adds up the samples', () => {
        expect(shape(fnOf(LOOP))).toEqual({
            blocks: ['1000 2 0', '1004 3 100', '100a 1 0', '1010 2 0'],
            edges: ['1000 1010 taken', '1000 1004 not-taken', '1004 1004 taken', '1004 100a not-taken'],
        });
    });

    it('keeps the index of each line, for showing it in the listing', () => {
        expect(basicBlocks(fnOf(LOOP)).blocks[1].instructions.map(({index}) => index)).toEqual([3, 4, 5]);
    });

    it('goes on to the next block where a jump lands in the middle', () => {
        const {edges} = shape(
            fnOf(`
    0.00 10: nop
    1.00 11: inc eax
    1.00 12: jmp 0x11 <f+0x1>`),
        );
        expect(edges).toEqual(['10 11 always', '11 11 always']);
    });

    it('leaves out jumps to other functions, and tells computed ones', () => {
        const {blocks, edges} = basicBlocks(
            fnOf(`
    0.00 10: je     9000 <g()>
    0.00 12: notrack jmp rax
    0.00 15: jmp    QWORD PTR [rip+0x2fe2]        # 10 <f>`),
        );
        expect(edges).toEqual([{from: '10', to: '12', kind: 'not-taken'}]);
        expect(blocks.map(({computedJump}) => !!computedJump)).toEqual([false, true, true]);
    });

    it('reads AT&T syntax and AArch64', () => {
        expect(shape(fnOf('0 10: jmpq *%rax\n0 12: jne,pn 10 <f>\n0 14: repz retq\n0 16: call 10 <f>')).edges).toEqual([
            '12 10 taken',
            '12 14 not-taken',
        ]);
        expect(
            shape(
                fnOf(`
    0 10: cbz x0, 20 <f+0x10>
    0 14: tbnz w1, #3, 10 <f>
    0 18: b.ne 10 <f>  // b.any
    0 1c: b 10 <f>
    0 20: bl 10 <f>
    0 24: ret`),
            ).edges,
        ).toEqual([
            '10 20 taken',
            '10 14 not-taken',
            '14 10 taken',
            '14 18 not-taken',
            '18 10 taken',
            '18 1c not-taken',
            '1c 10 always',
        ]);
    });

    it('has nothing for a function without instructions', () => {
        expect(basicBlocks({name: 'f', lines: [{text: 'f'}]})).toEqual({blocks: [], edges: []});
    });
});

// A hot loop of two blocks with a cold one between them, and a long cold tail.
const LONG = [
    '0 100: je 300 <f+0x200>',
    '60 200: je 204 <f+0x104>',
    '0 202: nop',
    '40 204: jne 200 <f+0x100>',
    ...Array.from({length: 12}, (_, i) => `0 ${(0x300 + i).toString(16)}: je 100 <f>`),
    '0.5 400: ret',
].join('\n');

describe('foldBlocks', () => {
    const graph = basicBlocks(fnOf(LONG));

    it('keeps the entry, what is hot and what links it, and folds the rest', () => {
        const {nodes, edges, foldable} = foldBlocks(graph);
        expect(foldable).toBe(true);
        expect(nodes.map(({id, kind}) => `${id} ${kind}`)).toEqual([
            '100 cold',
            '200 hot',
            '202 cold',
            '204 hot',
            'folded 300 folded',
        ]);
        expect(nodes[4]).toMatchObject({percent: 0.5});
        expect(edges).toContainEqual({from: '100', to: 'folded 300', kind: 'taken'});
        expect(edges).toContainEqual({from: 'folded 300', to: '100', kind: 'always'});
        expect(edges.some(({from, to}) => from === to)).toBe(false);
    });

    it('shows all of them when asked, or a group that was opened', () => {
        expect(foldBlocks(graph, true).nodes).toHaveLength(graph.blocks.length);
        expect(foldBlocks(graph, false, new Set(['305'])).nodes).toHaveLength(graph.blocks.length);
    });

    it('shows the biggest blocks of a function whose time is spread thin, and calls none of it cold', () => {
        // A switch with 300 cases that are about as common.
        const cases = Array.from({length: 300}, (_, i) => {
            const at = 0x1000 + 0x10 * i;
            return `${i === 200 ? '0.70' : '0.33'} ${at.toString(16)}: jmp 100 <f>`;
        });
        const {nodes} = foldBlocks(basicBlocks(fnOf(['0 100: jmp QWORD PTR [rax*8+0x4000]', ...cases].join('\n'))));
        const shown = nodes.filter(({kind}) => kind === 'hot').map(({id}) => id);
        expect(shown).toHaveLength(12);
        expect(shown).toContain((0x1000 + 0x10 * 200).toString(16));
        const folded = nodes.flatMap(node => (node.kind === 'folded' ? [node] : []));
        expect(folded.map(({blocks, cold}) => [blocks.length, cold])).toEqual([[288, false]]);
    });

    it('leaves a small function whole', () => {
        const {nodes, foldable} = foldBlocks(basicBlocks(fnOf(LOOP)));
        expect(foldable).toBe(false);
        expect(nodes.map(({kind}) => kind)).toEqual(['cold', 'hot', 'cold', 'cold']);
    });
});

describe('blockRows', () => {
    const rowsOf = (text: string) =>
        blockRows(basicBlocks(fnOf(text)).blocks[0]).map(row => ('skipped' in row ? row.skipped : row.text));

    it('cuts long runs without samples, but not the last instruction', () => {
        const text =
            '0 10: a1\n0 11: a2\n0 12: a3\n0 13: a4\n0 14: a5\n9 15: a6\n0 16: a7\n0 17: a8\n0 18: a9\n0 19: ret';
        expect(rowsOf(text)).toEqual([4, 'a5', 'a6', 'a7', 'a8', 'a9', 'ret']);
    });

    it('keeps what can be the reason for the samples of another: the instruction before, and calls', () => {
        const call = 'call   1030 <__popcountdi2@plt>';
        const loop = `0 10: a1\n0 11: a2\n0 12: ${call}\n0 13: a3\n9 14: cmp    a,b\n0 15: jne    10 <f>`;
        expect(rowsOf(loop)).toEqual(['a1', 'a2', call, 'a3', 'cmp    a,b', 'jne    10 <f>']);
        const cold = Array.from({length: 6}, (_, i) => `0 ${20 + i}: b${i}`).join('\n');
        expect(rowsOf(`${cold}\n0 30: bnd ${call}\n0 31: ret`)).toEqual([6, `bnd ${call}`, 'ret']);
        expect(rowsOf(`${cold}\n0 30: blr    x8\n0 31: ret`)).toEqual([6, 'blr    x8', 'ret']);
    });
});

describe('briefly', () => {
    it('shortens symbols', () => {
        expect(briefly('jne    f80b <void f<int>(int)+0xcb>')).toBe('jne f80b');
        expect(briefly('jmp    f80b <void ns::g<int>(int)>')).toBe('jmp ns::g');
        expect(briefly('call   6a10 <memcmp@plt>')).toBe('call memcmp@plt');
        expect(briefly('call   6a10 <void ns::g<int>(int)>')).toBe('call ns::g');
        expect(briefly('mov    eax,DWORD PTR [rip+0x10]        # 4ef20 <guard variable>')).toBe(
            'mov eax,DWORD PTR [rip+0x10]',
        );
        expect(briefly('add    rbx,0x4')).toBe('add rbx,0x4');
        expect(briefly('call   6a10 <ns::operator>>(int)>  // x')).toBe('call ns::operator>>');
    });

    it('shortens a symbol of any length', () => {
        const long = `f<${'a> <b '.repeat(20000)}>()`;
        const start = performance.now();
        expect(briefly(`call   6a10 <${long}>`)).toMatch(/^call /);
        expect(briefly(`call   6a10 <${long}`)).toMatch(/^call /);
        expect(performance.now() - start).toBeLessThan(1000);
    });
});
