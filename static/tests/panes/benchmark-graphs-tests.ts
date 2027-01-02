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

import $ from 'jquery';
import {describe, expect, it, vi} from 'vitest';

import {MOST_BLOCKS, namedText, renderBlockGraph} from '../../panes/benchmark-graphs.js';

describe('namedText', () => {
    it('shows the names that a program chose as they are, and not as HTML', () => {
        const name = 'BM_Sort<int><img src="x">';
        const root = $('<div/>').append(...namedText(name, ` few of them in ${name}`));
        expect(root.text()).toBe(`${name} few of them in ${name}`);
        expect(
            root
                .find('*')
                .toArray()
                .map(element => element.tagName),
        ).toEqual(['STRONG']);
    });
});

describe('renderBlockGraph', () => {
    // Conditional jumps one after another, each a block of its own.
    const chain = (count: number) => ({
        name: 'f',
        lines: Array.from({length: count}, (_, i) => {
            const address = (0x1000 + 2 * i).toString(16);
            return {address, percent: i === 0 ? 100 : 0, text: `jne    ${(0x1002 + 2 * i).toString(16)} <f>`};
        }),
    });
    const draw = (count: number, all: boolean) => {
        const root = $('<div/>').appendTo(document.body);
        const onFold = vi.fn();
        const {view, foldable} = renderBlockGraph(root, {
            fn: chain(count),
            all,
            opened: new Set<string>(),
            fontSize: 12,
            fontFamily: 'monospace',
            room: () => 400,
            onScale: () => {},
            onOpen: () => {},
            onFold,
            onBlock: () => {},
        });
        return {root, view, foldable, onFold};
    };

    it('draws as many blocks as there may be', () => {
        const {root, view} = draw(MOST_BLOCKS, true);
        expect(view).toBeDefined();
        expect(root.find('button')).toHaveLength(MOST_BLOCKS);
    });

    it('says that there are too many instead of running out of stack, and offers the way back', () => {
        const {root, view, foldable, onFold} = draw(20000, true);
        expect(view).toBeUndefined();
        expect(foldable).toBe(true);
        expect(root.text()).toContain('20000 blocks are too many to draw');
        root.find('button').trigger('click');
        expect(onFold).toHaveBeenCalledOnce();
        // Without the cold ones there is little left.
        expect(draw(20000, false).view).toBeDefined();
    });
});
