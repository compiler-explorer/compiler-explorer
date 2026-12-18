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

import {describe, expect, it, vi} from 'vitest';

import {Hub} from '../hub.js';
import {Tree} from '../panes/tree.js';

vi.mock('../widgets/load-save.js', () => ({LoadSave: class {}}));

function hubWithTree() {
    const layout = {registerComponentFactoryFunction: () => {}, eventHub: {on: () => {}}};
    const hub = new Hub(layout as any, undefined, 'c++');
    const tree = {id: 1} as Tree;
    (hub as any).tree = tree;
    return {hub, tree};
}

describe('Hub tree', () => {
    it('finds its tree by id', () => {
        const {hub, tree} = hubWithTree();

        expect(hub.getTree()).toBe(tree);
        expect(hub.getTreeById(1)).toBe(tree);
        expect(hub.getTreeById(2)).toBeUndefined();
    });

    it('only forgets its tree when that tree closes', () => {
        const {hub, tree} = hubWithTree();

        hub.removeTree(2);
        expect(hub.getTree()).toBe(tree);

        hub.removeTree(1);
        expect(hub.hasTree()).toBe(false);
        expect(hub.getTreeById(1)).toBeUndefined();
    });
});
