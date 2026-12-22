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
import {MultifileFile, MultifileService} from '../multifile-service.js';
import {Tree} from '../panes/tree.js';
import {Alert} from '../widgets/alert.js';

vi.mock('../widgets/load-save.js', () => ({LoadSave: class {}}));

function fakeLayout() {
    const handlers: Record<string, {fn: (...args: any[]) => void; ctx: unknown}[]> = {};
    return {
        registerComponentFactoryFunction: () => {},
        eventHub: {
            on: (event: string, fn: (...args: any[]) => void, ctx?: unknown) =>
                (handlers[event] ??= []).push({fn, ctx}),
            emit: (event: string, ...args: unknown[]) => {
                for (const h of handlers[event] ?? []) h.fn.apply(h.ctx, args);
            },
        },
    };
}

function file(fileId: number, filename: string, isIncluded: boolean, editorId: number): MultifileFile {
    const isOpen = editorId > 0;
    return {
        fileId,
        filename,
        isIncluded,
        isOpen,
        isMainSource: false,
        content: isOpen ? '' : `// ${filename}`,
        editorId: isOpen ? editorId : -1,
        langId: 'c++',
    };
}

/**
 * A hub holding a CMake tree of `main.cpp` (included, in editor 2), an unnamed scratch file (in editor 3) and
 * `CMakeLists.txt` (included, closed).
 */
function hubWithTree() {
    const layout = fakeLayout();
    const hub = new Hub(layout as any, undefined, 'c++');
    const paneNames: Record<number, string> = {2: 'main.cpp', 3: 'C++ source #3'};
    hub.editors = [2, 3].map(id => ({
        id,
        getSource: () => `// edited in ${id}`,
        getPaneName: () => paneNames[id],
        currentLanguage: {id: 'c++'},
    }));
    const multifileService = new MultifileService(hub, {} as Alert, {
        buildSystem: 'cmake',
        isCMakeProject: true,
        compilerLanguageId: 'c++',
        files: [file(1, 'main.cpp', true, 2), file(2, '', false, 3), file(3, 'CMakeLists.txt', true, -1)],
        newFileId: 4,
    });
    const tree = {
        id: 1,
        multifileService,
        currentState: () => ({id: 1, cmakeArgs: '-DFOO=1', customOutputFilename: '', ...multifileService.getState()}),
    } as unknown as Tree;
    (hub as any).tree = tree;
    const closeEditor = (id: number) => {
        layout.eventHub.emit('editorClose', id);
        hub.removeEditor(id);
    };
    const renamePane = (id: number, name: string) => {
        paneNames[id] = name;
        layout.eventHub.emit('renamePane');
    };
    return {hub, tree, closeEditor, renamePane};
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
        expect(hub.getClosedTreeState()).toBeUndefined();

        hub.removeTree(1);
        expect(hub.hasTree()).toBe(false);
        expect(hub.getTreeById(1)).toBeUndefined();
    });

    it('gives back the closed tree, files and settings, to open again', () => {
        const {hub} = hubWithTree();

        hub.removeTree(1);

        expect(hub.getClosedTreeState()).toMatchObject({
            id: 1,
            cmakeArgs: '-DFOO=1',
            buildSystem: 'cmake',
            files: [
                {filename: 'main.cpp', isOpen: true, editorId: 2},
                {filename: '', isOpen: true, editorId: 3},
                {filename: 'CMakeLists.txt', isOpen: false, content: '// CMakeLists.txt'},
            ],
        });
    });

    it('keeps what an editor held when it closes after the tree did', () => {
        const {hub, closeEditor} = hubWithTree();

        hub.removeTree(1);
        closeEditor(2);
        closeEditor(3);

        // editor ids are reused, so a file left pointing at a closed editor would take over the next one opened
        expect(hub.getClosedTreeState()?.files).toEqual([
            {...file(1, 'main.cpp', true, -1), content: '// edited in 2'},
            file(3, 'CMakeLists.txt', true, -1),
        ]);
    });

    it('names a file as its editor is renamed after the tree closed', () => {
        const {hub, closeEditor, renamePane} = hubWithTree();

        hub.removeTree(1);
        renamePane(2, 'app.cpp');
        closeEditor(2);

        expect(hub.getClosedTreeState()?.files[0]).toMatchObject({filename: 'app.cpp', content: '// edited in 2'});
    });
});
