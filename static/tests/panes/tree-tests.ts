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

import $ from 'jquery';
import {describe, expect, it, vi} from 'vitest';

import {MultifileFile} from '../../multifile-service.js';
import {DerivedEditor} from '../../panes/derived-editor.js';
import {Tree} from '../../panes/tree.js';

const rowTemplate = `<div>
    <li class="list-group-item tree-editor-file">
        <span class="filename"></span>
        <button class="btn delete-file"></button>
        <button class="btn rename-file"></button>
        <button class="btn stage-file"></button>
        <button class="btn unstage-file"></button>
    </li>
</div>`;

/** A tree listing `example.cpp`, included in the build, with its editor closed. */
function treeWithClosedFile() {
    const file: MultifileFile = {
        fileId: 1,
        isIncluded: true,
        isOpen: false,
        isMainSource: true,
        filename: 'example.cpp',
        content: 'int main() {}',
        editorId: -1,
        langId: 'c++',
    };
    const namedItems = $('<ul>');
    const multifileService = {
        getFileByFileId: () => file,
        renameFile: vi.fn(async () => true),
        includeByFileId: vi.fn(async () => {}),
        excludeByFileId: vi.fn(async () => {}),
    };
    const alertSystem = {ask: vi.fn()};
    const tree = Object.create(Tree.prototype) as Tree;
    Object.assign(tree, {
        rowTemplate: $(rowTemplate),
        namedItems,
        unnamedItems: $('<ul>'),
        multifileService,
        alertSystem,
        editFile: vi.fn(),
        refresh: vi.fn(),
        sendChangesToAllEditors: vi.fn(),
    });

    (tree as any).addRowToTreelist(file);

    return {tree: tree as any, row: namedItems.children().first(), multifileService, alertSystem};
}

describe('Tree file rows', () => {
    it('opens the file when its row is clicked', () => {
        const {tree, row} = treeWithClosedFile();

        row.find('.filename')[0].click();

        expect(tree.editFile).toHaveBeenCalledWith(1);
    });

    it.each<[string, (made: ReturnType<typeof treeWithClosedFile>) => unknown]>([
        ['delete-file', made => made.alertSystem.ask],
        ['rename-file', made => made.multifileService.renameFile],
        ['stage-file', made => made.multifileService.includeByFileId],
        ['unstage-file', made => made.multifileService.excludeByFileId],
    ])('only acts on the %s button, without opening the file', (button, handler) => {
        // opening it from the delete button left an editor whose pending change outlived it once the delete closed it
        const made = treeWithClosedFile();

        made.row.find(`.${button}`)[0].click();

        expect(handler(made)).toHaveBeenCalled();
        expect(made.tree.editFile).not.toHaveBeenCalled();
    });
});

describe('Tree dropped files', () => {
    it('asks about each existing file in turn, so every confirmed file is added', async () => {
        const added: string[] = [];
        const multifileService = {
            fileExists: () => true,
            removeFileByFilename: vi.fn(),
            addNewTextFile: (filename: string) => added.push(filename),
        };
        // The overwrite prompt is one shared modal: asking again replaces the pending question's handlers.
        let pending: {yes: () => void} | undefined;
        const alertSystem = {ask: vi.fn((title, question, options) => (pending = options))};
        const tree = Object.create(Tree.prototype) as Tree;
        Object.assign(tree, {multifileService, alertSystem, refresh: vi.fn(), removeFileByFilename: vi.fn()});

        const dropped = (tree as any).addDroppedFiles([new File(['int a;'], 'a.cpp'), new File(['int b;'], 'b.cpp')]);
        await vi.waitFor(() => expect(alertSystem.ask).toHaveBeenCalled());
        pending!.yes();
        await vi.waitFor(() => expect(alertSystem.ask).toHaveBeenCalledTimes(2));
        pending!.yes();
        await dropped;

        await vi.waitFor(() => expect(added).toEqual(['a.cpp', 'b.cpp']));
    });
});

describe('Tree editors', () => {
    it("doesn't take another compiler's output as one of its files", () => {
        const tree = Object.create(Tree.prototype) as Tree;
        const addFileForEditorId = vi.fn();
        Object.assign(tree, {
            hub: {getEditorById: () => Object.create(DerivedEditor.prototype)},
            multifileService: {getFileByEditorId: () => undefined, addFileForEditorId},
            refresh: vi.fn(),
            sendChangesToAllEditors: vi.fn(),
        });
        (tree as any).onEditorOpen(2);
        expect(addFileForEditorId).not.toHaveBeenCalled();
    });

    it('drops one that a layout saved earlier has as a file', () => {
        const tree = Object.create(Tree.prototype) as Tree;
        const removeFileByFileId = vi.fn();
        const emit = vi.fn();
        Object.assign(tree, {
            id: 1,
            hub: {getEditorById: () => Object.create(DerivedEditor.prototype)},
            eventHub: {emit},
            ourCompilers: {3: true},
            multifileService: {getFileByEditorId: () => ({fileId: 4, isIncluded: true}), removeFileByFileId},
            refresh: vi.fn(),
            updateState: vi.fn(),
        });
        (tree as any).onEditorOpen(2);
        expect(removeFileByFileId).toHaveBeenCalledWith(4);
        // Its compilers stop showing the editor their results, and build again without it.
        expect(emit.mock.calls).toEqual([
            ['treeCompilerEditorExcludeChange', 1, 2, 3],
            ['requestCompilation', false, 1],
        ]);
    });
});
