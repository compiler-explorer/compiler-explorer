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

import {MultifileFile, MultifileService} from '../../multifile-service.js';
import {DerivedEditor} from '../../panes/derived-editor.js';
import {Tree} from '../../panes/tree.js';
import {Alert} from '../../widgets/alert.js';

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

/**
 * A tree in a stack whose header holds its tab and the stack's close button, as GoldenLayout lays them out. The tree
 * includes `example.cpp`, open in editor 2, which is in another stack unless `editorInStack`, and with `unopened` also
 * `CMakeLists.txt`, not open in an editor.
 */
function treeInStack({unopened = false, editorInStack = false} = {}) {
    const header = $(`<div class="lm_header">
        <ul class="lm_tabs"><li class="lm_tab"><span class="lm_title">Tree #1</span><div class="lm_close_tab"></div></li></ul>
        <ul class="lm_controls"><li class="lm_close"></li></ul>
    </div>`);
    const treeItem = {};
    const editorItem = {};
    const stack = {remove: vi.fn(), contentItems: editorInStack ? [treeItem, editorItem] : [treeItem]};
    const hub = {editors: [{id: 2, container: {parent: editorItem}}]};
    const file = (fileId: number, filename: string, editorId: number): MultifileFile => ({
        fileId,
        filename,
        editorId,
        isOpen: editorId > 0,
        isIncluded: true,
        isMainSource: false,
        content: '',
        langId: 'c++',
    });
    const multifileService = new MultifileService(hub as any, {} as Alert, {
        files: [file(1, 'example.cpp', 2), ...(unopened ? [file(2, 'CMakeLists.txt', -1)] : [])],
        buildSystem: 'none',
        isCMakeProject: false,
        compilerLanguageId: 'c++',
        newFileId: 3,
    });
    const tab = {
        element: header.find('.lm_tab'),
        closeElement: header.find('.lm_close_tab'),
        header: {element: header, controlsContainer: header.find('.lm_controls'), parent: stack},
    };
    // What GoldenLayout itself does on these presses, which only runs if the tree lets them through.
    const goldenLayoutCloses = vi.fn();
    tab.closeElement.on('click', goldenLayoutCloses);
    header.find('.lm_close').on('click', goldenLayoutCloses);
    tab.element.on('mousedown', e => e.button === 1 && goldenLayoutCloses());

    const container = {tab, close: vi.fn()};
    const alertSystem = {ask: vi.fn()};
    const tree = Object.create(Tree.prototype) as Tree;
    Object.assign(tree, {container, alertSystem, hub, multifileService});
    (tree as any).guardClosing(tab.header);

    const press = (selector: string, type = 'click', button = 0) =>
        header.find(selector)[0].dispatchEvent(new MouseEvent(type, {bubbles: true, cancelable: true, button}));
    const answerYes = () => alertSystem.ask.mock.calls[0][2].yes();
    return {tree: tree as any, container, stack, alertSystem, goldenLayoutCloses, press, answerYes};
}

describe('Tree closing', () => {
    it.each<[string, string, string, number]>([
        ['its close button', '.lm_close_tab', 'click', 0],
        ['a middle click on its tab', '.lm_title', 'mousedown', 1],
    ])('asks before %s closes a tree with files not open in an editor', (what, selector, type, button) => {
        const made = treeInStack({unopened: true});

        made.press(selector, type, button);

        expect(made.alertSystem.ask).toHaveBeenCalledTimes(1);
        expect(made.goldenLayoutCloses).not.toHaveBeenCalled();
        expect(made.container.close).not.toHaveBeenCalled();
        made.answerYes();
        expect(made.container.close).toHaveBeenCalled();
    });

    it("asks before its stack's close button closes the stack", () => {
        const made = treeInStack({unopened: true});

        made.press('.lm_close');

        expect(made.goldenLayoutCloses).not.toHaveBeenCalled();
        made.answerYes();
        expect(made.stack.remove).toHaveBeenCalled();
    });

    it("asks before its stack's close button closes the editor of an included file with it", () => {
        const made = treeInStack({editorInStack: true});

        made.press('.lm_close');

        expect(made.goldenLayoutCloses).not.toHaveBeenCalled();
        expect(made.alertSystem.ask).toHaveBeenCalled();
    });

    it("doesn't ask when only the tree's tab closes, leaving the editors in its stack open", () => {
        const made = treeInStack({editorInStack: true});

        made.press('.lm_close_tab');

        expect(made.alertSystem.ask).not.toHaveBeenCalled();
        expect(made.goldenLayoutCloses).toHaveBeenCalled();
    });

    it('closes without asking when every file is open in an editor', () => {
        const made = treeInStack();

        made.press('.lm_close_tab');

        expect(made.alertSystem.ask).not.toHaveBeenCalled();
        expect(made.goldenLayoutCloses).toHaveBeenCalled();
    });

    it('lets presses that close nothing through', () => {
        const made = treeInStack({unopened: true});

        made.press('.lm_title', 'mousedown');
        made.press('.lm_title');

        expect(made.alertSystem.ask).not.toHaveBeenCalled();
    });

    it('stops guarding the header once closed', () => {
        const made = treeInStack({unopened: true});

        made.tree.unguardClosing();
        made.press('.lm_close_tab');

        expect(made.alertSystem.ask).not.toHaveBeenCalled();
        expect(made.goldenLayoutCloses).toHaveBeenCalled();
    });
});
