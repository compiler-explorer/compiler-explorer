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

import type {editor} from 'monaco-editor';
import {describe, expect, it, vi} from 'vitest';

import {ParsedAsmResultLine} from '../../../types/asmresult/asmresult.interfaces.js';
import {CompilerInfo} from '../../../types/compiler.interfaces.js';
import {Ir} from '../../panes/ir-view.js';

/**
 * Clang IR cut down to the shapes that decide whether "Scroll to source" may move the editor: a line from the user's
 * source, one from a header, a label with no source, and a line at line 0 (no particular line).
 */
const irCode: ParsedAsmResultLine[] = [
    {text: 'define dso_local noundef i32 @_Z1fii(i32 noundef %0, i32 noundef %1) {', source: {file: null, line: 3}},
    {text: '  %3 = mul nsw i32 %0, %0', source: {file: null, line: 4, column: 12}},
    {text: '  br label %5', source: {file: null, line: 0}},
    {text: '5:'},
    {
        text: '  %6 = add nsw i32 %0, %1',
        source: {file: '/usr/include/c++/14/bits/stl_function.h', line: 188, column: 16},
    },
];

function scrollToSource(lineNumber: number) {
    const actions: editor.IActionDescriptor[] = [];
    const view = Object.create(Ir.prototype) as Ir;
    Object.assign(view, {
        listing: irCode,
        compilerInfo: {compilerId: 1, editorId: 2, treeId: 0},
        eventHub: {emit: vi.fn()},
        editor: {
            createContextKey: vi.fn(),
            addAction: (action: editor.IActionDescriptor) => actions.push(action),
            getContribution: () => ({_onContextMenu: vi.fn()}),
        },
    });
    view.registerEditorActions();
    const viewSource = actions.find(action => action.id === 'viewsource')!;
    viewSource.run({getPosition: () => ({lineNumber, column: 1})} as unknown as editor.ICodeEditor);
    return view.eventHub.emit;
}

describe('LLVM IR pane Scroll to source', () => {
    it('reveals the editor line an IR line came from', () => {
        expect(scrollToSource(2)).toHaveBeenCalledWith('editorLinkLine', 2, 4, -1, -1, true);
    });

    it('leaves the editor alone for a line from another file', () => {
        // stl_function.h:188 is not the editor's line 188
        expect(scrollToSource(5)).not.toHaveBeenCalled();
    });

    it('leaves the editor alone for a line with no particular source line', () => {
        expect(scrollToSource(4)).not.toHaveBeenCalled();
        expect(scrollToSource(3)).not.toHaveBeenCalled();
    });
});

describe('LLVM IR pane on a compiler without LLVM IR support', () => {
    it('forgets the old output', async () => {
        const view = Object.create(Ir.prototype) as Ir;
        Object.assign(view, {
            compilerInfo: {compilerId: 1, editorId: 2, treeId: 0},
            decorations: {},
            editor: {getModel: () => null, setValue: vi.fn(), deltaDecorations: vi.fn().mockReturnValue([])},
            eventHub: {emit: vi.fn()},
            options: {enableToggle: vi.fn()},
            settings: {hoverShowSource: true},
            updateTitle: vi.fn(),
            restoreSelectionOnFirstResults: vi.fn(),
        });
        const hoverFirstLine = () =>
            view.onMouseMove({target: {position: {lineNumber: 1, column: 1}}} as editor.IEditorMouseEvent);

        view.showIrResults(irCode);
        await hoverFirstLine();
        expect(view.eventHub.emit).toHaveBeenCalledWith('editorLinkLine', 2, 3, -1, -1, false);
        vi.mocked(view.eventHub.emit).mockClear();

        view.onCompiler(1, {name: 'other', supportsIrView: false} as CompilerInfo, '', 2, 0);
        await hoverFirstLine();
        expect(view.eventHub.emit).not.toHaveBeenCalled();
    });
});
