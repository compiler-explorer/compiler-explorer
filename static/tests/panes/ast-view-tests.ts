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
import {describe, expect, it, Mock, vi} from 'vitest';

import {CompilerInfo} from '../../../types/compiler.interfaces.js';
import {Ast} from '../../panes/ast-view.js';

function astView() {
    const view = Object.create(Ast.prototype) as Ast;
    Object.assign(view, {
        compilerInfo: {compilerId: 1, editorId: 2, treeId: 0},
        container: {on: vi.fn()},
        editor: {onMouseMove: vi.fn(), onDidChangeCursorSelection: vi.fn()},
        eventHub: {emit: vi.fn(), on: vi.fn()},
        fontScale: {on: vi.fn()},
    });
    return view;
}

function repeatedEvents(on: Mock) {
    const events = on.mock.calls.map(([event]) => event);
    return events.filter((event, index) => events.indexOf(event) !== index);
}

describe('AST view pane', () => {
    it('subscribes to each event once', () => {
        const view = astView();
        (view as unknown as {registerStandardCallbacks(): void}).registerStandardCallbacks();
        view.registerCallbacks();

        expect(repeatedEvents(view.eventHub.on as unknown as Mock)).toEqual([]);
        expect(repeatedEvents(view.container.on as unknown as Mock)).toEqual([]);
        expect(repeatedEvents(view.fontScale.on as unknown as Mock)).toEqual([]);
    });

    it('links a node to every line it spans, and to columns only if it fits on one line', () => {
        const view = astView();
        const deltaDecorations = vi.fn().mockReturnValue([]);
        Object.assign(view, {
            listing: [
                {text: 'FunctionDecl', source: {from: {line: 2, col: 1}, to: {line: 4, col: 1}}},
                {text: 'ReturnStmt', source: {from: {line: 3, col: 5}, to: {line: 3, col: 12}}},
                {text: 'invalid', source: {from: {line: null, col: null}, to: {line: null, col: null}}},
            ],
            decorations: {},
            editor: {deltaDecorations},
            settings: {hoverShowSource: true, indefiniteLineHighlight: true},
        });

        view.onPanesLinkLine(1, 3, 5, 11, false, 'editor');
        const marked = deltaDecorations.mock.calls[0][1];
        expect(marked.map((d: any) => [d.range.startLineNumber, d.options.inlineClassName])).toEqual([
            [1, undefined],
            [2, undefined],
            [2, 'linked-code-decoration-column'],
        ]);

        view.onMouseMove({target: {position: {lineNumber: 1}}} as any);
        expect(view.eventHub.emit).toHaveBeenCalledWith('editorLinkLine', 2, 2, -1, -1, false);
    });

    it('forgets the old output when the new compiler has no AST support', () => {
        const view = astView();
        Object.assign(view, {
            decorations: {linkedCode: []},
            editor: {getModel: () => null, setValue: vi.fn(), deltaDecorations: vi.fn().mockReturnValue([])},
            settings: {hoverShowSource: true},
            updateTitle: vi.fn(),
            restoreSelectionOnFirstResults: vi.fn(),
        });
        const hoverFirstLine = () =>
            view.onMouseMove({target: {position: {lineNumber: 1, column: 1}}} as editor.IEditorMouseEvent);

        view.showAstResults([
            {
                text: 'FunctionDecl <line:3:1, line:5:1> line:3:5 f',
                source: {from: {line: 3, col: 1}, to: {line: 5, col: 1}},
            },
        ]);
        hoverFirstLine();
        expect(view.eventHub.emit).toHaveBeenCalledWith('editorLinkLine', 2, 3, -1, -1, false);
        vi.mocked(view.eventHub.emit).mockClear();

        view.onCompiler(1, {name: 'other', supportsAstView: false} as CompilerInfo, '', 2, 0);
        hoverFirstLine();
        expect(view.eventHub.emit).not.toHaveBeenCalled();
    });
});
