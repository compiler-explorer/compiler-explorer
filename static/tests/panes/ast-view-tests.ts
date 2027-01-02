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

import {describe, expect, it, Mock, vi} from 'vitest';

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

    it('is laid out again when its tab is shown', () => {
        const view = astView();
        const resize = vi.spyOn(view, 'resize').mockReturnValue();
        (view as unknown as {registerStandardCallbacks(): void}).registerStandardCallbacks();

        const {calls} = (view.container.on as unknown as Mock).mock;
        for (const [event, callback] of calls) if (event === 'shown') callback();
        expect(resize).toHaveBeenCalledTimes(1);
    });
});
