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

import {afterEach, describe, expect, it, vi} from 'vitest';

import type {suCodeEntry} from '../../panes/stack-usage-view.interfaces.js';
import {StackUsage} from '../../panes/stack-usage-view.js';

function usage(line: number, displayString: string): suCodeEntry {
    return {
        DebugLoc: {File: 'example.cpp', Line: line, Column: 0},
        Function: 'f',
        Qualifier: 'static',
        BytesUsed: 16,
        displayString,
    };
}

function shownLines(entries: suCodeEntry[], source: string): string[] {
    const editor = {setValue: vi.fn()};
    const editorDecorations = {set: vi.fn()};
    const view = Object.create(StackUsage.prototype) as StackUsage;
    Object.assign(view, {editor, editorDecorations});

    view.showStackUsageResults(entries, source);

    const lines = editor.setValue.mock.lastCall![0].trimEnd().split('\n');
    for (const {range, options} of editorDecorations.set.mock.lastCall![0]) {
        lines[range.startLineNumber - 1] = options.after.content;
    }
    return lines;
}

describe('Stack usage view', () => {
    afterEach(() => {
        vi.clearAllMocks();
    });

    it('shows the stack usage under the line of each function', () => {
        expect(shownLines([usage(1, 'for a'), usage(3, 'for b')], 'int a() {\n}\nint b() {\n}\n')).toEqual([
            'int a() {',
            'for a',
            '}',
            'int b() {',
            'for b',
            '}',
        ]);
    });

    it('shows the stack usage of a function on the last line', () => {
        expect(shownLines([usage(2, 'for b')], 'int a();\nint b() { return a(); }')).toEqual([
            'int a();',
            'int b() { return a(); }',
            'for b',
        ]);
    });

    it('leaves out lines the source does not have', () => {
        expect(shownLines([usage(348, 'for c')], 'int a();\nint b();')).toEqual(['int a();', 'int b();']);
    });
});
