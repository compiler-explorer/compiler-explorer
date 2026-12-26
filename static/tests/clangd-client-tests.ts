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

import * as monaco from 'monaco-editor';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {ClangdClient, isCompletionTrigger, type LspCompletionItem, toMonacoCompletion} from '../clangd-client.js';

const wordRange = {startLineNumber: 4, startColumn: 3, endLineNumber: 4, endColumn: 3};

function edit(startCharacter: number, newText: string): LspCompletionItem {
    const range = {start: {line: 3, character: startCharacter}, end: {line: 3, character: 2}};
    return {label: ' px', filterText: 'px', textEdit: {range, newText}};
}

describe('clangd completions', () => {
    it('uses the range that clangd gives', () => {
        const item = toMonacoCompletion(edit(2, 'px'), wordRange, 's.');
        expect(item).toMatchObject({label: 'px', insertText: 'px', filterText: 'px', range: wordRange});
    });

    it('can replace the dot after a pointer', () => {
        const item = toMonacoCompletion(edit(1, '->px'), wordRange, 'p.');
        expect(item).toMatchObject({
            insertText: '->px',
            filterText: '.px',
            range: {startLineNumber: 4, startColumn: 2, endLineNumber: 4, endColumn: 3},
        });
    });

    it('falls back to the label and the current word', () => {
        const item = toMonacoCompletion({label: 'size'}, wordRange, 's.');
        expect(item).toMatchObject({insertText: 'size', filterText: 'size', range: wordRange});
    });
});

describe('clangd completion triggers', () => {
    it.each([
        ['std:', ':', false],
        ['std::', ':', true],
        ['a >', '>', false],
        ['p->', '>', true],
        ['v.', '.', true],
        ['ve', undefined, true],
    ])('%s typed with %s', (text, character, expected) => {
        expect(isCompletionTrigger(text, character)).toBe(expected);
    });
});

const start = {compiler: 'g141', options: '', libraries: []};

class FakeSocket {
    static readonly OPEN = 1;
    static all: FakeSocket[] = [];
    readyState = 0;
    sent: any[] = [];
    onopen = () => {};
    onmessage = (_event: {data: string}) => {};
    onclose = (_event: {code: number}) => {};

    constructor() {
        FakeSocket.all.push(this);
    }

    send(data: string) {
        this.sent.push(JSON.parse(data));
    }

    close() {
        this.readyState = 3;
    }

    receive(message: object) {
        this.onmessage({data: JSON.stringify(message)});
    }

    open() {
        this.readyState = FakeSocket.OPEN;
        this.onopen();
    }

    openAndGetReady() {
        this.open();
        this.receive({type: 'ready', unsupportedLibraries: []});
    }

    get pings() {
        return this.sent.filter(message => message.type === 'ping').length;
    }
}

describe('clangd connections', () => {
    let model: monaco.editor.ITextModel;
    let client: ClangdClient;
    let notifications: string[];

    const latest = () => FakeSocket.all.at(-1)!;
    const type = (text: string) => model.setValue(text);
    const wait = (seconds: number) => vi.advanceTimersByTime(seconds * 1000);

    beforeEach(() => {
        vi.useFakeTimers();
        vi.stubGlobal('WebSocket', FakeSocket);
        // The middle of the range that delays are randomised in.
        vi.spyOn(Math, 'random').mockReturnValue(0.5);
        FakeSocket.all = [];
        notifications = [];
        model = monaco.editor.createModel('int a;', 'cpp');
        const editor = {
            getModel: () => model,
            onDidFocusEditorText: () => ({dispose: () => {}}),
            hasTextFocus: () => true,
        };
        client = new ClangdClient('ws://localhost/', editor as any, message => notifications.push(message));
        client.setContext(start);
        wait(0.5);
    });

    afterEach(() => {
        client.dispose();
        model.dispose();
        vi.useRealTimers();
        vi.unstubAllGlobals();
        vi.restoreAllMocks();
    });

    it('starts again with the current text after an instance has shut down', () => {
        latest().openAndGetReady();
        latest().onclose({code: 1001});
        type('int b;');
        expect(FakeSocket.all).toHaveLength(1);
        wait(1);
        expect(FakeSocket.all).toHaveLength(2);
        latest().openAndGetReady();
        expect(latest().sent[0]).toMatchObject({type: 'start', ...start});
        expect(latest().sent[1].params.textDocument.text).toBe('int b;');
        expect(notifications).toEqual([]);
    });

    it('notices while the user types that an instance has disappeared', () => {
        latest().openAndGetReady();
        type('int b;');
        wait(5);
        expect(latest().pings).toBe(1);
        wait(5);
        expect(latest().readyState).toBe(3);
        wait(1);
        expect(FakeSocket.all).toHaveLength(2);
    });

    it('keeps a connection that answers, however long clangd takes', () => {
        latest().open();
        for (let i = 0; i < 20; i++) {
            wait(5);
            latest().receive({type: 'pong'});
        }
        expect(latest().pings).toBe(20);
        expect(FakeSocket.all).toHaveLength(1);
    });

    it('asks nothing while the user does nothing', () => {
        latest().openAndGetReady();
        wait(200);
        expect(latest().pings).toBe(0);
        expect(FakeSocket.all).toHaveLength(1);
    });

    it('gives up on a connection that does not open', () => {
        wait(11);
        expect(FakeSocket.all).toHaveLength(2);
    });

    it('tries five times while the service is full, and then once a minute, saying so once', () => {
        const refuse = () => {
            latest().open();
            latest().receive({type: 'unavailable', reason: 'busy'});
        };
        refuse();
        for (const [index, delay] of [1, 2, 4, 8, 16].entries()) {
            expect(notifications).toEqual([]);
            wait(delay);
            expect(FakeSocket.all).toHaveLength(index + 2);
            refuse();
        }
        for (const attempts of [7, 8]) {
            wait(59);
            type(`int before${attempts};`);
            expect(FakeSocket.all).toHaveLength(attempts - 1);
            wait(1);
            type(`int after${attempts};`);
            expect(FakeSocket.all).toHaveLength(attempts);
            refuse();
        }
        expect(notifications).toEqual(['Code completion is busy at the moment']);
    });

    it('leaves an unsupported compiler alone until something else is chosen', () => {
        latest().open();
        latest().receive({type: 'unavailable', reason: 'unsupported-compiler'});
        wait(600);
        type('int b;');
        expect(FakeSocket.all).toHaveLength(1);
        client.setContext({...start, compiler: 'g151'});
        wait(0.5);
        expect(FakeSocket.all).toHaveLength(2);
    });
});
