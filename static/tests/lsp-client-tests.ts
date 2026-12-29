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

import {
    getCMakeStandardOption,
    getLspUrl,
    isCppCompletionTrigger,
    isLspFileLanguage,
    isLspPath,
    LspClient,
    type LspCompletionItem,
    toMonacoCompletion,
} from '../lsp-client.js';

const wordRange = {startLineNumber: 4, startColumn: 3, endLineNumber: 4, endColumn: 3};

function edit(startCharacter: number, newText: string): LspCompletionItem {
    const range = {start: {line: 3, character: startCharacter}, end: {line: 3, character: 2}};
    return {label: ' px', filterText: 'px', textEdit: {range, newText}};
}

describe('language server completions', () => {
    it('uses the range that the server gives', () => {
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

describe('C++ completion triggers', () => {
    it.each([
        ['std:', ':', false],
        ['std::', ':', true],
        ['a >', '>', false],
        ['p->', '>', true],
        ['v.', '.', true],
        ['ve', undefined, true],
    ])('%s typed with %s', (text, character, expected) => {
        expect(isCppCompletionTrigger(text, character)).toBe(expected);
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

describe('language server connections', () => {
    let model: monaco.editor.ITextModel;
    let client: LspClient;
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
        client = new LspClient('ws://localhost/', 'c++', message => notifications.push(message));
        client.addEditor(editor as any);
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
        expect(latest().sent[0]).toMatchObject({type: 'start', ...start, options: []});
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

    it('keeps a connection that answers, however long the server takes', () => {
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
        latest().receive({type: 'pong'});
        wait(200);
        expect(latest().pings).toBe(0);
        expect(FakeSocket.all).toHaveLength(1);
    });

    it('has no connection while the user has left the page, and a new one when they come back', () => {
        latest().openAndGetReady();
        window.dispatchEvent(new Event('pagehide'));
        expect(latest().readyState).toBe(3);
        wait(100);
        expect(FakeSocket.all).toHaveLength(1);
        window.dispatchEvent(new Event('pageshow'));
        expect(FakeSocket.all).toHaveLength(2);
        latest().openAndGetReady();
        expect(latest().sent[1].params.textDocument.text).toBe('int a;');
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

    it('sends the options split as for a compilation', () => {
        client.setContext({...start, options: '-std=c++20  -DNAME="two words" -DX=\\"y\\"'});
        wait(0.5);
        latest().open();
        expect(latest().sent[0].options).toEqual(['-std=c++20', '-DNAME=two words', '-DX="y"']);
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

describe('language server projects', () => {
    let client: LspClient;
    const editors = new Map<string, {model: monaco.editor.ITextModel; focus: () => void; editor: any}>();
    let focused = '';

    const latest = () => FakeSocket.all.at(-1)!;
    const wait = (seconds: number) => vi.advanceTimersByTime(seconds * 1000);
    const uri = (path: string) => `file:///app/${path}`;
    const sentFiles = () => latest().sent.flatMap(message => (message.type === 'files' ? message.files : []));
    const opened = () => {
        const open: string[] = [];
        for (const {method, params} of latest().sent) {
            if (method === 'textDocument/didOpen') open.push(params.textDocument.uri);
            if (method === 'textDocument/didClose') open.splice(open.indexOf(params.textDocument.uri), 1);
        }
        return open;
    };

    function makeEditor(path: string, text: string) {
        const model = monaco.editor.createModel(text, 'cpp');
        const listeners: (() => void)[] = [];
        const editor = {
            getModel: () => model,
            hasTextFocus: () => focused === path,
            onDidFocusEditorText: (listener: () => void) => {
                listeners.push(listener);
                return {dispose: () => listeners.splice(listeners.indexOf(listener), 1)};
            },
        };
        const focus = () => {
            focused = path;
            for (const listener of listeners) listener();
        };
        editors.set(path, {model, focus, editor});
    }

    function setProject(paths: string[], files: {path: string; text: string}[] = []) {
        client.setProject(new Map(paths.map(path => [editors.get(path)!.editor, path])), files);
        wait(0.3);
    }

    beforeEach(() => {
        vi.useFakeTimers();
        vi.stubGlobal('WebSocket', FakeSocket);
        FakeSocket.all = [];
        focused = '';
        for (const name of ['a', 'b', 'c', 'd']) makeEditor(`src/${name}.cpp`, `int ${name};`);
        client = new LspClient('ws://localhost/', 'c++', () => {});
        client.setContext(start);
        setProject(['src/a.cpp', 'src/b.cpp'], [{path: 'closed.h', text: 'int closed;'}]);
    });

    afterEach(() => {
        client.dispose();
        for (const {model} of editors.values()) model.dispose();
        vi.useRealTimers();
        vi.unstubAllGlobals();
    });

    it('starts only when the user works in one of the files', () => {
        wait(10);
        expect(FakeSocket.all).toHaveLength(0);
        editors.get('src/a.cpp')!.focus();
        expect(FakeSocket.all).toHaveLength(1);
    });

    it('sends the other files before it opens the one the user works in', () => {
        editors.get('src/a.cpp')!.focus();
        latest().openAndGetReady();
        expect(latest().sent.slice(1)).toMatchObject([
            {
                type: 'files',
                files: [
                    {path: 'closed.h', text: 'int closed;'},
                    {path: 'src/b.cpp', text: 'int b;'},
                ],
            },
            {method: 'textDocument/didOpen', params: {textDocument: {uri: uri('src/a.cpp'), text: 'int a;'}}},
        ]);
    });

    it('uses one connection, and keeps few files open', () => {
        const all = ['src/a.cpp', 'src/b.cpp', 'src/c.cpp', 'src/d.cpp'];
        setProject(all);
        editors.get(all[0])!.focus();
        latest().openAndGetReady();
        for (const path of all) editors.get(path)!.focus();
        expect(FakeSocket.all).toHaveLength(1);
        expect(opened()).toEqual(all.slice(2).map(uri));
    });

    it('sends changes of an open file as changes, and of others as text', () => {
        editors.get('src/a.cpp')!.focus();
        latest().openAndGetReady();
        latest().sent = [];
        editors.get('src/a.cpp')!.model.setValue('int a2;');
        editors.get('src/b.cpp')!.model.setValue('int b2;');
        wait(0.3);
        expect(latest().sent).toMatchObject([
            {method: 'textDocument/didChange', params: {textDocument: {uri: uri('src/a.cpp')}}},
            {type: 'files', files: [{path: 'src/b.cpp', text: 'int b2;'}]},
        ]);
    });

    it('only sends what has changed in the project', () => {
        editors.get('src/a.cpp')!.focus();
        latest().openAndGetReady();
        latest().sent = [];
        setProject(['src/a.cpp', 'src/b.cpp'], [{path: 'closed.h', text: 'int closed;'}]);
        expect(latest().sent).toEqual([]);
        setProject(['src/a.cpp'], [{path: 'renamed.h', text: 'int closed;'}]);
        expect(sentFiles()).toEqual([
            {path: 'closed.h', text: null},
            {path: 'src/b.cpp', text: null},
            {path: 'renamed.h', text: 'int closed;'},
        ]);
    });

    it('keeps the text of a file whose editor is closed', () => {
        editors.get('src/a.cpp')!.focus();
        latest().openAndGetReady();
        latest().sent = [];
        setProject(
            ['src/b.cpp'],
            [
                {path: 'closed.h', text: 'int closed;'},
                {path: 'src/a.cpp', text: 'int a;'},
            ],
        );
        expect(latest().sent).toMatchObject([
            {method: 'textDocument/didClose', params: {textDocument: {uri: uri('src/a.cpp')}}},
        ]);
    });

    it('sends everything again on a new connection', () => {
        vi.spyOn(Math, 'random').mockReturnValue(0.5);
        editors.get('src/a.cpp')!.focus();
        latest().openAndGetReady();
        latest().onclose({code: 1006});
        wait(1);
        expect(FakeSocket.all).toHaveLength(2);
        latest().openAndGetReady();
        expect(sentFiles().map(file => file.path)).toEqual(['closed.h', 'src/b.cpp']);
        expect(opened()).toEqual([uri('src/a.cpp')]);
        vi.restoreAllMocks();
    });

    it('never sends the text of a file that is open, whatever else has its name', () => {
        editors.get('src/a.cpp')!.focus();
        latest().openAndGetReady();
        client.setProject(
            new Map([
                [editors.get('src/a.cpp')!.editor, 'same.cpp'],
                [editors.get('src/b.cpp')!.editor, 'same.cpp'],
            ]),
            [{path: 'same.cpp', text: 'int other;'}],
        );
        latest().sent = [];
        editors.get('src/a.cpp')!.focus();
        wait(1);
        editors.get('src/b.cpp')!.focus();
        wait(1);
        expect(sentFiles().filter(file => file.path === 'same.cpp' && file.text !== null)).toEqual([]);
        expect(opened()).toEqual([uri('same.cpp')]);
    });

    it('sends headers first', () => {
        setProject(
            [],
            [
                {path: 'x.cpp', text: ''},
                {path: 'x.h', text: ''},
            ],
        );
        setProject(
            ['src/a.cpp'],
            [
                {path: 'x.cpp', text: ''},
                {path: 'x.h', text: ''},
            ],
        );
        editors.get('src/a.cpp')!.focus();
        latest().openAndGetReady();
        expect(sentFiles().map(file => file.path)).toEqual(['x.h', 'x.cpp']);
    });

    it('splits large projects over messages', () => {
        const files = ['x', 'y', 'z'].map(name => ({path: `${name}.h`, text: name.repeat(200_000)}));
        setProject(['src/a.cpp'], [...files, {path: 'huge.h', text: 'h'.repeat(300_001)}]);
        editors.get('src/a.cpp')!.focus();
        latest().openAndGetReady();
        expect(latest().sent.filter(message => message.type === 'files')).toHaveLength(3);
        expect(sentFiles().map(file => file.path)).toEqual(['x.h', 'y.h', 'z.h']);
    });

    it('never sends more than the service takes, and sends the rest when there is room', () => {
        const files = Array.from({length: 120}, (_, i) => ({path: `f${i}.h`, text: ''}));
        setProject(['src/a.cpp'], files);
        editors.get('src/a.cpp')!.focus();
        latest().openAndGetReady();
        expect(sentFiles()).toHaveLength(99);
        latest().sent = [];
        setProject(['src/a.cpp'], files.slice(1));
        expect(sentFiles()).toEqual([
            {path: 'f0.h', text: null},
            {path: 'f99.h', text: ''},
        ]);
    });

    it('limits the total size', () => {
        const files = Array.from({length: 20}, (_, i) => ({path: `f${i}.h`, text: 'x'.repeat(250_000)}));
        setProject(['src/a.cpp'], files);
        editors.get('src/a.cpp')!.focus();
        latest().openAndGetReady();
        expect(sentFiles()).toHaveLength(9);
    });

    it('leaves a file that is too large alone, and keeps the connection', () => {
        editors.get('src/a.cpp')!.model.setValue('x'.repeat(300_001));
        editors.get('src/a.cpp')!.focus();
        latest().openAndGetReady();
        expect(opened()).toEqual([]);
        editors.get('src/b.cpp')!.focus();
        expect(opened()).toEqual([uri('src/b.cpp')]);
        expect(FakeSocket.all).toHaveLength(1);
    });

    it('opens a file once it is no longer too large, without sending that change twice', () => {
        const {model, focus} = editors.get('src/a.cpp')!;
        model.setValue('x'.repeat(300_001));
        focus();
        latest().openAndGetReady();
        model.setValue('int small;');
        expect(applyMessages(latest().sent)['src/a.cpp']).toBe('int small;');
        expect(latest().sent.filter(message => message.method === 'textDocument/didChange')).toEqual([]);
    });

    /** What the service would have after these messages. It ends the connection over what this throws for. */
    function applyMessages(messages: any[]) {
        const texts = new Map<string, string>();
        const open = new Set<string>();
        for (const {type, files, method, params} of messages) {
            for (const {path, text} of files ?? []) {
                if (open.has(path)) throw new Error(`${path} is open`);
                if (text === null) texts.delete(path);
                else texts.set(path, text);
            }
            if (type || method === '$/cancelRequest') continue;
            const path = decodeURIComponent(params.textDocument.uri.slice(uri('').length));
            if (open.has(path) === (method === 'textDocument/didOpen')) throw new Error(`${method} for ${path}`);
            if (method === 'textDocument/didOpen') {
                open.add(path);
                texts.set(path, params.textDocument.text);
            } else if (method === 'textDocument/didClose') {
                open.delete(path);
            } else if (method === 'textDocument/didChange') {
                for (const {range, text} of params.contentChanges) {
                    const lines = texts.get(path)!.split('\n');
                    const offset = ({line, character}: {line: number; character: number}) =>
                        lines.slice(0, line).reduce((sum, previous) => sum + previous.length + 1, 0) + character;
                    const before = texts.get(path)!;
                    texts.set(path, before.slice(0, offset(range.start)) + text + before.slice(offset(range.end)));
                }
            }
            if (open.size > 3) throw new Error('Too many open');
        }
        return Object.fromEntries([...texts].sort());
    }

    it.each([1, 2, 3, 4, 5, 6, 7, 8])('has the same files on both sides, whatever happens (%i)', seed => {
        let state = seed * 7919;
        const random = (max: number) => {
            state = (state * 48271) % 2147483647;
            return state % max;
        };
        const paths = [...editors.keys()];
        const closed = new Map([['x.h', 'int x;']]);
        const names = new Map(paths.map(path => [path, path]));
        const included = new Set(paths);
        const update = () =>
            client.setProject(
                new Map([...included].map(path => [editors.get(path)!.editor, names.get(path)!])),
                [...closed].map(([path, text]) => ({path, text})),
            );
        update();
        editors.get(paths[0])!.focus();
        let connections = 0;
        let reconnected = 0;
        for (let step = 0; step < 400; step++) {
            const path = paths[random(paths.length)];
            const {model, focus} = editors.get(path)!;
            const action = random(12);
            if (action < 6) {
                if (random(4) > 0) focus();
                const end = random(model.getValueLength() + 1);
                const range = monaco.Range.fromPositions(
                    model.getPositionAt(random(end + 1)),
                    model.getPositionAt(end),
                );
                model.applyEdits([{range, text: ['a', 'bc\n', '', '{\n}\n', '\u00e9\u{1f600}'][random(5)]}]);
            } else if (action === 6) {
                if (!included.delete(path)) included.add(path);
                update();
            } else if (action === 7) {
                names.set(path, `renamed/${step % 5}-${path}`);
                update();
            } else if (action === 8) {
                const name = `h${random(4)}.h`;
                if (!closed.delete(name)) closed.set(name, `int h${step};`);
                update();
            } else if (action === 9) {
                closed.set('x.h', `int x${step};`);
                update();
            } else if (action === 10) {
                wait(random(3));
            } else if (latest().readyState !== 3) {
                // Also in the middle of starting.
                if (random(2) && latest().readyState === 0) latest().open();
                latest().readyState = 3;
                latest().onclose({code: 1006});
            }
            if (latest().readyState === 0 && random(2)) {
                latest().openAndGetReady();
                connections++;
            }
            if (step % 20 !== 19) continue;
            // Give it a chance to catch up, as a user does by working on.
            included.add(paths[0]);
            update();
            for (let i = 0; i < 80 && latest().readyState !== FakeSocket.OPEN; i++) {
                wait(1);
                editors.get(paths[0])!.model.applyEdits([{range: new monaco.Range(1, 1, 1, 1), text: ' '}]);
                editors.get(paths[0])!.focus();
                if (latest().readyState === 0) {
                    latest().openAndGetReady();
                    connections++;
                }
            }
            if (!latest().sent.some(message => message.method || message.type === 'files')) {
                latest().receive({type: 'ready', unsupportedLibraries: []});
            }
            editors.get(paths[0])!.focus();
            wait(0.3);
            const expected = new Map(closed);
            for (const name of included) expected.set(names.get(name)!, editors.get(name)!.model.getValue());
            expect(applyMessages(latest().sent)).toEqual(Object.fromEntries([...expected].sort()));
            latest().receive({type: 'pong'});
            reconnected = connections;
        }
        expect(reconnected).toBeGreaterThan(5);
    });
});

describe('language server languages', () => {
    const setUrls = (lspUrls: Record<string, string>) => {
        window.compilerExplorerOptions = {lspUrls} as typeof window.compilerExplorerOptions;
    };

    it('finds the server of a language', () => {
        setUrls({'c++': '/lsp/c++/ws'});
        expect(getLspUrl('c++')).toBe(`ws://${window.location.host}/lsp/c++/ws`);
        setUrls({'c++': 'https://example.com/lsp/c++/ws'});
        expect(getLspUrl('c++')).toBe('wss://example.com/lsp/c++/ws');
    });

    it('has none for languages that are not configured, or that it does not know', () => {
        setUrls({});
        expect(getLspUrl('c++')).toBeUndefined();
        setUrls({rust: '/lsp/rust/ws'});
        expect(getLspUrl('rust')).toBeUndefined();
        expect(getLspUrl('constructor')).toBeUndefined();
        expect(getLspUrl(undefined)).toBeUndefined();
    });

    it('opens the headers of a C++ project that look like C', () => {
        expect(isLspFileLanguage('c++', 'c')).toBe(true);
        expect(isLspFileLanguage('c++', 'cmake')).toBe(false);
        expect(isLspFileLanguage('rust', 'rust')).toBe(false);
    });
});

describe('language server project settings', () => {
    it.each([
        ['set(CMAKE_CXX_STANDARD 20)', '-std=gnu++20'],
        ['-DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_STANDARD=23', '-std=gnu++23'],
        ['target_compile_features(app PUBLIC cxx_std_17)', '-std=gnu++17'],
        ['set_target_properties(app PROPERTIES CXX_STANDARD 14)', '-std=gnu++14'],
        ['# set(CMAKE_CXX_STANDARD 20)', undefined],
        ['set(CMAKE_CXX_STANDARD_REQUIRED ON)', undefined],
    ])('%s', (text, expected) => {
        expect(getCMakeStandardOption(text)).toBe(expected);
    });

    it.each([
        ['src/a.h', true],
        ['/etc/passwd', false],
        ['../a.h', false],
        ['src//a.h', false],
        ['src\\a.h', false],
        ['a\nb.h', false],
        ['a'.repeat(256), false],
        ['my file é.h', true],
        ['', false],
    ])('path %s', (path, expected) => {
        expect(isLspPath(path)).toBe(expected);
    });
});
