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
import {afterEach, describe, expect, it, vi} from 'vitest';

import {Hub} from '../hub.js';
import {lazyPaneDefinitions, lazyPaneNames} from '../lazy-panes.js';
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

function deferred<T>() {
    let resolve!: (value: T) => void;
    let reject!: (reason?: unknown) => void;
    const promise = new Promise<T>((res, rej) => {
        resolve = res;
        reject = rej;
    });
    return {promise, resolve, reject};
}

function fakeContainer(isInitialised = true) {
    const handlers: Record<string, (() => void)[]> = {};
    const element = $('<div></div>');
    const parent: Record<string, unknown> = {};
    return {
        getElement: () => element,
        on: (event: string, fn: () => void) => {
            (handlers[event] ??= []).push(fn);
        },
        emit: (event: string) => {
            for (const fn of handlers[event] ?? []) fn();
        },
        parent,
        layoutManager: {isInitialised},
    };
}

describe('Hub async panes', () => {
    afterEach(() => vi.restoreAllMocks());

    it('automatically registers GoldenLayout factories for every declared lazy pane', () => {
        const registered = new Set<string>();
        const layout = {
            registerComponentFactoryFunction: (name: string) => registered.add(name),
            on: () => {},
            eventHub: {on: () => {}, emit: () => {}},
        };

        new Hub(layout as any, undefined, 'c++');

        for (const name of lazyPaneNames) {
            expect(registered.has(name), `missing factory for ${name}`).toBe(true);
        }
    });

    it('holds undefer and initialised until initial compile-blocking async panes finish loading', async () => {
        const factories: Record<string, (c: any, s: any) => any> = {};
        const events: string[] = [];
        const handlers: Record<string, {fn: (...args: any[]) => void; ctx: unknown}[]> = {};
        const layout = {
            registerComponentFactoryFunction: (name: string, fn: (c: any, s: any) => any) => {
                factories[name] = fn;
            },
            on: () => {},
            init: () => {
                factories['ast'](fakeContainer(), {id: 1});
                factories['opt'](fakeContainer(), {id: 1});
            },
            eventHub: {
                on: (event: string, fn: (...args: any[]) => void, ctx?: unknown) =>
                    (handlers[event] ??= []).push({fn, ctx}),
                emit: (event: string, ...args: unknown[]) => {
                    events.push(event);
                    for (const h of handlers[event] ?? []) h.fn.apply(h.ctx, args);
                },
            },
        };

        const astLoad = deferred<any>();
        const optLoad = deferred<any>();
        vi.spyOn(lazyPaneDefinitions.ast.loader, 'load').mockReturnValue(astLoad.promise);
        vi.spyOn(lazyPaneDefinitions.opt.loader, 'load').mockReturnValue(optLoad.promise);

        const hub = new Hub(layout as any, undefined, 'c++');
        hub.initLayout();

        expect(hub.deferred).toBe(true);
        expect(events).toEqual([]);

        astLoad.resolve(
            class {
                constructor(private readonly h: Hub) {}
                initialize() {
                    this.h.createEventHub().emit('astViewOpened', 1);
                }
                resize() {}
            },
        );
        await Promise.resolve();
        await Promise.resolve();

        expect(hub.deferred).toBe(true);
        expect(events).toEqual([]);

        optLoad.resolve(
            class {
                constructor(private readonly h: Hub) {}
                initialize() {
                    this.h.createEventHub().emit('optViewOpened', 1);
                }
                resize() {}
            },
        );
        await new Promise(resolve => setTimeout(resolve, 0));

        expect(hub.deferred).toBe(false);
        expect(events).toEqual(['astViewOpened', 'optViewOpened', 'initialised']);
    });

    it('does not block initLayout for non-compile-blocking lazy panes like conformance', () => {
        const factories: Record<string, (c: any, s: any) => any> = {};
        const events: string[] = [];
        const layout = {
            registerComponentFactoryFunction: (name: string, fn: (c: any, s: any) => any) => {
                factories[name] = fn;
            },
            on: () => {},
            init: () => {
                factories['conformance'](fakeContainer(), {editorid: 1, treeid: 0, langId: 'c++', source: ''});
            },
            eventHub: {
                on: () => {},
                emit: (event: string) => events.push(event),
            },
        };

        const conformanceLoad = deferred<any>();
        vi.spyOn(lazyPaneDefinitions.conformance.loader, 'load').mockReturnValue(conformanceLoad.promise);

        const hub = new Hub(layout as any, undefined, 'c++');
        hub.initLayout();

        expect(hub.deferred).toBe(false);
        expect(events).toEqual(['initialised']);
    });

    it('still finishes initLayout when an initial async pane fails or closes while loading', async () => {
        const factories: Record<string, (c: any, s: any) => any> = {};
        const events: string[] = [];
        const closingContainer = fakeContainer();
        const layout = {
            registerComponentFactoryFunction: (name: string, fn: (c: any, s: any) => any) => {
                factories[name] = fn;
            },
            on: () => {},
            init: () => {
                factories['ast'](fakeContainer(), {id: 1});
                factories['cfg'](closingContainer, {id: 1});
            },
            eventHub: {
                on: () => {},
                emit: (event: string) => events.push(event),
            },
        };

        const cfgLoad = deferred<any>();
        vi.spyOn(lazyPaneDefinitions.ast.loader, 'load').mockRejectedValue(new Error('network error'));
        vi.spyOn(lazyPaneDefinitions.cfg.loader, 'load').mockReturnValue(cfgLoad.promise);

        const hub = new Hub(layout as any, undefined, 'c++');
        hub.initLayout();

        expect(hub.deferred).toBe(true);
        closingContainer.emit('destroy');
        await new Promise(resolve => setTimeout(resolve, 0));

        expect(hub.deferred).toBe(false);
        expect(events).toEqual(['initialised']);
    });

    it('renders an error message with a Retry button on chunk failure and mounts the pane on retry', async () => {
        const layout = fakeLayout();
        const hub = new Hub(layout as any, undefined, 'c++');
        const container = fakeContainer();

        const initialize = vi.fn();
        const resize = vi.fn();
        class FakeAstPane {
            initialize = initialize;
            resize = resize;
        }

        const loadSpy = vi
            .spyOn(lazyPaneDefinitions.ast.loader, 'load')
            .mockRejectedValueOnce(new Error('ChunkLoadError'))
            .mockResolvedValueOnce(FakeAstPane as any);

        hub.createLazyPane('ast', container as any, {id: 7});
        await new Promise(resolve => setTimeout(resolve, 0));

        const errorEl = container.getElement().find('.async-pane-error');
        expect(errorEl.length).toBe(1);
        expect(errorEl.text()).toContain('Failed to load this pane');

        const retryBtn = errorEl.find('.async-pane-retry');
        expect(retryBtn.length).toBe(1);
        retryBtn.trigger('click');
        await new Promise(resolve => setTimeout(resolve, 0));

        expect(loadSpy).toHaveBeenCalledTimes(2);
        expect(container.parent.instance).toBeInstanceOf(FakeAstPane);
        expect(initialize).toHaveBeenCalledWith({id: 7});
        expect(resize).toHaveBeenCalledTimes(1);
    });
});
