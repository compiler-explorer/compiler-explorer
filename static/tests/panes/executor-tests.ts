// Copyright (c) 2026, Compiler Explorer Authors
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     Redistributions of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//     Redistributions in binary form must reproduce the above copyright
//     notice, this list of conditions and the following disclaimer in the
//     documentation and/or other materials provided with the distribution.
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

import {BypassCache} from '../../../types/compilation/compilation.interfaces.js';
import type {NewPaneStart} from '../../components.interfaces.js';
import type {Library} from '../../options.interfaces.js';
import {Executor} from '../../panes/executor.js';
import {compilersService} from '../../services/compilers.service.js';
import {languagesService} from '../../services/languages.service.js';
import {libsService} from '../../services/libs.service.js';
import {SetupQueue} from '../../setup-queue.js';

describe('Executor language change', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    const executorForEditor = (compileOnChange = true) => {
        vi.spyOn(languagesService, 'getLanguagesOrFail').mockReturnValue({
            'c++': {},
            c: {defaultOptions: '-O2'},
        } as any);
        const executor = Object.create(Executor.prototype) as Executor;
        const compiled: string[] = [];
        const state = {compilerOf: 'g++', compiled};
        // Its editor, already in the new language
        const editor = {
            id: 1,
            currentLanguage: {id: 'c'},
            getSource: () => 'int main() {}',
            newPaneStart: (): NewPaneStart => ({}),
        };
        Object.assign(executor, {
            setup: new SetupQueue(() => executor.undefer()),
            sourceEditorId: 1,
            currentLangId: 'c++',
            deferCompiles: false,
            infoByLang: {},
            settings: {compileOnChange},
            compilerShared: {getOverrides: () => []},
            hub: {getEditorById: () => editor},
            initLangAndCompiler: vi.fn(async () => {
                await Promise.resolve();
                state.compilerOf = 'gcc';
                // The libraries widget reports a change once it has the new language
                executor.onLibsChanged();
            }),
            updateCompilersSelector: vi.fn(),
            updateCompilerUI: vi.fn(),
            updateState: vi.fn(),
            compile: function (this: any, bypassCache?: BypassCache) {
                if (this.deferCompiles) Executor.prototype.compile.call(this, bypassCache);
                else compiled.push(state.compilerOf);
            },
        });
        return {executor, compiled, editor};
    };

    it("compiles the new source only once it has the new language's compiler", async () => {
        const {executor, compiled} = executorForEditor();
        // The editor broadcasts the new language, then its new source, before the compiler for that language loads
        executor.onLanguageChange(1, 'c');
        executor.onEditorChange(1, 'int main() {}', 'c');
        await vi.waitFor(() => expect(compiled).toEqual(['gcc']));
    });

    it('does not compile after a language change with compileOnChange off', async () => {
        const {executor, compiled} = executorForEditor(false);
        executor.onLanguageChange(1, 'c');
        executor.onEditorChange(1, 'int main() {}', 'c');
        await Reflect.get(executor, 'queueSetup').call(executor, async () => {});
        expect(executor.initLangAndCompiler).toHaveBeenCalled();
        expect(compiled).toEqual([]);
    });

    it.each([
        ['a compilation request', (executor: Executor) => executor.onRequestCompilation(1, false)],
        ['a rerun', (executor: Executor) => executor.compile(BypassCache.Execution)],
    ])('still compiles for %s while switching, whatever compileOnChange says', async (_name, ask) => {
        const {executor, compiled} = executorForEditor(false);
        executor.onLanguageChange(1, 'c');
        ask(executor);
        await vi.waitFor(() => expect(compiled).toEqual(['gcc']));
    });

    it.each([
        [undefined, '-O2'],
        ['', ''],
        ['-w', '-w'],
    ])("given options %s by its editor, starts a language it hasn't had with %s", async (options, expected) => {
        const {executor, editor} = executorForEditor();
        editor.newPaneStart = () => ({options});
        executor.onLanguageChange(1, 'c');
        await vi.waitFor(() => expect(executor.updateCompilersSelector).toHaveBeenCalledWith({options: expected}));
    });

    it('changes language only once its own state has loaded, keeping the libraries its editor starts panes with', async () => {
        const {executor, compiled, editor} = executorForEditor();
        const libs = [{name: 'nimbase', ver: '242'}];
        const addLibs = vi.fn();
        editor.newPaneStart = () => ({libs});
        let finishLoading = () => {};
        const loading = Reflect.get(executor, 'queueSetup').call(
            executor,
            () =>
                new Promise<void>(resolve => {
                    finishLoading = () => {
                        Object.assign(executor, {libsWidget: {addLibs}});
                        resolve();
                    };
                }),
        );
        executor.onLanguageChange(1, 'c');
        executor.onEditorChange(1, 'int main() {}', 'c');
        await Promise.resolve();
        expect(executor.initLangAndCompiler).not.toHaveBeenCalled();
        finishLoading();
        await loading;
        await vi.waitFor(() => expect(compiled).toEqual(['gcc']));
        expect(addLibs).toHaveBeenCalledWith(libs);
    });

    it('compiles with a new compiler only once, after its libraries are in', async () => {
        const {executor, compiled} = executorForEditor();
        let libsIn: (() => void) | undefined;
        Object.assign(executor, {
            hub: {compilerService: {findCompiler: async () => ({id: 'clang'})}},
            compilerShared: {updateState: async () => {}},
            getCurrentState: vi.fn(),
            // The libraries widget asks for a compile once it has the new compiler's libraries
            updateLibraries: () =>
                new Promise<void>(resolve => {
                    libsIn = () => {
                        executor.compile();
                        resolve();
                    };
                }),
        });
        const changed = executor.onCompilerChange('clang');
        await vi.waitFor(() => expect(libsIn).toBeDefined());
        await new Promise(resolve => setTimeout(resolve));
        expect(compiled).toEqual([]);
        libsIn?.();
        await changed;
        expect(compiled).toHaveLength(1);
    });
});

describe('Executor libraries', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it("still gets a libraries widget when its first library list can't be fetched", async () => {
        Object.assign(window, {compilerExplorerOptions: {}});
        vi.spyOn(languagesService, 'getLanguages').mockResolvedValue({});
        vi.spyOn(compilersService, 'getCompilersForLang').mockResolvedValue({});
        const fmt: Library = {
            name: 'fmt',
            dependencies: [],
            versions: {'1': {alias: [], hidden: false, libId: 'fmt', used: false, version: '1'}},
        };
        vi.spyOn(libsService, 'getLibsForLang').mockRejectedValueOnce(new Error('offline')).mockResolvedValue({fmt});
        const executor = Object.create(Executor.prototype) as Executor;
        Object.assign(executor, {
            currentLangId: 'c++',
            compiler: {id: 'g162', name: 'x86-64 gcc 16.2', libsArr: []},
            libsButton: $('<button>'),
            onLibsChanged: vi.fn(),
            panelCompilation: $('<div>'),
            compilerOutputSection: $('<div>'),
            panelArgs: $('<div>'),
            panelStdin: $('<div>'),
            toggleWrapButton: {get: () => ({wrap: false})},
            paneRenaming: {addState: vi.fn()},
            fontScale: {addState: vi.fn()},
            compilerShared: {getOverrides: () => [], getRuntimeTools: () => []},
        });

        await executor.initLibraries({libs: [{name: 'fmt', ver: '1'}]} as any);
        expect(executor.getCurrentState().libs).toEqual([{name: 'fmt', ver: '1'}]);
        await executor.updateLibraries();

        expect((executor as any).libsWidget.get()).toEqual([{name: 'fmt', ver: '1'}]);
    });
});
