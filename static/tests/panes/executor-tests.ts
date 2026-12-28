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

    const executorForEditor = () => {
        vi.spyOn(languagesService, 'getLanguagesOrFail').mockReturnValue({'c++': {}, c: {}} as any);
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
            settings: {compileOnChange: true},
            compilerShared: {getOverrides: () => []},
            hub: {getEditorById: () => editor},
            initLangAndCompiler: vi.fn(async () => {
                await Promise.resolve();
                state.compilerOf = 'gcc';
            }),
            updateCompilersSelector: vi.fn(),
            updateCompilerUI: vi.fn(),
            updateState: vi.fn(),
            compile: function (this: any) {
                if (this.deferCompiles) this.needsCompile = true;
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

describe('Executor results', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('says what a result was compiled with, also once something else is picked', () => {
        vi.spyOn(languagesService, 'getLanguagesOrFail').mockReturnValue({'c++': {id: 'c++'}} as any);
        const emit = vi.fn();
        const executor = Object.create(Executor.prototype) as any;
        Object.assign(executor, {
            id: 1,
            compiler: {id: 'g152', name: 'gcc 15.2'},
            options: '-O3',
            currentLangId: 'c++',
            lastResult: {code: 0},
            ranWith: {compiler: 'gcc 15.2', options: '-O0'},
            eventHub: {emit},
        });
        expect(executor.resendResult()).toBe(true);
        expect(emit).toHaveBeenCalledWith(
            'executeResult',
            1,
            executor.compiler,
            {code: 0},
            {id: 'c++'},
            {
                compiler: 'gcc 15.2',
                options: '-O0',
            },
        );
        // Another pane can ask before this one has its compiler, and so any result.
        emit.mockClear();
        executor.compiler = null;
        expect(executor.resendResult()).toBe(false);
        expect(emit).not.toHaveBeenCalled();
    });
});
