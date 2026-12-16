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

import {Executor} from '../../panes/executor.js';
import {languagesService} from '../../services/languages.service.js';

const libs = vi.hoisted(() => ({
    fetch: vi.fn(),
    widgetStates: [] as unknown[],
}));

vi.mock('../../lib-utils.js', async importOriginal => ({
    ...(await importOriginal<typeof import('../../lib-utils.js')>()),
    getSupportedLibraries: libs.fetch,
}));

vi.mock('../../widgets/libs-widget.js', async importOriginal => ({
    ...(await importOriginal<typeof import('../../widgets/libs-widget.js')>()),
    LibsWidget: class {
        stateLoaded = Promise.resolve();
        constructor(_lang: string, _compiler: unknown, _button: unknown, state: unknown) {
            libs.widgetStates.push(state);
        }
    },
}));

describe('Executor language change', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it("compiles the new source only once it has the new language's compiler", async () => {
        vi.spyOn(languagesService, 'getLanguagesOrFail').mockReturnValue({'c++': {}, c: {}} as any);
        const executor = Object.create(Executor.prototype) as Executor;
        let compilerOf = 'g++';
        const compiled: string[] = [];
        Object.assign(executor, {
            initialStateLoaded: true,
            sourceEditorId: 1,
            currentLangId: 'c++',
            deferCompiles: false,
            infoByLang: {},
            settings: {compileOnChange: true},
            compilerShared: {getOverrides: () => []},
            hub: {getEditorById: () => undefined},
            initLangAndCompiler: vi.fn(async () => {
                await Promise.resolve();
                compilerOf = 'gcc';
            }),
            updateCompilersSelector: vi.fn(),
            updateCompilerUI: vi.fn(),
            updateState: vi.fn(),
            compile: function (this: any) {
                if (this.deferCompiles) this.needsCompile = true;
                else compiled.push(compilerOf);
            },
        });
        // The editor broadcasts the new language, then its new source, before the compiler for that language loads
        executor.onLanguageChange(1, 'c');
        executor.onEditorChange(1, 'int main() {}', 'c');
        await vi.waitFor(() => expect(compiled).toEqual(['gcc']));
    });
});

describe('Executor library list that fails to load', () => {
    afterEach(() => {
        libs.fetch.mockReset();
        libs.widgetStates.length = 0;
    });

    it('sets up without a libraries widget, keeps the saved libraries, and builds it on the next update', async () => {
        const executor = Object.create(Executor.prototype) as Executor;
        Object.assign(executor, {compiler: null, currentLangId: 'c++', libsButton: $('<button>')});
        const saved = {
            libs: [
                {name: 'fmt', ver: '10'},
                {name: 'cpp2util', ver: 'old'},
            ],
        };

        libs.fetch.mockRejectedValueOnce(new Error('offline'));
        await executor.initLibraries(saved);
        expect(libs.widgetStates).toEqual([]);

        // What a hand-off needs replaces another version of the same library
        Reflect.get(executor, 'addLibs').call(executor, [{name: 'cpp2util', ver: 'trunk'}]);
        libs.fetch.mockResolvedValueOnce({});
        await executor.updateLibraries();
        expect(libs.widgetStates).toEqual([
            {
                libs: [
                    {name: 'fmt', ver: '10'},
                    {name: 'cpp2util', ver: 'trunk'},
                ],
            },
        ]);
    });
});
