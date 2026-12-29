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
import {describe, expect, it, vi} from 'vitest';

import {Conformance} from '../../panes/conformance-view.js';
import {SetupQueue} from '../../setup-queue.js';
import {LibsWidget} from '../../widgets/libs-widget.js';

vi.mock('../../widgets/libs-widget.js', async importOriginal => ({
    ...(await importOriginal<object>()),
    LibsWidget: vi.fn(function (this: any) {
        this.stateLoaded = Promise.resolve();
        this.get = () => [];
    }),
}));

describe('Conformance view libraries', () => {
    it('ends with the libraries of the compilers it has, whichever lookup finishes last', async () => {
        const view = Object.create(Conformance.prototype) as Conformance;
        const setNewLangId = vi.fn(async () => {});
        let compilerIds = ['remote', 'g162'];
        let remoteLibsArrive: (() => void) | undefined;
        Object.assign(view, {
            librariesSetup: new SetupQueue(() => {}),
            langId: 'c++',
            libsWidget: {setNewLangId},
            getCurrentCompilersIds: () => compilerIds,
            getOverlappingLibraries: async (ids: string[]) => {
                if (ids.includes('remote')) await new Promise<void>(resolve => (remoteLibsArrive = resolve));
                return {[ids.join('|')]: {}};
            },
        });

        const first = view.updateLibraries();
        await vi.waitFor(() => expect(remoteLibsArrive).toBeDefined());
        // The remote compiler's picker is closed before its libraries arrive
        compilerIds = ['g162'];
        const second = view.updateLibraries();
        await new Promise(resolve => setTimeout(resolve));
        remoteLibsArrive?.();
        await Promise.all([first, second]);

        expect(setNewLangId).toHaveBeenLastCalledWith('c++', 'g162', {g162: {}});
    });

    it('still gets a libraries widget when its first library lookup fails', async () => {
        const view = Object.create(Conformance.prototype) as Conformance;
        Object.assign(view, {
            langId: 'c++',
            currentLibs: [],
            getCurrentCompilersIds: () => ['g162'],
            getOverlappingLibraries: async () => {
                throw new Error('no libraries');
            },
        });
        await view.initLibraries({} as any);
        expect(LibsWidget).toHaveBeenCalledWith('c++', 'g162', undefined, {}, expect.any(Function), null);
    });
});

describe('Conformance view compilation', () => {
    it('shows why a request failed in the output button title', async () => {
        const view = Object.create(Conformance.prototype) as Conformance;
        const saveState = vi.fn();
        const parent = $('<div><button class="compiler-out d-none"></button></div>');
        Object.assign(view, {
            hub: {getEditorById: () => undefined},
            compilerInfo: {editorId: 1},
            compilerService: {submit: () => Promise.reject(new Error('Request failed: gateway timeout'))},
            expandToFiles: async () => ({source: '', files: []}),
            saveState,
        });

        view.compileChild({
            parent,
            picker: {lastCompilerId: 'g162'},
            optionsField: $('<input>'),
            compilationOptions: {displaySpinner: vi.fn(), processResult: vi.fn()},
        } as any);

        await vi.waitFor(() => expect(saveState).toHaveBeenCalled());
        const outputButton = parent.find('.compiler-out');
        expect(outputButton.hasClass('d-none')).toBe(false);
        expect(outputButton.prop('title')).toBe('Request failed: gateway timeout');
    });
});
