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

import * as monaco from 'monaco-editor';
import {afterEach, describe, expect, it, vi} from 'vitest';

import {Compiler} from '../../panes/compiler.js';

describe('Compiler output editor', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('does not enable color decorators for assembly output', () => {
        const createEditor = vi
            .spyOn(monaco.editor, 'create')
            .mockImplementation(() => ({}) as monaco.editor.IStandaloneCodeEditor);
        const compiler = Object.create(Compiler.prototype) as Compiler;

        compiler.createEditor(document.createElement('div'));

        expect(createEditor).toHaveBeenCalledWith(
            expect.anything(),
            expect.objectContaining({
                colorDecorators: false,
                language: 'asm',
                readOnly: true,
            }),
        );
    });
});

// A chained pane gets its root editor from its upstream, via the compiler event.
describe('Chained compiler root editor', () => {
    const inputCompilerId = 1;

    function makeChainedPane() {
        const pane = Object.create(Compiler.prototype) as Compiler;
        Object.assign(pane, {
            id: 2,
            inputCompilerId: inputCompilerId,
            sourceEditorId: null,
            sourceTreeId: null,
            rootEditorId: null,
            inputCompilerName: null,
            options: '',
            compiler: {id: 'irclang', name: 'llc'},
            eventHub: {emit: vi.fn()},
        });
        vi.spyOn(pane as any, 'updateTitle').mockImplementation(() => {});
        vi.spyOn(pane, 'getCompilerName').mockReturnValue('llc');
        vi.spyOn(pane, 'getSourceName').mockReturnValue('');
        return pane;
    }

    const announce = (pane: Compiler, editorId: number, name = 'clang') =>
        pane.onCompiler(inputCompilerId, {name} as any, '', editorId);

    it('Should name the editor at the root of the chain in the pane title', () => {
        const pane = makeChainedPane();

        announce(pane, 7);

        expect(pane.getPaneTag()).toEqual('llc (🔗clang, Editor #7)');
    });

    it('Should ignore compilers it is not chained to', () => {
        const pane = makeChainedPane();

        pane.onCompiler(99, {name: 'unrelated'} as any, '', 7);

        expect(pane.getPaneTag()).toEqual('llc (🔗Compiler #1)');
    });

    it('Should pass the root editor on to its own downstreams', () => {
        const pane = makeChainedPane();

        announce(pane, 7);

        expect((pane as any).eventHub.emit).toHaveBeenCalledWith(
            'compiler',
            2,
            expect.anything(),
            '',
            7,
            0,
            expect.anything(),
        );
    });

    it('Should stop passing the root editor on once nothing has changed', () => {
        const pane = makeChainedPane();

        announce(pane, 7);
        announce(pane, 7);

        expect((pane as any).eventHub.emit).toHaveBeenCalledTimes(1);
    });
});

// A downstream sends its saved language when it attaches, which sets the upstream's picker after a reload.
// Only the first downstream's language counts, so later downstreams match it.
describe('Chained compiler output language', () => {
    function makeUpstreamPane() {
        const pane = Object.create(Compiler.prototype) as Compiler;
        Object.assign(pane, {
            id: 1,
            inputCompilerId: null,
            chainLanguagePicker: null,
            chainOutputLang: null,
            downstreamCompilerIds: new Set<number>(),
            downstreamExecutorIds: new Set<number>(),
        });
        vi.spyOn(pane as any, 'sendCompiler').mockImplementation(() => {});
        vi.spyOn(pane as any, 'resendResult').mockImplementation(() => {});
        return pane;
    }

    it('Should fill the picker with the language of the first downstream to attach', () => {
        const pane = makeUpstreamPane();
        let langWhenPickerFilled: string | null = null;
        vi.spyOn(pane, 'initChainedLanguagePicker').mockImplementation(() => {
            langWhenPickerFilled = (pane as any).chainOutputLang;
        });

        pane.onChainedCompilerOpen(1, 2, 'llvm');

        expect(langWhenPickerFilled).toEqual('llvm');
    });

    it('Should keep that language when another downstream attaches', () => {
        const pane = makeUpstreamPane();
        vi.spyOn(pane, 'initChainedLanguagePicker').mockImplementation(() => {});

        pane.onChainedCompilerOpen(1, 2, 'llvm');
        pane.onChainedCompilerOpen(1, 3, 'c');

        expect((pane as any).chainOutputLang).toEqual('llvm');
    });

    it('Should take the language from a chained executor too', () => {
        const pane = makeUpstreamPane();
        vi.spyOn(pane, 'initChainedLanguagePicker').mockImplementation(() => {});

        pane.onChainedExecutorOpen(1, 5, 'llvm');

        expect((pane as any).chainOutputLang).toEqual('llvm');
    });
});

// The upstream keeps chainOutputLang in memory only. The chain language is saved in the downstream's lang.
describe('Chained compiler saved state', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('Should leave the chain output language out of its saved state', () => {
        const pane = Object.create(Compiler.prototype) as Compiler;
        Object.assign(pane, {
            id: 1,
            chainOutputLang: 'llvm',
            filters: {get: () => ({})},
            compilerShared: {getOverrides: () => undefined, getRuntimeTools: () => undefined},
            paneRenaming: {addState: () => {}},
            fontScale: {addState: () => {}},
        });
        vi.spyOn(Object.getPrototypeOf(Compiler.prototype), 'getCurrentState').mockReturnValue({});

        expect(pane.getCurrentState()).not.toHaveProperty('chainOutputLang');
    });
});
