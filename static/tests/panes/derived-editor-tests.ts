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

import {afterEach, describe, expect, it, vi} from 'vitest';

// the editor module builds one of these at import time, and its constructor asks the server for the builtin sources
vi.mock('../../widgets/load-save.js', () => ({LoadSave: class {}}));

import type {CompilationRequest, CompilationResult} from '../../../types/compilation/compilation.interfaces.js';
import type {CompilerInfo} from '../../../types/compiler.interfaces.js';
import {DerivedEditor} from '../../panes/derived-editor.js';
import {Editor} from '../../panes/editor.js';
import {languagesService} from '../../services/languages.service.js';

const cppfront = {
    name: 'cppfront',
    handoffLanguage: 'c++',
    handoffLibraries: [{id: 'cpp2util', version: 'trunk'}],
    handoffOptions: '-std=c++20',
} as CompilerInfo;
const handoffResult = {
    code: 0,
    handoff: {
        lang: 'c++',
        mainFile: 'example.cpp',
        files: [{filename: 'example.cpp', contents: '#include "cpp2util.h"\nint main() {\n}\n'}],
        lineSources: {file: 'example.cpp2', lines: [null, 3, 4]},
    },
} as unknown as CompilationResult;

const upstreamRequest = {
    source: 'main: () = {}',
    compiler: 'cppfront',
    lang: 'cpp2_cppfront',
    options: {userArguments: ''},
    files: [],
    bypassCache: 0,
} as unknown as CompilationRequest;

function makeEditor(compileOnChange = true) {
    vi.spyOn(languagesService, 'getLanguagesOrFail').mockReturnValue({'c++': {}, c: {}} as any);
    const editor = Object.create(DerivedEditor.prototype) as DerivedEditor;
    const emit = vi.fn();
    let text = '';
    Object.assign(editor, {
        id: 2,
        upstream: 1,
        upstreamError: 'Waiting for compiler #1',
        sourceColours: {},
        passedOn: new Map(),
        currentLanguage: {id: 'c++', name: 'C++'},
        settings: {compileOnChange},
        eventHub: {emit},
        setSource: vi.fn((source: string) => {
            text = source;
        }),
        getSource: () => text,
        // As the base class does: a change is only emitted when the text changed since the last one.
        maybeEmitChange: vi.fn((force?: boolean) => {
            const changed = text !== (editor as any).lastEmitted;
            (editor as any).lastEmitted = text;
            return changed || !!force;
        }),
        numberUsedLines: vi.fn(),
        updateTitle: vi.fn(),
        hub: {editors: [], getEditorById: () => undefined},
        domRoot: {find: () => ({prop: vi.fn()}), removeClass: vi.fn()},
    });
    return {editor, emit};
}

describe('Derived editor', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it("shows the upstream's hand-off, and lets its compilers compile it", () => {
        const {editor} = makeEditor();
        editor.onCompileResult(1, cppfront, handoffResult, '', undefined, upstreamRequest);
        expect((editor as any).setSource).toHaveBeenCalledWith('#include "cpp2util.h"\nint main() {\n}\n');
        expect(editor.getUpstreamError()).toBeUndefined();
        // What its panes send in place of the hand-off: the upstream's request, which the server compiles again.
        const {bypassCache, ...sent} = upstreamRequest;
        const request = {source: 'hand-off', compiler: 'g++', options: {compilerOptions: {}}} as any;
        editor.useUpstream(request);
        expect(request).toMatchObject({source: '', options: {compilerOptions: {upstream: sent}}});
    });

    it("shows any upstream's displayed asm, and has its panes ask the server for it", () => {
        const {editor} = makeEditor();
        Object.assign(editor, {upstreamOutput: 'displayed'});
        const gcc = {name: 'gcc'} as CompilerInfo;
        editor.onCompileResult(
            1,
            gcc,
            {code: 0, asm: [{text: 'square:'}, {text: '  ret'}]} as any,
            '',
            undefined,
            upstreamRequest,
        );
        expect((editor as any).setSource).toHaveBeenCalledWith('square:\n  ret');
        const {bypassCache, ...sent} = upstreamRequest;
        const request = {source: 'square:', compiler: 'llvm-mca', options: {compilerOptions: {}}} as any;
        editor.useUpstream(request);
        expect(request.options.compilerOptions.upstream).toEqual({...sent, output: 'displayed'});
        editor.onCompiler(1, gcc, '', 1);
        expect((editor as any).newPaneStart()).toBeUndefined();
        // Our server can't compile another environment's compiler to get its asm.
        editor.onCompileResult(
            1,
            {...gcc, remote: {}} as any,
            {code: 0, asm: []} as any,
            '',
            undefined,
            upstreamRequest,
        );
        expect(editor.getUpstreamError()).toContain('compiles on another server');
    });

    it("can't be detached while it shows demangled asm, which its analysers don't read", () => {
        const {editor} = makeEditor();
        const prop = vi.fn();
        Object.assign(editor, {upstreamOutput: 'displayed', domRoot: {find: () => ({prop})}});
        const gcc = {name: 'gcc', supportsDemangle: true} as CompilerInfo;
        const result = {code: 0, asm: [{text: 'square(int):'}]} as any;
        const withDemangle = (demangle: boolean) =>
            ({...upstreamRequest, options: {...upstreamRequest.options, filters: {demangle}}}) as CompilationRequest;
        editor.onCompileResult(1, gcc, result, '', undefined, withDemangle(true));
        expect(prop).toHaveBeenLastCalledWith('disabled', true);
        // One with no demangler leaves its asm mangled.
        editor.onCompileResult(1, {...gcc, supportsDemangle: false}, result, '', undefined, withDemangle(true));
        expect(prop).toHaveBeenLastCalledWith('disabled', false);
        editor.onCompileResult(1, gcc, result, '', undefined, withDemangle(false));
        expect(prop).toHaveBeenLastCalledWith('disabled', false);
    });

    it("starts new compilers on it with the libraries and options the upstream's output needs", () => {
        const {editor} = makeEditor();
        editor.onCompiler(1, cppfront, '', 1);
        expect((editor as any).newPaneStart()).toEqual({
            libs: [{name: 'cpp2util', ver: 'trunk'}],
            options: '-std=c++20',
        });
    });

    it("shows the upstream's errors, and stops its compilers compiling", () => {
        const {editor} = makeEditor();
        editor.onCompileResult(
            1,
            cppfront,
            {code: 1, handoff: {error: 'The compilation failed'}} as any,
            '',
            undefined,
            upstreamRequest,
        );
        expect(editor.getUpstreamError()).toEqual('cppfront: The compilation failed');
        editor.onCompileResult(
            1,
            cppfront,
            {code: 0, handoff: {...(handoffResult.handoff as any), lang: 'zz'}} as any,
            '',
            undefined,
            upstreamRequest,
        );
        expect(editor.getUpstreamError()).toEqual("cppfront hands on zz, which this site doesn't have");
        editor.onCompileResult(1, {name: 'gcc'} as CompilerInfo, handoffResult, '', undefined, upstreamRequest);
        expect(editor.getUpstreamError()).toEqual("gcc can't hand on its output");
    });

    it('hands its panes to an ordinary editor holding its text, next to it, then closes', () => {
        const {editor, emit} = makeEditor();
        editor.onCompileResult(1, cppfront, handoffResult, '', undefined, upstreamRequest);
        const item = {};
        const stack = {contentItems: [{}, item], addChild: vi.fn()};
        const container = {parent: Object.assign(item, {parent: stack}), close: vi.fn()};
        Object.assign(editor, {
            container,
            hub: {nextEditorId: () => 5},
            fontScale: {addState: vi.fn()},
            paneRenaming: {addState: vi.fn()},
        });
        emit.mockClear();
        editor.detach();
        expect(stack.addChild).toHaveBeenCalledWith(
            {
                type: 'component',
                componentName: 'codeEditor',
                componentState: {id: 5, source: '#include "cpp2util.h"\nint main() {\n}\n', lang: 'c++'},
            },
            2,
        );
        expect(emit.mock.calls).toEqual([['editorReplace', 2, 5]]);
        expect(container.close).toHaveBeenCalled();
    });

    it('says so when its upstream pane has no compiler, rather than wait for one', () => {
        const {editor} = makeEditor();
        editor.onCompiler(1, null, '', 1);
        expect(editor.getUpstreamError()).toEqual('Compiler #1 has no compiler selected');
    });

    it("changes to the hand-off's language, as any editor does, with the hand-off's text", () => {
        const {editor, emit} = makeEditor(false);
        const order: string[] = [];
        const setSource = (editor as any).setSource.getMockImplementation();
        (editor as any).setSource.mockImplementation((text: string) => {
            order.push('text');
            setSource(text);
        });
        (editor as any).onLanguageChange = vi.fn(() => order.push('language'));
        editor.onCompileResult(
            1,
            cppfront,
            {code: 0, handoff: {...(handoffResult.handoff as any), lang: 'c'}} as any,
            '',
            undefined,
            upstreamRequest,
        );
        expect((editor as any).onLanguageChange).toHaveBeenCalledWith('c');
        expect(order).toEqual(['text', 'language']);
        expect(editor.getUpstreamError()).toBeUndefined();
        expect(emit).toHaveBeenCalledWith('requestCompilation', 2, false);
    });

    it('has its compilers follow the upstream when they only compile on request', () => {
        const {editor, emit} = makeEditor(false);
        editor.onCompileResult(1, cppfront, handoffResult, '', undefined, upstreamRequest);
        expect(emit).toHaveBeenCalledWith('requestCompilation', 2, false);
        // The same output again: nothing to do, and the text (with our compilers' markers) stays.
        editor.onCompileResult(1, cppfront, handoffResult, '', undefined, upstreamRequest);
        expect(emit).toHaveBeenCalledTimes(1);
        expect((editor as any).setSource).toHaveBeenCalledTimes(1);
    });

    it('has its compilers compile again when only a file beside the main one changed', () => {
        const {editor, emit} = makeEditor(false);
        const withHeader = (header: string) =>
            ({
                code: 0,
                handoff: {
                    ...(handoffResult.handoff as any),
                    files: [...(handoffResult.handoff as any).files, {filename: 'example.h', contents: header}],
                },
            }) as any;
        editor.onCompileResult(1, cppfront, withHeader('int a;'), '', undefined, upstreamRequest);
        editor.onCompileResult(1, cppfront, withHeader('int b;'), '', undefined, upstreamRequest);
        expect(emit).toHaveBeenCalledTimes(2);
        editor.onCompileResult(1, cppfront, withHeader('int b;'), '', undefined, upstreamRequest);
        expect(emit).toHaveBeenCalledTimes(2);
    });

    it('leaves compiling on a change to its compilers when they compile on every change', () => {
        const {editor, emit} = makeEditor(true);
        editor.onCompileResult(1, cppfront, handoffResult, '', undefined, upstreamRequest);
        expect(emit).not.toHaveBeenCalledWith('requestCompilation', expect.anything(), expect.anything());
    });

    it("marks its compilers' diagnostics for the upstream's source on the lines that came from it", () => {
        const {editor} = makeEditor();
        editor.onCompileResult(1, cppfront, handoffResult, '', undefined, upstreamRequest);
        const collect = vi.spyOn(Editor.prototype, 'collectOutputWidgets').mockReturnValue({fixes: [], widgets: []});
        const line = (tag?: object) => ({text: 'x', sourcePane: 'g++', tag: tag as any});
        editor.collectOutputWidgets([
            line({file: 'example.cpp2', line: 4, column: 2, endline: 4, endcolumn: 5, text: 'bad'}),
            line({file: 'example.cpp2', line: 9, text: 'from no line here'}),
            line({line: 1, text: 'in the derived file'}),
            line(),
        ]);
        expect(collect.mock.calls[0][0]).toEqual([
            line({
                file: undefined,
                line: 3,
                column: undefined,
                endline: undefined,
                endcolumn: undefined,
                fixes: undefined,
                text: 'bad',
            }),
            {text: 'x', sourcePane: 'g++'},
            line({line: 1, text: 'in the derived file'}),
            line(),
        ]);
    });

    it("passes its compilers' diagnostics of the upstream's source on to its editor, and takes them back", () => {
        const {editor, emit} = makeEditor();
        Object.assign(editor, {upstreamEditorId: 5, ourCompilers: {3: true}});
        editor.onCompileResult(1, cppfront, handoffResult, '', undefined, upstreamRequest);
        vi.spyOn(Editor.prototype, 'onCompileResult').mockImplementation(() => {});
        const tag = {file: 'example.cpp2', line: 4, column: 2, text: 'bad'};
        editor.onCompileResult(3, {name: 'g++'} as CompilerInfo, {code: 1, stderr: [{text: 'x', tag}]} as any);
        expect(emit).toHaveBeenCalledWith('diagnosticsForEditor', 5, '2 compiler 3', [
            expect.objectContaining({tag: expect.objectContaining({line: 4, column: undefined, file: undefined})}),
        ]);
        vi.spyOn(Editor.prototype, 'onCompilerClose').mockImplementation(() => {});
        editor.onCompilerClose(3);
        expect(emit).toHaveBeenLastCalledWith('diagnosticsForEditor', 5, '2 compiler 3', []);
    });

    it("passes on diagnostics from further down the chain of lines that came from the upstream's source", () => {
        const {editor, emit} = makeEditor();
        Object.assign(editor, {upstreamEditorId: 5});
        editor.onCompileResult(1, cppfront, handoffResult, '', undefined, upstreamRequest);
        vi.spyOn(Editor.prototype, 'onDiagnosticsForEditor').mockImplementation(() => {});
        const diagnostic = {text: 'x', sourcePane: 'g++', tag: {line: 3, text: 'bad'} as any};
        editor.onDiagnosticsForEditor(2, '7 compiler 8', [diagnostic]);
        expect(emit).toHaveBeenLastCalledWith('diagnosticsForEditor', 5, '7 compiler 8', [
            expect.objectContaining({tag: expect.objectContaining({line: 4})}),
        ]);
        editor.onDiagnosticsForEditor(2, '7 compiler 8', []);
        expect(emit).toHaveBeenLastCalledWith('diagnosticsForEditor', 5, '7 compiler 8', []);
    });

    it("shows a benchmark's costs of the upstream's lines at the lines here that came from those", () => {
        const {editor} = makeEditor();
        editor.onCompileResult(1, cppfront, handoffResult, '', undefined, upstreamRequest);
        const revealLineInCenterIfOutsideViewport = vi.fn();
        Object.assign(editor, {
            sourceCosts: new Map(),
            costAmounts: new Map(),
            decorations: {},
            updateDecorations: vi.fn(),
            editor: {
                getModel: () => ({getLineCount: () => 4, getLineMaxColumn: () => 9}),
                updateOptions: vi.fn(),
                revealLineInCenterIfOutsideViewport,
            },
        });
        const cost = (line: number, amount: string) => ({line, heat: 1, amount, detail: '', title: ''});
        // Nothing here came from line 1.
        editor.onSourceCosts(2, 3, [cost(3, '10 ns'), cost(1, '20 ns')]);
        expect([...(editor as any).costAmounts]).toEqual([[2, '10 ns']]);
        editor.onRevealSourceLine(2, 4);
        expect(revealLineInCenterIfOutsideViewport).toHaveBeenCalledWith(3);
    });
});
