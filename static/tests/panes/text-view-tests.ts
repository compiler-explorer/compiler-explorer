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

import {describe, expect, it, vi} from 'vitest';

import type {CompilationResult} from '../../../types/compilation/compilation.interfaces.js';
import type {CompilerInfo} from '../../../types/compiler.interfaces.js';
import {HaskellCore} from '../../panes/haskellcore-view.js';
import {RustHir} from '../../panes/rusthir-view.js';
import {TextView} from '../../panes/text-view.js';

function openView(ctor: new (...args: ConstructorParameters<typeof HaskellCore>) => TextView) {
    const emit = vi.fn();
    const setValue = vi.fn();
    const hub = {createEventHub: () => ({emit, unsubscribe: vi.fn()})};
    const container = {getElement: vi.fn(), setTitle: vi.fn()};
    const view = new ctor(hub as any, container as any);
    Object.assign(view, {
        compilerInfo: {compilerId: 1},
        editor: {getModel: () => ({setValue}), onDidChangeCursorSelection: vi.fn(), dispose: vi.fn()},
    });
    return {view, emit, shown: () => setValue.mock.lastCall?.[0]};
}

const ghc = {name: 'GHC', supportsHaskellCoreView: true} as CompilerInfo;
const gcc = {name: 'GCC'} as CompilerInfo;

describe('Text views', () => {
    it('show their own output from a compilation of their compiler', () => {
        const {view, shown} = openView(HaskellCore);
        const result = {
            haskellCoreOutput: [{text: 'main'}, {text: '  = return ()'}],
            haskellStgOutput: [{text: 'STG'}],
        } as CompilationResult;
        view.onCompileResult(2, ghc, result);
        expect(shown()).toBeUndefined();
        view.onCompileResult(1, ghc, result);
        expect(shown()).toBe('main\n  = return ()');
    });

    it('show output that comes with its compilation options', () => {
        const {view, shown} = openView(RustHir);
        const result = {rustHirOutput: {code: 0, output: [{text: 'fn main() {}'}]}} as unknown as CompilationResult;
        view.onCompileResult(1, {supportsRustHirView: true} as CompilerInfo, result);
        expect(shown()).toBe('fn main() {}');
    });

    it('say why there is nothing to show', () => {
        const {view, shown} = openView(HaskellCore);
        view.onCompileResult(1, ghc, {haskellCoreOutput: []} as unknown as CompilationResult);
        expect(shown()).toBe('<No GHC Core generated>');
        view.onCompileResult(1, ghc, {} as CompilationResult);
        expect(shown()).toBe('<No output>');
        view.onCompiler(1, gcc, '', 1, 0);
        expect(shown()).toBe('<GHC Core output is not supported for this compiler>');
    });

    it('tell their compiler when they open and close', () => {
        const {view, emit} = openView(HaskellCore);
        view.registerCallbacks();
        expect(emit).toHaveBeenCalledWith('haskellCoreViewOpened', 1);
        view.close();
        expect(emit).toHaveBeenCalledWith('haskellCoreViewClosed', 1);
    });
});
