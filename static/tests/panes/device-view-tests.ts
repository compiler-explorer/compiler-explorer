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

import {afterEach, describe, expect, it, vi} from 'vitest';

import type {CompilerInfo} from '../../../types/compiler.interfaces.js';
import type {ResultLine} from '../../../types/resultline/resultline.interfaces.js';
import {applyColours} from '../../colour.js';
import {DeviceAsm} from '../../panes/device-view.js';

vi.mock('../../colour.js', () => ({applyColours: vi.fn()}));

const editorId = 1;
const compilerId = 2;
const deviceCode: ResultLine[] = [
    {text: 'a', source: {file: null, line: 1}},
    {text: 'b'},
    {text: 'c', source: {file: 'header.h', line: 1}},
    {text: 'd', source: {file: 'example.cu', line: 2, mainsource: true}},
];
const colours = {0: 10, 1: 11};

function deviceView() {
    const editorDecorations = {clear: vi.fn()};
    const view = Object.create(DeviceAsm.prototype) as DeviceAsm;
    Object.assign(view, {
        compilerInfo: {compilerId, editorId},
        deviceCode: [],
        editor: {getModel: () => null, setValue: vi.fn()},
        editorDecorations,
        isAwaitingInitialResults: true,
        updateTitle: vi.fn(),
    });
    return {view, editorDecorations};
}

describe('Device view source colours', () => {
    afterEach(() => {
        vi.clearAllMocks();
    });

    it('applies colours that arrived before the device code', () => {
        const {view, editorDecorations} = deviceView();

        view.onColours(editorId, colours, 'rainbow');
        view.showDeviceAsmResults(deviceCode);

        expect(applyColours).toHaveBeenLastCalledWith({0: 10, 3: 11}, 'rainbow', editorDecorations);
    });

    it('applies colours that arrive after the device code', () => {
        const {view, editorDecorations} = deviceView();

        view.showDeviceAsmResults(deviceCode);
        view.onColours(editorId, colours, 'rainbow');

        expect(applyColours).toHaveBeenLastCalledWith({0: 10, 3: 11}, 'rainbow', editorDecorations);
    });

    it('clears colours when empty ones arrive', () => {
        const {view, editorDecorations} = deviceView();

        view.showDeviceAsmResults(deviceCode);
        view.onColours(editorId, {}, 'rainbow');

        expect(applyColours).toHaveBeenLastCalledWith({}, 'rainbow', editorDecorations);
    });

    it('ignores colours for another editor', () => {
        const {view} = deviceView();

        view.showDeviceAsmResults(deviceCode);
        view.onColours(editorId + 1, colours, 'rainbow');

        expect(applyColours).not.toHaveBeenCalled();
    });

    it('does not apply colours before any have arrived', () => {
        const {view} = deviceView();

        view.showDeviceAsmResults(deviceCode);

        expect(applyColours).not.toHaveBeenCalled();
    });

    it('does not colour the unsupported compiler message with the previous device code', () => {
        const {view, editorDecorations} = deviceView();
        view.onColours(editorId, colours, 'rainbow');
        view.showDeviceAsmResults(deviceCode);
        vi.clearAllMocks();

        const compiler = {name: 'other', supportsDeviceAsmView: false} as CompilerInfo;
        view.onCompiler(compilerId, compiler, '', editorId, 0);

        expect(applyColours).not.toHaveBeenCalled();
        expect(editorDecorations.clear).toHaveBeenCalled();
    });
});
