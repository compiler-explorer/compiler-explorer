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
import TomSelect from 'tom-select';
import {afterEach, describe, expect, it} from 'vitest';

import type {CFGResult} from '../../../types/compilation/cfg.interfaces.js';
import type {CompilationResult} from '../../../types/compilation/compilation.interfaces.js';
import type {CompilerInfo} from '../../../types/compiler.interfaces.js';
import {Cfg} from '../../panes/cfg-view.js';
import {Toggles} from '../../widgets/toggles.js';

const GCC = {id: 'g142', name: 'x86-64 gcc 14.2'} as CompilerInfo;

const cfg: CFGResult = {
    'square(int):': {nodes: [], edges: []},
    'main:': {nodes: [], edges: []},
};

function makeView() {
    const select = document.createElement('select');
    document.body.append(select);
    const view = Object.create(Cfg.prototype) as Cfg;
    const selected: (string | null)[] = [];
    Object.assign(view, {
        compilerInfo: {compilerId: 1},
        state: {isircfg: false, selectedFunction: ''},
        functionSelector: new TomSelect(select, {valueField: 'value', labelField: 'title', options: [], items: []}),
        selectFunction: async (name: string | null) => {
            selected.push(name);
        },
    });
    return {view, selected};
}

describe('Cfg view', () => {
    it('shows the graphs of a compilation', () => {
        const {view, selected} = makeView();

        view.onCompileResult(1, GCC, {code: 0, cfg} as CompilationResult);

        expect(Object.keys(view.functionSelector.options)).toEqual(['square(int):', 'main:']);
        expect(selected).toEqual(['square(int):']);
    });

    it('shows the graphs of a CMake build, which come back in the inner result', () => {
        const {view, selected} = makeView();

        view.onCompileResult(1, GCC, {
            code: 0,
            buildsteps: [],
            result: {code: 0, cfg, compilationOptions: ['-O1', '-g']},
        } as unknown as CompilationResult);

        expect(Object.keys(view.functionSelector.options)).toEqual(['square(int):', 'main:']);
        expect(selected).toEqual(['square(int):']);
    });

    it('drops the previous graph when the selected function is missing', async () => {
        const view = Object.assign(Object.create(Cfg.prototype) as Cfg, {
            blockContainer: document.createElement('div'),
            svg: document.createElementNS('http://www.w3.org/2000/svg', 'svg'),
            estimatedPNGSize: document.createElement('span'),
            results: {},
            renderGeneration: 0,
            layout: {},
        });

        await view.selectFunction('main:');

        expect(view.layout).toBeUndefined();
    });
});

describe('Cfg view before any graph is drawn', () => {
    it('ignores Reset View', () => {
        const view = Object.create(Cfg.prototype) as Cfg;

        expect(() => view.resetView(true)).not.toThrow();
    });

    it('exports no PNG', async () => {
        const view = Object.create(Cfg.prototype) as Cfg;

        await expect(view.exportPNG()).resolves.toBeUndefined();
    });
});

describe('CFG wheel zoom', () => {
    afterEach(() => {
        $('body').off('click');
    });

    it.each([
        [WheelEvent.DOM_DELTA_PIXEL, -5, 1.005],
        [WheelEvent.DOM_DELTA_PIXEL, -100, 1.1],
        [WheelEvent.DOM_DELTA_PIXEL, 5, 0.995],
        [WheelEvent.DOM_DELTA_LINE, -3, 1.1],
        [WheelEvent.DOM_DELTA_PAGE, -1, 1.1],
    ])('scales wheel delta %s:%s to zoom %s', (deltaMode, deltaY, expectedZoom) => {
        const cfg = Object.assign(Object.create(Cfg.prototype) as Cfg, {
            graphContainer: document.createElement('div'),
            graphElement: document.createElement('div'),
            zoom: 1,
            extraTransforms: '',
            currentPosition: {x: 0, y: 0},
            toggles: new Toggles($('<div>'), {}),
            exportPNGButton: $('<button>'),
            exportSVGButton: $('<button>'),
        });
        cfg.registerCallbacks();

        cfg.graphContainer.dispatchEvent(new WheelEvent('wheel', {deltaMode, deltaY, cancelable: true}));

        expect(cfg.zoom).toBeCloseTo(expectedZoom, 5);
    });
});
