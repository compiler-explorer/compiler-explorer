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
import * as monaco from 'monaco-editor';
import TomSelect from 'tom-select';
import {describe, expect, it, vi} from 'vitest';

import type {CompilationResult} from '../../../types/compilation/compilation.interfaces.js';
import type {Pass} from '../../../types/compilation/opt-pipeline-output.interfaces.js';
import type {CompilerInfo} from '../../../types/compiler.interfaces.js';
import {OptPipeline} from '../../panes/opt-pipeline.js';

function makePipeline(hideUnchanged = false) {
    const passes: Pass[] = [
        {name: 'No-op', before: [], after: [], machine: false, irChanged: false},
        {name: 'Fold <values>', before: [], after: [], machine: false, irChanged: true},
    ];
    const pipeline = Object.create(OptPipeline.prototype) as OptPipeline;
    const displayPass = vi.fn();
    Object.assign(pipeline, {
        state: {selectedIndex: 0},
        results: {group: passes},
        filters: {get: () => ({'filter-inconsequential-passes': hideUnchanged})},
        passesFilter: $('<input>'),
        passesList: $('<div>'),
        displayPass,
    });
    pipeline.selectGroup('group');
    return {passesList: pipeline.passesList, displayPass};
}

describe('LLVM opt pipeline pass list', () => {
    it('labels changed passes in visible text without altering unchanged names', () => {
        const {passesList} = makePipeline();

        expect(passesList.find('.pass').eq(0).text()).toBe('No-op');
        expect(passesList.find('.pass').eq(1).text()).toBe('Fold <values> (changed)');
    });

    it('keeps the pass index when filtering and clicking a labelled pass', () => {
        const {passesList, displayPass} = makePipeline(true);

        expect(passesList.find('.pass')).toHaveLength(1);
        passesList.find('.pass').trigger('click');
        expect(displayPass).toHaveBeenLastCalledWith(1);
    });
});

const NIGHTLY = {name: 'rustc nightly', optPipeline: {}, rustMirOptPipeline: {}} as CompilerInfo;
const STABLE = {name: 'rustc 1.92.0', optPipeline: {}} as CompilerInfo;
const NOT_SUPPORTED = {
    passes: 0,
    original: '<MIR Opt pipeline output is not supported for this compiler>',
    modified: '',
};

function makePasses(name: string): Pass[] {
    const before = [{text: `${name} before`}];
    const after = [{text: `${name} after`}];
    return [{name: 'Inline', before, after, machine: false, irChanged: true}];
}

const mirResult = {
    rustMirOptPipelineOutput: {code: 0, results: {add: makePasses('add'), square: makePasses('square')}},
} as unknown as CompilationResult;

function openMirPipeline() {
    const select = document.createElement('select');
    document.body.append(select);
    const originalModel = monaco.editor.createModel('');
    const modifiedModel = monaco.editor.createModel('');
    const pipeline = Object.create(OptPipeline.prototype) as OptPipeline;
    Object.assign(pipeline, {
        compilerInfo: {compilerId: 1},
        container: {setTitle: vi.fn()},
        state: {kind: 'rustMirOptPipeline', selectedGroup: '', selectedIndex: 0},
        results: {},
        filters: {get: () => ({})},
        groupName: $('<span>'),
        groupSelector: new TomSelect(select, {
            valueField: 'value',
            labelField: 'title',
            onChange: (value: string) => pipeline.onGroupPicked(value),
        }),
        passesFilter: $('<input>'),
        passesList: $('<div>'),
        originalModel,
        modifiedModel,
        editor: {getModel: () => ({original: originalModel, modified: modifiedModel})},
        updateState: vi.fn(),
    });
    const shown = () => ({
        passes: pipeline.passesList.find('.pass').length,
        original: originalModel.getValue(),
        modified: modifiedModel.getValue(),
    });
    return {pipeline, shown};
}

describe('MIR opt pipeline on a compiler without one', () => {
    it('says so instead of keeping the passes of the previous compiler', () => {
        const {pipeline, shown} = openMirPipeline();
        pipeline.onCompileResult(1, NIGHTLY, mirResult);
        expect(shown()).toEqual({passes: 1, original: 'add before', modified: 'add after'});

        pipeline.onCompiler(1, STABLE, '', 1, 0);
        expect(shown()).toEqual(NOT_SUPPORTED);
    });

    it('ignores the passes of a compilation that finishes after the compiler has changed', () => {
        const {pipeline, shown} = openMirPipeline();
        pipeline.onCompiler(1, STABLE, '', 1, 0);
        pipeline.onCompileResult(1, STABLE, mirResult);
        expect(shown()).toEqual(NOT_SUPPORTED);
    });

    it('shows the selected function again when going back', () => {
        const {pipeline, shown} = openMirPipeline();
        pipeline.onCompileResult(1, NIGHTLY, mirResult);
        pipeline.groupSelector.setValue('group:square');

        pipeline.onCompiler(1, STABLE, '', 1, 0);
        pipeline.onCompileResult(1, STABLE, {} as CompilationResult);
        expect(shown()).toEqual(NOT_SUPPORTED);

        pipeline.onCompiler(1, NIGHTLY, '', 1, 0);
        pipeline.onCompileResult(1, NIGHTLY, mirResult);
        expect(shown()).toEqual({passes: 1, original: 'square before', modified: 'square after'});
    });
});

describe('opt pipeline function picker', () => {
    it('shows functions named like object members, and moves on when they are renamed', () => {
        const {pipeline, shown} = openMirPipeline();
        for (const name of ['constructor', 'foo', 'hasOwnProperty', '__proto__', 'bar']) {
            // JSON.parse, unlike an object literal, makes `__proto__` an ordinary key as it does for a real response
            pipeline.updateResults(JSON.parse(`{"${name}": ${JSON.stringify(makePasses(name))}}`));
            expect(pipeline.groupSelector.items).toEqual([`group:${name}`]);
            expect(shown()).toEqual({passes: 1, original: `${name} before`, modified: `${name} after`});
        }
    });
});
