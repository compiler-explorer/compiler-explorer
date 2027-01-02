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
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

import {describe, expect, it, vi} from 'vitest';

import {applyFilter} from '../../../shared/benchmark-call-stacks.js';
import {Benchmark} from '../../panes/benchmark.js';

const benchmarkResult = (name: string) => ({
    code: 0,
    didExecute: true,
    artifacts: [
        {
            type: 'googlebenchmarkjson',
            content: btoa(
                JSON.stringify({context: {}, benchmarks: [{name, cpu_time: 1, real_time: 1, time_unit: 'ns'}]}),
            ),
        },
    ],
});

describe('What a benchmark pane calls the panes it compares', () => {
    const paneBesideAnother = () => {
        const pane = Object.create(Benchmark.prototype) as any;
        Object.assign(pane, {
            id: 1,
            closed: false,
            compiler: {name: 'gcc'},
            options: '-O2',
            otherPanes: new Map(),
            eventHub: {emit: vi.fn()},
            redraw: vi.fn(),
            updateState: vi.fn(),
        });
        const picks = (options: string) => pane.onOtherPane(2, {name: 'clang'}, options, 1, -1);
        const ran = (options: string) =>
            pane.onOtherResult(2, {name: 'clang'}, benchmarkResult(options), {}, {compiler: 'clang', options});
        return {pane, picks, ran};
    };

    it('goes by what the results are of, not by what has been picked since', () => {
        const {pane, picks, ran} = paneBesideAnother();
        picks('-O0');
        ran('-O0');
        expect(pane.paneLabel(2)).toBe('clang -O0');
        picks('-O3');
        expect(pane.paneLabel(2)).toBe('clang -O0');
        ran('-O3');
        expect(pane.paneLabel(2)).toBe('clang -O3');
    });

    it('does the same for its own results', () => {
        const {pane} = paneBesideAnother();
        expect(pane.paneLabel(1)).toBe('gcc -O2');
        pane.ranWith = {compiler: 'gcc', options: '-O1'};
        expect(pane.paneLabel(1)).toBe('gcc -O1');
    });

    it('forgets a pane that closed, also when its run finishes after that', () => {
        const {pane, picks, ran} = paneBesideAnother();
        picks('-O0');
        pane.onOtherClose(2);
        ran('-O0');
        expect(pane.otherPanes.size).toBe(0);
    });

    it('shows the new compiler of the pane it is compared with, also before that has run', () => {
        const {pane, picks} = paneBesideAnother();
        picks('-O0');
        picks('-O2');
        expect(pane.redraw).not.toHaveBeenCalled();
        pane.comparePane = 2;
        picks('-O3');
        expect(pane.redraw).toHaveBeenCalled();
    });

    it('asks who the others are when any pane is renamed, as nothing says which one', () => {
        const {pane} = paneBesideAnother();
        const heard: Record<string, () => void> = {};
        pane.eventHub.on = (event: string, callback: () => void) => {
            heard[event] = callback;
        };
        vi.spyOn(Object.getPrototypeOf(Benchmark.prototype), 'initialize').mockImplementation(() => {});
        pane.initialize({});
        pane.eventHub.emit.mockClear();
        heard.renamePane();
        expect(pane.eventHub.emit).toHaveBeenCalledWith('findExecutors');
        // It may be this one, whose name is in the headings.
        expect(pane.redraw).toHaveBeenCalled();
        vi.restoreAllMocks();
    });

    it('filters both runs by the same names, whichever of them has a second function of one', () => {
        const long = 'long work<long>(long)';
        const runOf = (names: string[]) => ({
            samples: 100,
            functions: [],
            stackFunctions: names.map(name => ({name, dso: 'a.out', own: true})),
            stacks: [[-1, 0, 0, 100, 100]],
        });
        const keptOf = (mine: string[], theirs: string[]) => {
            const {pane} = paneBesideAnother();
            const functions = runOf(theirs) as any;
            Object.assign(pane, {perfFilter: {focus: 'long', ignore: ''}, liveFunctions: runOf(mine)});
            pane.comparison = () => ({functions});
            return [pane.liveFunctions, functions].map(run => applyFilter(run, pane.stackFilter()).kept);
        };
        expect(keptOf([long, 'int work<int>(int)'], [long])).toEqual([100, 100]);
        expect(keptOf([long], [long, 'int work<int>(int)'])).toEqual([100, 100]);
        expect(keptOf([long], [long])).toEqual([0, 0]);
    });
});

describe('What the source costs', () => {
    it('is sent once to an editor, and again to one that replaces it', () => {
        const pane = Object.create(Benchmark.prototype) as any;
        const emit = vi.fn();
        const noop = () => {};
        Object.assign(pane, {id: 1, sourceEditorId: 1, sentCosts: '[]', eventHub: {emit}});
        Object.assign(pane, {updateTitle: noop, updateState: noop, sendExecutor: noop});
        const lines = [{line: 3}];
        const sentTo = () => emit.mock.calls.filter(([event]) => event === 'sourceCosts').map(([, editor]) => editor);
        pane.sendSourceCosts(lines);
        pane.sendSourceCosts(lines);
        expect(sentTo()).toEqual([1]);
        pane.onEditorReplace(1, 2);
        pane.sendSourceCosts(lines);
        expect(sentTo()).toEqual([1, 2]);
    });
});

describe('The time of a benchmark', () => {
    it('is not known for a name that two of them have', () => {
        const pane = Object.create(Benchmark.prototype) as any;
        const row = (name: string, cpuTime: number) => ({name, cpuTime});
        pane.parsed = {rows: [row('BM_A', 1), row('dup', 2), row('dup', 30)]};
        expect(pane.cpuNsOf('BM_A')).toBe(1);
        expect(pane.cpuNsOf('dup')).toBeUndefined();
        expect(pane.cpuNsOf('BM_B')).toBeUndefined();
        // The parser makes them one row.
        pane.parsed = {rows: [{...row('dup', 30), sharedName: true}]};
        expect(pane.cpuNsOf('dup')).toBeUndefined();
        Object.assign(pane, {liveFunctions: {}, perfScope: 'dup', showingArchive: () => false});
        expect(pane.sharedNameNote()).toContain('Several benchmarks are called dup');
    });
});

describe('What a profile opens on', () => {
    const paneOf = (names: string[], times: Record<string, number>) => {
        const pane = Object.create(Benchmark.prototype) as any;
        pane.parsed = {rows: Object.entries(times).map(([name, cpuTime]) => ({name, cpuTime}))};
        pane.liveFunctions = {benchmarks: names.map(name => ({name}))};
        return pane;
    };

    it('is the benchmark that takes the longest, if any could be told apart', () => {
        expect(paneOf(['fast', 'slow'], {fast: 1, slow: 5}).slowestBenchmark()).toBe('slow');
        expect(paneOf(['first', 'second'], {}).slowestBenchmark()).toBe('first');
        expect(paneOf([], {alone: 1}).slowestBenchmark()).toBeUndefined();
    });

    it("has that benchmark's samples at the instructions, where they are known", () => {
        const pane = paneOf(['a', 'b'], {});
        pane.livePerf = [{name: 'f', samples: 10, lines: [{address: 'c4', percent: 100, text: 'nop'}]}];
        pane.liveFunctions.benchmarks[0].instructions = [[0xc4, 3]];
        pane.perfScope = 'a';
        const shown = pane.perfOnShow();
        expect(shown[0].samples).toBe(3);
        // The same list each time, as it is drawn again only when it is another.
        expect(pane.perfOnShow()).toBe(shown);
        pane.perfScope = 'b';
        expect(pane.perfOnShow()).toBe(pane.livePerf);
        pane.perfScope = undefined;
        expect(pane.perfOnShow()).toBe(pane.livePerf);
    });
});

describe('The code of a function', () => {
    it('is the same whatever the shares are, unless an instruction or its address differs', () => {
        const code = (address: string, text: string, percent: number) => ({lines: [{address, text, percent}]});
        const same = (Benchmark as any).sameCode;
        expect(same(code('c4', 'nop', 5), code('c4', 'nop', 90))).toBe(true);
        expect(same(code('c4', 'nop', 5), code('c5', 'nop', 5))).toBe(false);
        expect(same(code('c4', 'nop', 5), code('c4', 'ret', 5))).toBe(false);
        expect(same(code('c4', 'nop', 5), {lines: []})).toBe(false);
        expect(same(undefined, {lines: []})).toBe(false);
    });
});
