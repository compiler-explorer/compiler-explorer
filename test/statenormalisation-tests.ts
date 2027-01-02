// Copyright (c) 2018, Compiler Explorer Authors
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

import fs from 'node:fs';

import {describe, expect, it} from 'vitest';

import {
    ClientState,
    ClientStateCompilerOptions,
    ClientStateSession,
    ClientStateTool,
    ClientStateTree,
    MultifileFile,
} from '../lib/clientstate.js';
import {
    ClientStateGoldenifier,
    ClientStateNormalizer,
    GoldenLayoutRootStruct,
    goldenLayoutFromClientState,
} from '../lib/clientstate-normalizer.js';
import {CompilerOverrideType, ConfiguredOverrides} from '../types/compilation/compiler-overrides.interfaces.js';

describe('Normalizing clientstate', () => {
    it('Should translate 2 compilers GL layout to clientstate', () => {
        const normalizer = new ClientStateNormalizer();

        const data = JSON.parse(fs.readFileSync('test/state/twocompilers.json', {encoding: 'utf8'}));
        normalizer.fromGoldenLayout(data);

        const resultdata = JSON.parse(fs.readFileSync('test/state/twocompilers.normalized.json', {encoding: 'utf8'}));

        // note: this trick is to get rid of undefined parameters
        const normalized = JSON.parse(JSON.stringify(normalizer.normalized));

        expect(normalized).toEqual(resultdata);
    });

    it('Should recognize everything and kitchensink as well', () => {
        const normalizer = new ClientStateNormalizer();

        const data = JSON.parse(fs.readFileSync('test/state/andthekitchensink.json', {encoding: 'utf8'}));

        normalizer.fromGoldenLayout(data);

        const resultdata = JSON.parse(
            fs.readFileSync('test/state/andthekitchensink.normalized.json', {encoding: 'utf8'}),
        );

        const normalized = JSON.parse(JSON.stringify(normalizer.normalized));

        expect(normalized).toEqual(resultdata);
    });

    it('Should support conformanceview', () => {
        const normalizer = new ClientStateNormalizer();

        const data = JSON.parse(fs.readFileSync('test/state/conformanceview.json', {encoding: 'utf8'}));

        normalizer.fromGoldenLayout(data);

        const resultdata = JSON.parse(
            fs.readFileSync('test/state/conformanceview.normalized.json', {encoding: 'utf8'}),
        );

        const normalized = JSON.parse(JSON.stringify(normalizer.normalized));

        expect(normalized).toEqual(resultdata);
    });

    it('Should support executors', () => {
        const normalizer = new ClientStateNormalizer();

        const data = JSON.parse(fs.readFileSync('test/state/executor.json', {encoding: 'utf8'}));

        normalizer.fromGoldenLayout(data);

        const resultdata = JSON.parse(fs.readFileSync('test/state/executor.normalized.json', {encoding: 'utf8'}));

        const normalized = JSON.parse(JSON.stringify(normalizer.normalized));

        expect(normalized).toEqual(resultdata);
    });

    it('Should support newer features', () => {
        const normalizer = new ClientStateNormalizer();

        const data = JSON.parse(fs.readFileSync('test/state/executorwrap.json', {encoding: 'utf8'}));

        normalizer.fromGoldenLayout(data);

        const resultdata = JSON.parse(fs.readFileSync('test/state/executorwrap.normalized.json', {encoding: 'utf8'}));

        const normalized = JSON.parse(JSON.stringify(normalizer.normalized));

        expect(normalized).toEqual(resultdata);
    });

    it('Allow output without editor id', () => {
        const normalizer = new ClientStateNormalizer();
        const data = JSON.parse(fs.readFileSync('test/state/output-editor-id.json', {encoding: 'utf8'}));
        normalizer.fromGoldenLayout(data);

        const resultdata = JSON.parse(
            fs.readFileSync('test/state/output-editor-id.normalized.json', {encoding: 'utf8'}),
        );

        const normalized = JSON.parse(JSON.stringify(normalizer.normalized));

        expect(normalized).toEqual(resultdata);
    });

    it('Should keep default filters for a compiler without filters', () => {
        const normalizer = new ClientStateNormalizer();
        normalizer.fromGoldenLayout({
            content: [
                {
                    type: 'row',
                    content: [
                        {
                            type: 'stack',
                            content: [
                                {
                                    type: 'component',
                                    componentName: 'codeEditor',
                                    componentState: {id: 1, lang: 'c++', source: 'int main() {}'},
                                    isClosable: true,
                                    reorderEnabled: true,
                                },
                            ],
                        },
                        {
                            type: 'stack',
                            content: [
                                {
                                    type: 'component',
                                    componentName: 'compiler',
                                    componentState: {lang: 'c++', source: 1},
                                    isClosable: true,
                                    reorderEnabled: true,
                                },
                            ],
                        },
                    ],
                },
            ],
        });

        const compilers = normalizer.normalized.sessions[0].compilers;
        expect(compilers.length).toEqual(1);
        expect(compilers[0].filters).toEqual(new ClientStateCompilerOptions());
    });

    const component = (componentName: string, componentState: object) => ({
        type: 'component',
        componentName,
        componentState,
    });
    const chainLayout = (...more: object[]) =>
        ({
            content: [
                {
                    type: 'row',
                    content: [
                        component('codeEditor', {id: 1, lang: 'cpp2_cppfront', source: 'main: () = {}'}),
                        component('compiler', {id: 1, compiler: 'cppfront_trunk', source: 1, lang: 'cpp2_cppfront'}),
                        component('derivedEditor', {id: 2, lang: 'c++', upstream: {compiler: 1, output: 'handoff'}}),
                        component('compiler', {id: 2, compiler: 'g142', source: 2, lang: 'c++'}),
                        ...more,
                    ],
                },
            ],
        }) as unknown as GoldenLayoutRootStruct;

    it('Should nest derived editors under their upstream compiler', () => {
        const normalizer = new ClientStateNormalizer();
        normalizer.fromGoldenLayout(chainLayout());

        const sessions = normalizer.normalized.sessions;
        expect(sessions.map(session => session.id)).toEqual([1]);
        const downstream = sessions[0].compilers[0].downstream!;
        expect(downstream.map(session => session.language)).toEqual(['c++']);
        expect(downstream[0].compilers.map(compiler => compiler.id)).toEqual(['g142']);
    });

    it('Should leave out derived editors whose upstream is missing or a cycle, and keep any output they name', () => {
        const normalizer = new ClientStateNormalizer();
        normalizer.fromGoldenLayout(
            chainLayout(
                component('derivedEditor', {id: 3, lang: 'c', upstream: {compiler: 9}}),
                component('derivedEditor', {id: 4, lang: 'c', upstream: {compiler: 5}}),
                component('compiler', {id: 5, compiler: 'cg142', source: 4, lang: 'c'}),
                component('derivedEditor', {id: 6, lang: 'c++', upstream: {compiler: 1, output: 'other'}}),
                component('compiler', {id: 6, compiler: 'g142', source: 6, lang: 'c++'}),
                component('derivedEditor', {id: 7, lang: 'c++'}),
            ),
        );

        expect(normalizer.normalized.sessions.map(session => session.id)).toEqual([1]);
        const downstream = normalizer.normalized.sessions[0].compilers[0].downstream!;
        expect(downstream.map(session => session.upstreamOutput)).toEqual([undefined, 'other']);
    });

    it("Should keep that a derived editor takes the upstream's displayed asm, through a layout and back", () => {
        const normalizer = new ClientStateNormalizer();
        normalizer.fromGoldenLayout(
            chainLayout(
                component('derivedEditor', {id: 3, lang: 'analysis', upstream: {compiler: 1, output: 'displayed'}}),
                component('compiler', {id: 3, compiler: 'llvm-mcatrunk', source: 3, lang: 'analysis'}),
            ),
        );
        const downstream = normalizer.normalized.sessions[0].compilers[0].downstream!;
        expect(downstream.map(session => session.upstreamOutput)).toEqual([undefined, 'displayed']);

        const gl = new ClientStateGoldenifier();
        gl.fromClientState(new ClientState(JSON.parse(JSON.stringify(normalizer.normalized))));
        const components = (item: any): any[] =>
            item.componentState ? [item] : (item.content ?? []).flatMap(components);
        const outputs = components(gl.golden)
            .filter(c => c.componentName === 'derivedEditor')
            .map(c => [c.componentState.lang, c.componentState.upstream.output]);
        expect(outputs).toEqual([
            ['c++', 'handoff'],
            ['analysis', 'displayed'],
        ]);
    });

    it('Should round-trip a chain through a layout', () => {
        const state = new ClientState({
            sessions: [
                {
                    language: 'cpp2_cppfront',
                    source: 'main: () = {}',
                    compilers: [
                        {
                            id: 'cppfront_trunk',
                            downstream: [
                                {language: 'c++', compilers: [{id: 'g142', options: '-O2', specialoutputs: ['opt']}]},
                            ],
                        },
                    ],
                },
            ],
        });
        const gl = new ClientStateGoldenifier();
        gl.fromClientState(state);

        const components = (item: any): any[] =>
            item.componentState ? [item] : (item.content ?? []).flatMap(components);
        const all = components(gl.golden);
        const states = Object.fromEntries(
            all.map(c => [c.componentName + (c.componentState.compiler ?? ''), c.componentState]),
        );
        expect(states.codeEditor.id).not.toEqual(states.derivedEditor.id);
        expect(states.derivedEditor.upstream.compiler).toEqual(states.compilercppfront_trunk.id);
        expect(states.compilerg142.source).toEqual(states.derivedEditor.id);
        expect(states.opt.id).toEqual(states.compilerg142.id);

        const normalizer = new ClientStateNormalizer();
        normalizer.fromGoldenLayout(gl.golden);
        const compiler = normalizer.normalized.sessions[0].compilers[0];
        expect(compiler.id).toEqual('cppfront_trunk');
        expect(compiler.downstream![0].compilers.map(c => [c.id, c.options, c.specialoutputs])).toEqual([
            ['g142', '-O2', ['opt']],
        ]);
        // The state given to the goldenifier is left as it was.
        expect(state.sessions.length).toEqual(1);
        expect(state.sessions[0].id).toBeNull();
    });
});

describe('ClientState parsing', () => {
    it('Should work without executors', () => {
        const state = new ClientState({
            sessions: [
                {id: 1, language: 'c++', source: 'int main() {}', compilers: [{id: 'g91', options: '-O3 -std=c++2a'}]},
            ],
        });

        expect(state.sessions[0].compilers.length).toEqual(1);
        expect(state.sessions[0].executors.length).toEqual(0);
    });

    it('Should work with executor', () => {
        const state = new ClientState({
            sessions: [
                {
                    id: 1,
                    language: 'c++',
                    source: 'int main() {}',
                    compilers: [],
                    executors: [
                        {
                            compiler: {id: 'g91', options: '-O3 -std=c++2a'},
                        },
                    ],
                },
            ],
        });

        expect(state.sessions[0].compilers.length).toEqual(0);
        expect(state.sessions[0].executors.length).toEqual(1);
    });

    it('Should work without a compilers key', () => {
        const state = new ClientState({
            sessions: [{id: 1, language: 'c++', source: 'int main() {}'}],
        });

        expect(state.sessions[0].compilers.length).toEqual(0);
        expect(state.sessions[0].source).toEqual('int main() {}');
    });

    it('Should not contain id-less compilers', () => {
        const jsonStr = fs.readFileSync('test/state/bug-2231.json', {encoding: 'utf8'});
        const state = new ClientState(JSON.parse(jsonStr));
        expect(state.sessions[0].compilers.length).toEqual(1);
    });

    it.each([
        {name: 'one file', fileIds: [1], saved: undefined, expected: 2},
        {name: 'several files', fileIds: [1, 2, 3], saved: undefined, expected: 4},
        {name: 'files out of order', fileIds: [5, 2], saved: undefined, expected: 6},
        {name: 'a saved id already in use', fileIds: [1, 2], saved: 2, expected: 3},
        {name: 'a saved id beyond the last file', fileIds: [1, 2], saved: 7, expected: 7},
    ])('Should give a tree with $name an unused newFileId', ({fileIds, saved, expected}) => {
        const state = new ClientState({
            sessions: [],
            trees: [
                {
                    ...new ClientStateTree(),
                    files: fileIds.map(fileId => ({...new MultifileFile(), fileId})),
                    newFileId: saved,
                },
            ],
        });

        expect(state.trees[0].newFileId).toEqual(expected);
    });
});

describe('Special output panes', () => {
    it('Should open the pane each special output names', () => {
        const gl = new ClientStateGoldenifier();
        for (const viewtype of ['ast', 'opt', 'stackusage', 'cfg']) {
            const pane = gl.createSpecialOutputComponent(viewtype, 3, 7);
            expect(pane.componentName).toEqual(viewtype);
            expect(pane.componentState).toMatchObject({id: 3, editorid: 7});
        }
        expect(gl.createSpecialOutputComponent('cfg', 3, 7).componentState).toMatchObject({narrowtreelayout: true});

        const gccDump = gl.createSpecialOutputComponent('gccdump', 3, 7);
        expect(gccDump.componentName).toEqual('gccdump');
        expect(gccDump.componentState).toEqual({_compilerid: 3, _editorid: 7});
    });

    // For each pane: the keys in links saved now, then those in older links.
    it.each([
        ['output', {id: 1, editorid: 1}, 'compilerOutput'],
        ['output', {compiler: 1, editor: 1}, 'compilerOutput'],
        ['gccdump', {id: 1, editorid: 1}, 'gccdump'],
        ['gccdump', {_compilerid: 1, _editorid: 1}, 'gccdump'],
    ])('Should keep %s panes with %j', (componentName, componentState, specialoutput) => {
        const normalizer = new ClientStateNormalizer();
        normalizer.fromGoldenLayout({
            content: [
                {
                    type: 'row',
                    content: [
                        {type: 'component', componentName: 'codeEditor', componentState: {id: 1, lang: 'c++'}},
                        {
                            type: 'component',
                            componentName: 'compiler',
                            componentState: {id: 1, compiler: 'g142', source: 1, lang: 'c++'},
                        },
                        {type: 'component', componentName, componentState},
                    ],
                },
            ],
        } as unknown as GoldenLayoutRootStruct);

        expect(normalizer.normalized.sessions[0].compilers[0].specialoutputs).toEqual([specialoutput]);
    });
});

describe('Tool panes', () => {
    it('Should keep each tool on its own compiler when a layout is built and read back', () => {
        const readelf = {id: 'readelf', args: '-h', stdin: ''};
        const nm = {id: 'nm', args: '', stdin: ''};
        const sessionWith = (id: number, tool: ClientStateTool) => ({
            id,
            language: 'c++',
            source: '',
            compilers: [{id: 'g141', options: '', tools: [tool]}],
        });
        const state = new ClientState({sessions: [sessionWith(1, readelf), sessionWith(2, nm)]});

        const normalizer = new ClientStateNormalizer();
        normalizer.fromGoldenLayout(goldenLayoutFromClientState(state));

        const toolsOf = (session: ClientStateSession) => session.compilers.map(({id, tools}) => ({id, tools}));
        expect(normalizer.normalized.sessions.map(toolsOf)).toEqual([
            [{id: 'g141', tools: [readelf]}],
            [{id: 'g141', tools: [nm]}],
        ]);
    });
});

describe('Benchmark panes', () => {
    it('survive a round trip through ClientState', () => {
        const layout: GoldenLayoutRootStruct = {
            content: [
                {
                    type: 'row',
                    content: [
                        {
                            type: 'component',
                            isClosable: true,
                            reorderEnabled: true,
                            componentName: 'codeEditor',
                            componentState: {id: 1, source: 'int main() {}', lang: 'c++'},
                        },
                        {
                            type: 'component',
                            isClosable: true,
                            reorderEnabled: true,
                            componentName: 'benchmark',
                            componentState: {
                                source: 1,
                                lang: 'c++',
                                compiler: 'g141',
                                options: '-O2',
                                libs: [{name: 'benchmark', ver: '162'}],
                                normalisation: 'baseline',
                                baseline: 'BM_A',
                                timeMetric: 'real',
                                perfEvent: 'cpu-clock',
                                archived: 'AAAKL644HkKE7g6iVEUfd5QvHvc',
                                archivedCompiler: 'clang1701',
                                archivedOptions: '-std=c++20 -O0',
                                archivedCode: '0123abcd',
                            },
                        },
                    ],
                },
            ],
        };
        const normalizer = new ClientStateNormalizer();
        normalizer.fromGoldenLayout(layout);
        const state = new ClientState(JSON.parse(JSON.stringify(normalizer.normalized)));
        expect(state.sessions[0].executors[0].benchmark).toEqual({
            normalisation: 'baseline',
            baseline: 'BM_A',
            timeMetric: 'real',
            perfEvent: 'cpu-clock',
            archived: 'AAAKL644HkKE7g6iVEUfd5QvHvc',
            archivedCompiler: 'clang1701',
            archivedOptions: '-std=c++20 -O0',
            archivedCode: '0123abcd',
        });

        const gl = new ClientStateGoldenifier();
        gl.fromClientState(state);
        const golden = JSON.stringify(gl.golden);
        expect(golden).toContain('"componentName":"benchmark"');
        expect(golden).toContain('"normalisation":"baseline"');
        expect(golden).toContain('"timeMetric":"real"');
        expect(golden).toContain('"perfEvent":"cpu-clock"');
        expect(golden).toContain('"archivedCode":"0123abcd"');
        expect(golden).not.toContain('"componentName":"executor"');
    });
});

describe('Trees', () => {
    it('Should give compilers beside a tree ids apart from its own', () => {
        const data = JSON.parse(fs.readFileSync('test/state/tree.json', {encoding: 'utf8'}));
        data.sessions = [{id: 9, language: 'c++', source: '', compilers: [{id: 'g142', _internalid: 1}]}];
        const gl = new ClientStateGoldenifier();
        gl.fromClientState(new ClientState(data));

        const components = (item: any): any[] =>
            item.componentState ? [item] : (item.content ?? []).flatMap(components);
        const ids = components(gl.golden)
            .filter(c => c.componentName === 'compiler')
            .map(c => c.componentState.id);
        expect(new Set(ids).size).toEqual(ids.length);
    });

    it('Should give a chain under a tree ids of its own', () => {
        const data = JSON.parse(fs.readFileSync('test/state/tree.json', {encoding: 'utf8'}));
        const chained = (id: string) => ({id, downstream: [{language: 'c', compilers: [{id: 'cg142'}]}]});
        data.trees[0].compilers = [{...data.trees[0].compilers[0], ...chained('g103')}];
        data.trees[0].compilers[0].downstream[0].compilers[0] = chained('cg142');
        data.trees[0].compilers[0].downstream[0].executors = [{compiler: {id: 'cg142'}}];
        const gl = new ClientStateGoldenifier();
        gl.fromClientState(new ClientState(data));

        const components = (item: any): any[] =>
            item.componentState ? [item] : (item.content ?? []).flatMap(components);
        const all = components(gl.golden);
        const ids = (name: string) => all.filter(c => c.componentName === name).map(c => c.componentState.id);
        const compilerIds = ids('compiler');
        expect(compilerIds.length).toEqual(3);
        expect(new Set(compilerIds).size).toEqual(3);
        const editorIds = [...ids('codeEditor'), ...ids('derivedEditor')];
        expect(new Set(editorIds).size).toEqual(editorIds.length);
        const upstreams = all
            .filter(c => c.componentName === 'derivedEditor')
            .map(c => c.componentState.upstream.compiler);
        expect(upstreams).toEqual(compilerIds.slice(0, 2));
        const executor = all.find(c => c.componentName === 'executor');
        expect(executor.componentState.source).toEqual(ids('derivedEditor')[0]);
    });

    it('ClientState to GL', () => {
        const jsonStr = fs.readFileSync('test/state/tree.json', {encoding: 'utf8'});
        const state = new ClientState(JSON.parse(jsonStr));
        expect(state.trees.length).toEqual(1);

        const gl = new ClientStateGoldenifier();
        gl.fromClientState(state);

        const golden = JSON.parse(JSON.stringify(gl.golden));

        const resultdata = JSON.parse(fs.readFileSync('test/state/tree.goldenified.json', {encoding: 'utf8'}));
        expect(golden).toEqual(resultdata);
    });

    it('GL to ClientState', () => {
        const jsonStr = fs.readFileSync('test/state/tree-gl.json', {encoding: 'utf8'});
        const gl = JSON.parse(jsonStr);

        const normalizer = new ClientStateNormalizer();
        normalizer.fromGoldenLayout(gl);

        const normalized = JSON.parse(JSON.stringify(normalizer.normalized));

        const resultdata = JSON.parse(fs.readFileSync('test/state/tree.normalized.json', {encoding: 'utf8'}));

        expect(normalized).toEqual(resultdata);
    });

    it('GL to ClientState with correct output pane', () => {
        const jsonStr = fs.readFileSync('test/state/tree-gl-outputpane.json', {encoding: 'utf8'});
        const gl = JSON.parse(jsonStr);

        const normalizer = new ClientStateNormalizer();
        normalizer.fromGoldenLayout(gl);

        const normalized = JSON.parse(JSON.stringify(normalizer.normalized));

        const resultdata = JSON.parse(
            fs.readFileSync('test/state/tree-gl-outputpane.normalized.json', {encoding: 'utf8'}),
        );

        expect(normalized).toEqual(resultdata);
    });

    // A stack may only hold components; anything else renders as a blank, untitled tab.
    function expectNoNestedStacks(golden: any) {
        const check = (item: any) => {
            if (item.type === 'stack') {
                for (const child of item.content ?? []) {
                    expect(child.type).toEqual('component');
                }
            }
            for (const child of item.content ?? []) check(child);
        };
        check({content: golden.content});
    }

    function componentNamesOf(golden: any): string[] {
        const names: string[] = [];
        const collect = (item: any) => {
            if (item.componentName) names.push(item.componentName);
            for (const child of item.content ?? []) collect(child);
        };
        collect({content: golden.content});
        return names;
    }

    // https://godbolt.org/z/59q8GYa5z: a CMake tree whose only pane is an executor, with no
    // editor-attached compilers or executors either. The right hand pane came out empty.
    function goldenifyExecutorOnlyTree(mutate?: (state: ClientState) => void) {
        const jsonStr = fs.readFileSync('test/state/tree-executor-only.json', {encoding: 'utf8'});
        const state = new ClientState(JSON.parse(jsonStr));
        expect(state.trees.length).toEqual(1);
        mutate?.(state);

        const gl = new ClientStateGoldenifier();
        gl.fromClientState(state);

        const golden = JSON.parse(JSON.stringify(gl.golden));
        expectNoNestedStacks(golden);
        return golden;
    }

    it('ClientState to GL with only a tree executor', () => {
        const golden = goldenifyExecutorOnlyTree(state => {
            expect(state.trees[0].compilers.length).toEqual(0);
            expect(state.trees[0].executors.length).toEqual(1);
        });

        expect(componentNamesOf(golden)).toContain('executor');
    });

    it('ClientState to GL with only a tree compiler', () => {
        const treeJson = fs.readFileSync('test/state/tree.json', {encoding: 'utf8'});
        const treeCompiler = new ClientState(JSON.parse(treeJson)).trees[0].compilers[0];

        const golden = goldenifyExecutorOnlyTree(state => {
            state.trees[0].compilers = [treeCompiler];
            state.trees[0].executors = [];
        });

        const names = componentNamesOf(golden);
        expect(names).toContain('compiler');
        expect(names).not.toContain('executor');
    });

    it('ClientState to GL with neither tree compilers nor executors', () => {
        const golden = goldenifyExecutorOnlyTree(state => {
            state.trees[0].compilers = [];
            state.trees[0].executors = [];
        });

        // Nothing to show on the right, so no empty pane should be reserved for it.
        expect(componentNamesOf(golden)).toEqual(['tree', 'codeEditor', 'codeEditor', 'codeEditor']);
        expect(golden.content[0].content.length).toEqual(2);
    });

    describe('tools of a tree compiler', () => {
        const readelf = {id: 'readelf', args: '-h', stdin: ''};

        function treeStateWithTool() {
            const data = JSON.parse(fs.readFileSync('test/state/tree.json', {encoding: 'utf8'}));
            data.trees[0].id = 2;
            data.trees[0].compilers[0].tools = [readelf];
            return new ClientState(data);
        }

        function componentStatesOf(layout: any, componentName: string): any[] {
            if (layout.componentName === componentName) return [layout.componentState];
            return (layout.content ?? []).flatMap((item: any) => componentStatesOf(item, componentName));
        }

        it('have a pane in the desktop layout', () => {
            const gl = new ClientStateGoldenifier();
            gl.fromClientState(treeStateWithTool());

            const [compiler] = componentStatesOf(gl.golden, 'compiler');
            expect(componentStatesOf(gl.golden, 'tool')).toEqual([
                {tree: 2, id: compiler.id, toolId: 'readelf', args: '-h', stdin: ''},
            ]);
        });

        it('survive a round trip through the desktop layout', () => {
            const gl = new ClientStateGoldenifier();
            gl.fromClientState(treeStateWithTool());
            const normalizer = new ClientStateNormalizer();
            normalizer.fromGoldenLayout(gl.golden);

            expect(normalizer.normalized.trees[0].compilers[0].tools).toEqual([readelf]);
        });

        it('name the tree of their mobile slide', () => {
            const [slide] = new ClientStateGoldenifier().generatePresentationModeMobileViewerSlides(
                treeStateWithTool(),
            );

            const [tree] = componentStatesOf(slide, 'tree');
            const [tool] = componentStatesOf(slide, 'tool');
            expect(tool.tree).toEqual(tree.id);
        });
    });

    it('ClientState to Mobile GL', () => {
        const jsonStr = fs.readFileSync('test/state/tree-mobile.json', {encoding: 'utf8'});
        const state = new ClientState(JSON.parse(jsonStr));
        expect(state.trees.length).toEqual(1);

        const gl = new ClientStateGoldenifier();
        const slides = gl.generatePresentationModeMobileViewerSlides(state);

        const golden = JSON.parse(JSON.stringify(slides));
        //fs.writeFileSync('test/state/tree-mobile.goldenified.json', JSON.stringify(golden));

        const resultdata = JSON.parse(fs.readFileSync('test/state/tree-mobile.goldenified.json', {encoding: 'utf8'}));
        expect(golden).toEqual(resultdata);
    });
});

describe('bug-6380', () => {
    it('Should goldenify properly', () => {
        const jsonStr = fs.readFileSync('test/state/bug-6380.json', {encoding: 'utf8'});
        const state = new ClientState(JSON.parse(jsonStr));

        const gl = new ClientStateGoldenifier();
        gl.fromClientState(state);

        const golden = JSON.parse(JSON.stringify(gl.golden));

        const normalizer = new ClientStateNormalizer();
        normalizer.fromGoldenLayout(golden);
    });
});

describe('overrides-and-runtimeTools', () => {
    it('Should normalize overrides and runtimetools', () => {
        const jsonGlStr = fs.readFileSync('test/state/libsegfault.json', {encoding: 'utf8'});
        const golden = JSON.parse(jsonGlStr);

        const normalizer = new ClientStateNormalizer();
        normalizer.fromGoldenLayout(golden);

        const normalized = JSON.parse(JSON.stringify(normalizer.normalized));

        const resultdata = JSON.parse(fs.readFileSync('test/state/libsegfault.normalized.json', {encoding: 'utf8'}));
        expect(normalized).toEqual(resultdata);
    });
});

describe('executor overrides', () => {
    function findExecutorStates(item: any): any[] {
        if (item.type === 'component' && item.componentName === 'executor') return [item.componentState];
        return (item.content || []).flatMap(findExecutorStates);
    }

    function goldenify(state: ClientState) {
        const gl = new ClientStateGoldenifier();
        gl.fromClientState(state);
        return JSON.parse(JSON.stringify(gl.golden));
    }

    it('Should keep overrides set on a ClientState executor', () => {
        const overrides: ConfiguredOverrides = [{name: CompilerOverrideType.arch, value: 'aarch64'}];
        const state = new ClientState({
            sessions: [
                {
                    id: 1,
                    language: 'c++',
                    source: 'int main() {}',
                    compilers: [],
                    executors: [{compiler: {id: 'g91', options: ''}, overrides}],
                },
            ],
        });

        expect(state.sessions[0].executors[0].overrides).toEqual(overrides);
        expect(findExecutorStates(goldenify(state)).map(executor => executor.overrides)).toEqual([overrides]);
    });

    it('Should keep executor overrides through a layout to ClientState to layout round trip', () => {
        const golden = JSON.parse(fs.readFileSync('test/state/libsegfault.json', {encoding: 'utf8'}));
        const originalOverrides = findExecutorStates(golden).map(executor => executor.overrides);
        expect(originalOverrides).toEqual([[{name: 'stdver', value: 'c++2b'}]]);

        const normalizer = new ClientStateNormalizer();
        normalizer.fromGoldenLayout(golden);
        const state = new ClientState(JSON.parse(JSON.stringify(normalizer.normalized)));

        expect(findExecutorStates(goldenify(state)).map(executor => executor.overrides)).toEqual(originalOverrides);
    });
});
