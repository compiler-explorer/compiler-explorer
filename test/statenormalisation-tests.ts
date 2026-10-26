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

import {ClientState, ClientStateCompiler} from '../lib/clientstate.js';
import {
    ClientStateGoldenifier,
    ClientStateNormalizer,
    configToClientState,
    goldenLayoutFromClientState,
} from '../lib/clientstate-normalizer.js';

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

    it('Should keep a chained compiler and its Opt view in the session', () => {
        const normalizer = new ClientStateNormalizer();
        const data = JSON.parse(fs.readFileSync('test/state/chained-compiler-opt.json', {encoding: 'utf8'}));
        normalizer.fromGoldenLayout(data);

        const resultdata = JSON.parse(
            fs.readFileSync('test/state/chained-compiler-opt.normalized.json', {encoding: 'utf8'}),
        );

        const normalized = JSON.parse(JSON.stringify(normalizer.normalized));

        expect(normalized).toEqual(resultdata);
    });

    it('Should keep each pane of a three-pane chain in the session with its own language', () => {
        const normalizer = new ClientStateNormalizer();
        const data = JSON.parse(fs.readFileSync('test/state/chained-compiler-three-pane.json', {encoding: 'utf8'}));
        normalizer.fromGoldenLayout(data);

        const resultdata = JSON.parse(
            fs.readFileSync('test/state/chained-compiler-three-pane.normalized.json', {encoding: 'utf8'}),
        );

        const normalized = JSON.parse(JSON.stringify(normalizer.normalized));

        expect(normalized).toEqual(resultdata);
    });

    it("Should put an executor whose source is a compiler's output in that compiler's session", () => {
        const normalizer = new ClientStateNormalizer();
        const data = JSON.parse(fs.readFileSync('test/state/chained-executor.json', {encoding: 'utf8'}));
        normalizer.fromGoldenLayout(data);

        const normalized = JSON.parse(JSON.stringify(normalizer.normalized));

        expect(normalized.sessions).toHaveLength(1);
        const session = normalized.sessions[0];
        expect(session.id).toEqual(1);
        expect(session.executors).toHaveLength(1);
        expect(session.executors[0].compiler.id).toEqual('irclang');
        expect(session.executors[0].compiler.inputCompiler).toEqual(1);
        expect(session.executors[0].compiler.inputLang).toEqual('llvm');
    });

    // The chain's root is editor #7, not #1, to catch a normalizer that assumes the first editor.
    it('Should put a chained compiler in the session of the editor at its chain root', () => {
        const normalizer = new ClientStateNormalizer();
        const data = JSON.parse(fs.readFileSync('test/state/chained-compiler-root-session.json', {encoding: 'utf8'}));
        normalizer.fromGoldenLayout(data);

        const resultdata = JSON.parse(
            fs.readFileSync('test/state/chained-compiler-root-session.normalized.json', {encoding: 'utf8'}),
        );

        const normalized = JSON.parse(JSON.stringify(normalizer.normalized));

        expect(normalized).toEqual(resultdata);
        expect(normalized.sessions).toHaveLength(1);
        expect(normalized.sessions[0].id).toEqual(7);
    });
});

// Hand-written or truncated layouts can hold broken chains.
// The normalizer skips any pane in a broken chain, without throwing.
// Each layout also holds a sound pane, to show the normalizer skipped only the broken ones.
describe('Malformed chains', () => {
    const SOUND_COMPILER_ID = 1;

    const editorPane = (id: number) => ({
        type: 'component',
        componentName: 'codeEditor',
        componentState: {id, lang: 'c++', source: 'int main() {}'},
    });
    const compilerPane = (id: number, extra: Record<string, unknown>) => ({
        type: 'component',
        componentName: 'compiler',
        componentState: {id, compiler: 'g142', options: '', libs: [], filters: {}, ...extra},
    });
    /** An editor and an editor-backed compiler, which every test expects the normalizer to keep. */
    const soundPanes = () => [editorPane(1), compilerPane(SOUND_COMPILER_ID, {source: 1, lang: 'c++'})];
    const layout = (content: unknown[]) => ({content: [{type: 'row', content}]}) as any;

    function normalise(content: unknown[]) {
        const normalizer = new ClientStateNormalizer();
        normalizer.fromGoldenLayout(layout(content));
        return JSON.parse(JSON.stringify(normalizer.normalized));
    }

    const compilerIdsIn = (normalized: any) =>
        normalized.sessions.flatMap((s: any) => s.compilers.map((c: any) => c._internalid));

    it('Should skip a chained compiler whose upstream is not in the layout', () => {
        const normalized = normalise([...soundPanes(), compilerPane(2, {inputCompiler: 99, lang: 'assembly'})]);

        expect(compilerIdsIn(normalized)).toEqual([SOUND_COMPILER_ID]);
        expect(normalized.trees).toHaveLength(0);
    });

    it('Should skip compilers chained to each other in a cycle', () => {
        const normalized = normalise([
            ...soundPanes(),
            compilerPane(2, {inputCompiler: 3, lang: 'assembly'}),
            compilerPane(3, {inputCompiler: 2, lang: 'assembly'}),
        ]);

        expect(compilerIdsIn(normalized)).toEqual([SOUND_COMPILER_ID]);
    });

    it('Should skip a special-output view attached to a compiler with a broken chain', () => {
        const normalized = normalise([
            ...soundPanes(),
            compilerPane(2, {inputCompiler: 99, lang: 'assembly'}),
            {type: 'component', componentName: 'opt', componentState: {id: 2, editorid: 0}},
        ]);

        expect(compilerIdsIn(normalized)).toEqual([SOUND_COMPILER_ID]);
        // The view belonged to the skipped pane, so it shouldn't move to the sound one.
        expect(normalized.sessions[0].compilers[0].specialoutputs).toEqual([]);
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

    it('Should not contain id-less compilers', () => {
        const jsonStr = fs.readFileSync('test/state/bug-2231.json', {encoding: 'utf8'});
        const state = new ClientState(JSON.parse(jsonStr));
        expect(state.sessions[0].compilers.length).toEqual(1);
    });
});

describe('Trees', () => {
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

describe('chained compiler', () => {
    it('Should round-trip inputCompiler and inputLang through the layout conversion', () => {
        const jsonStr = fs.readFileSync('test/state/chained-compiler-opt.normalized.json', {encoding: 'utf8'});
        const state = new ClientState(JSON.parse(jsonStr));

        const gl = new ClientStateGoldenifier();
        gl.fromClientState(state);

        const golden = JSON.parse(JSON.stringify(gl.golden));

        const normalizer = new ClientStateNormalizer();
        normalizer.fromGoldenLayout(golden);

        const normalized = JSON.parse(JSON.stringify(normalizer.normalized));
        const resultdata = JSON.parse(jsonStr);

        expect(normalized).toEqual(resultdata);
    });

    function componentsOf(golden: any, componentName: string): any[] {
        const found: any[] = [];
        const collect = (item: any) => {
            if (!item) return;
            if (item.componentName === componentName) found.push(item.componentState);
            for (const child of item.content ?? []) collect(child);
        };
        for (const child of golden.content ?? []) collect(child);
        return found;
    }

    const compilerComponentsOf = (golden: any) => componentsOf(golden, 'compiler');

    it('Should lay a chained executor back out reading from its upstream, not from an editor', () => {
        const saved = JSON.parse(fs.readFileSync('test/state/chained-executor.json', {encoding: 'utf8'}));

        const relaidOut = JSON.parse(JSON.stringify(goldenLayoutFromClientState(configToClientState(saved))));

        const executors = componentsOf(relaidOut, 'executor');
        expect(executors).toHaveLength(1);
        const upstream = compilerComponentsOf(relaidOut).find(c => c.id === executors[0].inputCompiler);
        expect(upstream?.compiler).toEqual('clangdefault');
        expect(executors[0].source).toBeUndefined();
        expect(executors[0].lang).toEqual('llvm');
    });

    // Checks that every chained compiler and executor reads from the expected upstream compiler.
    function expectChainedPanesReadFrom(golden: any, expectedUpstream: string) {
        const compilers = compilerComponentsOf(golden);
        const chained = [...compilers, ...componentsOf(golden, 'executor')].filter(c => c.inputCompiler !== undefined);
        expect(chained.length).toBeGreaterThan(0);
        for (const pane of chained) {
            const upstream = compilers.find(c => c.id === pane.inputCompiler);
            expect(upstream?.compiler).toEqual(expectedUpstream);
        }
    }

    it('Should keep a chained executor pointing at its upstream when a tree renumbers compilers', () => {
        const saved = JSON.parse(fs.readFileSync('test/state/chained-executor.json', {encoding: 'utf8'}));
        const state = configToClientState(saved);
        // Adding a tree renumbers the session's compilers.
        state.findOrCreateTree(1).compilers.push(new ClientStateCompiler({id: 'gdefault', options: '', libs: []}));

        const relaidOut = JSON.parse(JSON.stringify(goldenLayoutFromClientState(state)));

        expectChainedPanesReadFrom(relaidOut, 'clangdefault');
    });

    // _internalids start at 5, so building the mobile layout, which numbers compilers from 1, renumbers them.
    function chainedSession() {
        return {
            id: 1,
            language: 'c++',
            source: 'int main() {}',
            compilers: [
                {_internalid: 5, id: 'clang_trunk', options: '', libs: []},
                {
                    _internalid: 6,
                    id: 'llc_trunk',
                    options: '',
                    libs: [],
                    inputCompiler: 5,
                    inputLang: 'llvm',
                },
            ],
        };
    }

    // Reset UI layout (`/resetlayout/<id>`) converts a saved layout to ClientState, then builds a fresh layout from it.
    it('Should keep a chain wired to the same compiler through a layout reset', () => {
        const saved = JSON.parse(fs.readFileSync('test/state/chained-compiler-with-tree.json', {encoding: 'utf8'}));

        const before = compilerComponentsOf(saved);
        const chainedBefore = before.find(c => c.inputCompiler !== undefined);
        const upstreamBefore = before.find(c => c.id === chainedBefore.inputCompiler);
        expect(upstreamBefore.compiler).toEqual('clangdefault');
        expect(chainedBefore.lang).toEqual('llvm');

        const relaidOut = JSON.parse(JSON.stringify(goldenLayoutFromClientState(configToClientState(saved))));

        expectChainedPanesReadFrom(relaidOut, 'clangdefault');
        const after = compilerComponentsOf(relaidOut);
        const chainedAfter = after.find(c => c.inputCompiler !== undefined);
        const upstreamAfter = after.find(c => c.id === chainedAfter.inputCompiler);
        expect(upstreamAfter.compiler).toEqual(upstreamBefore.compiler);
        expect(upstreamAfter.tree).toBeUndefined();
        // The chain language is saved in the downstream's lang.
        expect(chainedAfter.lang).toEqual(chainedBefore.lang);
    });

    function expectChainFedByTree(golden: any) {
        expectChainedPanesReadFrom(golden, 'clangdefault');
        const compilers = compilerComponentsOf(golden);
        const chained = [...compilers, ...componentsOf(golden, 'executor')].filter(c => c.inputCompiler !== undefined);
        expect(chained).toHaveLength(2);
        for (const pane of chained) {
            expect(pane.tree).toBeUndefined();
            expect(pane.lang).toEqual('llvm');
            expect(compilers.find(c => c.id === pane.inputCompiler)?.tree).toEqual(1);
        }
    }

    it("Should maintain a chain fed by a tree's compiler through a layout reset", () => {
        const saved = JSON.parse(fs.readFileSync('test/state/chained-compiler-tree-root.json', {encoding: 'utf8'}));

        expectChainFedByTree(JSON.parse(JSON.stringify(goldenLayoutFromClientState(configToClientState(saved)))));
    });

    it("Should maintain a chain fed by a tree's compiler in the mobile layout", () => {
        const saved = JSON.parse(fs.readFileSync('test/state/chained-compiler-tree-root.json', {encoding: 'utf8'}));

        const slides = new ClientStateGoldenifier().generatePresentationModeMobileViewerSlides(
            configToClientState(saved),
        );

        expect(slides).toHaveLength(1);
        expectChainFedByTree(JSON.parse(JSON.stringify(slides[0])));
    });

    it('Should keep inputCompiler pointing at its upstream in presentation mode', () => {
        const gl = new ClientStateGoldenifier();
        const slides = gl.generatePresentationModeMobileViewerSlides(
            new ClientState({sessions: [chainedSession()], trees: []}),
        );

        expect(slides.length).toBeGreaterThan(0);
        for (const slide of slides) expectChainedPanesReadFrom(JSON.parse(JSON.stringify(slide)), 'clang_trunk');
    });

    // inputLang is ignored unless inputCompiler is set.
    it('Should apply inputLang only to chained panes', () => {
        const unchained = {id: 'g142', options: '', libs: [], inputLang: 'c'};
        const state = new ClientState({
            sessions: [
                {
                    id: 1,
                    language: 'c++',
                    source: 'int main() {}',
                    compilers: [{_internalid: 1, ...unchained}],
                    executors: [{arguments: '', compiler: unchained}],
                },
            ],
            trees: [],
        });

        const golden = JSON.parse(JSON.stringify(goldenLayoutFromClientState(state)));

        const panes = [...compilerComponentsOf(golden), ...componentsOf(golden, 'executor')];
        expect(panes).toHaveLength(2);
        for (const pane of panes) expect(pane.lang).toEqual('c++');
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
