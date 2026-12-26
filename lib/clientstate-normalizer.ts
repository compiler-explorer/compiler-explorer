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

import zlib from 'node:zlib';

import type {ConfiguredOverrides} from '../types/compilation/compiler-overrides.interfaces.js';
import type {ConfiguredRuntimeTools} from '../types/execution/execution.interfaces.js';
import type {StateLib} from '../types/libraries/libraries.interfaces.js';
import {assert} from './assert.js';
import {
    benchmarkSettingsFrom,
    ClientState,
    ClientStateBenchmarkSettings,
    ClientStateCompiler,
    ClientStateCompilerJson,
    ClientStateConformanceView,
    ClientStateExecutor,
    ClientStateFilters,
    ClientStateJson,
    ClientStateSession,
    ClientStateTree,
    ClientStateTreeJson,
} from './clientstate.js';
import {logger} from './logger.js';

type BasicGoldenLayoutStruct = {
    type: string;
    width?: number;
    height?: number;
    isClosable?: boolean;
    reorderEnabled?: boolean;
    activeItemIndex?: number;
    content: GoldenLayoutItem[];
};

/** The editor or tree a compiler or executor pane takes its source from, and its language. */
type PaneOwner = {source?: number | null; tree?: number; lang: string};

type SpecialOutputPaneState = {id: number; editorid?: number | null};

/** The state of each pane the normalizer reads or the goldenifier writes, as CE saves it. */
type PaneStates = {
    codeEditor: {id: number | null; lang: string; source?: string; filename?: string};
    derivedEditor: {id: number | null; lang: string; upstream?: {compiler?: number; output?: string}};
    tree: ClientStateTreeJson;
    compiler: PaneOwner & {
        id?: number;
        compiler?: string;
        options?: string;
        filters?: ClientStateFilters;
        libs?: StateLib[];
        overrides?: ConfiguredOverrides;
    };
    executor: ExecutorPaneState;
    benchmark: ExecutorPaneState;
    ast: SpecialOutputPaneState;
    opt: SpecialOutputPaneState;
    stackusage: SpecialOutputPaneState;
    cfg: SpecialOutputPaneState & {selectedFunction: string | null; narrowtreelayout: boolean};
    gccdump: {_compilerid: number; _editorid?: number | null};
    output: {compiler: number; editor?: number | null; wrap?: boolean; fontScale?: number};
    conformance: {editorid: number | null; langId: string; compilers: ClientStateCompilerJson[]; libs: StateLib[]};
    tool: {editor?: number | null; tree?: number; id: number; toolId: string; args?: string; stdin?: string};
};

type ExecutorPaneState = PaneOwner &
    ClientStateBenchmarkSettings & {
        compiler?: string;
        options?: string;
        execArgs: string;
        execStdin: string;
        libs?: StateLib[];
        compilationPanelShown: boolean;
        compilerOutShown: boolean;
        argsPanelShown: boolean;
        stdinPanelShown: boolean;
        wrap?: boolean;
        overrides?: ConfiguredOverrides;
        runtimeTools?: ConfiguredRuntimeTools;
    };

type PaneName = keyof PaneStates;

type PaneComponent<N extends PaneName> = {
    type: string;
    title?: string;
    componentName: N;
    componentState: PaneStates[N];
    isClosable: boolean;
    reorderEnabled: boolean;
};

type KnownPaneComponent = {[N in PaneName]: PaneComponent<N>}[PaneName];

/** A pane of a layout. Panes not in PaneStates can hold anything. */
type GoldenLayoutComponentStruct =
    | KnownPaneComponent
    | {
          type: string;
          title?: string;
          componentName: string;
          componentState: unknown;
          isClosable: boolean;
          reorderEnabled: boolean;
      };

type GoldenLayoutItem = BasicGoldenLayoutStruct | GoldenLayoutComponentStruct;

export type GoldenLayoutRootStruct = {
    settings?: Record<string, unknown>;
    dimensions?: Record<string, number>;
    labels?: Record<string, string>;
    content?: Array<BasicGoldenLayoutStruct>;
};

function isPane<N extends PaneName>(item: GoldenLayoutItem, name: N): item is PaneComponent<N> {
    return 'componentName' in item && item.componentName === name;
}

export class ClientStateNormalizer {
    normalized = new ClientState();
    // Each derived editor's id, and the id of the compiler whose hand-off it shows, or null if it can't be chained.
    private readonly derivedEditors = new Map<number, number | null>();
    rootContent: GoldenLayoutItem[] | undefined;

    fromGoldenLayoutContent(content: GoldenLayoutItem[]) {
        if (!this.rootContent) this.rootContent = content;

        for (const component of content) {
            this.fromGoldenLayoutComponent(component);
        }
    }

    setFilterSettingsFromComponentState(compiler: ClientStateCompiler, componentState: {filters?: ClientStateFilters}) {
        if (!componentState.filters) return;
        compiler.filters.binary = componentState.filters.binary;
        compiler.filters.binaryObject = componentState.filters.binaryObject;
        compiler.filters.execute = componentState.filters.execute;
        compiler.filters.labels = componentState.filters.labels;
        compiler.filters.libraryCode = componentState.filters.libraryCode;
        compiler.filters.directives = componentState.filters.directives;
        compiler.filters.commentOnly = componentState.filters.commentOnly;
        compiler.filters.trim = componentState.filters.trim;
        compiler.filters.intel = componentState.filters.intel;
        compiler.filters.demangle = componentState.filters.demangle;
        compiler.filters.debugCalls = componentState.filters.debugCalls;
    }

    findCompilerInGoldenLayout(content: GoldenLayoutItem[], id: number): PaneComponent<'compiler'> | null {
        let result: PaneComponent<'compiler'> | null = null;

        for (const component of content) {
            if (isPane(component, 'compiler')) {
                if (component.componentState.id === id) {
                    return component;
                }
            } else if ('content' in component && component.content.length > 0) {
                result = this.findCompilerInGoldenLayout(component.content, id);
                if (result) break;
            }
        }

        return result;
    }

    addSpecialOutputToCompiler(compilerId: number, name: string, editorId: number | null | undefined) {
        const glCompiler = this.findCompilerInGoldenLayout(this.rootContent!, compilerId);
        if (glCompiler) {
            let compiler: ClientStateCompiler;
            if (glCompiler.componentState.source) {
                const session = this.normalized.findOrCreateSession(glCompiler.componentState.source);
                compiler = session.findOrCreateCompiler(compilerId);
            } else {
                assert(glCompiler.componentState.tree);
                const tree = this.normalized.findOrCreateTree(glCompiler.componentState.tree);
                compiler = tree.findOrCreateCompiler(compilerId);
            }

            compiler.specialoutputs.push(name);
        } else if (editorId) {
            const session = this.normalized.findOrCreateSession(editorId);
            const compiler = session.findOrCreateCompiler(compilerId);
            compiler.specialoutputs.push(name);
        }
    }

    addToolToCompiler(compilerId: number, toolId: string, args: string | undefined, stdin: string | undefined) {
        const glCompiler = this.findCompilerInGoldenLayout(this.rootContent!, compilerId);
        if (glCompiler) {
            let compiler: ClientStateCompiler;
            if (glCompiler.componentState.source) {
                const session = this.normalized.findOrCreateSession(glCompiler.componentState.source);
                compiler = session.findOrCreateCompiler(compilerId);
            } else {
                assert(glCompiler.componentState.tree);
                const tree = this.normalized.findOrCreateTree(glCompiler.componentState.tree);
                compiler = tree.findOrCreateCompiler(compilerId);
            }

            compiler.tools.push({
                id: toolId,
                args: args,
                stdin: stdin,
            });
        }
    }

    addExecutorFromComponentState(componentState: ExecutorPaneState, isBenchmark = false) {
        const executor = new ClientStateExecutor();
        executor.compiler.id = componentState.compiler;
        executor.compiler.options = componentState.options;
        executor.compiler.libs = componentState.libs;
        executor.compilerVisible = componentState.compilationPanelShown;
        executor.compilerOutputVisible = componentState.compilerOutShown;
        executor.arguments = componentState.execArgs;
        executor.argumentsVisible = componentState.argsPanelShown;
        executor.stdin = componentState.execStdin;
        executor.stdinVisible = componentState.stdinPanelShown;
        if (componentState.overrides) {
            executor.compiler.overrides = componentState.overrides;
        }
        if (componentState.runtimeTools) {
            executor.runtimeTools = componentState.runtimeTools;
        }
        if (componentState.wrap) executor.wrap = true;
        if (isBenchmark) executor.benchmark = benchmarkSettingsFrom(componentState);

        if (componentState.source) {
            const session = this.normalized.findOrCreateSession(componentState.source);

            session.executors.push(executor);
        } else if (componentState.tree) {
            const tree = this.normalized.findOrCreateTree(componentState.tree);

            tree.executors.push(executor);
        }
    }

    addCompilerFromComponentState(componentState: PaneStates['compiler']) {
        let compiler: ClientStateCompiler;
        if (componentState.id) {
            if (componentState.source) {
                const session = this.normalized.findOrCreateSession(componentState.source);
                compiler = session.findOrCreateCompiler(componentState.id);
            } else if (componentState.tree) {
                const tree = this.normalized.findOrCreateTree(componentState.tree);
                compiler = tree.findOrCreateCompiler(componentState.id);
            } else {
                return;
            }
        } else {
            // Layouts saved by CE's UI always give compiler panes an id, but hand-written ones POSTed straight to
            // /api/shortener may not, and can omit other state too (filters, options, libs).
            compiler = new ClientStateCompiler();
            if (componentState.source) {
                const session = this.normalized.findOrCreateSession(componentState.source);
                session.compilers.push(compiler);

                this.normalized.numberCompilersIfNeeded(session, this.normalized.getNextCompilerId());
            } else if (componentState.tree) {
                const tree = this.normalized.findOrCreateTree(componentState.tree);
                tree.compilers.push(compiler);
            } else {
                return;
            }
        }

        // Ofek: id and compiler get mixed up in Compiler.getCurrentState?
        compiler.id = componentState.compiler;
        compiler.options = componentState.options;
        compiler.libs = componentState.libs;
        if (componentState.overrides) {
            compiler.overrides = componentState.overrides;
        }
        this.setFilterSettingsFromComponentState(compiler, componentState);
    }

    fromGoldenLayoutComponent(item: GoldenLayoutItem) {
        if ('componentName' in item) {
            // Any pane not in PaneStates falls through the switch.
            const component = item as KnownPaneComponent;
            switch (component.componentName) {
                case 'tree': {
                    const tree = this.normalized.findOrCreateTree(component.componentState.id);
                    tree.fromJsonData(component.componentState);
                    break;
                }
                case 'derivedEditor': {
                    const {id, lang, upstream} = component.componentState;
                    if (!isPaneId(id)) break;
                    const session = this.normalized.findOrCreateSession(id);
                    session.language = lang;
                    const output = upstream?.output ?? 'handoff';
                    if (output === 'displayed') session.upstreamOutput = output;
                    this.derivedEditors.set(
                        id,
                        (output === 'handoff' || output === 'displayed') && isPaneId(upstream?.compiler)
                            ? upstream.compiler
                            : null,
                    );
                    break;
                }
                case 'codeEditor': {
                    const session = this.normalized.findOrCreateSession(component.componentState.id);
                    session.language = component.componentState.lang;
                    session.source = component.componentState.source;
                    if (component.componentState.filename) session.filename = component.componentState.filename;
                    break;
                }
                case 'compiler': {
                    this.addCompilerFromComponentState(component.componentState);
                    break;
                }
                case 'executor': {
                    this.addExecutorFromComponentState(component.componentState);
                    break;
                }
                case 'benchmark': {
                    this.addExecutorFromComponentState(component.componentState, true);
                    break;
                }
                case 'ast': {
                    this.addSpecialOutputToCompiler(
                        component.componentState.id,
                        'ast',
                        component.componentState.editorid,
                    );
                    break;
                }
                case 'opt': {
                    this.addSpecialOutputToCompiler(
                        component.componentState.id,
                        'opt',
                        component.componentState.editorid,
                    );
                    break;
                }
                case 'stackusage': {
                    this.addSpecialOutputToCompiler(
                        component.componentState.id,
                        'stackusage',
                        component.componentState.editorid,
                    );
                    break;
                }
                case 'cfg': {
                    this.addSpecialOutputToCompiler(
                        component.componentState.id,
                        'cfg',
                        component.componentState.editorid,
                    );
                    break;
                }
                case 'gccdump': {
                    this.addSpecialOutputToCompiler(
                        component.componentState._compilerid,
                        'gccdump',
                        component.componentState._editorid,
                    );
                    break;
                }
                case 'output': {
                    this.addSpecialOutputToCompiler(
                        component.componentState.compiler,
                        'compilerOutput',
                        component.componentState.editor,
                    );
                    break;
                }
                case 'conformance': {
                    const session = this.normalized.findOrCreateSession(component.componentState.editorid);
                    session.conformanceview = new ClientStateConformanceView(component.componentState);
                    break;
                }
                case 'tool': {
                    this.addToolToCompiler(
                        component.componentState.id,
                        component.componentState.toolId,
                        component.componentState.args,
                        component.componentState.stdin,
                    );
                    break;
                }
            }
        } else if ('content' in item) {
            this.fromGoldenLayoutContent(item.content);
        }

        this.fixFilesInTrees();
    }

    fixFilesInTrees() {
        for (const tree of this.normalized.trees) {
            tree.files = tree.files.filter(file => file.isIncluded);

            for (const file of tree.files) {
                if (file.editorId) {
                    const session = this.normalized.findSessionById(file.editorId);
                    if (session) {
                        file.content = session.source ?? '';
                        if (!file.filename && session.filename) {
                            // it's fine if the session doesn't contain the filename, the filename in the tree is always leading
                            file.filename = session.filename;
                        }
                    }
                }
            }
        }
    }

    fromGoldenLayout(globj: GoldenLayoutRootStruct) {
        this.rootContent = globj.content;

        if (globj.content) {
            this.fromGoldenLayoutContent(globj.content);
        }
        this.nestDerivedSessions(globj.content ?? []);
    }

    // A derived editor's session goes in its upstream compiler's downstream. One whose chain of upstreams doesn't lead to
    // an ordinary editor or a tree is left out: as an ordinary session, it would compile the wrong code.
    private nestDerivedSessions(content: BasicGoldenLayoutStruct[]) {
        const panes = new Map<number | undefined, PaneComponent<'compiler'>>();
        const collect = (items: GoldenLayoutItem[]) => {
            for (const item of items) {
                if ('componentName' in item) {
                    if (!isPane(item, 'compiler')) continue;
                    const id = item.componentState?.id;
                    if (!panes.has(id)) panes.set(id, item);
                } else if ('content' in item && Array.isArray(item.content)) {
                    collect(item.content);
                }
            }
        };
        collect(content);
        const upstreamOf = (sessionId: number) => {
            const compilerId = this.derivedEditors.get(sessionId);
            return compilerId == null ? undefined : panes.get(compilerId);
        };

        // Whether each derived editor's chain leads to an ordinary editor or a tree, found once per editor.
        const rooted = new Map<number, boolean>();
        const isRooted = (start: number) => {
            const path = new Set<number>();
            let id = start;
            let result = false;
            for (;;) {
                const known = rooted.get(id);
                if (known !== undefined) {
                    result = known;
                    break;
                }
                if (path.has(id)) break;
                path.add(id);
                const upstream = upstreamOf(id);
                if (!upstream) break;
                const {source, tree} = upstream.componentState;
                if (!source || !this.derivedEditors.has(source)) {
                    result = !!(source || tree);
                    break;
                }
                id = source;
            }
            for (const seen of path) rooted.set(seen, result);
            return result;
        };

        for (const [sessionId, compilerId] of this.derivedEditors) {
            const upstream = upstreamOf(sessionId);
            if (compilerId === null || !upstream || !isRooted(sessionId)) continue;
            const {source: editorId, tree: treeId} = upstream.componentState;
            const owner = editorId
                ? this.normalized.findOrCreateSession(editorId)
                : this.normalized.findOrCreateTree(treeId!);
            const compiler = owner.findOrCreateCompiler(compilerId);
            const session = this.normalized.findSessionById(sessionId);
            if (session) (compiler.downstream ??= []).push(session);
        }
        this.normalized.sessions = this.normalized.sessions.filter(
            session => session.id === null || !this.derivedEditors.has(session.id),
        );
    }
}

function paneComponent<N extends PaneName>(componentName: N, componentState: PaneStates[N]): PaneComponent<N> {
    return {type: 'component', componentName, componentState, isClosable: true, reorderEnabled: true};
}

class GoldenLayoutComponents {
    createSourceComponent(session: ClientStateSession, customSessionId?: number): GoldenLayoutComponentStruct {
        const id = customSessionId || session.id;
        if (session.upstream) {
            return paneComponent('derivedEditor', {
                id,
                lang: session.language,
                upstream: {compiler: session.upstream._internalid, output: session.upstreamOutput ?? 'handoff'},
            });
        }
        const editor = paneComponent('codeEditor', {id, source: session.source, lang: session.language});
        if (session.filename) {
            editor.title = session.filename;
            editor.componentState.filename = session.filename;
        }
        return editor;
    }

    createTreeComponent(tree: ClientStateTree, customTreeId?: number): GoldenLayoutComponentStruct {
        return paneComponent('tree', {
            id: customTreeId || tree.id,
            cmakeArgs: tree.cmakeArgs,
            customOutputFilename: tree.customOutputFilename,
            isCMakeProject: tree.isCMakeProject,
            buildSystem: tree.buildSystem,
            compilerLanguageId: tree.compilerLanguageId,
            files: tree.files,
            newFileId: tree.newFileId,
        });
    }

    createToolComponent(
        editorId: number | null,
        compilerIndex: number,
        toolId: string,
        args: string | undefined,
        stdin: string | undefined,
    ): GoldenLayoutComponentStruct {
        return paneComponent('tool', {editor: editorId, id: compilerIndex, toolId, args, stdin});
    }

    createToolComponentForTreeCompiler(
        tree: ClientStateTree,
        compilerIndex: number,
        toolId: string,
        args: string | undefined,
        stdin: string | undefined,
        customTreeId?: number,
    ): GoldenLayoutComponentStruct {
        return paneComponent('tool', {tree: customTreeId || tree.id, id: compilerIndex, toolId, args, stdin});
    }

    createConformanceViewComponent(
        session: ClientStateSession,
        conformanceview: ClientStateConformanceView,
    ): PaneComponent<'conformance'> {
        return paneComponent('conformance', {
            editorid: session.id,
            langId: session.language,
            compilers: [],
            libs: conformanceview.libs,
        });
    }

    createSourceCompilerComponent(
        session: ClientStateSession,
        compiler: ClientStateCompiler,
        customSessionId?: number,
        idxCompiler?: number,
    ) {
        return this.createCompilerComponent(compiler, idxCompiler, {
            source: customSessionId || session.id,
            lang: session.language,
        });
    }

    createCompilerComponentForTree(
        tree: ClientStateTree,
        compiler: ClientStateCompiler,
        customTreeId: number | null,
        idxCompiler?: number,
    ) {
        return this.createCompilerComponent(compiler, idxCompiler, {
            tree: customTreeId || tree.id,
            lang: tree.compilerLanguageId,
        });
    }

    private createCompilerComponent(compiler: ClientStateCompiler, id: number | undefined, owner: PaneOwner) {
        return paneComponent('compiler', {
            id,
            compiler: compiler.id,
            ...owner,
            options: compiler.options,
            filters: {...compiler.filters},
            libs: compiler.libs,
            overrides: compiler.overrides,
        });
    }

    createExecutorComponent(session: ClientStateSession, executor: ClientStateExecutor, customSessionId?: number) {
        return this.createExecutorComponentFor(executor, {
            source: customSessionId || session.id,
            lang: session.language,
        });
    }

    createExecutorComponentForTree(tree: ClientStateTree, executor: ClientStateExecutor, customTreeId?: number) {
        return this.createExecutorComponentFor(executor, {
            tree: customTreeId || tree.id,
            lang: tree.compilerLanguageId,
        });
    }

    private createExecutorComponentFor(executor: ClientStateExecutor, owner: PaneOwner) {
        return paneComponent(executor.benchmark ? 'benchmark' : 'executor', {
            compiler: executor.compiler.id,
            ...owner,
            options: executor.compiler.options,
            execArgs: executor.arguments,
            execStdin: executor.stdin,
            libs: executor.compiler.libs,
            compilationPanelShown: executor.compilerVisible,
            compilerOutShown: executor.compilerOutputVisible,
            argsPanelShown: executor.argumentsVisible,
            stdinPanelShown: executor.stdinVisible,
            wrap: executor.wrap,
            // Overrides can be stored on the executor itself or on its compiler (which is where normalizing a layout
            // puts them), so accept both when building the layout back.
            overrides: executor.overrides.length > 0 ? executor.overrides : executor.compiler.overrides,
            runtimeTools: executor.runtimeTools,
            ...executor.benchmark,
        });
    }

    createSpecialOutputComponent(
        viewtype: string,
        compilerId: number,
        editorId?: number | null,
    ): GoldenLayoutComponentStruct {
        switch (viewtype) {
            case 'ast':
            case 'opt':
            case 'stackusage':
                return paneComponent(viewtype, {id: compilerId, editorid: editorId});
            case 'cfg':
                return paneComponent('cfg', {
                    id: compilerId,
                    editorid: editorId,
                    selectedFunction: null,
                    narrowtreelayout: true,
                });
            case 'gccdump':
                return paneComponent('gccdump', {_compilerid: compilerId, _editorid: editorId});
            case 'compilerOutput':
                return paneComponent('output', {compiler: compilerId, editor: editorId, wrap: false, fontScale: 14});
            default:
                throw new Error(`Unknown viewtype for compiler(${compilerId}) ${viewtype}`);
        }
    }
}

export class ClientStateGoldenifier extends GoldenLayoutComponents {
    golden: GoldenLayoutRootStruct = {};

    newEmptyStack(width: number): BasicGoldenLayoutStruct {
        return {
            type: 'stack',
            width: width,
            content: [],
        };
    }

    newEmptyRow(height: number): BasicGoldenLayoutStruct {
        return {
            type: 'row',
            height: height,
            content: [],
        };
    }

    newEmptyColumn(width?: number): BasicGoldenLayoutStruct {
        return {
            type: 'column',
            width: width,
            content: [],
        };
    }

    newStackWithOneComponent(width: number, component: GoldenLayoutComponentStruct): BasicGoldenLayoutStruct {
        return {
            type: 'stack',
            width: width,
            content: [component],
        };
    }

    newTreeFromTree(tree: ClientStateTree, width: number): BasicGoldenLayoutStruct {
        return this.newStackWithOneComponent(width, this.createTreeComponent(tree));
    }

    newSourceStackFromSession(session: ClientStateSession, width: number): BasicGoldenLayoutStruct {
        return this.newStackWithOneComponent(width, this.createSourceComponent(session));
    }

    newToolStackFromCompiler(
        session: ClientStateSession,
        compilerIndex: number,
        toolId: string,
        args: string | undefined,
        stdin: string | undefined,
        width: number,
    ): BasicGoldenLayoutStruct {
        return this.newStackWithOneComponent(
            width,
            this.createToolComponent(session.id, compilerIndex, toolId, args, stdin),
        );
    }

    newConformanceViewStack(
        session: ClientStateSession,
        width: number,
        conformanceview: ClientStateConformanceView,
    ): BasicGoldenLayoutStruct {
        const component = this.createConformanceViewComponent(session, conformanceview);

        for (const compiler of conformanceview.compilers) {
            const compjson = {
                compilerId: compiler.id,
                options: compiler.options,
            };

            component.componentState.compilers.push(compjson);
        }

        return this.newStackWithOneComponent(width, component);
    }

    newCompilerStackFromSession(
        session: ClientStateSession,
        compiler: ClientStateCompiler,
        width: number,
    ): BasicGoldenLayoutStruct {
        return this.newStackWithOneComponent(
            width,
            this.createSourceCompilerComponent(session, compiler, undefined, compiler._internalid),
        );
    }

    newExecutorStackFromSession(
        session: ClientStateSession,
        executor: ClientStateExecutor,
        width: number,
    ): BasicGoldenLayoutStruct {
        return this.newStackWithOneComponent(width, this.createExecutorComponent(session, executor));
    }

    createSourceContentArray(state: ClientState, leftSession: number, rightSession: number): BasicGoldenLayoutStruct[] {
        if (leftSession === rightSession) {
            return [this.createPresentationModeComponents(state.sessions[leftSession], 1, 100)];
        }
        return [
            this.createPresentationModeComponents(state.sessions[leftSession], 1),
            this.createPresentationModeComponents(state.sessions[rightSession], 2),
        ];
    }

    getPresentationModeEmptyLayout(): GoldenLayoutRootStruct & {content: BasicGoldenLayoutStruct[]} {
        return {
            settings: {
                hasHeaders: true,
                constrainDragToContainer: false,
                reorderEnabled: true,
                selectionEnabled: false,
                popoutWholeStack: false,
                blockedPopoutsThrowError: true,
                closePopoutsOnUnload: true,
                showPopoutIcon: false,
                showMaximiseIcon: true,
                showCloseIcon: false,
                responsiveMode: 'onload',
                tabOverlapAllowance: 0,
                reorderOnTabMenuClick: true,
                tabControlOffset: 10,
            },
            dimensions: {
                borderWidth: 5,
                borderGrabWidth: 15,
                minItemHeight: 10,
                minItemWidth: 10,
                headerHeight: 20,
                dragProxyWidth: 300,
                dragProxyHeight: 200,
            },
            labels: {
                close: 'close',
                maximise: 'maximise',
                minimise: 'minimise',
                popout: 'open in new window',
                popin: 'pop in',
                tabDropdown: 'additional tabs',
            },
            content: [
                {
                    type: 'column',
                    content: [],
                },
            ],
        };
    }

    getPresentationModeLayoutForSource(state: ClientState, sessionIdx: number) {
        const gl = this.getPresentationModeEmptyLayout();
        gl.content[0].content = [
            {
                type: 'column',
                width: 100,
                content: this.createSourceContentArray(state, sessionIdx, sessionIdx),
            },
        ];

        return gl;
    }

    closeAllEditors(tree: ClientStateTree) {
        for (const file of tree.files) {
            file.editorId = -1;
            file.isOpen = false;
        }
    }

    getPresentationModeLayoutForTree(state: ClientState, leftTreeIdx: number) {
        const gl = this.getPresentationModeEmptyLayout();
        const tree = state.trees[leftTreeIdx];
        const customTreeId = 1;

        this.closeAllEditors(tree);

        const stack = this.newEmptyStack(100);
        gl.content[0].content = [
            {
                type: 'column',
                width: 100,
                content: [
                    {
                        type: 'row',
                        height: 50,
                        content: [this.createTreeComponent(tree, customTreeId)],
                    },
                    {
                        type: 'row',
                        height: 50,
                        content: [stack],
                    },
                ],
            },
        ];

        for (let idxCompiler = 0; idxCompiler < tree.compilers.length; idxCompiler++) {
            const compiler = tree.compilers[idxCompiler];
            stack.content.push(
                this.createCompilerComponentForTree(tree, compiler, customTreeId, paneId(compiler, idxCompiler + 1)),
            );

            for (const viewtype of compiler.specialoutputs) {
                stack.content.push(this.createSpecialOutputComponent(viewtype, paneId(compiler, idxCompiler + 1)));
            }

            for (const tool of compiler.tools) {
                stack.content.push(
                    this.createToolComponentForTreeCompiler(
                        tree,
                        paneId(compiler, idxCompiler + 1),
                        tool.id,
                        tool.args,
                        tool.stdin,
                        customTreeId,
                    ),
                );
            }
        }

        for (let idxExecutor = 0; idxExecutor < tree.executors.length; idxExecutor++) {
            stack.content.push(this.createExecutorComponentForTree(tree, tree.executors[idxExecutor], customTreeId));
        }

        return gl;
    }

    createPresentationModeComponents(session: ClientStateSession, customSessionId?: number, customWidth?: number) {
        const editorId = customSessionId || session.id;
        const stack: BasicGoldenLayoutStruct = {
            type: 'stack',
            width: customWidth || 50,
            activeItemIndex: 0,
            content: [this.createSourceComponent(session, customSessionId)],
        };

        for (let idxCompiler = 0; idxCompiler < session.compilers.length; idxCompiler++) {
            const compiler = session.compilers[idxCompiler];
            stack.content.push(this.createSourceCompilerComponent(session, compiler, customSessionId));

            for (const viewtype of compiler.specialoutputs) {
                stack.content.push(this.createSpecialOutputComponent(viewtype, idxCompiler + 1, editorId));
            }

            for (const tool of compiler.tools) {
                stack.content.push(this.createToolComponent(editorId, idxCompiler + 1, tool.id, tool.args, tool.stdin));
            }
        }

        for (let idxExecutor = 0; idxExecutor < session.executors.length; idxExecutor++) {
            stack.content.push(this.createExecutorComponent(session, session.executors[idxExecutor], customSessionId));
        }

        return stack;
    }

    generatePresentationModeMobileViewerSlides(state: ClientState) {
        const slides: GoldenLayoutRootStruct[] = [];

        if (state.trees.length > 0) {
            for (let idxTree = 0; idxTree < state.trees.length; idxTree++) {
                const gl = this.getPresentationModeLayoutForTree(state, idxTree);
                slides.push(gl);
            }

            return slides;
        }

        for (let idxSession = 0; idxSession < state.sessions.length; idxSession++) {
            const gl = this.getPresentationModeLayoutForSource(state, idxSession);
            slides.push(gl);
        }

        return slides;
    }

    treeLayoutFromClientstate(state: ClientState, leaveSomeSpace: boolean): BasicGoldenLayoutStruct | undefined {
        const firstTree = state.trees[0];
        const leftSide = this.newTreeFromTree(firstTree, 25);
        const middle = this.newEmptyStack(40);
        for (const session of state.sessions) {
            middle.content.push(this.createSourceComponent(session));
        }

        let rightSide: BasicGoldenLayoutStruct;
        let contentRow: BasicGoldenLayoutStruct;
        let extraRow: BasicGoldenLayoutStruct | undefined;

        // A stack may only ever hold components; putting a row in one renders as a blank, untitled tab.
        if (leaveSomeSpace) {
            contentRow = this.newEmptyRow(50);
            extraRow = this.newEmptyRow(50);
            rightSide = this.newEmptyColumn();
        } else {
            contentRow = this.newEmptyRow(100);
            rightSide = this.newEmptyColumn(40);
        }
        rightSide.content.push(contentRow);
        if (extraRow) rightSide.content.push(extraRow);

        let idxCompiler = 0;
        for (const compiler of firstTree.compilers) {
            contentRow.content.push(
                this.createCompilerComponentForTree(firstTree, compiler, null, paneId(compiler, idxCompiler + 1)),
            );

            for (const specialOutput of compiler.specialoutputs) {
                contentRow.content.push(
                    this.createSpecialOutputComponent(specialOutput, paneId(compiler, idxCompiler + 1)),
                );
            }

            for (const tool of compiler.tools) {
                contentRow.content.push(
                    this.createToolComponentForTreeCompiler(
                        firstTree,
                        paneId(compiler, idxCompiler + 1),
                        tool.id,
                        tool.args,
                        tool.stdin,
                    ),
                );
            }

            idxCompiler++;
        }

        for (const executor of firstTree.executors) {
            contentRow.content.push(this.createExecutorComponentForTree(firstTree, executor));
        }

        assert(this.golden.content);
        this.golden.content[0].content.push(leftSide, middle);
        // With nothing to put on the right, adding it anyway just reserves a blank slice of the screen.
        if (contentRow.content.length > 0 || extraRow) {
            this.golden.content[0].content.push(rightSide);
        }

        return extraRow;
    }

    hasEditorCompilersOrExecutors(state: ClientState) {
        for (const session of state.sessions) {
            if (session.compilers.length > 0 || session.executors.length > 0) {
                return true;
            }
        }

        return false;
    }

    fromClientState(state: ClientState) {
        this.layoutFromClientState(withDownstreamSessions(state));
    }

    private layoutFromClientState(state: ClientState) {
        this.golden = {
            settings: {
                hasHeaders: true,
                constrainDragToContainer: false,
                reorderEnabled: true,
                selectionEnabled: false,
                popoutWholeStack: false,
                blockedPopoutsThrowError: true,
                closePopoutsOnUnload: true,
                showPopoutIcon: false,
                showMaximiseIcon: true,
                showCloseIcon: true,
                responsiveMode: 'onload',
                tabOverlapAllowance: 0,
                reorderOnTabMenuClick: true,
                tabControlOffset: 10,
            },
            dimensions: {
                borderWidth: 5,
                borderGrabWidth: 15,
                minItemHeight: 10,
                minItemWidth: 10,
                headerHeight: 20,
                dragProxyWidth: 300,
                dragProxyHeight: 200,
            },
            labels: {
                close: 'close',
                maximise: 'maximise',
                minimise: 'minimise',
                popout: 'open in new window',
                popin: 'pop in',
                tabDropdown: 'additional tabs',
            },
            content: [
                {
                    type: 'row',
                    content: [],
                },
            ],
        };

        if (state.trees.length > 0) {
            const hasOtherPanes = this.hasEditorCompilersOrExecutors(state);
            const extraRow = this.treeLayoutFromClientstate(state, hasOtherPanes);

            if (!hasOtherPanes || !extraRow) return;

            const treeCompilerCount = state.trees[0].compilers.length;

            for (let idxSession = 0; idxSession < state.sessions.length; idxSession++) {
                const session = state.sessions[idxSession];

                if (session.compilers.length > 0 || session.executors.length > 0) {
                    const rightCol: BasicGoldenLayoutStruct = {
                        type: 'column',
                        content: [],
                    };
                    const rightStack = this.newEmptyStack(100);

                    for (let idxCompiler = 0; idxCompiler < session.compilers.length; idxCompiler++) {
                        const compiler = session.compilers[idxCompiler];
                        const compilerComponent = this.createSourceCompilerComponent(
                            session,
                            compiler,
                            undefined,
                            paneId(compiler, treeCompilerCount + idxCompiler + 1),
                        );
                        rightStack.content.push(compilerComponent);

                        for (const viewtype of compiler.specialoutputs) {
                            rightStack.content.push(
                                this.createSpecialOutputComponent(
                                    viewtype,
                                    paneId(compiler, treeCompilerCount + idxCompiler + 1),
                                    session.id,
                                ),
                            );
                        }

                        for (const tool of compiler.tools) {
                            rightStack.content.push(
                                this.createToolComponent(
                                    session.id,
                                    paneId(compiler, treeCompilerCount + idxCompiler + 1),
                                    tool.id,
                                    tool.args,
                                    tool.stdin,
                                ),
                            );
                        }
                    }

                    for (let idxExecutor = 0; idxExecutor < session.executors.length; idxExecutor++) {
                        const executor = session.executors[idxExecutor];
                        const executorComponent = this.createExecutorComponent(session, executor);
                        rightStack.content.push(executorComponent);
                    }

                    rightCol.content.push(rightStack);

                    extraRow.content.push({
                        type: 'row',
                        content: [rightCol],
                    });
                }
            }

            return;
        }

        assert(this.golden.content);

        if (state.sessions.length > 1) {
            const sessionWidth = 100 / state.sessions.length;

            for (let idxSession = 0; idxSession < state.sessions.length; idxSession++) {
                const session = state.sessions[idxSession];

                const topRow: BasicGoldenLayoutStruct = {
                    type: 'row',
                    content: [],
                };
                const bottomRow: BasicGoldenLayoutStruct = {
                    type: 'row',
                    content: [],
                };

                const stack = this.newSourceStackFromSession(session, 100);
                topRow.content.push(stack);

                const compilerWidth =
                    100 /
                    (1 +
                        session.compilers.length +
                        session.executors.length +
                        session.countNumberOfSpecialOutputsAndTools());

                if (session.conformanceview) {
                    const stack = this.newConformanceViewStack(session, compilerWidth, session.conformanceview);
                    bottomRow.content.push(stack);
                }

                for (let idxCompiler = 0; idxCompiler < session.compilers.length; idxCompiler++) {
                    const compiler = session.compilers[idxCompiler];
                    const stack = this.newCompilerStackFromSession(session, compiler, compilerWidth);
                    bottomRow.content.push(stack);

                    for (const viewtype of compiler.specialoutputs) {
                        const stack = this.newStackWithOneComponent(
                            compilerWidth,
                            this.createSpecialOutputComponent(viewtype, paneId(compiler, idxCompiler + 1), session.id),
                        );

                        if (stack) {
                            bottomRow.content.push(stack);
                        }
                    }

                    for (const tool of compiler.tools) {
                        const stack = this.newToolStackFromCompiler(
                            session,
                            paneId(compiler, idxCompiler + 1),
                            tool.id,
                            tool.args,
                            tool.stdin,
                            compilerWidth,
                        );
                        bottomRow.content.push(stack);
                    }
                }

                for (let idxExecutor = 0; idxExecutor < session.executors.length; idxExecutor++) {
                    const executor = session.executors[idxExecutor];
                    const stack = this.newExecutorStackFromSession(session, executor, compilerWidth);
                    bottomRow.content.push(stack);
                }

                const sessionColumn: BasicGoldenLayoutStruct = {
                    type: 'column',
                    isClosable: true,
                    reorderEnabled: true,
                    width: sessionWidth,
                    content: [topRow, bottomRow],
                };

                this.golden.content[0].content[idxSession] = sessionColumn;
            }
        } else if (state.sessions.length === 1) {
            const session = state.sessions[0];
            this.golden.content[0] = {
                type: 'row',
                content: [],
            };

            const width =
                100 /
                (1 +
                    session.compilers.length +
                    session.executors.length +
                    session.countNumberOfSpecialOutputsAndTools());
            this.golden.content[0].content.push(this.newSourceStackFromSession(session, width));

            if (session.conformanceview) {
                const stack = this.newConformanceViewStack(session, width, session.conformanceview);
                this.golden.content[0].content.push(stack);
            }

            for (let idxCompiler = 0; idxCompiler < session.compilers.length; idxCompiler++) {
                const compiler = session.compilers[idxCompiler];
                const stack = this.newCompilerStackFromSession(session, compiler, width);
                this.golden.content[0].content.push(stack);

                for (const viewtype of compiler.specialoutputs) {
                    const stack = this.newStackWithOneComponent(
                        width,
                        this.createSpecialOutputComponent(viewtype, paneId(compiler, idxCompiler + 1), session.id),
                    );

                    if (stack) {
                        this.golden.content[0].content.push(stack);
                    }
                }

                for (const tool of compiler.tools) {
                    const stack = this.newToolStackFromCompiler(
                        session,
                        paneId(compiler, idxCompiler + 1),
                        tool.id,
                        tool.args,
                        tool.stdin,
                        width,
                    );
                    this.golden.content[0].content.push(stack);
                }
            }

            for (const executor of session.executors) {
                const stack = this.newExecutorStackFromSession(session, executor, width);
                this.golden.content[0].content.push(stack);
            }
        }
    }
}

function isPaneId(id: unknown): id is number {
    return Number.isInteger(id) && (id as number) > 0;
}

function paneId(compiler: ClientStateCompiler, fallback: number) {
    return compiler._internalid ?? fallback;
}

// The ids, with each one that's missing, invalid or a repeat replaced by a new one, which is never one of `avoid`.
function uniqueIds(ids: unknown[], avoid: unknown[] = []): number[] {
    const taken = new Set<number>();
    const kept = ids.map(id => {
        if (!isPaneId(id) || taken.has(id)) return null;
        taken.add(id);
        return id;
    });
    for (const id of avoid) if (isPaneId(id)) taken.add(id);
    let next = 1;
    return kept.map(id => {
        if (id !== null) return id;
        while (taken.has(next)) next++;
        taken.add(next);
        return next;
    });
}

/**
 * The state with each compiler's downstream sessions as sessions of their own, after the others, each fed by its
 * upstream compiler. Tool, special output and derived editor panes name their compiler's pane by id, so every editor
 * and compiler gets an id of its own. The state passed in is left as it is.
 */
function withDownstreamSessions(state: ClientState): ClientState {
    const copyCompilers = (owner: {compilers: ClientStateCompiler[]}) =>
        owner.compilers.map(compiler => Object.assign(new ClientStateCompiler(), compiler));
    const copySession = (session: ClientStateSession, changes: Partial<ClientStateSession> = {}) =>
        Object.assign(new ClientStateSession(), session, {compilers: copyCompilers(session)}, changes);
    const result = Object.assign(new ClientState(), state, {
        trees: state.trees.map(tree => Object.assign(new ClientStateTree(), tree, {compilers: copyCompilers(tree)})),
        sessions: state.sessions.map(session => copySession(session)),
    });

    // Only the first tree is laid out.
    const compilers = [...result.trees.slice(0, 1), ...result.sessions].flatMap(owner => owner.compilers);
    for (let i = 0; i < compilers.length; i++) {
        for (const downstream of compilers[i].downstream ?? []) {
            const session = copySession(downstream, {id: null, upstream: compilers[i]});
            result.sessions.push(session);
            compilers.push(...session.compilers);
        }
    }

    const treeEditorIds = result.trees.flatMap(tree => tree.files.map(file => file.editorId));
    // A tree's open files are sessions too, under their own ids.
    const sessionIds = uniqueIds(
        result.sessions.map(session => session.id),
        treeEditorIds,
    );
    for (const [i, session] of result.sessions.entries()) session.id = sessionIds[i];
    const compilerIds = uniqueIds(compilers.map(compiler => compiler._internalid));
    for (const [i, compiler] of compilers.entries()) compiler._internalid = compilerIds[i];
    return result;
}

// Decode a base64/inline client-state buffer into a raw config object, transparently
// inflating it first if it was compressed with zlib deflate (as used by gzip).
export function extractJsonFromBufferAndInflateIfRequired(buffer: Buffer): unknown {
    const firstByte = buffer.at(0); // for uncompressed data this is probably '{'
    const isGzipUsed = firstByte !== undefined && (firstByte & 0x0f) === 0x8; // https://datatracker.ietf.org/doc/html/rfc1950, https://datatracker.ietf.org/doc/html/rfc1950, for '{' this yields 11

    let jsonString: string;
    if (isGzipUsed) {
        try {
            jsonString = zlib.inflateSync(buffer).toString();
        } catch (inflateError) {
            logger.debug('Failed to inflate gzipped buffer, falling back to raw buffer', inflateError);
            jsonString = buffer.toString();
        }
    } else {
        jsonString = buffer.toString();
    }

    try {
        return JSON.parse(jsonString);
    } catch (parseError) {
        logger.debug('Failed to parse JSON from client state', {
            error: parseError,
            jsonString: jsonString.substring(0, 100) + (jsonString.length > 100 ? '...' : ''),
            bufferLength: buffer.length,
        });
        const errorMessage = parseError instanceof Error ? parseError.message : 'Unknown parsing error';
        throw new Error(`Invalid JSON in client state: ${errorMessage}`);
    }
}

// Goldenify a fully-constructed ClientState into its default GoldenLayout representation.
export function goldenLayoutFromClientState(state: ClientState): GoldenLayoutRootStruct {
    const goldenifier = new ClientStateGoldenifier();
    goldenifier.fromClientState(state);
    return goldenifier.golden;
}

// A raw config is either a GoldenLayout `{content}` or else a ClientState `{sessions}`.
function isGoldenLayout(config: unknown): config is GoldenLayoutRootStruct {
    return !!(config as GoldenLayoutRootStruct).content;
}

// Interpret a raw config as a GoldenLayout, passing GoldenLayout through unchanged.
export function configToGoldenLayout(config: unknown): GoldenLayoutRootStruct {
    if (isGoldenLayout(config)) {
        return config;
    }
    return goldenLayoutFromClientState(new ClientState(config as ClientStateJson));
}

// Interpret a raw config as a ClientState, normalizing GoldenLayout back into sessions.
export function configToClientState(config: unknown): ClientState {
    if (isGoldenLayout(config)) {
        const normalizer = new ClientStateNormalizer();
        normalizer.fromGoldenLayout(config);
        return normalizer.normalized;
    }
    return new ClientState(config as ClientStateJson);
}
