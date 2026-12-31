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
    MultifileFile,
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

/** What a layout's compiler and executor panes belong to. */
type PaneHolder = ClientStateSession | ClientStateTree;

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
    // Unlike the other special outputs, the Output and GCC dump panes have changed the keys they save.
    // Links saved now have id and editorid, like the others.
    // Older links have compiler/editor (Output) or _compilerid/_editorid (GCC dump), so the normaliser reads both.
    gccdump: Partial<SpecialOutputPaneState> & {_compilerid?: number; _editorid?: number | null};
    output: Partial<SpecialOutputPaneState> & {
        compiler?: number;
        editor?: number | null;
        wrap?: boolean;
        fontScale?: number;
    };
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
        for (const name of Object.keys(compiler.filters) as (keyof ClientStateFilters)[]) {
            compiler.filters[name] = componentState.filters[name];
        }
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

    private findOrCreatePaneHolder({source, tree}: Pick<PaneOwner, 'source' | 'tree'>): PaneHolder | undefined {
        if (source) return this.normalized.findOrCreateSession(source);
        if (tree) return this.normalized.findOrCreateTree(tree);
        return undefined;
    }

    private findCompilerById(compilerId: number): ClientStateCompiler | undefined {
        const glCompiler = this.findCompilerInGoldenLayout(this.rootContent!, compilerId);
        if (!glCompiler) return undefined;
        const holder = this.findOrCreatePaneHolder(glCompiler.componentState);
        assert(holder);
        return holder.findOrCreateCompiler(compilerId);
    }

    addSpecialOutputToCompiler(compilerId: number | undefined, name: string, editorId: number | null | undefined) {
        if (compilerId === undefined) return;
        const compiler =
            this.findCompilerById(compilerId) ??
            this.findOrCreatePaneHolder({source: editorId})?.findOrCreateCompiler(compilerId);
        compiler?.specialoutputs.push(name);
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

        this.findOrCreatePaneHolder(componentState)?.executors.push(executor);
    }

    addCompilerFromComponentState(componentState: PaneStates['compiler']) {
        const holder = this.findOrCreatePaneHolder(componentState);
        if (!holder) return;

        let compiler: ClientStateCompiler;
        if (componentState.id) {
            compiler = holder.findOrCreateCompiler(componentState.id);
        } else {
            // Layouts saved by CE's UI always give compiler panes an id, but hand-written ones POSTed straight to
            // /api/shortener may not, and can omit other state too (filters, options, libs).
            compiler = new ClientStateCompiler();
            holder.compilers.push(compiler);
            if (holder instanceof ClientStateSession) {
                this.normalized.numberCompilersIfNeeded(holder, this.normalized.getNextCompilerId());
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
                    if (output !== 'handoff') session.upstreamOutput = output;
                    this.derivedEditors.set(id, isPaneId(upstream?.compiler) ? upstream.compiler : null);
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
                case 'ast':
                case 'opt':
                case 'stackusage':
                case 'cfg': {
                    const {id, editorid} = component.componentState;
                    this.addSpecialOutputToCompiler(id, component.componentName, editorid);
                    break;
                }
                case 'gccdump': {
                    const {id, editorid, _compilerid, _editorid} = component.componentState;
                    this.addSpecialOutputToCompiler(id ?? _compilerid, 'gccdump', editorid ?? _editorid);
                    break;
                }
                case 'output': {
                    const {id, editorid, compiler, editor} = component.componentState;
                    this.addSpecialOutputToCompiler(id ?? compiler, 'compilerOutput', editorid ?? editor);
                    break;
                }
                case 'conformance': {
                    const session = this.normalized.findOrCreateSession(component.componentState.editorid);
                    session.conformanceview = new ClientStateConformanceView(component.componentState);
                    break;
                }
                case 'tool': {
                    const {id, toolId, args, stdin} = component.componentState;
                    this.findCompilerById(id)?.tools.push({id: toolId, args, stdin});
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
            const compiler = this.findOrCreatePaneHolder(upstream.componentState)!.findOrCreateCompiler(compilerId);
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

function paneOwner(holder: PaneHolder): PaneOwner {
    return holder instanceof ClientStateTree
        ? {tree: holder.id, lang: holder.compilerLanguageId}
        : {source: holder.id, lang: holder.language};
}

function layoutOf(root: BasicGoldenLayoutStruct, showCloseIcon: boolean): GoldenLayoutRootStruct {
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
            showCloseIcon,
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
        content: [root],
    };
}

function row(content: GoldenLayoutItem[], height?: number): BasicGoldenLayoutStruct {
    return {type: 'row', height, content};
}

function column(content: GoldenLayoutItem[], width?: number): BasicGoldenLayoutStruct {
    return {type: 'column', width, content};
}

/** Tabs. A stack may only ever hold components: a row in one renders as a blank, untitled tab. */
function stack(content: GoldenLayoutComponentStruct[], width: number): BasicGoldenLayoutStruct {
    return {type: 'stack', width, content};
}

function copyCompilers(holder: PaneHolder): ClientStateCompiler[] {
    return holder.compilers.map(compiler => Object.assign(new ClientStateCompiler(), compiler));
}

function copySession(session: ClientStateSession, changes: Partial<ClientStateSession> = {}): ClientStateSession {
    return Object.assign(new ClientStateSession(), session, {compilers: copyCompilers(session)}, changes);
}

function copyTree(tree: ClientStateTree, changes: Partial<ClientStateTree> = {}): ClientStateTree {
    return Object.assign(new ClientStateTree(), tree, {compilers: copyCompilers(tree)}, changes);
}

export class ClientStateGoldenifier {
    golden: GoldenLayoutRootStruct = {};

    private createSourceComponent(session: ClientStateSession): GoldenLayoutComponentStruct {
        const {id, language: lang} = session;
        if (session.upstream) {
            return paneComponent('derivedEditor', {
                id,
                lang,
                upstream: {compiler: session.upstream._internalid, output: session.upstreamOutput ?? 'handoff'},
            });
        }
        const editor = paneComponent('codeEditor', {id, source: session.source, lang});
        if (session.filename) {
            editor.title = session.filename;
            editor.componentState.filename = session.filename;
        }
        return editor;
    }

    private createTreeComponent(tree: ClientStateTree): GoldenLayoutComponentStruct {
        return paneComponent('tree', {
            id: tree.id,
            cmakeArgs: tree.cmakeArgs,
            customOutputFilename: tree.customOutputFilename,
            isCMakeProject: tree.isCMakeProject,
            buildSystem: tree.buildSystem,
            compilerLanguageId: tree.compilerLanguageId,
            files: tree.files,
            newFileId: tree.newFileId,
        });
    }

    private createCompilerComponent(compiler: ClientStateCompiler, id: number, owner: PaneOwner) {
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

    private createExecutorComponent(executor: ClientStateExecutor, owner: PaneOwner) {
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

    /** Each compiler of a session or tree followed by its special outputs and tools, and then the executors. */
    private createCompilerAndExecutorComponents(holder: PaneHolder): GoldenLayoutComponentStruct[] {
        const owner = paneOwner(holder);
        const {source: editor, tree} = owner;
        return [
            ...holder.compilers.flatMap((compiler, index) => {
                const id = compiler._internalid ?? index + 1;
                return [
                    this.createCompilerComponent(compiler, id, owner),
                    ...compiler.specialoutputs.map(viewtype => this.createSpecialOutputComponent(viewtype, id, editor)),
                    ...compiler.tools.map(tool =>
                        paneComponent('tool', {editor, tree, id, toolId: tool.id, args: tool.args, stdin: tool.stdin}),
                    ),
                ];
            }),
            ...holder.executors.map(executor => this.createExecutorComponent(executor, owner)),
        ];
    }

    private presentationModeLayoutForSession(session: ClientStateSession): GoldenLayoutRootStruct {
        // A slide is a page of its own, so its editor and compilers are numbered from 1.
        const slide = copySession(session, {id: 1});
        for (const [index, compiler] of slide.compilers.entries()) compiler._internalid = index + 1;
        const panes = [this.createSourceComponent(slide), ...this.createCompilerAndExecutorComponents(slide)];
        return layoutOf(column([column([{...stack(panes, 100), activeItemIndex: 0}], 100)]), false);
    }

    private presentationModeLayoutForTree(tree: ClientStateTree): GoldenLayoutRootStruct {
        const slide = copyTree(tree, {
            id: 1,
            files: tree.files.map(file => Object.assign(new MultifileFile(), file, {editorId: -1, isOpen: false})),
        });
        const panes = this.createCompilerAndExecutorComponents(slide);
        const rows = [row([this.createTreeComponent(slide)], 50), row([stack(panes, 100)], 50)];
        return layoutOf(column([column(rows, 100)]), false);
    }

    generatePresentationModeMobileViewerSlides(state: ClientState): GoldenLayoutRootStruct[] {
        if (state.trees.length > 0) return state.trees.map(tree => this.presentationModeLayoutForTree(tree));
        return state.sessions.map(session => this.presentationModeLayoutForSession(session));
    }

    private layoutTree(tree: ClientStateTree, sessions: ClientStateSession[]): GoldenLayoutItem[] {
        const editors = sessions.map(session => this.createSourceComponent(session));
        const panes = this.createCompilerAndExecutorComponents(tree);
        const sessionRows = sessions
            .map(session => this.createCompilerAndExecutorComponents(session))
            .filter(sessionPanes => sessionPanes.length > 0)
            .map(sessionPanes => row([column([stack(sessionPanes, 100)])]));

        const content = [stack([this.createTreeComponent(tree)], 25), stack(editors, 40)];
        if (sessionRows.length > 0) {
            content.push(column([row(panes, 50), row(sessionRows, 50)]));
        } else if (panes.length > 0) {
            // With nothing to put on the right, adding it anyway just reserves a blank slice of the screen.
            content.push(column([row(panes, 100)], 40));
        }
        return content;
    }

    private createSessionOutputComponents(session: ClientStateSession): GoldenLayoutComponentStruct[] {
        const panes = this.createCompilerAndExecutorComponents(session);
        const {conformanceview} = session;
        if (!conformanceview) return panes;
        return [
            paneComponent('conformance', {
                editorid: session.id,
                langId: session.language,
                compilers: conformanceview.compilers.map(({id, options}) => ({compilerId: id, options})),
                libs: conformanceview.libs,
            }),
            ...panes,
        ];
    }

    private layoutSessions(sessions: ClientStateSession[]): GoldenLayoutItem[] {
        if (sessions.length === 1) {
            const panes = [this.createSourceComponent(sessions[0]), ...this.createSessionOutputComponents(sessions[0])];
            return panes.map(pane => stack([pane], 100 / panes.length));
        }
        return sessions.map(session => {
            const outputs = this.createSessionOutputComponents(session);
            const outputWidth = 100 / (1 + outputs.length);
            const rows = [
                row([stack([this.createSourceComponent(session)], 100)]),
                row(outputs.map(pane => stack([pane], outputWidth))),
            ];
            return {...column(rows, 100 / sessions.length), isClosable: true, reorderEnabled: true};
        });
    }

    fromClientState(state: ClientState) {
        const {trees, sessions} = withDownstreamSessions(state);
        const content = trees.length > 0 ? this.layoutTree(trees[0], sessions) : this.layoutSessions(sessions);
        this.golden = layoutOf(row(content), true);
    }
}

function isPaneId(id: unknown): id is number {
    return Number.isInteger(id) && (id as number) > 0;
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
    const result = Object.assign(new ClientState(), state, {
        trees: state.trees.map(tree => copyTree(tree)),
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
