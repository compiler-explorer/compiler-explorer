// Copyright (c) 2022, Compiler Explorer Authors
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

import GoldenLayout, {ContentItem} from 'golden-layout';
import $ from 'jquery';
import _ from 'underscore';

import type {UpstreamOutput} from '../types/compilation/compilation.interfaces.js';
import {LanguageKey} from '../types/languages.interfaces.js';
import {CompilerService} from './compiler-service.js';
import {
    AST_VIEW_COMPONENT_NAME,
    BENCHMARK_COMPONENT_NAME,
    CFG_VIEW_COMPONENT_NAME,
    CLANGIR_VIEW_COMPONENT_NAME,
    CLOJURE_MACRO_EXP_VIEW_COMPONENT_NAME,
    COMPILER_COMPONENT_NAME,
    CONFORMANCE_VIEW_COMPONENT_NAME,
    DERIVED_EDITOR_COMPONENT_NAME,
    DEVICE_VIEW_COMPONENT_NAME,
    DIFF_VIEW_COMPONENT_NAME,
    EDITOR_COMPONENT_NAME,
    EXECUTOR_COMPONENT_NAME,
    EXPLAIN_VIEW_COMPONENT_NAME,
    FLAGS_VIEW_COMPONENT_NAME,
    GCC_DUMP_VIEW_COMPONENT_NAME,
    GNAT_DEBUG_TREE_VIEW_COMPONENT_NAME,
    GNAT_DEBUG_VIEW_COMPONENT_NAME,
    HASKELL_CMM_VIEW_COMPONENT_NAME,
    HASKELL_CORE_VIEW_COMPONENT_NAME,
    HASKELL_STG_VIEW_COMPONENT_NAME,
    InferComponentState,
    IR_VIEW_COMPONENT_NAME,
    JVM_BYTECODE_VIEW_COMPONENT_NAME,
    LEAN_C_VIEW_COMPONENT_NAME,
    LLVM_OPT_PIPELINE_VIEW_COMPONENT_NAME,
    MACH_IR_VIEW_COMPONENT_NAME,
    OPT_PIPELINE_VIEW_COMPONENT_NAME,
    OPT_VIEW_COMPONENT_NAME,
    OUTPUT_COMPONENT_NAME,
    PP_VIEW_COMPONENT_NAME,
    RUST_HIR_VIEW_COMPONENT_NAME,
    RUST_MACRO_EXP_VIEW_COMPONENT_NAME,
    RUST_MIR_VIEW_COMPONENT_NAME,
    STACK_USAGE_VIEW_COMPONENT_NAME,
    TOOL_COMPONENT_NAME,
    TOOL_INPUT_VIEW_COMPONENT_NAME,
    TREE_COMPONENT_NAME,
    YUL_VIEW_COMPONENT_NAME,
} from './components.interfaces.js';
import {EventHub} from './event-hub.js';
import {EventMap} from './event-map.js';
import {IdentifierSet} from './identifier-set.js';
import {defineLazyRegistry} from './lazy.js';
import {diffEditorLoader} from './monaco-diff.js';
import type {MultifileService} from './multifile-service.js';
import {Compiler} from './panes/compiler.js';
import {DerivedEditor} from './panes/derived-editor.js';
import {Editor} from './panes/editor.js';
import {Executor} from './panes/executor.js';
import {Output} from './panes/output.js';
import {Pane} from './panes/pane.js';
import {Tree, TreeState} from './panes/tree.js';

type GLC = GoldenLayout.Container;

type EventDescriptorMap = {
    [E in keyof EventMap]: [E, ...Parameters<EventMap[E]>];
};
export type EventDescriptor = EventDescriptorMap[keyof EventDescriptorMap];

export class Hub {
    public readonly editorIds: IdentifierSet = new IdentifierSet();
    public readonly compilerIds: IdentifierSet = new IdentifierSet();
    public readonly executorIds: IdentifierSet = new IdentifierSet();
    public readonly treeIds: IdentifierSet = new IdentifierSet();

    private tree: Tree | undefined;
    /** The tree last closed, with editors closed since then taken out of it: opening a tree again carries on with it. */
    private closedTree: {state: TreeState; multifileService: MultifileService} | undefined;
    public editors: any[] = []; // typeof Editor

    public readonly compilerService: CompilerService;

    public deferred = true;
    public deferredEmissions: EventDescriptor[] = [];
    private initialPanePromises: Promise<void>[] | null = null;
    private destroyed = false;

    public lastOpenedLangId: LanguageKey | null;
    public subdomainLangId: string | undefined;
    public defaultLangId: LanguageKey;

    public constructor(
        public readonly layout: GoldenLayout,
        subLangId: string | undefined,
        defaultLangId: LanguageKey,
    ) {
        this.lastOpenedLangId = null;
        this.subdomainLangId = subLangId;
        this.defaultLangId = defaultLangId;
        this.compilerService = new CompilerService(this.layout.eventHub);

        layout.registerComponentFactoryFunction(EDITOR_COMPONENT_NAME, (c: GLC, s: any) =>
            this.codeEditorFactory(c, s),
        );
        layout.registerComponentFactoryFunction(DERIVED_EDITOR_COMPONENT_NAME, (c: GLC, s: any) =>
            this.derivedEditorFactory(c, s),
        );
        layout.registerComponentFactoryFunction(COMPILER_COMPONENT_NAME, (c: GLC, s: any) =>
            this.compilerFactory(c, s),
        );
        layout.registerComponentFactoryFunction(TREE_COMPONENT_NAME, (c: GLC, s: any) => this.treeFactory(c, s));
        layout.registerComponentFactoryFunction(EXECUTOR_COMPONENT_NAME, (c: GLC, s: any) =>
            this.executorFactory(c, s),
        );
        layout.registerComponentFactoryFunction(BENCHMARK_COMPONENT_NAME, (c: GLC, s: any) =>
            this.benchmarkFactory(c, s),
        );
        layout.registerComponentFactoryFunction(OUTPUT_COMPONENT_NAME, (c: GLC, s: any) => this.outputFactory(c, s));
        layout.registerComponentFactoryFunction(TOOL_COMPONENT_NAME, (c: GLC, s: any) => this.toolFactory(c, s));
        layout.registerComponentFactoryFunction(TOOL_INPUT_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.toolInputViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(DIFF_VIEW_COMPONENT_NAME, (c: GLC, s: any) => this.diffFactory(c, s));
        layout.registerComponentFactoryFunction(OPT_VIEW_COMPONENT_NAME, (c: GLC, s: any) => this.optViewFactory(c, s));
        layout.registerComponentFactoryFunction(STACK_USAGE_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.stackUsageViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(FLAGS_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.flagsViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(PP_VIEW_COMPONENT_NAME, (c: GLC, s: any) => this.ppViewFactory(c, s));
        layout.registerComponentFactoryFunction(AST_VIEW_COMPONENT_NAME, (c: GLC, s: any) => this.astViewFactory(c, s));
        layout.registerComponentFactoryFunction(IR_VIEW_COMPONENT_NAME, (c: GLC, s: any) => this.irViewFactory(c, s));
        layout.registerComponentFactoryFunction(CLANGIR_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.clangirViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(OPT_PIPELINE_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.optPipelineFactory(c, s),
        );
        // Historical LLVM-specific name preserved to keep old links working
        layout.registerComponentFactoryFunction(LLVM_OPT_PIPELINE_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.optPipelineFactory(c, s),
        );
        layout.registerComponentFactoryFunction(DEVICE_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.deviceViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(RUST_MIR_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.rustMirViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(HASKELL_CORE_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.haskellCoreViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(HASKELL_STG_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.haskellStgViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(HASKELL_CMM_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.haskellCmmViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(MACH_IR_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.machIrViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(JVM_BYTECODE_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.jvmBytecodeViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(LEAN_C_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.leanCViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(GNAT_DEBUG_TREE_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.gnatDebugTreeViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(GNAT_DEBUG_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.gnatDebugViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(RUST_MACRO_EXP_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.rustMacroExpViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(RUST_HIR_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.rustHirViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(CLOJURE_MACRO_EXP_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.clojureMacroExpViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(GCC_DUMP_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.gccDumpViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(CFG_VIEW_COMPONENT_NAME, (c: GLC, s: any) => this.cfgViewFactory(c, s));
        layout.registerComponentFactoryFunction(CONFORMANCE_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.conformanceViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(EXPLAIN_VIEW_COMPONENT_NAME, (c: GLC, s: any) =>
            this.explainViewFactory(c, s),
        );
        layout.registerComponentFactoryFunction(YUL_VIEW_COMPONENT_NAME, (c: GLC, s: any) => this.yulViewFactory(c, s));

        layout.eventHub.on(
            'editorOpen',
            function (this: Hub, id: number) {
                this.editorIds.add(id);
            },
            this,
        );
        layout.eventHub.on(
            'editorClose',
            function (this: Hub, id: number) {
                this.editorIds.remove(id);
                this.closedTree?.multifileService.closeEditor(id);
            },
            this,
        );
        layout.eventHub.on(
            'renamePane',
            function (this: Hub) {
                this.closedTree?.multifileService.takeNamesFromEditors();
            },
            this,
        );
        layout.eventHub.on(
            'compilerOpen',
            function (this: Hub, id: number) {
                this.compilerIds.add(id);
            },
            this,
        );
        layout.eventHub.on(
            'compilerClose',
            function (this: Hub, id: number) {
                this.compilerIds.remove(id);
            },
            this,
        );
        layout.eventHub.on(
            'treeOpen',
            function (this: Hub, id: number) {
                this.treeIds.add(id);
            },
            this,
        );
        layout.eventHub.on(
            'treeClose',
            function (this: Hub, id: number) {
                this.treeIds.remove(id);
            },
            this,
        );
        layout.eventHub.on(
            'executorOpen',
            function (this: Hub, id: number) {
                this.executorIds.add(id);
            },
            this,
        );
        layout.eventHub.on(
            'executorClose',
            function (this: Hub, id: number) {
                this.executorIds.remove(id);
            },
            this,
        );
        layout.eventHub.on(
            'languageChange',
            function (this: Hub, editorId: number, langId: LanguageKey) {
                this.lastOpenedLangId = langId;
            },
            this,
        );
        layout.on?.('destroy', () => {
            this.destroyed = true;
        });
    }

    public initLayout() {
        // To be called after setupSettings, as layout.init depends on them
        const pending: Promise<void>[] = [];
        this.initialPanePromises = pending;
        try {
            this.layout.init();
        } finally {
            this.initialPanePromises = null;
        }

        const finish = () => {
            if (this.destroyed) return;
            this.undefer();
            this.layout.eventHub.emit('initialised');
        };
        if (pending.length === 0) {
            finish();
        } else {
            void Promise.all(pending).then(finish);
        }
    }

    public nextTreeId(): number {
        return this.treeIds.next();
    }

    public nextEditorId(): number {
        return this.editorIds.next();
    }

    public nextCompilerId(): number {
        return this.compilerIds.next();
    }

    public nextExecutorId(): number {
        return this.executorIds.next();
    }

    public createEventHub(): EventHub {
        return new EventHub(this, this.layout.eventHub);
    }

    public undefer(): void {
        this.deferred = false;
        const eventHub = this.layout.eventHub;
        const compilerEmissions: EventDescriptor[] = [];
        const nonCompilerEmissions: EventDescriptor[] = [];

        for (const emission of this.deferredEmissions) {
            if (emission[0] === 'compiler') {
                compilerEmissions.push(emission);
            } else {
                nonCompilerEmissions.push(emission);
            }
        }

        for (const args of nonCompilerEmissions) {
            // ts doesn't allow spreading a union of tuples

            eventHub.emit.apply(eventHub, args);
        }

        for (const args of compilerEmissions) {
            // ts doesn't allow spreading a union of tuples

            eventHub.emit.apply(eventHub, args);
        }

        this.deferredEmissions = [];
    }

    public getTree(): Tree | undefined {
        return this.tree;
    }

    public getTreeById(id: number): Tree | undefined {
        return this.tree?.id === id ? this.tree : undefined;
    }

    public hasTree(): boolean {
        return this.tree !== undefined;
    }

    public removeTree(id: number) {
        if (this.tree?.id !== id) return;
        this.closedTree = {state: this.tree.currentState(), multifileService: this.tree.multifileService};
        this.tree = undefined;
    }

    public getClosedTreeState(): TreeState | undefined {
        if (!this.closedTree) return undefined;
        return {...this.closedTree.state, ...this.closedTree.multifileService.getState()};
    }

    public getEditorById(id: number): Editor | undefined {
        return this.editors.find(e => e.id === id);
    }

    /** The id of the editor that takes the given output of the compiler pane, if there is one. */
    public derivedEditorId(compilerId: number, output: UpstreamOutput = 'handoff'): number | undefined {
        return this.editors.find(
            editor => (output === 'handoff' ? editor.handoffCompiler : editor.displayedCompiler) === compilerId,
        )?.id;
    }

    public removeEditor(id: number) {
        this.editors = this.editors.filter(e => e.id !== id);
    }

    // Layout getters

    public findParentRowOrColumn(elem: GoldenLayout.ContentItem): GoldenLayout.ContentItem | null {
        let currentElem: GoldenLayout.ContentItem | null = elem;
        while (currentElem) {
            if (currentElem.isRow || currentElem.isColumn) return currentElem;
            // currentElem.parent may be null, this is reflected in newer GoldenLayout versions but not the version
            // we're using. Making a cast here just to be precise about what's going on.
            currentElem = currentElem.parent as GoldenLayout.ContentItem | null;
        }
        return null;
    }

    public findParentRowOrColumnOrStack(elem: GoldenLayout.ContentItem): GoldenLayout.ContentItem | null {
        let currentElem: GoldenLayout.ContentItem | null = elem;
        while (currentElem) {
            if (currentElem.isRow || currentElem.isColumn || currentElem.isStack) return currentElem;
            // currentElem.parent may be null, this is reflected in newer GoldenLayout versions but not the version
            // we're using. Making a cast here just to be precise about what's going on.
            currentElem = currentElem.parent as GoldenLayout.ContentItem | null;
        }
        return null;
    }

    public findEditorInChildren(elem: GoldenLayout.ContentItem): GoldenLayout.ContentItem | boolean | null {
        const count = elem.contentItems.length;
        let index = 0;
        while (index < count) {
            const child = elem.contentItems[index];

            // @ts-expect-error -- GoldenLayout's types are messed up here. This
            // is a ContentItem, which can be a Component which has a componentName
            // property
            if (child.componentName === 'codeEditor') {
                return this.findParentRowOrColumnOrStack(child);
            }
            if (child.isRow || child.isColumn || child.isStack) {
                const editor = this.findEditorInChildren(child);
                if (editor) return editor;
            }
            index++;
        }
        return false;
    }

    public findEditorParentRowOrColumn(): GoldenLayout.ContentItem | boolean | null {
        return this.findEditorInChildren(this.layout.root);
    }

    public addToParentRowOrColumn(container: GoldenLayout.Container, elem: GoldenLayout.ItemConfigType): void {
        const insertionPoint = this.findParentRowOrColumn(container.parent) || this.layout.root.contentItems[0];
        insertionPoint.addChild(elem);
    }

    public addInEditorStackIfPossible(elem: GoldenLayout.ItemConfig): void {
        const insertionPoint = this.findEditorParentRowOrColumn();
        // required not-true check because findEditorParentRowOrColumn returns
        // false if there is no editor parent
        if (insertionPoint && insertionPoint !== true) {
            insertionPoint.addChild(elem);
        } else {
            this.addAtRoot(elem);
        }
    }

    public addAtRoot(elem: GoldenLayout.ItemConfig): void {
        if (this.layout.root.contentItems.length > 0) {
            const rootFirstItem = this.layout.root.contentItems[0];
            if (rootFirstItem.isRow || rootFirstItem.isColumn) {
                rootFirstItem.addChild(elem);
            } else {
                // @ts-expect-error -- GoldenLayout's types are messed up here?
                const newRow: ContentItem = this.layout.createContentItem(
                    {
                        type: 'row',
                    },
                    this.layout.root,
                );
                this.layout.root.replaceChild(rootFirstItem, newRow);
                newRow.addChild(rootFirstItem);
                newRow.addChild(elem);
            }
        } else {
            this.layout.root.addChild({
                type: 'row',
                content: [elem],
            });
        }
    }

    public activateTabForContainer(container?: GLC) {
        if (container && (container.tab as typeof container.tab | null)) {
            container.tab.header.parent.setActiveContentItem(container.tab.contentItem);
        }
    }

    public hasOpenEditorsOrFiles() {
        // A derived editor's source comes from another editor, so it doesn't count.
        return this.editors.filter(editor => !editor.isDerived).length > 1 || this.hasTree();
    }

    public updateCloseButtons(container) {
        // note: container can be of multiple dynamic types, must query properties instead of assuming they're there
        if (container.tab !== undefined) {
            // prohibit closing the editor if it is the only one
            if (this.hasOpenEditorsOrFiles()) {
                if (container.tab.header.tabs.length === 1 && container.tab.header.closeButton) {
                    container.tab.header.closeButton.element.show();
                }
                container.tab.header.tabs.forEach(tab => {
                    tab.closeElement.show();
                });
            } else {
                if (container.tab.header.tabs.length === 1 && container.tab.header.closeButton) {
                    container.tab.header.closeButton.element.hide();
                }
                container.tab.header.tabs.forEach(tab => {
                    tab.closeElement.hide();
                });
            }
        }
    }

    // Component Factories

    /** Constructs a pane and runs its setup; a pane's constructor leaves that to `initialize`. */
    private createPane<P extends Pane<any>>(
        ctor: new (hub: Hub, container: GoldenLayout.Container) => P,
        container: GoldenLayout.Container,
        state: InferComponentState<P>,
    ): P {
        const pane = new ctor(this, container);
        pane.initialize(state);
        return pane;
    }

    private createAsyncPane(key: AsyncPaneKey, container: GoldenLayout.Container, state: any): Record<string, never> {
        let destroyed = false;
        let resolveInitial: (() => void) | undefined;
        if (this.initialPanePromises) {
            this.initialPanePromises.push(
                new Promise<void>(resolve => {
                    resolveInitial = resolve;
                }),
            );
        }
        const settleInitial = () => {
            if (resolveInitial) {
                const resolve = resolveInitial;
                resolveInitial = undefined;
                resolve();
            }
        };

        container.on('destroy', () => {
            destroyed = true;
            settleInitial();
        });

        const loadPane = () => {
            void asyncPaneRegistry
                .load(key)
                .then(
                    Ctor => {
                        if (destroyed) return;
                        const pane = new Ctor(this, container);
                        (container.parent as any).instance = pane;
                        pane.initialize(state);
                        if (container.layoutManager.isInitialised) {
                            pane.resize();
                        }
                    },
                    () => {
                        if (destroyed) return;
                        this.renderAsyncPaneError(container, loadPane);
                    },
                )
                .finally(settleInitial);
        };

        loadPane();
        return {};
    }

    private renderAsyncPaneError(container: GoldenLayout.Container, retry: () => void): void {
        const root = container.getElement();
        root.empty();
        const wrapper = $('<div class="async-pane-error p-3"></div>');
        wrapper.append(
            $('<p class="mb-2"></p>').text('Failed to load this pane. Check your connection and try again.'),
        );
        const button = $('<button type="button" class="btn btn-sm btn-primary async-pane-retry">Retry</button>');
        button.on('click', () => {
            button.prop('disabled', true).text('Retrying...');
            retry();
        });
        wrapper.append(button);
        root.append(wrapper);
    }

    private codeEditorFactory(container: GoldenLayout.Container, state: InferComponentState<Editor>): Editor {
        // Ensure editors are closable: some older versions had 'isClosable' false.
        // NB there doesn't seem to be a better way to do this than reach into the config and rely on the fact nothing
        // has used it yet.
        container.parent.config.isClosable = true;
        _.defer(() => {
            this.updateCloseButtons(container);
        });
        const editor = this.createPane(Editor, container, state);
        this.editors.push(editor);
        return editor;
    }

    private derivedEditorFactory(container: GoldenLayout.Container, state: InferComponentState<DerivedEditor>): Editor {
        const editor = this.createPane(DerivedEditor, container, state);
        this.editors.push(editor);
        return editor;
    }

    private treeFactory(container: GoldenLayout.Container, state: TreeState): Tree {
        const tree = new Tree(this, container, state);
        if (!this.tree) {
            this.tree = tree;
            this.closedTree = undefined;
        }
        return tree;
    }

    public compilerFactory(container: GoldenLayout.Container, state: InferComponentState<Compiler>): Compiler {
        return this.createPane(Compiler, container, state);
    }

    public executorFactory(container: GoldenLayout.Container, state: InferComponentState<Executor>): Executor {
        return this.createPane(Executor, container, state);
    }

    public benchmarkFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('benchmark', container, state);
    }

    public outputFactory(container: GoldenLayout.Container, state: InferComponentState<Output>): Output {
        return this.createPane(Output, container, state);
    }

    public toolFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('tool', container, state);
    }

    public diffFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('diff', container, state);
    }

    public toolInputViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('toolInputView', container, state);
    }

    public optViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('opt', container, state);
    }

    public stackUsageViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('stackusage', container, state);
    }

    public flagsViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('flags', container, state);
    }

    public ppViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('pp', container, state);
    }

    public astViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('ast', container, state);
    }

    public irViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('ir', container, state);
    }

    public clangirViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('clangir', container, state);
    }

    public optPipelineFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('optPipeline', container, state);
    }

    public deviceViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('device', container, state);
    }

    public gnatDebugTreeViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('gnatdebugtree', container, state);
    }

    public gnatDebugViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('gnatdebug', container, state);
    }

    public rustMirViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('rustmir', container, state);
    }

    public rustMacroExpViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('rustmacroexp', container, state);
    }

    public rustHirViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('rusthir', container, state);
    }

    public haskellCoreViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('haskellCore', container, state);
    }

    public haskellStgViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('haskellStg', container, state);
    }

    public haskellCmmViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('haskellCmm', container, state);
    }

    public leanCViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('leanc', container, state);
    }

    public machIrViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('machIr', container, state);
    }

    public jvmBytecodeViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('jvmBytecode', container, state);
    }

    public clojureMacroExpViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('clojuremacroexp', container, state);
    }

    public gccDumpViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('gccdump', container, state);
    }

    public cfgViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('cfg', container, state);
    }

    public conformanceViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('conformance', container, state);
    }

    public explainViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('explain', container, state);
    }

    public yulViewFactory(container: GoldenLayout.Container, state: any): Record<string, never> {
        return this.createAsyncPane('yul', container, state);
    }
}

type AsyncPaneCtor = new (hub: Hub, container: GoldenLayout.Container) => Pane<any>;

export const asyncPaneRegistry = defineLazyRegistry({
    benchmark: async (): Promise<AsyncPaneCtor> => (await import('./panes/benchmark.js')).Benchmark,
    tool: async (): Promise<AsyncPaneCtor> => (await import('./panes/tool.js')).Tool,
    diff: async (): Promise<AsyncPaneCtor> => {
        const [, mod] = await Promise.all([diffEditorLoader.load(), import('./panes/diff.js')]);
        return mod.Diff;
    },
    toolInputView: async (): Promise<AsyncPaneCtor> => (await import('./panes/tool-input-view.js')).ToolInputView,
    opt: async (): Promise<AsyncPaneCtor> => (await import('./panes/opt-view.js')).Opt,
    stackusage: async (): Promise<AsyncPaneCtor> => (await import('./panes/stack-usage-view.js')).StackUsage,
    flags: async (): Promise<AsyncPaneCtor> => (await import('./panes/flags-view.js')).Flags,
    pp: async (): Promise<AsyncPaneCtor> => (await import('./panes/pp-view.js')).PP,
    ast: async (): Promise<AsyncPaneCtor> => (await import('./panes/ast-view.js')).Ast,
    ir: async (): Promise<AsyncPaneCtor> => (await import('./panes/ir-view.js')).Ir,
    clangir: async (): Promise<AsyncPaneCtor> => (await import('./panes/clangir-view.js')).Clangir,
    optPipeline: async (): Promise<AsyncPaneCtor> => {
        const [, mod] = await Promise.all([diffEditorLoader.load(), import('./panes/opt-pipeline.js')]);
        return mod.OptPipeline;
    },
    device: async (): Promise<AsyncPaneCtor> => (await import('./panes/device-view.js')).DeviceAsm,
    gnatdebugtree: async (): Promise<AsyncPaneCtor> => (await import('./panes/gnatdebugtree-view.js')).GnatDebugTree,
    gnatdebug: async (): Promise<AsyncPaneCtor> => (await import('./panes/gnatdebug-view.js')).GnatDebug,
    rustmir: async (): Promise<AsyncPaneCtor> => (await import('./panes/rustmir-view.js')).RustMir,
    rustmacroexp: async (): Promise<AsyncPaneCtor> => (await import('./panes/rustmacroexp-view.js')).RustMacroExp,
    rusthir: async (): Promise<AsyncPaneCtor> => (await import('./panes/rusthir-view.js')).RustHir,
    haskellCore: async (): Promise<AsyncPaneCtor> => (await import('./panes/haskellcore-view.js')).HaskellCore,
    haskellStg: async (): Promise<AsyncPaneCtor> => (await import('./panes/haskellstg-view.js')).HaskellStg,
    haskellCmm: async (): Promise<AsyncPaneCtor> => (await import('./panes/haskellcmm-view.js')).HaskellCmm,
    leanc: async (): Promise<AsyncPaneCtor> => (await import('./panes/leanc-view.js')).LeanC,
    machIr: async (): Promise<AsyncPaneCtor> => (await import('./panes/machir-view.js')).MachIr,
    jvmBytecode: async (): Promise<AsyncPaneCtor> => (await import('./panes/jvm-bytecode-view.js')).JvmBytecode,
    clojuremacroexp: async (): Promise<AsyncPaneCtor> =>
        (await import('./panes/clojuremacroexp-view.js')).ClojureMacroExp,
    gccdump: async (): Promise<AsyncPaneCtor> => (await import('./panes/gccdump-view.js')).GccDump,
    cfg: async (): Promise<AsyncPaneCtor> => (await import('./panes/cfg-view.js')).Cfg,
    conformance: async (): Promise<AsyncPaneCtor> => (await import('./panes/conformance-view.js')).Conformance,
    explain: async (): Promise<AsyncPaneCtor> => (await import('./panes/explain-view.js')).ExplainView,
    yul: async (): Promise<AsyncPaneCtor> => (await import('./panes/yul-view.js')).Yul,
});

type AsyncPaneKey = (typeof asyncPaneRegistry.keys)[number];
