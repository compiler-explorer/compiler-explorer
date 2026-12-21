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

import $ from 'jquery';
import type * as monaco from 'monaco-editor';
import _ from 'underscore';

import {escapeHTML} from '../../shared/common-utils.js';
import {CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import {CompilerInfo} from '../../types/compiler.interfaces.js';
import {Fix} from '../../types/resultline/resultline.interfaces.js';
import {LineRenderOptions, SourceLocationEvent, StreamingOutputRenderer} from '../ansi-stream-renderer.js';
import {returnCodeText, updateAndCalcTopBarHeight} from '../utils.js';
import {FontScale} from '../widgets/fontscale.js';
import {Toggles} from '../widgets/toggles.js';
import {OutputState} from './output.interfaces.js';
import {PaneState} from './pane.interfaces.js';
import {Pane} from './pane.js';

export class Output extends Pane<OutputState> {
    contentRoot: JQuery<HTMLElement>;
    optionsToolbar: JQuery<HTMLElement>;
    fontScale: FontScale;
    wrapButton: JQuery<HTMLElement>;
    ansiColoursButton: JQuery<HTMLElement>;
    selectAllButton: JQuery;
    renderer: StreamingOutputRenderer;
    wrapTitle: string;
    ansiColoursTitle: string;
    options: Toggles;

    clickCallback: (e: JQuery.ClickEvent) => void;

    keydownCallback: (e: JQuery.KeyDownEvent) => void;

    private isOutputCurrentSelection = false;

    override initialize(state: OutputState & PaneState): void {
        // canonicalize state
        if ((state as any).compiler) state.id = (state as any).compiler;
        if ((state as any).editor) state.editorid = (state as any).editor;
        if ((state as any).tree) state.treeid = (state as any).tree;
        if (state.ansiColours === undefined) {
            state.ansiColours = true;
        }
        super.initialize(state);
        this.contentRoot = this.domRoot.find('.content');
        this.optionsToolbar = this.domRoot.find('.options-toolbar');
        this.fontScale = new FontScale(this.domRoot, state, '.content');
        this.fontScale.on('change', this.updateState.bind(this));
        this.renderer = new StreamingOutputRenderer({
            container: this.contentRoot[0],
            ansiColours: this.getEffectiveOptions().ansiColours ?? true,
            knownFilenames: () => this.getKnownFilenames(),
            onSourceLinkClick: loc => this.handleSourceLink(loc, true),
            onSourceLinkHover: loc => this.handleSourceLink(loc, false),
            onQuickfixClick: (fixes, filename) => this.applyQuickfixes(fixes, filename),
        });
        this.eventHub.emit('outputOpened', this.compilerInfo.compilerId);
        this.eventHub.on('printrequest', this.sendPrintData, this);
        this.onOptionsChange();
    }

    private getKnownFilenames(): ReadonlySet<string> {
        const names = new Set<string>();
        if (this.compilerInfo.treeId) {
            const tree = this.hub.getTreeById(this.compilerInfo.treeId);
            if (tree) {
                for (const file of tree.multifileService.getFiles()) {
                    if (file.filename) names.add(file.filename);
                }
            }
        }
        return names;
    }

    private handleSourceLink(loc: SourceLocationEvent, goto: boolean): void {
        this.emitEditorLinkLine(loc.line, loc.column, loc.filename, goto);
    }

    private applyQuickfixes(fixes: Fix[], filename: string): void {
        for (const fix of fixes) {
            for (const {text, line, endline, column, endcolumn} of fix.edits) {
                if (line && endline && column && endcolumn) {
                    this.emitEditorApplyQuickfix(
                        filename,
                        {
                            startLineNumber: line,
                            startColumn: column,
                            endLineNumber: endline,
                            endColumn: endcolumn,
                        },
                        text,
                    );
                }
            }
        }
    }

    private onClickCallback(e: JQuery.ClickEvent) {
        this.isOutputCurrentSelection = this.contentRoot[0].contains(e.target);
    }

    private onKeydownCallback(e: JQuery.KeyDownEvent) {
        if (this.isOutputCurrentSelection && e.ctrlKey && e.key === 'a') {
            e.preventDefault();
            this.selectAll();
        }
    }

    private selectAll() {
        const range = document.createRange();
        range.selectNode(this.contentRoot[0]);
        const selection = window.getSelection();
        if (selection !== null) {
            selection.removeAllRanges();
            selection.addRange(range);
        }
    }

    override getInitialHTML(): string {
        return $('#compiler-output').html();
    }

    override registerButtons(state: OutputState & PaneState) {
        this.wrapButton = this.domRoot.find('.wrap-lines');
        this.ansiColoursButton = this.domRoot.find('.ansi-colours');
        this.selectAllButton = this.domRoot.find('.select-all');
        this.wrapTitle = this.wrapButton.prop('title');
        this.ansiColoursTitle = this.ansiColoursButton.prop('title') ?? 'Ansi colours';
        // TODO: Would be nice to be able to get rid of this cast
        this.options = new Toggles(this.domRoot.find('.options'), state as unknown as Record<string, boolean>);
    }

    override registerCallbacks() {
        this.options.on('change', this.onOptionsChange.bind(this));
        this.eventHub.on('compiling', this.onCompiling, this);
        this.eventHub.on('revealOutput', this.onRevealOutput, this);
        this.selectAllButton.on('click', this.onSelectAllButton.bind(this));

        this.clickCallback = e => {
            this.onClickCallback(e);
        };

        this.keydownCallback = e => {
            this.onKeydownCallback(e);
        };

        $(document).on('click', this.clickCallback);
        // domRoot is not sufficient here
        $(document).on('keydown', this.keydownCallback);
    }

    onOptionsChange() {
        const options = this.getEffectiveOptions();
        const ansiColours = options.ansiColours ?? true;
        this.contentRoot.toggleClass('wrap', options.wrap);
        this.wrapButton.prop('title', '[' + (options.wrap ? 'ON' : 'OFF') + '] ' + this.wrapTitle);
        if (this.ansiColoursButton.length > 0) {
            this.ansiColoursButton.prop('title', '[' + (ansiColours ? 'ON' : 'OFF') + '] ' + this.ansiColoursTitle);
        }
        this.renderer?.setAnsiColours(ansiColours);
        this.updateState();
    }

    getEffectiveOptions() {
        return this.options.get();
    }

    override resize() {
        const rootHeight = this.domRoot.height();
        const toolbarHeight = updateAndCalcTopBarHeight(this.domRoot, this.optionsToolbar, this.hideable);
        if (rootHeight && toolbarHeight) {
            this.contentRoot.height(rootHeight - toolbarHeight - 5);
        }
    }

    override getCurrentState() {
        const parent = super.getCurrentState();
        const state = {
            ...this.getEffectiveOptions(),
            ...parent,
        };
        this.fontScale.addState(state);
        return state as any;
    }

    public clear(): void {
        this.renderer.clear();
    }

    public onCompileStreamChunk(chunk: string): void {
        this.renderer.appendChunk(chunk);
    }

    public finishStream(): void {
        this.renderer.finishStream();
    }

    addOutputLines(result: CompilationResult) {
        // When MS upgrade to a server version later than Nov 11, 2022 (the merge of PR #4278)
        // the `undefined` check can be removed.
        const stdout = (result.stdout as any) !== undefined ? result.stdout : [];
        const stderr = result.stderr;
        for (const obj of stdout.concat(stderr)) {
            const lineNumber = obj.tag ? obj.tag.line : obj.line;
            const columnNumber = obj.tag ? obj.tag.column : -1;
            if (obj.text === '') {
                this.renderer.appendLine('');
            } else {
                this.add(obj.text, lineNumber, columnNumber, obj.tag?.file, obj.tag?.fixes);
            }
        }
    }

    onRevealOutput(compilerId: number) {
        if (this.compilerInfo.compilerId === compilerId) this.hub.activateTabForContainer(this.container);
    }

    onCompiling(compilerId: number) {
        if (this.compilerInfo.compilerId === compilerId) {
            this.setCompileStatus(true);
        }
    }

    override onCompileResult(compilerId: number, compiler: CompilerInfo, result: CompilationResult) {
        if (compilerId !== this.compilerInfo.compilerId) return;
        this.compilerInfo.compilerName = compiler.name;

        this.clear();

        if (result.buildsteps) {
            for (const step of result.buildsteps) {
                this.add(returnCodeText(`Step ${step.step} returned`, step));
                this.addOutputLines(step);
            }
        } else {
            this.addOutputLines(result);
            if (!result.networkError) {
                if (!result.execResult) {
                    this.add(returnCodeText('Compiler returned', result));
                } else {
                    this.add(returnCodeText('ASM generation compiler returned', result));
                    if (result.execResult.buildResult) {
                        this.addOutputLines(result.execResult.buildResult);
                        this.add(returnCodeText('Execution build compiler returned', result.execResult.buildResult));
                    }
                }
            }
        }

        if (result.execResult) {
            if (result.execResult.didExecute || result.didExecute) {
                this.add(returnCodeText('Program returned', result.execResult));
            }

            if (result.execResult.stderr.length || result.execResult.stdout.length) {
                this.renderer.resetAnsiState();
                for (const obj of result.execResult.stderr) {
                    this.programOutput(obj.text, true);
                }

                this.renderer.resetAnsiState();
                for (const obj of result.execResult.stdout) {
                    this.programOutput(obj.text, false);
                }
            }
        }

        this.renderer.flush();
        this.setCompileStatus(false);
        this.updateTitle();
    }

    override onCompiler(
        compilerId: number,
        compiler: CompilerInfo | null,
        options: string,
        editorId: number,
        treeId: number,
    ) {}

    programOutput(msg: string, isStderr = false) {
        const lineOpts: LineRenderOptions = {
            extraClass: 'program-exec-output',
            defaultColorClass: isStderr ? 'ce-program-stderr' : undefined,
            linkWholeLine: false,
        };
        this.renderer.appendLine(msg, lineOpts);
    }

    getEditorIdByFilename(filename: string) {
        if (this.compilerInfo.treeId) {
            const tree = this.hub.getTreeById(this.compilerInfo.treeId);
            if (tree) {
                return tree.multifileService.getEditorIdByFilename(filename);
            }
            return false;
        }
    }

    emitEditorLinkLine(lineNum: number, column: number, filename: string, goto: boolean) {
        if (this.compilerInfo.editorId) {
            this.eventHub.emit('editorLinkLine', this.compilerInfo.editorId, lineNum, column, column + 1, goto);
        } else if (filename) {
            const editorId = this.getEditorIdByFilename(filename);
            if (editorId) {
                this.eventHub.emit('editorLinkLine', editorId, lineNum, column, column + 1, goto);
            }
        }
    }

    emitEditorApplyQuickfix(filename: string, range: monaco.IRange, text: string | null): void {
        if (this.compilerInfo.editorId) {
            this.eventHub.emit('editorApplyQuickfix', this.compilerInfo.editorId, range, text);
        } else if (filename) {
            const editorId = this.getEditorIdByFilename(filename);
            if (editorId) {
                this.eventHub.emit('editorApplyQuickfix', editorId, range, text);
            }
        }
    }

    add(msg: string, lineNum?: number, column?: number, filename?: string, fixes?: Fix[]) {
        const linkWholeLine = Boolean(lineNum && column && filename);
        this.renderer.appendLine(msg, {
            lineNumber: lineNum,
            columnNumber: column,
            filename,
            fixes,
            linkWholeLine,
        });
    }

    override getDefaultPaneName() {
        return `Output of ${this.compilerInfo.compilerName}`;
    }

    override getPaneTag() {
        return `(Compiler #${this.compilerInfo.compilerId})`;
    }

    override onCompilerClose(id: number) {
        if (id === this.compilerInfo.compilerId) {
            // We can't immediately close as an outer loop somewhere in GoldenLayout is iterating over
            // the hierarchy. We can't modify while it's being iterated over.
            this.close();
            _.defer(() => {
                this.container.close();
            });
        }
    }

    override close() {
        this.renderer?.dispose();
        this.eventHub.emit('outputClosed', this.compilerInfo.compilerId);
        this.eventHub.unsubscribe();
        $(document).off('click', this.clickCallback);
        $(document).off('keydown', this.keydownCallback);
    }

    setCompileStatus(isCompiling: boolean) {
        this.contentRoot.toggleClass('compiling', isCompiling);
    }

    private onSelectAllButton(unused: JQuery.ClickEvent) {
        this.selectAll();
    }

    protected sendPrintData() {
        this.eventHub.emit(
            'printdata',

            `<h1>Output Pane: ${escapeHTML(this.getPaneName())}</h1>` +
                `<code>${escapeHTML(this.contentRoot[0].textContent ?? '')}</code>`,
        );
    }
}
