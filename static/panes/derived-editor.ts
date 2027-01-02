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

import * as monaco from 'monaco-editor';
import _ from 'underscore';

import {unwrap} from '../../shared/assert.js';
import {
    CompilationRequest,
    CompilationResult,
    UpstreamRequest,
} from '../../types/compilation/compilation.interfaces.js';
import {CompilerInfo, canHandOn} from '../../types/compiler.interfaces.js';
import {Language, LanguageKey} from '../../types/languages.interfaces.js';
import * as colour from '../colour.js';
import {type DerivedEditorUpstream, EDITOR_COMPONENT_NAME, type NewPaneStart} from '../components.interfaces.js';
import {languagesService} from '../services/languages.service.js';
import {EditorState} from './editor.interfaces.js';
import {Editor, type ResultLineWithSourcePane} from './editor.js';
import {MonacoPaneState} from './pane.interfaces.js';

/** What a new pane on a compiler's output starts with: e.g. cppfront's needs its cpp2util.h, and C++20. */
export function handoffPaneStart(compiler: CompilerInfo): NewPaneStart {
    return {
        // Only when there are some: libraries in a new pane's state replace the language's defaults.
        libs: compiler.handoffLibraries?.length
            ? compiler.handoffLibraries.map(lib => ({name: lib.id, ver: lib.version}))
            : undefined,
        options: compiler.handoffOptions,
    };
}

export type DerivedEditorPaneState = EditorState & {upstream: DerivedEditorUpstream};

// A diagnostic of the upstream's source, marking the given line of an editor. Its columns are of the text the
// compiler saw, so it marks the whole line, and its fixes would edit that text.
function wholeLine({tag, ...rest}: ResultLineWithSourcePane, line: number): ResultLineWithSourcePane {
    return {
        ...rest,
        tag: {
            ...unwrap(tag),
            file: undefined,
            line,
            column: undefined,
            endline: undefined,
            endcolumn: undefined,
            fixes: undefined,
        },
    };
}

/**
 * A read-only editor whose source is the hand-off of an upstream compiler pane. Compilers and executors on it are
 * ordinary panes: they start with the libraries and options the upstream's output needs, and show the upstream's error
 * rather than compile while there's no hand-off.
 *
 * When the hand-off maps its lines to the upstream's source (cppfront's #line directives), the compilers on this editor
 * report lines of that source too. So lines to and from them are in the upstream source's numbering, and this editor
 * maps them to its own lines, and passes highlights and colours on between the upstream panes and its own. It also
 * passes its compilers' diagnostics of the upstream's source on to the upstream's source editor.
 */
export class DerivedEditor extends Editor {
    private upstream = 0;
    private upstreamOutput?: string;
    private upstreamName = '';
    private besideMain?: string;
    // Files the main one includes, which an ordinary editor can't hold.
    private filesBeside = false;
    // Shows demangled asm, while our panes analyse the mangled asm that the server compiles for them.
    private demangled = false;
    private upstreamEditorId = 0;
    private upstreamError?: string;
    private upstreamRequest?: UpstreamRequest;
    private handoffStart?: NewPaneStart;
    private lineSources?: {file: string; lines: (number | null)[]};
    private sourceColours: Record<number, number> = {};
    // The diagnostics passed on to the upstream's source editor, by owner, to move or take them back.
    private readonly passedOn = new Map<string, ResultLineWithSourcePane[]>();

    override get isDerived(): boolean {
        return true;
    }

    /** The compiler whose hand-off this takes: none for another output. */
    override get handoffCompiler(): number | undefined {
        return this.upstreamOutput === undefined || this.upstreamOutput === 'handoff' ? this.upstream : undefined;
    }

    override get displayedCompiler(): number | undefined {
        return this.upstreamOutput === 'displayed' ? this.upstream : undefined;
    }

    override get upstreamEditor(): number {
        return this.upstreamEditorId;
    }

    override initializeStateDependentProperties(state: MonacoPaneState & DerivedEditorPaneState): void {
        super.initializeStateDependentProperties(state);
        ({compiler: this.upstream, output: this.upstreamOutput} = unwrap(state.upstream));
        this.upstreamError = `Waiting for compiler #${this.upstream}`;
    }

    override initialize(state: MonacoPaneState & DerivedEditorPaneState): void {
        super.initialize(state);
        // Where no editor can be edited (an embedded read-only link, the mobile viewer), there's nothing to detach to.
        if (this.editor.getOption(monaco.editor.EditorOption.readOnly)) this.domRoot.find('.detach').remove();
        // Monaco hides diagnostics in a read-only editor unless told otherwise.
        this.editor.updateOptions({readOnly: true, renderValidationDecorations: 'on'});
        // The language is the upstream's to choose: it follows the hand-off's.
        this.selectize?.disable();
        this.domRoot.addClass('derived-editor');
        this.domRoot.find('.detach').on('click', () => this.detach());
    }

    /**
     * Replaces this with an ordinary editor holding its current text, e.g. to hand-edit generated C or keep a snapshot.
     * Our panes move to the new editor before this one closes, so closing it takes none of them with it.
     */
    detach(): void {
        const id = this.hub.nextEditorId();
        const state = {...this.getEditorState(), id};
        const item = this.container.parent;
        const stack = item.parent;
        stack.addChild(
            {type: 'component', componentName: EDITOR_COMPONENT_NAME, componentState: state},
            stack.contentItems.indexOf(item) + 1,
        );
        this.eventHub.emit('editorReplace', this.id, id);
        // Our panes' results are of the upstream's request, in its source's numbering: they compile the text now, even
        // when they don't compile on every change.
        if (!this.settings.compileOnChange) this.eventHub.emit('requestCompilation', id, false);
        this.container.close();
    }

    // Loading a file would write over the upstream's output, so there's no Save/Load button.
    override initLoadSaver(): void {
        this.domRoot.find('.load-save').remove();
    }

    override registerCallbacks(): void {
        super.registerCallbacks();
        this.eventHub.on('colours', this.onUpstreamColours, this);
        this.eventHub.on('panesLinkLine', this.onUpstreamPanesLinkLine, this);
        // Once the hub knows about this editor: the upstream has to compile again to hand on its output, and
        // findCompilers gets us its name and editor.
        this.container.on('open', () => {
            if (!this.unsupportedOutput()) this.eventHub.emit('derivedEditorOpen', this.upstream);
            this.eventHub.emit('findCompilers');
        });
        // A link naming a compiler that isn't in it would otherwise wait for good.
        const layout = this.container.layoutManager;
        const checkUpstream = () => {
            if (this.unsupportedOutput()) {
                this.showError(
                    `This link takes compiler #${this.upstream}'s ${this.upstreamOutput}, which isn't supported`,
                );
            } else if (!layout.root.getComponentsByName('compiler').some((c: {id: number}) => c.id === this.upstream)) {
                this.showError(`Compiler #${this.upstream} isn't open`);
            }
        };
        if (layout.isInitialised) checkUpstream();
        else layout.on('initialised', checkUpstream);
    }

    // A link from a newer site may take an output this one doesn't know.
    private unsupportedOutput(): boolean {
        return this.handoffCompiler === undefined && this.displayedCompiler === undefined;
    }

    override getUpstreamError(): string | undefined {
        return this.upstreamError;
    }

    // The server compiles the upstream's request (usually a cache hit) to get the source, so the hand-off isn't sent
    // back. That's our server even for a remote compiler: it passes the result on.
    override useUpstream(request: CompilationRequest): void {
        if (!this.upstreamRequest || this.upstreamError) return;
        request.source = '';
        request.options.compilerOptions.upstream = this.upstreamRequest;
    }

    override newPaneStart(): NewPaneStart | undefined {
        return this.handoffStart;
    }

    override updateState(): void {
        super.updateState();
        const {source, ...state} = this.container.getState();
        this.container.setState({...state, upstream: {compiler: this.upstream, output: this.upstreamOutput}});
    }

    override updateEditorCode(): void {
        if (this.upstreamError) this.setSource(`<${this.upstreamError}>`);
    }

    override getPaneName(): string {
        if (this.paneName) return this.paneName;
        return `${this.currentLanguage?.name} from ${this.upstreamName || 'compiler'} (Compiler #${this.upstream})`;
    }

    override onCompiler(compilerId: number, compiler: CompilerInfo | null, options: string, editorId: number): void {
        if (compilerId !== this.upstream) return;
        this.upstreamName = compiler?.name ?? '';
        this.handoffStart = compiler && this.handoffCompiler ? handoffPaneStart(compiler) : undefined;
        if (editorId !== this.upstreamEditorId) {
            const passedOn = [...this.passedOn];
            this.takeBackDiagnostics();
            this.upstreamEditorId = editorId;
            for (const [owner, output] of passedOn) this.passOn(owner, output);
        }
        this.updateTitle();
        if (!compiler) {
            this.showError(`Compiler #${this.upstream} has no compiler selected`);
            return;
        }
        // A hand-edited link could make a loop, where nothing ever compiles.
        let id = editorId;
        for (let hops = 0; id && hops <= this.hub.editors.length; hops++) {
            if (id === this.id) {
                this.showError('This editor is the source of its own compiler');
                return;
            }
            id = this.hub.getEditorById(id)?.upstreamEditor ?? 0;
        }
    }

    override onCompileResult(
        compilerId: number,
        compiler: CompilerInfo,
        result: CompilationResult,
        source?: string,
        language?: Language,
        request?: CompilationRequest,
    ): void {
        if (compilerId !== this.upstream) {
            super.onCompileResult(compilerId, compiler, result);
            if (compiler && this.ourCompilers[compilerId]) {
                this.passOnDiagnostics(
                    `${this.id} compiler ${compilerId}`,
                    this.getAllOutputAndErrors(result, compiler.name, compilerId),
                );
            }
            return;
        }
        // checkUpstream has said so.
        if (this.unsupportedOutput()) return;
        if (this.displayedCompiler) {
            this.onUpstreamDisplayed(compiler, result, request);
            return;
        }
        const handoff = result.handoff;
        if (!canHandOn(compiler)) {
            this.showError(`${compiler.name} can't hand on its output`);
        } else if (!handoff) {
            // A successful result without one is from a request sent before this editor opened: the one it asked for
            // follows. Otherwise the request itself failed.
            if (result.code !== 0) this.showError(`${compiler.name}'s compilation failed`);
        } else if ('error' in handoff) {
            this.showError(`${compiler.name}: ${handoff.error}`);
        } else if (!request) {
            this.showError(`${compiler.name}'s request is unknown`);
        } else {
            this.upstreamError = undefined;
            const {bypassCache, ...upstreamRequest} = request;
            // Our server can't compile a remote upstream, so our panes send its hand-off.
            this.upstreamRequest = compiler.remote ? undefined : upstreamRequest;
            this.lineSources = handoff.lineSources;
            // Our compilers also take the files beside the main one and link the units, so they have to compile again
            // when only those changed.
            const others = handoff.files.filter(file => file.filename !== handoff.mainFile);
            this.filesBeside = others.length > 0;
            const besideMain = JSON.stringify([others, handoff.extraUnitsDigest]);
            const besideChanged = besideMain !== this.besideMain;
            this.besideMain = besideMain;
            const source = handoff.files.find(file => file.filename === handoff.mainFile)?.contents ?? '';
            if (handoff.lang === this.currentLanguage?.id) {
                this.show(source, besideChanged);
            } else if (!(handoff.lang in languagesService.getLanguagesOrFail())) {
                this.showError(`${compiler.name} hands on ${handoff.lang}, which this site doesn't have`);
            } else {
                // A change of language like any editor's, so our compilers follow it. They get the new text with it.
                this.setSource(source);
                this.selectize?.setValue(handoff.lang, true);
                this.onLanguageChange(handoff.lang as LanguageKey);
                this.show(source, true);
            }
        }
    }

    // The asm as the upstream shows it, which any compiler has: our server takes it from the same request.
    private onUpstreamDisplayed(compiler: CompilerInfo, result: CompilationResult, request?: CompilationRequest): void {
        if (compiler.remote) {
            this.showError(`${compiler.name} compiles on another server, which this one can't take its asm from`);
        } else if (result.code !== 0) {
            this.showError(`${compiler.name}'s compilation failed`);
        } else if (!request) {
            this.showError(`${compiler.name}'s request is unknown`);
        } else {
            this.upstreamError = undefined;
            const {bypassCache, ...upstreamRequest} = request;
            this.upstreamRequest = {...upstreamRequest, output: 'displayed'};
            // A compiler with no demangler leaves its asm as it is, whatever the filter says.
            this.demangled = !!request.options.filters?.demangle && !!compiler.supportsDemangle;
            const asm = result.asm ?? [];
            this.show(typeof asm === 'string' ? asm : asm.map(line => line.text).join('\n'));
        }
    }

    private showError(error: string): void {
        this.takeBackDiagnostics();
        this.upstreamError = error;
        this.lineSources = undefined;
        this.besideMain = undefined;
        this.filesBeside = false;
        this.demangled = false;
        this.show(`<${error}>`);
    }

    private show(source: string, force = false): void {
        // A detached copy of an error message is no use to anyone, nor is one without the headers it includes, nor
        // demangled asm, which an analyser can't read.
        this.domRoot.find('.detach').prop('disabled', !!this.upstreamError || this.filesBeside || this.demangled);
        // Replacing the text, even with the same text, would drop the markers of our compilers' diagnostics.
        if (source !== this.getSource()) this.setSource(source);
        // Straight away: the text didn't come from typing, so there's nothing to wait for. The upstream compiled, so
        // ours follow it even when they don't compile on every change.
        if (this.maybeEmitChange(force) && !this.settings.compileOnChange) {
            this.eventHub.emit('requestCompilation', this.id, false);
        }
    }

    override onCompilerClose(compilerId: number): void {
        if (compilerId === this.upstream) {
            _.defer(() => {
                if (this.container?.parent && this.container.layoutManager?.isInitialised) this.container.close();
            });
        } else {
            if (this.ourCompilers[compilerId]) this.takeBackDiagnostics(`${this.id} compiler ${compilerId}`);
            super.onCompilerClose(compilerId);
        }
    }

    // Our compilers report the lines that came from the upstream's source under its name, in its numbering: mark each
    // line here that came from it.
    override collectOutputWidgets(output: ResultLineWithSourcePane[]) {
        const file = this.lineSources?.file;
        return super.collectOutputWidgets(
            output.flatMap(obj => {
                if (!file || obj.tag?.file !== file) return [obj];
                const lines = this.linesFrom(obj.tag.line ?? 0);
                if (lines.length === 0) return [_.omit(obj, 'tag')];
                return lines.map(line => wholeLine(obj, line));
            }),
        );
    }

    // The upstream's source is where the user fixes its lines, so our compilers' diagnostics of them go there too.
    private passOnDiagnostics(owner: string, output: ResultLineWithSourcePane[]): void {
        const file = this.lineSources?.file;
        const ofSource = file ? output.filter(obj => obj.tag?.file === file && obj.tag.line) : [];
        if (ofSource.length > 0)
            this.passOn(
                owner,
                ofSource.map(obj => wholeLine(obj, unwrap(obj.tag?.line))),
            );
        else this.takeBackDiagnostics(owner);
    }

    private passOn(owner: string, output: ResultLineWithSourcePane[]): void {
        this.passedOn.set(owner, output);
        this.eventHub.emit('diagnosticsForEditor', this.upstreamEditorId, owner, output);
    }

    private takeBackDiagnostics(owner?: string): void {
        for (const passed of owner ? [owner] : [...this.passedOn.keys()]) {
            if (this.passedOn.delete(passed))
                this.eventHub.emit('diagnosticsForEditor', this.upstreamEditorId, passed, []);
        }
    }

    // Diagnostics of our own lines, from a derived editor further down the chain: mark them, and pass on those of lines
    // that came from our upstream's source.
    override onDiagnosticsForEditor(editorId: number, owner: string, output: ResultLineWithSourcePane[]): void {
        super.onDiagnosticsForEditor(editorId, owner, output);
        if (editorId !== this.id) return;
        const lines = this.lineSources?.lines ?? [];
        const ofSource = output.flatMap(obj => {
            const line = lines[(obj.tag?.line ?? 0) - 1];
            return line ? [wholeLine(obj, line)] : [];
        });
        if (ofSource.length > 0) this.passOn(owner, ofSource);
        else this.takeBackDiagnostics(owner);
    }

    override onExecuteResponse(executorId: number, compiler: CompilerInfo, result: CompilationResult): void {
        super.onExecuteResponse(executorId, compiler, result);
        if (this.ourExecutors[executorId]) {
            this.passOnDiagnostics(
                `${this.id} executor ${executorId}`,
                this.executionOutput(executorId, compiler, result),
            );
        }
    }

    override onExecutorClose(id: number): void {
        if (this.ourExecutors[id]) this.takeBackDiagnostics(`${this.id} executor ${id}`);
        super.onExecutorClose(id);
    }

    override close(): void {
        this.takeBackDiagnostics();
        super.close();
    }

    /** The lines of this editor that came from the given line of the upstream's source. */
    private linesFrom(sourceLine: number): number[] {
        return (this.lineSources?.lines ?? []).flatMap((line, index) => (line === sourceLine ? [index + 1] : []));
    }

    // The first of them, as a cost shown at each would look like several.
    protected override lineOfSource(sourceLine: number): number | undefined {
        return this.lineSources ? this.linesFrom(sourceLine)[0] : sourceLine;
    }

    private linkOurCompilers(sourceLine: number, colBegin: number, colEnd: number, reveal: boolean): void {
        for (const id of Object.keys(this.ourCompilers)) {
            this.eventHub.emit(
                'panesLinkLine',
                Number(id),
                sourceLine,
                colBegin,
                colEnd,
                reveal,
                this.getPaneName(),
                this.id,
            );
        }
    }

    /**
     * Highlights the upstream source line here and in the upstream panes. When it came from this editor, also in our
     * compilers, revealing it there; otherwise revealing it here.
     */
    private linkSourceLine(sourceLine: number, reveal: boolean, fromHere: boolean): void {
        const lines = this.linesFrom(sourceLine);
        if (reveal && !fromHere && lines.length > 0) this.editor.revealLineInCenter(lines[0]);
        this.showLinkedCode(this.linkedLines(lines));
        this.eventHub.emit('editorLinkLine', this.upstreamEditorId, sourceLine, -1, -1, false);
        this.eventHub.emit(
            'panesLinkLine',
            this.upstream,
            sourceLine,
            -1,
            -1,
            false,
            this.getPaneName(),
            this.upstreamEditorId,
        );
        if (fromHere) this.linkOurCompilers(sourceLine, -1, -1, reveal);
    }

    override tryPanesLinkLine(line: number, column: number, reveal: boolean): void {
        if (!this.lineSources) {
            super.tryPanesLinkLine(line, column, reveal);
            return;
        }
        const sourceLine = this.lineSources.lines[line - 1];
        if (sourceLine) this.linkSourceLine(sourceLine, reveal, true);
    }

    // From the compilers on this editor, so the line is in the upstream source's numbering.
    override onEditorLinkLine(editorId: number, line: number, colBegin: number, colEnd: number, reveal: boolean): void {
        if (!this.lineSources || editorId !== this.id || line <= 0) {
            super.onEditorLinkLine(editorId, line, colBegin, colEnd, reveal);
            return;
        }
        this.linkSourceLine(line, reveal, false);
    }

    // From the upstream's source editor or the upstream compiler: pass it on to the compilers on this editor.
    private onUpstreamPanesLinkLine(
        compilerId: number,
        line: number,
        colBegin: number,
        colEnd: number,
        reveal: boolean,
        sender: string,
        editorId?: number,
    ): void {
        if (!this.lineSources || compilerId !== this.upstream || editorId !== this.upstreamEditorId) return;
        if (sender === this.getPaneName()) return;
        this.showLinkedCode(this.linkedLines(this.linesFrom(line)));
        this.linkOurCompilers(line, colBegin, colEnd, false);
    }

    private onUpstreamColours(editorId: number, colours: Record<number, number>): void {
        if (editorId !== this.upstreamEditorId || editorId === this.id) return;
        this.sourceColours = colours;
        this.numberUsedLines();
    }

    // Colour each line as the upstream colours its source line, and hand the same colours on.
    override numberUsedLines(): void {
        if (!this.lineSources) {
            super.numberUsedLines();
            return;
        }
        const colours: Record<number, number> = {};
        this.lineSources.lines.forEach((line, index) => {
            if (line && this.sourceColours[line - 1] !== undefined) colours[index] = this.sourceColours[line - 1];
        });
        colour.applyColours(colours, this.settings.colourScheme, this.editorDecorations);
        this.eventHub.emit('colours', this.id, this.sourceColours, this.settings.colourScheme);
    }
}
