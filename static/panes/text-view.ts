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
import _ from 'underscore';

import {CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import {CompilerInfo} from '../../types/compiler.interfaces.js';
import {ResultLine} from '../../types/resultline/resultline.interfaces.js';
import {extendConfig} from '../monaco-config.js';
import {MonacoPaneState} from './pane.interfaces.js';
import {MonacoPane} from './pane.js';

type TextViewName =
    | 'clangir'
    | 'clojureMacroExp'
    | 'gnatDebug'
    | 'gnatDebugTree'
    | 'haskellCmm'
    | 'haskellCore'
    | 'haskellStg'
    | 'leanC'
    | 'rustHir'
    | 'rustMacroExp'
    | 'rustMir'
    | 'yul';

export type TextViewState = Pick<CompilationResult, `${TextViewName}Output`>;

export type TextViewDescription = {
    /** The start of the name of the view's events and of its output in a compilation result. */
    name: TextViewName;
    /** What people see the output called. */
    title: string;
    templateId: string;
    language: string;
    supportedBy: keyof CompilerInfo;
};

/** A read-only editor showing one of a compiler's outputs as plain lines of text. */
export abstract class TextView<S extends TextViewState = TextViewState> extends MonacoPane<
    monaco.editor.IStandaloneCodeEditor,
    S
> {
    protected abstract readonly description: TextViewDescription;

    override initialize(state: S & MonacoPaneState): void {
        super.initialize(state);
        this.showOutput(state);
    }

    override getInitialHTML(): string {
        return $('#' + this.description.templateId).html();
    }

    override createEditor(editorRoot: HTMLElement): void {
        this.editor = monaco.editor.create(
            editorRoot,
            extendConfig({
                language: this.description.language,
                readOnly: true,
                glyphMargin: true,
                lineNumbersMinChars: 3,
            }),
        );
    }

    override getPrintName(): string {
        return `${this.description.title} Output`;
    }

    override getDefaultPaneName(): string {
        return `${this.description.title} Viewer`;
    }

    override registerCallbacks(): void {
        const throttleFunction = _.throttle(
            (event: monaco.editor.ICursorSelectionChangedEvent) => this.onDidChangeCursorSelection(event),
            500,
        );
        this.editor.onDidChangeCursorSelection(event => throttleFunction(event));
        this.eventHub.emit(`${this.description.name}ViewOpened`, this.compilerInfo.compilerId);
        this.eventHub.emit('requestSettings');
    }

    override onCompileResult(compilerId: number, compiler: CompilerInfo, result: CompilationResult): void {
        if (this.compilerInfo.compilerId !== compilerId) return;
        if (!this.showOutput(result) && compiler[this.description.supportedBy]) {
            this.showResults([{text: '<No output>'}]);
        }
    }

    override onCompiler(
        compilerId: number,
        compiler: CompilerInfo | null,
        options: string,
        editorId?: number,
        treeId?: number,
    ): void {
        if (this.compilerInfo.compilerId !== compilerId) return;
        this.compilerInfo.compilerName = compiler ? compiler.name : '';
        this.compilerInfo.editorId = editorId;
        this.compilerInfo.treeId = treeId;
        this.updateTitle();
        if (compiler && !compiler[this.description.supportedBy]) {
            this.showResults([{text: `<${this.description.title} output is not supported for this compiler>`}]);
        }
    }

    /** Shows this view's output, if there is any, and returns whether there was. */
    private showOutput(source: TextViewState): boolean {
        const output = source[`${this.description.name}Output`];
        if (!output) return false;
        this.showResults('output' in output ? output.output : output);
        return true;
    }

    protected showResults(result: ResultLine[]): void {
        this.editor
            .getModel()
            ?.setValue(result.length ? _.pluck(result, 'text').join('\n') : `<No ${this.description.title} generated>`);

        this.restoreSelectionOnFirstResults();
    }

    override close(): void {
        this.eventHub.unsubscribe();
        this.eventHub.emit(`${this.description.name}ViewClosed`, this.compilerInfo.compilerId);
        this.editor.dispose();
    }
}
