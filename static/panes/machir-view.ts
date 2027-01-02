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

import {ParsedAsmResultLine} from '../../types/asmresult/asmresult.interfaces.js';
import {CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import {CompilerInfo} from '../../types/compiler.interfaces.js';
import {extendConfig} from '../monaco-config.js';
import {MachIrState} from './machir-view.interfaces.js';
import {MonacoPaneState} from './pane.interfaces.js';
import {SourceLinkedView, SourceSpan, spanOfOwnSource} from './source-linked-view.js';

/**
 * The pane shows the MIRL that `--emit ir-opt` wrote, as the compiler wrote it.
 *
 * A line maps to the editor only when its position is in the user's own source, which the adapter marks with a null
 * file. A position in another file of the project, or in std, keeps its path and so links to nothing: the editor
 * holds one file, and a line number from a different one names a line the user never wrote.
 */
export class MachIr extends SourceLinkedView<ParsedAsmResultLine, MachIrState> {
    override initialize(state: MachIrState & MonacoPaneState): void {
        super.initialize(state);
        if (state.machIrOutput) {
            this.showMachIrResults(state.machIrOutput);
        }
        // announced only once built: the source editor answers requestSettings with colours synchronously
        this.eventHub.emit('machIrViewOpened', this.compilerInfo.compilerId);
        this.eventHub.emit('requestSettings');
    }

    override getInitialHTML(): string {
        return $('#machIr').html();
    }

    override createEditor(editorRoot: HTMLElement): void {
        this.editor = monaco.editor.create(
            editorRoot,
            extendConfig({
                language: 'mach-ir',
                readOnly: true,
                glyphMargin: true,
                lineNumbersMinChars: 3,
            }),
        );
    }

    override getPrintName() {
        return 'Mach IR Output';
    }

    override getDefaultPaneName(): string {
        return 'Mach IR Viewer';
    }

    override registerEditorActions(): void {
        this.addScrollToSourceAction();
    }

    override onCompileResult(compilerId: number, compiler: CompilerInfo, result: CompilationResult): void {
        if (this.compilerInfo.compilerId !== compilerId) return;
        if (result.machIrOutput) {
            this.showMachIrResults(result.machIrOutput);
        } else if (compiler.supportsMachIrView) {
            this.showMachIrResults([{text: '<No output>'}]);
        }
    }

    override onCompiler(
        compilerId: number,
        compiler: CompilerInfo | null,
        options: string,
        editorId?: number,
        treeId?: number,
    ): void {
        if (this.compilerInfo.compilerId === compilerId) {
            this.compilerInfo.compilerName = compiler ? compiler.name : '';
            this.compilerInfo.editorId = editorId;
            this.compilerInfo.treeId = treeId;
            this.updateTitle();
            if (compiler && !compiler.supportsMachIrView) {
                this.showMachIrResults([{text: '<Mach IR output is not supported for this compiler>'}]);
            }
        }
    }

    showMachIrResults(result: ParsedAsmResultLine[]): void {
        this.showListing(result, '<No Mach IR generated>');
    }

    protected override sourceSpan({source}: ParsedAsmResultLine): SourceSpan | undefined {
        return spanOfOwnSource(source);
    }

    override close(): void {
        super.close();
        this.eventHub.emit('machIrViewClosed', this.compilerInfo.compilerId);
    }
}
