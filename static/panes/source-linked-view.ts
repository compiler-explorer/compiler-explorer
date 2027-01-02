// Copyright (c) 2027, Compiler Explorer Authors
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

import {AsmResultSource} from '../../types/asmresult/asmresult.interfaces.js';
import {AstSourceRange, ResultLine} from '../../types/resultline/resultline.interfaces.js';
import {applyColours} from '../colour.js';
import {MonacoPane} from './pane.js';

/** Where in the editor a line of a listing came from. Columns are null when the compiler didn't give them. */
export type SourceSpan = AstSourceRange;

/** The span of a listing line that came from a single place in the source. */
export function spanOfPoint(line: number, col?: number): SourceSpan {
    const point = {line, col: col ?? null};
    return {from: point, to: point};
}

/** The span of a listing line whose source has a null file when it is the user's own. */
export function spanOfOwnSource(source: AsmResultSource | null | undefined): SourceSpan | undefined {
    if (source?.file !== null || source.line === null) return undefined;
    return spanOfPoint(source.line, source.column);
}

/**
 * A read-only pane listing compiler output whose lines know which source line they came from. Lines have the colours of
 * the source they came from, and hovering a line here, in the editor or in another pane highlights the related lines.
 */
export abstract class SourceLinkedView<L extends Pick<ResultLine, 'text'>, S> extends MonacoPane<
    monaco.editor.IStandaloneCodeEditor,
    S
> {
    protected listing: L[] = [];
    private srcColours?: Record<number, number>;
    private colourScheme?: string;
    private linkedFadeTimeoutId: NodeJS.Timeout | null = null;
    // TODO: eliminate deprecated deltaDecorations monaco API
    protected readonly decorations: Record<string, monaco.editor.IModelDeltaDecoration[]> = {};
    private previousDecorations: string[] = [];

    /** Where in the editor a line came from, or undefined if it came from another file or from nowhere. */
    protected abstract sourceSpan(line: L): SourceSpan | undefined;

    override registerCallbacks(): void {
        const onMouseMove = _.throttle(this.onMouseMove.bind(this), 50);
        this.editor.onMouseMove(event => onMouseMove(event));

        const onDidChangeCursorSelection = _.throttle(this.onDidChangeCursorSelection.bind(this), 500);
        this.editor.onDidChangeCursorSelection(event => onDidChangeCursorSelection(event));

        this.eventHub.on('colours', this.onColours, this);
        this.eventHub.on('panesLinkLine', this.onPanesLinkLine, this);
    }

    protected addScrollToSourceAction(): void {
        this.editor.addAction({
            id: 'viewsource',
            label: 'Scroll to source',
            keybindings: [monaco.KeyMod.CtrlCmd | monaco.KeyCode.F10],
            contextMenuGroupId: 'navigation',
            contextMenuOrder: 1.5,
            run: editor => {
                const position = editor.getPosition();
                if (position === null) return;
                const sourceLine = this.sourceSpanAt(position.lineNumber)?.from.line;
                if (sourceLine && this.compilerInfo.editorId != null) {
                    this.eventHub.emit('editorLinkLine', this.compilerInfo.editorId, sourceLine, -1, -1, true);
                }
            },
        });
    }

    /** Shows a new listing, or the given message if it's empty. */
    protected showListing(listing: L[], emptyMessage: string): void {
        this.listing = listing;
        this.editor.getModel()?.setValue(listing.length ? listing.map(line => line.text).join('\n') : emptyMessage);

        this.restoreSelectionOnFirstResults();
        this.applySourceColours();
    }

    private sourceSpanAt(lineNumber: number): SourceSpan | undefined {
        const line = this.listing[lineNumber - 1];
        return line && this.sourceSpan(line);
    }

    onColours(editorId: number, srcColours: Record<number, number>, scheme: string): void {
        if (editorId !== this.compilerInfo.editorId) return;
        this.srcColours = srcColours;
        this.colourScheme = scheme;
        this.applySourceColours();
    }

    /**
     * Gives each line the colour of the first coloured source line it came from. Colours can arrive before the listing
     * they belong to, and showing a new listing drops the existing ones, so this runs on both occasions.
     */
    private applySourceColours(): void {
        if (!this.srcColours || !this.colourScheme) return;

        const listingColours: Record<number, number> = {};
        for (const [index, line] of this.listing.entries()) {
            const span = this.sourceSpan(line);
            if (!span?.from.line || !span.to.line || span.to.line >= span.from.line + 100) continue;
            for (let sourceLine = span.from.line; sourceLine <= span.to.line; ++sourceLine) {
                const colour = this.srcColours[sourceLine - 1];
                if (colour !== undefined) {
                    listingColours[index] = colour;
                    break;
                }
            }
        }
        applyColours(listingColours, this.colourScheme, this.editorDecorations);
    }

    onMouseMove(event: monaco.editor.IEditorMouseEvent): void {
        if (event.target.position === null || this.settings.hoverShowSource !== true) return;

        this.clearLinkedLines();
        const {lineNumber} = event.target.position;
        if (lineNumber <= this.listing.length) this.linkHoveredSource(this.sourceSpanAt(lineNumber));
    }

    /**
     * Highlights the source of the line under the mouse in the editor and the other panes, or clears their highlights
     * if there is no span. The compiler pane only responds if it's also given the id of the editor the line is in.
     */
    protected linkHoveredSource(span: SourceSpan | undefined, panesEditorId?: number): void {
        if (this.compilerInfo.editorId == null) return;

        const line = span?.from.line ?? -1;
        let colBegin = -1;
        let colEnd = -1;
        // Columns only make sense when the whole span is on one line.
        if (span?.from.line === span?.to.line && span?.from.col && span.to.col) {
            colBegin = span.from.col;
            colEnd = span.to.col;
        }

        this.eventHub.emit('editorLinkLine', this.compilerInfo.editorId, line, colBegin, colEnd, false);
        this.eventHub.emit(
            'panesLinkLine',
            this.compilerInfo.compilerId,
            line,
            colBegin,
            colEnd,
            false,
            this.getPaneName(),
            panesEditorId,
        );
    }

    onPanesLinkLine(
        compilerId: number,
        sourceLine: number,
        colBegin: number,
        colEnd: number,
        revealLine: boolean,
        sender: string,
    ): void {
        if (compilerId !== this.compilerInfo.compilerId) return;

        const isFromAnotherPane = sender !== this.getPaneName();
        const linkedLines: number[] = [];
        const directlyLinkedLines: number[] = [];
        for (const [index, line] of this.listing.entries()) {
            const span = this.sourceSpan(line);
            if (span?.from.line == null || span.to.line == null) continue;
            if (sourceLine < span.from.line || span.to.line < sourceLine) continue;
            linkedLines.push(index + 1);
            if (isFromAnotherPane && this.isDirectlyLinked(span, colBegin, colEnd)) directlyLinkedLines.push(index + 1);
        }

        if (revealLine && linkedLines[0]) this.editor.revealLineInCenter(linkedLines[0]);

        this.decorations.linkedCode = [
            ...linkedLines.map(line => ({
                range: new monaco.Range(line, 1, line, 1),
                options: {
                    isWholeLine: true,
                    linesDecorationsClassName: 'linked-code-decoration-margin',
                    className: isFromAnotherPane ? 'linked-code-decoration-line' : '',
                },
            })),
            ...directlyLinkedLines.map(line => ({
                range: new monaco.Range(line, 1, line, 1),
                options: {isWholeLine: true, inlineClassName: 'linked-code-decoration-column'},
            })),
        ];

        if (!this.settings.indefiniteLineHighlight) {
            if (this.linkedFadeTimeoutId !== null) clearTimeout(this.linkedFadeTimeoutId);
            this.linkedFadeTimeoutId = setTimeout(() => {
                this.clearLinkedLines();
                this.linkedFadeTimeoutId = null;
            }, 5000);
        }
        this.updateDecorations();
    }

    /** Whether a span on the linked line also overlaps the linked columns. A span over several lines never does. */
    protected isDirectlyLinked(span: SourceSpan, colBegin: number, colEnd: number): boolean {
        const {from, to} = span;
        return from.line === to.line && !!from.col && !!to.col && colBegin <= to.col && from.col <= colEnd;
    }

    protected updateDecorations(): void {
        this.previousDecorations = this.editor.deltaDecorations(
            this.previousDecorations,
            Object.values(this.decorations).flat(),
        );
    }

    private clearLinkedLines(): void {
        this.decorations.linkedCode = [];
        this.updateDecorations();
    }

    override close(): void {
        if (this.linkedFadeTimeoutId !== null) clearTimeout(this.linkedFadeTimeoutId);
        this.eventHub.unsubscribe();
        this.editor.dispose();
    }
}
