// Copyright (c) 2025, Compiler Explorer Authors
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
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

import {AsmResultSource, ParsedAsmResultLine} from '../../types/asmresult/asmresult.interfaces.js';

/** Everything the parser keeps track of while it reads one compiler's text output. */
export class ParsingState {
    readonly asm: ParsedAsmResultLine[] = [];
    readonly labelDefinitions: Record<string, number> = {};

    source: AsmResultSource | null = null;
    /** Whether anything so far in this block came from the user's own source. */
    seenOwnSource = false;
    prevLabel = '';
    prevLabelIsUserFunction = false;

    mayRemovePreviousLabel = true;
    keepInlineCode = false;
    inNvccDef = false;
    inNvccCode = false;
    inVLIWpacket = false;
    inMachODebugInfo = false;
    customAssemblyDepth = 0;

    constructor(
        readonly asmLines: string[],
        readonly labelsUsed: Set<string>,
        readonly files: Record<number, string>,
        readonly dontMaskFilenames: boolean,
    ) {}

    get inCustomAssembly(): boolean {
        return this.customAssemblyDepth > 0;
    }

    endBlock() {
        this.source = null;
        this.seenOwnSource = false;
        this.prevLabel = '';
    }
}

/** Everything the parser keeps track of while it looks for the labels that some text output uses. */
export class FindLabelsState {
    public labelsUsed = new Set<string>();
    public weakUsages = new Map<string, Set<string>>();
    public currentLabelSet: string[] = [];
    public inLabelGroup = false;
    public customAssemblyDepth = 0;
    public inFunction = false;
    public inNvccCode = false;
    public inVLIWpacket = false;
    public definingAlias: string | undefined;

    markWeak(fromLabel: string, toLabel: string): void {
        const usageSet = this.weakUsages.get(fromLabel) ?? new Set<string>();
        if (!this.weakUsages.has(fromLabel)) this.weakUsages.set(fromLabel, usageSet);
        usageSet.add(toLabel);
    }

    enterLabelGroup(label: string): void {
        if (this.inLabelGroup) {
            this.currentLabelSet.push(label);
        } else {
            this.currentLabelSet = [label];
        }
        this.inLabelGroup = true;

        if (this.definingAlias) {
            this.markWeak(this.definingAlias, label);
        }
    }

    exitLabelGroup(): void {
        this.inLabelGroup = false;
        this.definingAlias = undefined;
    }
}
