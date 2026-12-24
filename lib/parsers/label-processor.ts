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
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

import {AsmResultLabel, ParsedAsmResultLine} from '../../types/asmresult/asmresult.interfaces.js';
import type {AsmParser} from './asm-parser.js';

class FindLabelsState {
    public labelsUsed = new Set<string>();
    public weakUsages = new Map<string, Set<string>>();
    public currentLabelSet: string[] = [];
    public inLabelGroup = false;
    public inCustomAssembly = 0;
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

/** Finds the labels a parser's asm uses, going by that parser's patterns. */
export class LabelProcessor {
    constructor(private readonly parser: AsmParser) {}

    getLabelFind(asmLines: string[]): RegExp {
        const isMips = asmLines.some(line => this.parser.mipsLabelDefinition.test(line));
        return isMips ? this.parser.labelFindMips : this.parser.labelFindNonMips;
    }

    getUsedLabelsInLine(line: string): AsmResultLabel[] {
        const labelsInLine: AsmResultLabel[] = [];

        // Strip any comments
        const instruction = line.split(this.parser.commentRe, 1)[0];

        // Remove the instruction
        const params = instruction.replace(this.parser.instructionRe, '');

        const removedCol = instruction.length - params.length + 1;
        params.replace(this.parser.identifierFindRe, (symbol, target, index) => {
            const startCol = removedCol + index;
            const label: AsmResultLabel = {
                name: symbol,
                range: {
                    startCol: startCol,
                    endCol: startCol + symbol.length,
                },
            };
            if (target !== symbol) label.target = target;
            labelsInLine.push(label);
            return symbol;
        });

        return labelsInLine;
    }

    removeLabelsWithoutDefinition(asm: ParsedAsmResultLine[], labelDefinitions: Record<string, number>) {
        for (const obj of asm) {
            if (obj.labels) {
                obj.labels = obj.labels.filter(label => labelDefinitions[label.target || label.name]);
            }
        }
    }

    private updateAssemblyContext(line: string, state: FindLabelsState): void {
        const trimmedLine = line.trim();
        if (this.parser.startAppBlock.test(trimmedLine) || this.parser.startAsmNesting.test(trimmedLine)) {
            state.inCustomAssembly++;
        } else if (this.parser.endAppBlock.test(trimmedLine) || this.parser.endAsmNesting.test(trimmedLine)) {
            state.inCustomAssembly--;
        } else if (this.parser.startBlock.test(line)) {
            state.inFunction = true;
        } else if (this.parser.endBlock.test(line)) {
            state.inFunction = false;
            state.currentLabelSet = [];
        } else if (this.parser.cudaBeginDef.test(line)) {
            state.inNvccCode = true;
        } else {
            state.inVLIWpacket = this.parser.checkVLIWpacket(line, state.inVLIWpacket);
        }
    }

    private preprocessLine(originalLine: string, state: FindLabelsState): string {
        return state.inCustomAssembly > 0
            ? this.parser.fixLabelIndentation(originalLine)
            : this.parser.fixLocalLabelIndentation(originalLine);
    }

    private processLabelDefinition(line: string, state: FindLabelsState): void {
        const match = line.match(this.parser.labelDef);
        if (match) {
            state.enterLabelGroup(match[1]);
        } else if (state.inLabelGroup) state.exitLabelGroup();
    }

    private processGlobalWeakDefinitions(line: string, state: FindLabelsState): void {
        const match =
            line.match(this.parser.definesGlobal) ??
            line.match(this.parser.definesWeak) ??
            line.match(this.parser.cudaBeginDef);
        if (match) state.labelsUsed.add(match[1]);

        const definesAlias = line.match(this.parser.definesAlias);
        if (definesAlias) state.definingAlias = definesAlias[1];
    }

    private processLabelUsages(
        line: string,
        state: FindLabelsState,
        filterDirectives: boolean,
        labelFind: RegExp,
    ): void {
        const definesFunction = line.match(this.parser.definesFunction);
        if (!definesFunction && (!line || line[0] === '.')) return;

        const match = this.findLabelsInLine(line, labelFind);
        if (match.length === 0) return;

        const isDataDefinition = this.parser.dataDefn.test(line);
        if (
            !filterDirectives ||
            definesFunction ||
            this.parser.hasOpcode(line, state.inNvccCode, state.inVLIWpacket) ||
            (isDataDefinition && state.inFunction)
        ) {
            for (const label of match) state.labelsUsed.add(label);
        } else if (isDataDefinition) {
            for (const currentLabel of state.currentLabelSet) {
                for (const label of match) state.markWeak(currentLabel, label);
            }
        }
    }

    /**
     * Names of the labels this line refers to. A GNU as numeric local label is defined as `1:` and
     * referred to as `1f` or `1b`, which the label finders do not match because they only accept
     * names starting with a letter, a dot or an underscore. Those references name the label `1`.
     */
    private findLabelsInLine(line: string, labelFind: RegExp): string[] {
        const labels = line.match(labelFind) ?? [];
        const localRefs = line.match(this.parser.numericLocalLabelRef);
        if (!localRefs) return labels;
        return [...labels, ...localRefs.map(ref => ref.slice(0, -1))];
    }

    private resolveWeakUsages(state: FindLabelsState): void {
        const recurseMarkUsed = (label: string) => {
            state.labelsUsed.add(label);
            const usages = state.weakUsages.get(label);
            if (!usages) return;
            for (const nowUsed of usages) {
                if (!state.labelsUsed.has(nowUsed)) recurseMarkUsed(nowUsed);
            }
        };

        // Create a snapshot of labelsUsed to avoid processing labels added during recursion
        for (const label of new Set(state.labelsUsed)) recurseMarkUsed(label);
    }

    findUsedLabels(asmLines: string[], filterDirectives: boolean): Set<string> {
        const state = new FindLabelsState();
        const labelFind = this.getLabelFind(asmLines);

        for (const originalLine of asmLines) {
            this.updateAssemblyContext(originalLine, state);
            const line = this.preprocessLine(originalLine, state);

            this.processLabelDefinition(line, state);
            this.processGlobalWeakDefinitions(line, state);
            this.processLabelUsages(line, state, filterDirectives, labelFind);
        }

        this.resolveWeakUsages(state);
        return state.labelsUsed;
    }
}
