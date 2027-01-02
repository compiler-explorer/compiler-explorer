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

import {AssemblyLine, BaseCFGParser} from './base.js';

// Intel's classic compilers (icc, icpc and ifort) name a basic block `..B1.3`
const blockLabel = /\.\.B\d+\.\d+/;
const blockLabelDefinition = new RegExp(`^${blockLabel.source}:`);
// The label of a function's first block, unless something jumps back to it: `..B1.1:    # Preds ..B1.0`
const entryLabel = /# Preds \.\.B\d+\.0$/;

export class IccCFGParser extends BaseCFGParser {
    static override get key() {
        return 'icc';
    }

    static hasBlockLabels(asm: AssemblyLine[]) {
        return asm.some(line => blockLabelDefinition.test(line.text));
    }

    // Every line ends in a comment, e.g. `jle       ..B1.9        # Prob 10%                      #5.25`
    override filterData(assembly: AssemblyLine[]) {
        return this.filterTextSection(assembly)
            .filter(line => blockLabelDefinition.test(line.text) || this.isFunctionName(line))
            .filter(line => !entryLabel.test(line.text))
            .map(line => ({...line, text: line.text.replace(/\s*#.*$/, '')}))
            .filter(line => line.text.length > 0);
    }

    override extractJmpTargetName(inst: string) {
        return inst.match(blockLabel) + ':';
    }
}
