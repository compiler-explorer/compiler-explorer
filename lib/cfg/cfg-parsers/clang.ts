// Copyright (c) 2023, Compiler Explorer Authors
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

import _ from 'underscore';

import type {ResultLine} from '../../../types/resultline/resultline.interfaces.js';
import {AssemblyLine, BaseCFGParser} from './base.js';

// LLVM's name for a basic block: `.LBB0_2`, without the dot on macOS and 32-bit Windows, or `$BB0_2` on MIPS o32
const blockLabel = /(?:\.?L|\$)BB\d+_\d+/;
const blockLabelDefinition = new RegExp(`^${blockLabel.source}:`);
// Comment-only lines and comments after a label colon start with `#`, `//` or `;`; other inline comments
// follow whitespace and require whitespace or end-of-line after `#`/`##` so ARM immediates (`#0`, `#0x10`,
// `#:lo12:`), Hexagon extended immediates (`##123456`), and PTX statement-ending `;` are kept.
const commentStart = /(?:(?:^|(?<=:))\s*(?:#|\/\/|;)|(?<=\s)(?:##?(?=\s|$)|\/\/|;)).*$/;

export class ClangCFGParser extends BaseCFGParser {
    static override get key() {
        return 'clang';
    }

    static hasBlockLabels(asm: AssemblyLine[]) {
        return asm.some(line => blockLabelDefinition.test(line.text));
    }

    protected override isLocalLabelOrDirective(text: string) {
        return blockLabelDefinition.test(text) || super.isLocalLabelOrDirective(text);
    }

    override filterData(assembly: ResultLine[]) {
        const isCode = (x: ResultLine) =>
            x?.text && (x.source !== null || blockLabelDefinition.test(x.text) || this.isFunctionName(x));

        const removeComments = (x: ResultLine) => {
            x.text = x.text.replace(commentStart, '').trimEnd();
            return x;
        };

        return this.filterTextSection(assembly)
            .map(_.clone)
            .filter(isCode)
            .map(removeComments)
            .filter(x => x.text.length > 0);
    }

    override extractJmpTargetName(inst: string) {
        return inst.match(blockLabel) + ':';
    }
}
