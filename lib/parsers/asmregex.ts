// Copyright (c) 2018, Compiler Explorer Authors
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

import {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import * as utils from '../utils.js';

const QUOTE_CODE = 34; // "
const BACKSLASH_CODE = 92; // \

export class AsmRegex {
    protected labelDef: RegExp;

    constructor() {
        this.labelDef = /^(?:.proc\s+)?([\w$.@]+|"[\w$.@]+"):/i;
    }

    static squashHorizontalWhitespace(line: string, atStart: boolean): string {
        const parts: string[] = [];
        let pos = 0;
        let currentAtStart = atStart;

        while (pos < line.length) {
            const open = line.indexOf('"', pos);
            if (open === -1) break;

            let close = -1;
            let j = open + 1;
            while (j < line.length) {
                const ch = line.charCodeAt(j);
                if (ch === BACKSLASH_CODE) {
                    j += 2;
                } else if (ch === QUOTE_CODE) {
                    close = j;
                    break;
                } else {
                    j++;
                }
            }
            // If no unescaped closing quote exists after `open`, every subsequent `"` is part of an
            // escaped `\"` pair, so no later position can begin a valid quoted string either.
            if (close === -1) break;

            parts.push(utils.squashHorizontalWhitespace(line.slice(pos, open), currentAtStart));
            parts.push(line.slice(open, close + 1));
            pos = close + 1;
            currentAtStart = false;
        }

        if (parts.length === 0) {
            return utils.squashHorizontalWhitespace(line, atStart);
        }
        parts.push(utils.squashHorizontalWhitespace(line.slice(pos), currentAtStart));
        return parts.join('');
    }

    static filterAsmLine(line: string, filters: ParseFiltersAndOutputOptions): string {
        if (!filters.trim) return line;
        return AsmRegex.squashHorizontalWhitespace(line, true);
    }
}
