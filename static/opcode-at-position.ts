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

import type {editor} from 'monaco-editor';

import type {TokenLike} from './register-tooltips.js';

/**
 * The opcode at the (1-based) column, or ending just before it, if there is one: a word in a token of one of the given
 * types. Monaco's own idea of a word ends at a dot, but an opcode can contain them (e.g. RISC-V's sext.w), so this goes
 * by the token.
 */
export function findOpcode(
    tokens: TokenLike[],
    lineContent: string,
    column: number,
    keywordTypes: string[],
): editor.IWordAtPosition | null {
    for (const {offset, type} of tokens) {
        if (!keywordTypes.includes(type)) continue;
        // One that starts with a dot is a directive
        const word = /^\w[\w.]*/.exec(lineContent.substring(offset))?.[0];
        if (!word) continue;
        const startColumn = offset + 1;
        const endColumn = startColumn + word.length;
        if (startColumn <= column && column <= endColumn) return {word, startColumn, endColumn};
    }
    return null;
}
