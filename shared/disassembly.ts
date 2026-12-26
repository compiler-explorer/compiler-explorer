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
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

// What the instructions in a disassembly by objdump or perf do to the flow of control.

/** Where control goes from an instruction: on to the next, nowhere, to a jump's target, or to either. */
export type Flow = 'on' | 'end' | 'always' | 'maybe';

/** What can come before an instruction, in the same text. */
export const PREFIXES = /^(?:(?:bnd|notrack|rep\w*|data16|addr32|[c-gs]s)\s+)+/;
const COMMENT = /\s+(?:# |\/\/).*$/;
const TARGET = /(?:^|[\s,])(?:0x)?([\da-f]+)(?:\s+<.*>)?$/;
// Between two pieces of code, to have the second start at a round address.
const PADDING = /^(?:(?:data16|addr32|[c-gs]s)\s+)*(?:nop\w*|int3)\b|^xchg\s+%?ax,\s*%?ax$/;

/** For x86, in either of its syntaxes, and AArch64. */
export function flowOf(text: string): Flow {
    const op = text.replace(PREFIXES, '').split(/[\s,]/, 1)[0];
    if (/^(?:jmpq?|b|br|braaz?|brabz?)$/.test(op)) return 'always';
    if (/^(?:j[a-z]+|loop\w*|bc?\.[a-z]+|cbn?z|tbn?z)$/.test(op)) return 'maybe';
    if (/^(?:ret[a-z]*|ud[0-9f][a-z]*|hlt|brk)$/.test(op)) return 'end';
    return 'on';
}

/** The address that a jump goes to, in hex, if it names one. */
export function jumpTarget(text: string): string | undefined {
    const operands = text
        .replace(PREFIXES, '')
        .replace(COMMENT, '')
        .trim()
        .replace(/^\S+\s*/, '');
    return TARGET.exec(operands)?.[1];
}

export function isPadding(text: string): boolean {
    return PADDING.test(text);
}
