// Copyright (c) 2022, Compiler Explorer Authors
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

export type Link = {
    text: string;
    url: string;
};

export type Fix = {
    title: string;
    edits: MessageWithLocation[];
};

export type MessageWithLocation = {
    line?: number;
    column?: number;
    file?: string;
    text: string;
    endline?: number;
    endcolumn?: number;
};

/**
 * The severity CE reports for a diagnostic in its compilation results. This is CE's own scale, not Monaco's
 * `MarkerSeverity` (whose values differ), so the editor converts it before marking anything.
 */
export enum DiagnosticSeverity {
    Note = 1,
    Warning = 2,
    Error = 3,
}

export type ResultLineTag = MessageWithLocation & {
    severity: DiagnosticSeverity;
    link?: Link;
    flow?: MessageWithLocation[];
    fixes?: Fix[];
};

export type ResultLineSource = {
    file: string | null;
    line: number;
    mainsource?: boolean;
};

export type ResultLine = {
    text: string;
    tag?: ResultLineTag;
    source?: ResultLineSource;
    line?: number; // todo: this should not exist
};

export type AstSourcePoint = {
    line: number | null; // Null only for malformed locations
    col: number | null; // Ditto
};

// The source an AST node spans, from the start of its first token to the start of its last
export type AstSourceRange = {
    from: AstSourcePoint;
    to: AstSourcePoint;
};

export type AstResultLine = {
    text: string;
    source?: AstSourceRange;
};
