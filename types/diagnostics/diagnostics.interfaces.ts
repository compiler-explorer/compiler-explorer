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

import {DiagnosticSeverity} from '../resultline/resultline.interfaces.js';

export {DiagnosticSeverity};

/** 1-based source location span for a diagnostic, related note, or quickfix edit. */
export type DiagnosticLocation = {
    file?: string;
    line: number;
    column?: number;
    endLine?: number;
    endColumn?: number;
};

/** Secondary/related location (e.g. "previous declaration here", SARIF relatedLocation or codeFlow step). */
export type DiagnosticRelatedLocation = DiagnosticLocation & {
    message: string;
};

/** Text replacement edit for a quickfix, using 1-based line/column coordinates. */
export type DiagnosticFixEdit = DiagnosticLocation & {
    replacement: string;
};

export type DiagnosticFix = {
    title: string;
    edits: DiagnosticFixEdit[];
};

/** Optional rule / diagnostic identifier (e.g. `-Wunused-variable`, `E0382`, `C2065`, SARIF `ruleId`). */
export type DiagnosticCode = {
    value: string;
    /** Validated `https:` documentation URL when provided (e.g. SARIF `helpUri` or tool rule link). */
    url?: string;
};

/** How a diagnostic was extracted from compiler or tool output. */
export type DiagnosticOrigin = 'sarif' | 'stream' | 'problem-matcher' | 'legacy';

/**
 * Strongly-typed, streamable compiler/tool diagnostic aligned with SARIF 2.1.0,
 * VS Code Problem Matchers, and structured compiler JSON streams.
 */
export type Diagnostic = {
    severity: DiagnosticSeverity;
    message: string;
    location?: DiagnosticLocation;
    code?: DiagnosticCode;
    /** Producing compiler or tool name (e.g. `gcc`, `clang-tidy`, `rustc`, SARIF `tool.driver.name`). */
    source?: string;
    origin?: DiagnosticOrigin;
    related?: DiagnosticRelatedLocation[];
    fixes?: DiagnosticFix[];
    /** 0-based line index into the corresponding output stream when derived from line output. */
    lineIndex?: number;
};

/** Derived diagnostic counts grouped by severity. */
export type DiagnosticCounts = {
    errors: number;
    warnings: number;
    notes: number;
    total: number;
};

/**
 * Single pattern step in a VS Code-compatible Problem Matcher (`tasks.json` `problemMatcher.pattern`).
 * Capture group numbers are 1-based indices into `RegExpExecArray`.
 */
export type ProblemPattern = {
    regexp: string | RegExp;
    kind?: 'file' | 'location';
    file?: number;
    /** Combined location group (e.g. `line`, `line,col`, `line,col,endLine,endColumn`, `line:col`). */
    location?: number;
    line?: number;
    column?: number;
    endLine?: number;
    endColumn?: number;
    severity?: number;
    code?: number;
    message?: number;
    /** For multi-line matchers, repeats the final pattern across subsequent matching lines. */
    loop?: boolean;
};

export const PROBLEM_MATCHER_SEVERITIES = ['error', 'warning', 'info', 'note'] as const;
export type ProblemMatcherSeverity = (typeof PROBLEM_MATCHER_SEVERITIES)[number];

/**
 * Declarative VS Code-compatible Problem Matcher definition.
 * Supports both single-line (`ProblemPattern`) and multi-line (`ProblemPattern[]`) matchers.
 */
export type ProblemMatcher = {
    name?: string;
    owner?: string;
    severity?: ProblemMatcherSeverity;
    fileLocation?: 'absolute' | 'relative' | ['relative', string] | 'autoDetect';
    pattern: ProblemPattern | readonly ProblemPattern[];
};

/** JSON-serialisable pattern step (string `regexp`) for `.properties` config and `CompilerInfo`. */
export type SerializedProblemPattern = Omit<ProblemPattern, 'regexp'> & {
    regexp: string;
};

/** JSON-serialisable VS Code-compatible Problem Matcher definition. */
export type SerializedProblemMatcher = Omit<ProblemMatcher, 'pattern'> & {
    pattern: SerializedProblemPattern | SerializedProblemPattern[];
};

/**
 * Single validated entry in a compiler's `problemMatcher` configuration:
 * either a reference to a registered named matcher (e.g. `$gcc`, `$msCompile`, `$rustc`)
 * or an inline VS Code-compatible matcher definition.
 */
export type ProblemMatcherConfigEntry =
    | {kind: 'named'; name: string}
    | {kind: 'custom'; matcher: SerializedProblemMatcher};

/** Validated, JSON-serialisable problem matcher configuration stored on `CompilerInfo`. */
export type ProblemMatcherConfig = ProblemMatcherConfigEntry[];
