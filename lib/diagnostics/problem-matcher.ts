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

import {
    Diagnostic,
    DiagnosticLocation,
    DiagnosticSeverity,
    ProblemMatcher,
    ProblemPattern,
} from '../../types/diagnostics/diagnostics.interfaces.js';
import {filterEscapeSequences} from '../utils.js';
import {
    DiagnosticParseContext,
    DiagnosticStreamExtractor,
    MAX_DIAGNOSTIC_LINE_LENGTH,
    MAX_DIAGNOSTICS_PER_STREAM,
    mapSeverityName,
    normalizeDiagnosticFile,
} from './types.js';

type CompiledPattern = {
    pattern: ProblemPattern;
    regex: RegExp;
};

type PartialFields = {
    file?: string;
    line?: number;
    column?: number;
    endLine?: number;
    endColumn?: number;
    severity?: DiagnosticSeverity;
    code?: string;
    message?: string;
    lineIndex?: number;
};

type MatcherRunnerState = {
    matcher: ProblemMatcher;
    defaultSeverity: DiagnosticSeverity;
    patterns: CompiledPattern[];
    step: number;
    /** Fields captured by steps `0..patterns.length-2` (preserved across `loop: true` iterations). */
    prefixFields: PartialFields;
    /** Fields accumulated up through the current step. */
    currentFields: PartialFields;
};

function compilePattern(pattern: ProblemPattern): CompiledPattern {
    const regex =
        pattern.regexp instanceof RegExp
            ? new RegExp(pattern.regexp.source, pattern.regexp.flags.replace(/[gy]/g, ''))
            : new RegExp(pattern.regexp);
    return {pattern, regex};
}

function parsePositiveInt(value: string | undefined): number | undefined {
    if (!value) return undefined;
    const parsed = Number.parseInt(value.trim(), 10);
    return Number.isInteger(parsed) && parsed >= 1 ? parsed : undefined;
}

/**
 * Parses a VS Code Problem Matcher `location` capture group:
 * - `12` -> line 12
 * - `12,5` or `12:5` -> line 12, col 5
 * - `12,5,14,9` -> line 12 col 5 to line 14 col 9
 * - `12,5-14,9` or `12:5-14:9` -> line 12 col 5 to line 14 col 9
 * - `12,5-9` or `12:5-9` -> line 12 col 5 to line 12 col 9
 */
export function parseProblemLocation(raw: string): Omit<DiagnosticLocation, 'file'> | undefined {
    const cleaned = raw.trim().replace(/^[([ ]+|[)\] ]+$/g, '');
    if (!cleaned) return undefined;

    // 4-part comma or dash span: `line,col,endLine,endColumn` or `line,col-endLine,endColumn` or `line:col-endLine:endColumn`
    const fourPart = cleaned.match(/^(\d+)\s*[,:]\s*(\d+)\s*(?:,|-)\s*(\d+)\s*[,:]\s*(\d+)$/);
    if (fourPart) {
        const line = parsePositiveInt(fourPart[1]);
        if (!line) return undefined;
        return {
            line,
            column: parsePositiveInt(fourPart[2]),
            endLine: parsePositiveInt(fourPart[3]),
            endColumn: parsePositiveInt(fourPart[4]),
        };
    }

    // Same-line column range: `line,col-endCol` or `line:col-endCol`
    const sameLineSpan = cleaned.match(/^(\d+)\s*[,:]\s*(\d+)\s*-\s*(\d+)$/);
    if (sameLineSpan) {
        const line = parsePositiveInt(sameLineSpan[1]);
        if (!line) return undefined;
        return {
            line,
            column: parsePositiveInt(sameLineSpan[2]),
            endLine: line,
            endColumn: parsePositiveInt(sameLineSpan[3]),
        };
    }

    // Line and column: `line,col` or `line:col`
    const twoPart = cleaned.match(/^(\d+)\s*[,:]\s*(\d+)$/);
    if (twoPart) {
        const line = parsePositiveInt(twoPart[1]);
        if (!line) return undefined;
        return {
            line,
            column: parsePositiveInt(twoPart[2]),
        };
    }

    // Line only: `line`
    const onePart = cleaned.match(/^(\d+)$/);
    if (onePart) {
        const line = parsePositiveInt(onePart[1]);
        if (!line) return undefined;
        return {line};
    }

    return undefined;
}

function captureGroup(match: RegExpExecArray, index: number | undefined): string | undefined {
    if (index === undefined || index < 0 || index >= match.length) return undefined;
    const val = match[index];
    return typeof val === 'string' && val.length > 0 ? val : undefined;
}

function applyMatchToFields(
    base: PartialFields,
    pattern: ProblemPattern,
    match: RegExpExecArray,
    lineIndex: number,
): PartialFields {
    const next: PartialFields = {...base};
    if (next.lineIndex === undefined) {
        next.lineIndex = lineIndex;
    }

    const file = captureGroup(match, pattern.file);
    if (file !== undefined) next.file = file;

    const locationRaw = captureGroup(match, pattern.location);
    if (locationRaw !== undefined) {
        const loc = parseProblemLocation(locationRaw);
        if (loc) {
            next.line = loc.line;
            if (loc.column !== undefined) next.column = loc.column;
            if (loc.endLine !== undefined) next.endLine = loc.endLine;
            if (loc.endColumn !== undefined) next.endColumn = loc.endColumn;
        }
    }

    const line = parsePositiveInt(captureGroup(match, pattern.line));
    if (line !== undefined) next.line = line;

    const column = parsePositiveInt(captureGroup(match, pattern.column));
    if (column !== undefined) next.column = column;

    const endLine = parsePositiveInt(captureGroup(match, pattern.endLine));
    if (endLine !== undefined) next.endLine = endLine;

    const endColumn = parsePositiveInt(captureGroup(match, pattern.endColumn));
    if (endColumn !== undefined) next.endColumn = endColumn;

    const severityRaw = captureGroup(match, pattern.severity);
    if (severityRaw !== undefined) {
        next.severity = mapSeverityName(severityRaw);
    }

    const code = captureGroup(match, pattern.code);
    if (code !== undefined) next.code = code.trim();

    const message = captureGroup(match, pattern.message);
    if (message !== undefined) next.message = message.trim();

    return next;
}

function buildDiagnostic(
    fields: PartialFields,
    state: MatcherRunnerState,
    context: DiagnosticParseContext,
    defaultSource?: string,
): Diagnostic | undefined {
    const message = fields.message?.trim();
    if (!message) return undefined;

    const file = normalizeDiagnosticFile(fields.file, context);
    const location: DiagnosticLocation | undefined =
        fields.line !== undefined
            ? {
                  line: fields.line,
                  ...(file !== undefined && {file}),
                  ...(fields.column !== undefined && {column: fields.column}),
                  ...(fields.endLine !== undefined && {endLine: fields.endLine}),
                  ...(fields.endColumn !== undefined && {endColumn: fields.endColumn}),
              }
            : undefined;

    const source = state.matcher.owner || defaultSource || context.sourceName;

    return {
        severity: fields.severity ?? state.defaultSeverity,
        message,
        ...(location && {location}),
        ...(fields.code && {code: {value: fields.code}}),
        ...(source && {source}),
        origin: 'problem-matcher',
        ...(fields.lineIndex !== undefined && {lineIndex: fields.lineIndex}),
    };
}

function createRunnerState(matcher: ProblemMatcher): MatcherRunnerState {
    const rawPatterns = Array.isArray(matcher.pattern) ? matcher.pattern : [matcher.pattern];
    return {
        matcher,
        defaultSeverity: mapSeverityName(matcher.severity, DiagnosticSeverity.Error),
        patterns: rawPatterns.map(compilePattern),
        step: 0,
        prefixFields: {},
        currentFields: {},
    };
}

function tryAdvanceRunner(
    state: MatcherRunnerState,
    cleanLine: string,
    lineIndex: number,
    context: DiagnosticParseContext,
    defaultSource?: string,
): {matched: boolean; diagnostic?: Diagnostic} {
    if (state.patterns.length === 0) return {matched: false};

    const lastIndex = state.patterns.length - 1;
    const active = state.patterns[state.step];
    const match = active.regex.exec(cleanLine);

    if (match) {
        const base = state.step === lastIndex && active.pattern.loop ? state.prefixFields : state.currentFields;
        const updated = applyMatchToFields(base, active.pattern, match, lineIndex);

        if (state.step === lastIndex) {
            const diagnostic = buildDiagnostic(updated, state, context, defaultSource);
            if (active.pattern.loop) {
                // Remain on the final looping step, reusing captured prefix fields
                state.currentFields = {...state.prefixFields};
            } else {
                state.step = 0;
                state.prefixFields = {};
                state.currentFields = {};
            }
            return {matched: true, diagnostic};
        }

        state.currentFields = updated;
        if (state.step === lastIndex - 1) {
            state.prefixFields = {...updated};
        }
        state.step++;
        return {matched: true};
    }

    // Mismatch while mid-pattern or looping: reset and retry step 0 on the same line
    if (state.step > 0) {
        state.step = 0;
        state.prefixFields = {};
        state.currentFields = {};
        return tryAdvanceRunner(state, cleanLine, lineIndex, context, defaultSource);
    }

    return {matched: false};
}

/**
 * Chunk-safe streaming extractor driven by one or more VS Code-compatible `ProblemMatcher` definitions.
 * Handles single-line matchers, multi-line matchers, `loop: true` trailing patterns, ANSI colour codes,
 * and arbitrary chunk boundaries.
 */
export function createProblemMatcherExtractor(
    matcherOrList: ProblemMatcher | readonly ProblemMatcher[],
    context: DiagnosticParseContext = {},
    defaultSource?: string,
): DiagnosticStreamExtractor {
    const matchers = Array.isArray(matcherOrList) ? matcherOrList : [matcherOrList];
    const runners = matchers.map(createRunnerState);

    let pendingLine = '';
    let discardingOversizeLine = false;
    let lineIndex = 0;
    let emitted = 0;

    function processLine(rawLine: string, out: Diagnostic[]) {
        const currentLineIndex = lineIndex++;
        if (emitted >= MAX_DIAGNOSTICS_PER_STREAM) return;

        const cleanLine = filterEscapeSequences(rawLine.replace(/\r$/, '')).trimEnd();
        if (!cleanLine) {
            // Blank lines reset any in-progress multi-line matcher cleanly
            for (const runner of runners) {
                if (runner.step > 0) {
                    runner.step = 0;
                    runner.prefixFields = {};
                    runner.currentFields = {};
                }
            }
            return;
        }

        // Prioritize runners already mid-sequence so multi-line matchers finish before fallbacks steal lines
        const activeFirst = [...runners.filter(r => r.step > 0), ...runners.filter(r => r.step === 0)];

        for (const runner of activeFirst) {
            const res = tryAdvanceRunner(runner, cleanLine, currentLineIndex, context, defaultSource);
            if (res.matched) {
                if (res.diagnostic && emitted < MAX_DIAGNOSTICS_PER_STREAM) {
                    out.push(res.diagnostic);
                    emitted++;
                }
                // Reset any other runners that were waiting on a multi-line continuation
                for (const other of runners) {
                    if (other !== runner && other.step > 0) {
                        other.step = 0;
                        other.prefixFields = {};
                        other.currentFields = {};
                    }
                }
                return;
            }
        }
    }

    return {
        push(chunk: string): Diagnostic[] {
            const out: Diagnostic[] = [];
            if (!chunk || emitted >= MAX_DIAGNOSTICS_PER_STREAM) return out;

            let start = 0;
            for (let i = 0; i < chunk.length; i++) {
                if (chunk[i] === '\n') {
                    if (discardingOversizeLine) {
                        discardingOversizeLine = false;
                        pendingLine = '';
                        lineIndex++;
                    } else {
                        const segment = chunk.slice(start, i);
                        if (pendingLine.length + segment.length <= MAX_DIAGNOSTIC_LINE_LENGTH) {
                            const line = pendingLine + segment;
                            pendingLine = '';
                            processLine(line, out);
                        } else {
                            pendingLine = '';
                            lineIndex++;
                        }
                    }
                    start = i + 1;
                }
            }
            if (start < chunk.length && !discardingOversizeLine) {
                const tail = chunk.slice(start);
                if (pendingLine.length + tail.length > MAX_DIAGNOSTIC_LINE_LENGTH) {
                    pendingLine = '';
                    discardingOversizeLine = true;
                } else {
                    pendingLine += tail;
                }
            }
            return out;
        },

        flush(): Diagnostic[] {
            const out: Diagnostic[] = [];
            if (discardingOversizeLine) {
                discardingOversizeLine = false;
                pendingLine = '';
                return out;
            }
            if (pendingLine.length > 0) {
                const line = pendingLine;
                pendingLine = '';
                processLine(line, out);
            }
            return out;
        },
    };
}
