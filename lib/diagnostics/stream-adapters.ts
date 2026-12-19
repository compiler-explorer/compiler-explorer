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
    DiagnosticFix,
    DiagnosticLocation,
    DiagnosticRelatedLocation,
    DiagnosticSeverity,
} from '../../types/diagnostics/diagnostics.interfaces.js';
import {ResultLine} from '../../types/resultline/resultline.interfaces.js';
import {
    DiagnosticParseContext,
    DiagnosticStreamExtractor,
    DiagnosticStreamFn,
    diagnosticToResultLineTag,
    MAX_DIAGNOSTIC_LINE_LENGTH,
    MAX_DIAGNOSTICS_PER_STREAM,
    MAX_STREAM_FN_BUFFER_BYTES,
    mapSeverityName,
    normalizeDiagnosticFile,
    sanitizeHttpsUrl,
} from './types.js';

type RustcJsonSpan = {
    file_name?: string;
    line_start?: number;
    line_end?: number;
    column_start?: number;
    column_end?: number;
    is_primary?: boolean;
    label?: string | null;
    suggested_replacement?: string | null;
};

type RustcJsonMessage = {
    $message_type?: string;
    message?: string;
    code?: {code?: string; explanation?: string} | null;
    level?: string;
    spans?: RustcJsonSpan[];
    children?: RustcJsonMessage[];
};

function rustcSpanToLocation(span: RustcJsonSpan, context: DiagnosticParseContext): DiagnosticLocation | undefined {
    if (typeof span.line_start !== 'number' || span.line_start < 1) return undefined;
    const file = normalizeDiagnosticFile(span.file_name, context);
    return {
        ...(file !== undefined && {file}),
        line: span.line_start,
        ...(typeof span.column_start === 'number' && span.column_start >= 1 && {column: span.column_start}),
        ...(typeof span.line_end === 'number' && span.line_end >= 1 && {endLine: span.line_end}),
        ...(typeof span.column_end === 'number' && span.column_end >= 1 && {endColumn: span.column_end}),
    };
}

function parseRustcJsonRecord(
    raw: unknown,
    context: DiagnosticParseContext,
    lineIndex: number,
): Diagnostic | undefined {
    if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) return undefined;
    const msg = raw as RustcJsonMessage;
    if (msg.$message_type !== 'diagnostic' && typeof msg.level !== 'string') return undefined;
    if (typeof msg.message !== 'string' || !msg.message.trim()) return undefined;

    // Skip summary noise like "aborting due to 1 previous error" that has no spans and no code
    const spans = Array.isArray(msg.spans) ? msg.spans : [];
    const primarySpan = spans.find(s => s.is_primary) ?? spans[0];
    const primaryLocation = primarySpan ? rustcSpanToLocation(primarySpan, context) : undefined;
    const codeValue = msg.code?.code?.trim();
    if (!primaryLocation && !codeValue && msg.level === 'error' && /^aborting due to/i.test(msg.message)) {
        return undefined;
    }

    const related: DiagnosticRelatedLocation[] = [];
    const fixes: DiagnosticFix[] = [];

    for (const span of spans) {
        if (span === primarySpan) continue;
        const loc = rustcSpanToLocation(span, context);
        if (loc) {
            related.push({
                ...loc,
                message: span.label?.trim() || 'related span',
            });
        }
    }

    if (Array.isArray(msg.children)) {
        for (const child of msg.children) {
            if (!child || typeof child.message !== 'string') continue;
            const childSpans = Array.isArray(child.spans) ? child.spans : [];
            const suggestedSpans = childSpans.filter(s => typeof s.suggested_replacement === 'string');
            if (suggestedSpans.length > 0) {
                const edits = suggestedSpans
                    .map(s => {
                        const loc = rustcSpanToLocation(s, context);
                        return loc ? {...loc, replacement: s.suggested_replacement!} : undefined;
                    })
                    .filter((e): e is NonNullable<typeof e> => e !== undefined);
                if (edits.length > 0) {
                    fixes.push({title: child.message.trim(), edits});
                    continue;
                }
            }

            if (childSpans.length > 0) {
                for (const s of childSpans) {
                    const loc = rustcSpanToLocation(s, context);
                    if (loc) {
                        related.push({
                            ...loc,
                            message: s.label?.trim() || child.message.trim(),
                        });
                    }
                }
            } else if (primaryLocation) {
                related.push({
                    ...primaryLocation,
                    message: `${child.level ?? 'note'}: ${child.message.trim()}`,
                });
            }
        }
    }

    const codeUrl = codeValue
        ? sanitizeHttpsUrl(`https://doc.rust-lang.org/error_codes/${encodeURIComponent(codeValue)}.html`)
        : undefined;

    return {
        severity: mapSeverityName(msg.level, DiagnosticSeverity.Error),
        message: msg.message.trim(),
        ...(primaryLocation && {location: primaryLocation}),
        ...(codeValue && {code: {value: codeValue, ...(codeUrl && {url: codeUrl})}}),
        source: context.sourceName || 'rustc',
        origin: 'stream',
        ...(related.length > 0 && {related}),
        ...(fixes.length > 0 && {fixes}),
        lineIndex,
    };
}

/**
 * Incremental push/flush extractor for `rustc --error-format=json` (newline-delimited JSON).
 * Emits each `Diagnostic` immediately during `push(chunk)` as `\n`-terminated JSON lines arrive.
 */
export function createRustcJsonExtractor(
    context: DiagnosticParseContext = {},
    defaultSource?: string,
): DiagnosticStreamExtractor {
    const effectiveCtx: DiagnosticParseContext = defaultSource
        ? {...context, sourceName: context.sourceName ?? defaultSource}
        : context;
    let pending = '';
    let discardingOversizeLine = false;
    let lineIndex = 0;
    let emitted = 0;

    function parseLine(line: string): Diagnostic | undefined {
        const idx = lineIndex++;
        const trimmed = line.trim();
        if (!trimmed.startsWith('{')) return undefined;
        try {
            const parsed: unknown = JSON.parse(trimmed);
            return parseRustcJsonRecord(parsed, effectiveCtx, idx);
        } catch {
            return undefined;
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
                        pending = '';
                        lineIndex++;
                    } else {
                        const segment = chunk.slice(start, i);
                        if (pending.length + segment.length <= MAX_DIAGNOSTIC_LINE_LENGTH) {
                            const line = pending + segment;
                            pending = '';
                            const diag = parseLine(line);
                            if (diag) {
                                out.push(diag);
                                emitted++;
                                if (emitted >= MAX_DIAGNOSTICS_PER_STREAM) return out;
                            }
                        } else {
                            pending = '';
                            lineIndex++;
                        }
                    }
                    start = i + 1;
                }
            }
            if (start < chunk.length && !discardingOversizeLine) {
                const tail = chunk.slice(start);
                if (pending.length + tail.length > MAX_DIAGNOSTIC_LINE_LENGTH) {
                    pending = '';
                    discardingOversizeLine = true;
                } else {
                    pending += tail;
                }
            }
            return out;
        },

        flush(): Diagnostic[] {
            if (discardingOversizeLine || !pending || emitted >= MAX_DIAGNOSTICS_PER_STREAM) {
                discardingOversizeLine = false;
                pending = '';
                return [];
            }
            const line = pending;
            pending = '';
            const diag = parseLine(line);
            if (!diag) return [];
            emitted++;
            return [diag];
        },
    };
}

/**
 * Streaming diagnostic parser for `rustc --error-format=json` (newline-delimited JSON).
 * Yields each `Diagnostic` immediately as complete `\n`-terminated JSON lines arrive across chunks.
 */
export function* rustcJsonDiagnosticStream(
    chunks: Iterable<string>,
    context: DiagnosticParseContext,
): Generator<Diagnostic> {
    const extractor = createRustcJsonExtractor(context);
    for (const chunk of chunks) {
        for (const diag of extractor.push(chunk)) {
            yield diag;
        }
    }
    for (const diag of extractor.flush()) {
        yield diag;
    }
}

/**
 * Wraps a synchronous `DiagnosticStreamFn` (`(chunks, ctx) => Iterable<Diagnostic>`) into a
 * push/flush `DiagnosticStreamExtractor`.
 * When driven via `DiagnosticStream.parseChunks`, the generator is invoked directly without buffering.
 */
export function createStreamFnExtractor(
    parse: DiagnosticStreamFn,
    context: DiagnosticParseContext = {},
    defaultSource?: string,
): DiagnosticStreamExtractor {
    const chunks: string[] = [];
    let bufferedBytes = 0;

    return {
        push(chunk: string): Diagnostic[] {
            if (!chunk || bufferedBytes >= MAX_STREAM_FN_BUFFER_BYTES) return [];
            const remaining = MAX_STREAM_FN_BUFFER_BYTES - bufferedBytes;
            const accepted = chunk.length > remaining ? chunk.slice(0, remaining) : chunk;
            chunks.push(accepted);
            bufferedBytes += accepted.length;
            return [];
        },
        flush(): Diagnostic[] {
            if (chunks.length === 0) return [];
            const captured = chunks.splice(0, chunks.length);
            bufferedBytes = 0;
            const effectiveCtx: DiagnosticParseContext = defaultSource
                ? {...context, sourceName: context.sourceName ?? defaultSource}
                : context;
            const out: Diagnostic[] = [];
            for (const diag of parse(captured, effectiveCtx)) {
                if (out.length >= MAX_DIAGNOSTICS_PER_STREAM) break;
                out.push({
                    ...diag,
                    source: diag.source ?? effectiveCtx.sourceName,
                    origin: diag.origin ?? 'stream',
                });
            }
            return out;
        },
    };
}

/**
 * Enriches parsed `ResultLine[]` with `tag` metadata from structured `Diagnostic[]` whenever
 * a line has no tag yet (or carries richer SARIF/matcher metadata such as end spans, links, or fixes).
 */
export function enrichResultLinesWithDiagnostics(
    lines: ResultLine[],
    diagnostics: readonly Diagnostic[],
): ResultLine[] {
    if (diagnostics.length === 0 || lines.length === 0) return lines;
    const enriched = lines.slice();

    for (const diag of diagnostics) {
        if (diag.lineIndex === undefined || diag.lineIndex < 0 || diag.lineIndex >= enriched.length) continue;
        const tag = diagnosticToResultLineTag(diag);
        if (!tag) continue;
        const existing = enriched[diag.lineIndex];
        if (!existing.tag || diag.origin === 'sarif' || (tag.fixes && !existing.tag.fixes)) {
            enriched[diag.lineIndex] = {...existing, tag};
        }
    }

    return enriched;
}
