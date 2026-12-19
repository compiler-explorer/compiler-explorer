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

import path from 'node:path';

import {Diagnostic, DiagnosticSeverity, ProblemMatcher} from '../../types/diagnostics/diagnostics.interfaces.js';
import {Fix, MessageWithLocation, ResultLineTag} from '../../types/resultline/resultline.interfaces.js';
import {maskRootdir} from '../utils.js';
import type {JsonToSarifFieldMap, JsonToSarifMapper} from './json-to-sarif.js';

export const MAX_DIAGNOSTICS_PER_STREAM = 5000;
export const MAX_DIAGNOSTIC_URL_LENGTH = 2048;
export const MAX_DIAGNOSTIC_LINE_LENGTH = 16 * 1024;
export const MAX_STREAM_FN_BUFFER_BYTES = 16 * 1024 * 1024;

export type DiagnosticParseContext = {
    inputFilename?: string;
    pathPrefix?: string;
    sourceName?: string;
};

/** Stateful chunk-safe diagnostic extractor (push arbitrary string chunks, flush at EOF). */
export interface DiagnosticStreamExtractor {
    push(chunk: string): Diagnostic[];
    flush(): Diagnostic[];
}

/** Synchronous streaming function yielding diagnostics from an iterable of text chunks. */
export type DiagnosticStreamFn = (chunks: Iterable<string>, context: DiagnosticParseContext) => Iterable<Diagnostic>;

/** Asynchronous streaming function yielding diagnostics from an async iterable of text chunks. */
export type AsyncDiagnosticStreamFn = (
    chunks: AsyncIterable<string>,
    context: DiagnosticParseContext,
) => AsyncIterable<Diagnostic>;

/** Synchronous extractor specs supported by push/flush extractors, composite pipelines, and transforms. */
export type SyncDiagnosticExtractorSpec =
    | {kind: 'sarif'; source?: string}
    | {kind: 'json-sarif'; mapper: JsonToSarifFieldMap | JsonToSarifMapper; source?: string}
    | {kind: 'problem-matcher'; matcher: ProblemMatcher | readonly ProblemMatcher[]; source?: string}
    | {kind: 'stream-fn'; parse: DiagnosticStreamFn; source?: string}
    | {kind: 'custom'; create: (context: DiagnosticParseContext) => DiagnosticStreamExtractor}
    | {kind: 'composite'; extractors: readonly SyncDiagnosticExtractorSpec[]};

/** Declarative specification for how a compiler or tool extracts structured diagnostics. */
export type DiagnosticExtractorSpec =
    | SyncDiagnosticExtractorSpec
    | {kind: 'async-stream-fn'; parse: AsyncDiagnosticStreamFn; source?: string};

/** Strictly validates an external diagnostic documentation URL (only `https:` permitted). */
export function sanitizeHttpsUrl(raw: string | undefined): string | undefined {
    if (!raw || raw.length > MAX_DIAGNOSTIC_URL_LENGTH) return undefined;
    try {
        const parsed = new URL(raw.trim());
        if (parsed.protocol !== 'https:') return undefined;
        return parsed.toString();
    } catch {
        return undefined;
    }
}

/** Maps severity text from compilers, SARIF, or VS Code Problem Matchers to `DiagnosticSeverity`. */
export function mapSeverityName(
    raw: string | undefined,
    fallback: DiagnosticSeverity = DiagnosticSeverity.Error,
): DiagnosticSeverity {
    if (!raw) return fallback;
    const normalized = raw.trim().toLowerCase();
    if (normalized === 'error' || normalized === 'fatal error' || normalized === 'fatal' || normalized === 'err') {
        return DiagnosticSeverity.Error;
    }
    if (normalized === 'warning' || normalized === 'warn') {
        return DiagnosticSeverity.Warning;
    }
    if (
        normalized === 'note' ||
        normalized === 'info' ||
        normalized === 'information' ||
        normalized === 'hint' ||
        normalized === 'help' ||
        normalized === 'remark' ||
        normalized === 'message' ||
        normalized === 'none'
    ) {
        return DiagnosticSeverity.Note;
    }
    return fallback;
}

/**
 * Normalises a raw compiler/SARIF file path or `file://` URI into the editor-facing filename
 * used by Compiler Explorer (matching `parseOutput` and `diagnosticFile` conventions).
 */
export function normalizeDiagnosticFile(
    rawFile: string | undefined,
    context: DiagnosticParseContext,
): string | undefined {
    if (!rawFile) return undefined;
    let file = rawFile.trim();
    if (!file) return undefined;

    if (file.startsWith('file://')) {
        try {
            const url = new URL(file);
            file = decodeURIComponent(url.pathname);
            // Strip leading slash on Windows drive paths like `/C:/foo.cpp`
            if (/^\/[A-Za-z]:\//.test(file)) {
                file = file.slice(1);
            }
        } catch {
            // Keep raw string if URI decoding fails
        }
    }

    if (file === '<stdin>' || file === '<source>') {
        return context.inputFilename ? path.basename(context.inputFilename) : '<source>';
    }

    if (context.pathPrefix && file.startsWith(context.pathPrefix)) {
        file = file.slice(context.pathPrefix.length);
    }

    if (context.inputFilename) {
        if (file === context.inputFilename) {
            return path.basename(context.inputFilename);
        }
        if (context.inputFilename.startsWith('./')) {
            const stripped = context.inputFilename.slice(2);
            if (file === `/home/ubuntu/${stripped}` || file === `/home/ce/${stripped}`) {
                return path.basename(context.inputFilename);
            }
        }
        const root = path.dirname(context.inputFilename);
        if (root && root !== '.') {
            const resolved = path.resolve(root, file);
            const rel = path.relative(root, resolved).split(path.sep).join('/');
            // Avoid turning sandbox `/app/...` paths into `../../app/...` when inputFilename is a host temp path
            if (rel.startsWith('../') && file.startsWith('/app/')) {
                return maskRootdir(file).replace(/^\.\//, '');
            }
            return rel;
        }
    }

    file = maskRootdir(file).replace(/^\.\//, '');
    return file;
}

/**
 * Re-normalises diagnostic file paths once `filenameTransform(inputFilename)` is known (e.g. under nsjail/firejail
 * where the compiler saw `/app/example.cpp` while the host input path was `/tmp/ce-.../example.cpp`).
 */
export function remapDiagnosticFiles(
    diagnostics: readonly Diagnostic[],
    context: DiagnosticParseContext,
): Diagnostic[] {
    if (diagnostics.length === 0) return [];
    return diagnostics.map(diag => ({
        ...diag,
        ...(diag.location && {
            location: {
                ...diag.location,
                ...(diag.location.file !== undefined && {
                    file: normalizeDiagnosticFile(diag.location.file, context),
                }),
            },
        }),
        ...(diag.related && {
            related: diag.related.map(rel => ({
                ...rel,
                ...(rel.file !== undefined && {file: normalizeDiagnosticFile(rel.file, context)}),
            })),
        }),
        ...(diag.fixes && {
            fixes: diag.fixes.map(fix => ({
                ...fix,
                edits: fix.edits.map(edit => ({
                    ...edit,
                    ...(edit.file !== undefined && {file: normalizeDiagnosticFile(edit.file, context)}),
                })),
            })),
        }),
    }));
}

/** Converts a structured `Diagnostic` into a legacy `ResultLineTag` for backwards-compatible consumers. */
export function diagnosticToResultLineTag(diagnostic: Diagnostic): ResultLineTag | undefined {
    if (!diagnostic.location) return undefined;
    const {file, line, column, endLine, endColumn} = diagnostic.location;
    const tag: ResultLineTag = {
        severity: diagnostic.severity,
        text: diagnostic.code ? `${diagnostic.message} [${diagnostic.code.value}]` : diagnostic.message,
        line,
        ...(column !== undefined && {column}),
        ...(endLine !== undefined && {endline: endLine}),
        ...(endColumn !== undefined && {endcolumn: endColumn}),
        ...(file !== undefined && {file}),
    };

    if (diagnostic.code?.url) {
        tag.link = {
            text: diagnostic.code.value,
            url: diagnostic.code.url,
        };
    }

    if (diagnostic.related && diagnostic.related.length > 0) {
        tag.flow = diagnostic.related.map(
            (rel): MessageWithLocation => ({
                file: rel.file,
                line: rel.line,
                column: rel.column,
                endline: rel.endLine,
                endcolumn: rel.endColumn,
                text: rel.message,
            }),
        );
    }

    if (diagnostic.fixes && diagnostic.fixes.length > 0) {
        tag.fixes = diagnostic.fixes.map(
            (fix): Fix => ({
                title: fix.title,
                edits: fix.edits.map(edit => ({
                    file: edit.file,
                    line: edit.line,
                    column: edit.column,
                    endline: edit.endLine,
                    endcolumn: edit.endColumn,
                    text: edit.replacement,
                })),
            }),
        );
    }

    return tag;
}
