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

import {CompilationResult} from '../types/compilation/compilation.interfaces.js';
import {
    Diagnostic,
    DiagnosticCounts,
    DiagnosticFix,
    DiagnosticRelatedLocation,
    DiagnosticSeverity,
} from '../types/diagnostics/diagnostics.interfaces.js';
import {ResultLine} from '../types/resultline/resultline.interfaces.js';

const MAX_URL_LENGTH = 2048;

/** Allows only validated `https:` URLs for diagnostic documentation links. */
export function sanitizeDiagnosticUrl(raw: string | undefined): string | undefined {
    if (!raw || raw.length > MAX_URL_LENGTH) return undefined;
    try {
        const parsed = new URL(raw.trim());
        if (parsed.protocol !== 'https:') return undefined;
        return parsed.toString();
    } catch {
        return undefined;
    }
}

/** Computes error/warning/note/total counts from a list of diagnostics. */
export function countDiagnostics(diagnostics: readonly Diagnostic[]): DiagnosticCounts {
    let errors = 0;
    let warnings = 0;
    let notes = 0;
    for (const d of diagnostics) {
        if (d.severity === DiagnosticSeverity.Warning) {
            warnings++;
        } else if (d.severity === DiagnosticSeverity.Note) {
            notes++;
        } else {
            errors++;
        }
    }
    return {errors, warnings, notes, total: diagnostics.length};
}

function diagnosticDedupeKey(diag: Diagnostic): string {
    const loc = diag.location;
    return [diag.severity, loc?.file ?? '', loc?.line ?? '', loc?.column ?? '', diag.message.trim()].join('\0');
}

function resultLineToDiagnostic(line: ResultLine, lineIndex: number, source?: string): Diagnostic | undefined {
    const tag = line.tag;
    if (!tag) return undefined;
    const message = tag.text.trim();
    // Skip empty-text navigation helper tags (e.g. rustc `-->` location lines)
    if (!message) return undefined;

    const url = sanitizeDiagnosticUrl(tag.link?.url);
    const code = tag.link?.text ? {value: tag.link.text, ...(url && {url})} : undefined;

    const related: DiagnosticRelatedLocation[] | undefined =
        tag.flow && tag.flow.length > 0
            ? tag.flow
                  .filter(f => f.line !== undefined)
                  .map(f => ({
                      ...(f.file !== undefined && {file: f.file}),
                      line: f.line!,
                      ...(f.column !== undefined && f.column > 0 && {column: f.column}),
                      ...(f.endline !== undefined && {endLine: f.endline}),
                      ...(f.endcolumn !== undefined && {endColumn: f.endcolumn}),
                      message: f.text,
                  }))
            : undefined;

    const fixes: DiagnosticFix[] | undefined =
        tag.fixes && tag.fixes.length > 0
            ? tag.fixes.map(fix => ({
                  title: fix.title,
                  edits: fix.edits
                      .filter(e => e.line !== undefined)
                      .map(e => ({
                          ...(e.file !== undefined && {file: e.file}),
                          line: e.line!,
                          ...(e.column !== undefined && e.column > 0 && {column: e.column}),
                          ...(e.endline !== undefined && {endLine: e.endline}),
                          ...(e.endcolumn !== undefined && {endColumn: e.endcolumn}),
                          replacement: e.text,
                      })),
              }))
            : undefined;

    return {
        severity: tag.severity,
        message,
        ...(tag.line !== undefined && {
            location: {
                ...(tag.file !== undefined && {file: tag.file}),
                line: tag.line,
                ...(tag.column !== undefined && tag.column > 0 && {column: tag.column}),
                ...(tag.endline !== undefined && {endLine: tag.endline}),
                ...(tag.endcolumn !== undefined && {endColumn: tag.endcolumn}),
            },
        }),
        ...(code && {code}),
        ...(source && {source}),
        origin: 'legacy',
        ...(related && related.length > 0 && {related}),
        ...(fixes && fixes.length > 0 && {fixes}),
        lineIndex,
    };
}

/**
 * Unifies structured `result.diagnostics` (from SARIF, VS Code Problem Matchers, or stream functions),
 * buildsteps, and tool diagnostics with a backwards-compatible fallback to legacy `ResultLine.tag` entries.
 */
export function collectCompilationDiagnostics(result: CompilationResult, defaultSource?: string): Diagnostic[] {
    const out: Diagnostic[] = [];
    const seen = new Set<string>();
    const structuredKeys = new Set<string>();
    const structuredSourcesWithLines = new Set<string>();

    function pushStructured(diags: readonly Diagnostic[] | undefined, source?: string) {
        if (!diags) return;
        const scopeSource = source ?? '';
        for (const raw of diags) {
            const url = sanitizeDiagnosticUrl(raw.code?.url);
            const code = raw.code ? {value: raw.code.value, ...(url && {url})} : undefined;
            const diag: Diagnostic = {
                ...raw,
                ...(code ? {code} : {}),
                source: raw.source ?? source,
            };
            const key = diagnosticDedupeKey(diag);
            if (seen.has(key)) continue;
            seen.add(key);
            if (diag.lineIndex !== undefined) {
                structuredSourcesWithLines.add(`${scopeSource}\0${diag.lineIndex}`);
            }
            if (diag.location) {
                structuredKeys.add(
                    `${scopeSource}\0${diag.severity}\0${diag.location.file ?? ''}\0${diag.location.line}\0${diag.location.column ?? ''}`,
                );
            }
            out.push(diag);
        }
    }

    function pushLegacyLines(lines: readonly ResultLine[] | undefined, source?: string) {
        if (!lines) return;
        const scopeSource = source ?? '';
        for (let i = 0; i < lines.length; i++) {
            const diag = resultLineToDiagnostic(lines[i], i, source);
            if (!diag) continue;
            const key = diagnosticDedupeKey(diag);
            if (seen.has(key)) continue;
            // Suppress only when the SAME source already produced a structured diagnostic for this output line
            // or exact (source, severity, file, line, column) coordinate — preserving distinct errors and tool tags.
            if (structuredSourcesWithLines.has(`${scopeSource}\0${i}`)) continue;
            if (
                diag.location &&
                structuredKeys.has(
                    `${scopeSource}\0${diag.severity}\0${diag.location.file ?? ''}\0${diag.location.line}\0${diag.location.column ?? ''}`,
                )
            ) {
                continue;
            }
            seen.add(key);
            out.push(diag);
        }
    }

    pushStructured(result.diagnostics, defaultSource);
    if (result.buildsteps) {
        for (const step of result.buildsteps) {
            pushStructured(step.diagnostics, defaultSource);
        }
    }
    if (result.tools) {
        for (const tool of result.tools) {
            pushStructured(tool.diagnostics, tool.name ?? tool.id);
        }
    }

    // Backwards-compatible fallback for cached/legacy compilers & tools without structured `diagnostics[]`
    pushLegacyLines(result.stderr, defaultSource);
    pushLegacyLines(result.stdout, defaultSource);
    if (result.buildsteps) {
        for (const step of result.buildsteps) {
            pushLegacyLines(step.stderr, defaultSource);
            pushLegacyLines(step.stdout, defaultSource);
        }
    }
    if (result.tools) {
        for (const tool of result.tools) {
            const toolSource = tool.name ?? tool.id;
            pushLegacyLines(tool.stderr, toolSource);
            pushLegacyLines(tool.stdout, toolSource);
        }
    }

    return out;
}
