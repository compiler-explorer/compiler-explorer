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

import {Diagnostic} from '../../types/diagnostics/diagnostics.interfaces.js';
import {ResultLine} from '../../types/resultline/resultline.interfaces.js';
import {
    DiagnosticParseContext,
    DiagnosticStreamExtractor,
    DiagnosticStreamFn,
    diagnosticToResultLineTag,
    MAX_DIAGNOSTICS_PER_STREAM,
    MAX_STREAM_FN_BUFFER_BYTES,
} from './types.js';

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
