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
import {defineJsonToSarifMapper} from './json-to-sarif.js';
import {CE_DEFAULT_PROBLEM_MATCHERS} from './matchers.js';
import {createProblemMatcherExtractor} from './problem-matcher.js';
import {createSarifExtractor} from './sarif.js';
import {createStreamFnExtractor} from './stream-adapters.js';
import {
    DiagnosticExtractorSpec,
    DiagnosticParseContext,
    DiagnosticStreamExtractor,
    MAX_DIAGNOSTICS_PER_STREAM,
    sanitizeHttpsUrl,
} from './types.js';

function diagnosticKey(d: Diagnostic): string {
    const loc = d.location;
    return [d.severity, loc?.file ?? '', loc?.line ?? '', loc?.column ?? '', d.code?.value ?? '', d.message].join('\0');
}

function finalizeDiagnostic(diag: Diagnostic, context: DiagnosticParseContext, defaultSource?: string): Diagnostic {
    const sanitizedUrl = diag.code?.url ? sanitizeHttpsUrl(diag.code.url) : undefined;
    const code = diag.code ? {value: diag.code.value, ...(sanitizedUrl && {url: sanitizedUrl})} : undefined;
    const source = diag.source ?? defaultSource ?? context.sourceName;
    return {
        ...diag,
        ...(code ? {code} : {}),
        ...(source ? {source} : {}),
    };
}

/**
 * Instantiates a stateful, chunk-safe `DiagnosticStreamExtractor` from any `DiagnosticExtractorSpec`
 * (SARIF 2.1.0, VS Code Problem Matcher(s), stream function, custom extractor, or composite pipeline).
 */
export function createDiagnosticExtractor(
    spec: DiagnosticExtractorSpec,
    context: DiagnosticParseContext = {},
): DiagnosticStreamExtractor {
    switch (spec.kind) {
        case 'sarif':
            return createSarifExtractor(context, spec.source);
        case 'json-sarif': {
            const mapper = 'createExtractor' in spec.mapper ? spec.mapper : defineJsonToSarifMapper(spec.mapper);
            return mapper.createExtractor(context, spec.source);
        }
        case 'problem-matcher':
            return createProblemMatcherExtractor(spec.matcher, context, spec.source);
        case 'stream-fn':
            return createStreamFnExtractor(spec.parse, context, spec.source);
        case 'custom':
            return spec.create(context);
        case 'composite': {
            const children = spec.extractors.map(child => createDiagnosticExtractor(child, context));
            const seen = new Set<string>();
            let emitted = 0;

            function collect(items: Diagnostic[], out: Diagnostic[]) {
                for (const raw of items) {
                    if (emitted >= MAX_DIAGNOSTICS_PER_STREAM) break;
                    const diag = finalizeDiagnostic(raw, context);
                    const key = diagnosticKey(diag);
                    if (seen.has(key)) continue;
                    seen.add(key);
                    out.push(diag);
                    emitted++;
                }
            }

            return {
                push(chunk: string): Diagnostic[] {
                    const out: Diagnostic[] = [];
                    for (const child of children) {
                        collect(child.push(chunk), out);
                    }
                    return out;
                },
                flush(): Diagnostic[] {
                    const out: Diagnostic[] = [];
                    for (const child of children) {
                        collect(child.flush(), out);
                    }
                    return out;
                },
            };
        }
    }
}

/**
 * Default Compiler Explorer extractor specification:
 * automatically extracts SARIF 2.1.0 payloads (e.g. `-fdiagnostics-format=sarif-stderr`)
 * alongside GCC/Clang/MSVC/TypeScript/generic VS Code Problem Matchers.
 */
export const DEFAULT_DIAGNOSTIC_EXTRACTOR_SPEC: DiagnosticExtractorSpec = {
    kind: 'composite',
    extractors: [{kind: 'sarif'}, {kind: 'problem-matcher', matcher: CE_DEFAULT_PROBLEM_MATCHERS}],
};

/**
 * High-level streaming driver for extracting typed `Diagnostic` entries from text,
 * synchronous chunk iterables, or asynchronous chunk streams.
 */
export class DiagnosticStream {
    private readonly spec: DiagnosticExtractorSpec;
    private readonly context: DiagnosticParseContext;

    constructor(
        spec: DiagnosticExtractorSpec = DEFAULT_DIAGNOSTIC_EXTRACTOR_SPEC,
        context: DiagnosticParseContext = {},
    ) {
        this.spec = spec;
        this.context = context;
    }

    /** Creates an incremental push/flush extractor for event-driven streaming callers. */
    createExtractor(): DiagnosticStreamExtractor {
        return createDiagnosticExtractor(this.spec, this.context);
    }

    /** Synchronously yields diagnostics as text chunks are consumed. */
    *parseChunks(chunks: Iterable<string>): Generator<Diagnostic> {
        if (this.spec.kind === 'stream-fn') {
            const effectiveCtx: DiagnosticParseContext = this.spec.source
                ? {...this.context, sourceName: this.context.sourceName ?? this.spec.source}
                : this.context;
            let emitted = 0;
            for (const raw of this.spec.parse(chunks, effectiveCtx)) {
                if (emitted >= MAX_DIAGNOSTICS_PER_STREAM) return;
                yield finalizeDiagnostic({...raw, origin: raw.origin ?? 'stream'}, effectiveCtx);
                emitted++;
            }
            return;
        }

        const extractor = this.createExtractor();
        for (const chunk of chunks) {
            for (const diag of extractor.push(chunk)) {
                yield finalizeDiagnostic(diag, this.context);
            }
        }
        for (const diag of extractor.flush()) {
            yield finalizeDiagnostic(diag, this.context);
        }
    }

    /** Asynchronously yields diagnostics as chunks arrive from an `AsyncIterable<string>`. */
    async *parseAsyncChunks(chunks: AsyncIterable<string>): AsyncGenerator<Diagnostic> {
        const extractor = this.createExtractor();
        for await (const chunk of chunks) {
            for (const diag of extractor.push(chunk)) {
                yield finalizeDiagnostic(diag, this.context);
            }
        }
        for (const diag of extractor.flush()) {
            yield finalizeDiagnostic(diag, this.context);
        }
    }

    /** Convenience helper to parse a complete string into a `Diagnostic[]` array. */
    parseText(text: string): Diagnostic[] {
        if (!text) return [];
        return Array.from(this.parseChunks([text]));
    }
}
