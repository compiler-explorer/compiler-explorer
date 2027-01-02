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

import {type Readable, Transform} from 'node:stream';
import {StringDecoder} from 'node:string_decoder';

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
    SyncDiagnosticExtractorSpec,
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

function capExtractor(inner: DiagnosticStreamExtractor, context: DiagnosticParseContext): DiagnosticStreamExtractor {
    let emitted = 0;
    const take = (items: Diagnostic[]): Diagnostic[] => {
        if (items.length === 0 || emitted >= MAX_DIAGNOSTICS_PER_STREAM) return [];
        const out: Diagnostic[] = [];
        for (const item of items) {
            if (emitted >= MAX_DIAGNOSTICS_PER_STREAM) break;
            out.push(finalizeDiagnostic(item, context));
            emitted++;
        }
        return out;
    };
    return {
        push(chunk: string): Diagnostic[] {
            if (emitted >= MAX_DIAGNOSTICS_PER_STREAM) return [];
            return take(inner.push(chunk));
        },
        flush(): Diagnostic[] {
            if (emitted >= MAX_DIAGNOSTICS_PER_STREAM) return [];
            return take(inner.flush());
        },
    };
}

/**
 * Instantiates a stateful, chunk-safe `DiagnosticStreamExtractor` from any synchronous `SyncDiagnosticExtractorSpec`
 * (SARIF 2.1.0, JSON-to-SARIF mapper, VS Code Problem Matcher(s), stream function, custom extractor, or composite).
 */
export function createDiagnosticExtractor(
    spec: SyncDiagnosticExtractorSpec,
    context: DiagnosticParseContext = {},
): DiagnosticStreamExtractor {
    switch (spec.kind) {
        case 'sarif':
            return capExtractor(createSarifExtractor(context, spec.source), context);
        case 'json-sarif': {
            const mapper = 'createExtractor' in spec.mapper ? spec.mapper : defineJsonToSarifMapper(spec.mapper);
            return capExtractor(mapper.createExtractor(context, spec.source), context);
        }
        case 'problem-matcher':
            return capExtractor(createProblemMatcherExtractor(spec.matcher, context, spec.source), context);
        case 'stream-fn':
            return capExtractor(createStreamFnExtractor(spec.parse, context, spec.source), context);
        case 'custom':
            return capExtractor(spec.create(context), context);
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
export const DEFAULT_DIAGNOSTIC_EXTRACTOR_SPEC: SyncDiagnosticExtractorSpec = {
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
        if (this.spec.kind === 'async-stream-fn') {
            throw new Error(
                'Async stream-fn extractors must be consumed via DiagnosticStream.parseAsyncChunks() or fromReadable()',
            );
        }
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

    /** Creates a Node `stream.Transform` (readableObjectMode) that emits `Diagnostic` objects as chunks arrive. */
    createNodeTransform(): Transform {
        const extractor = this.createExtractor();
        const decoder = new StringDecoder('utf8');
        const context = this.context;

        return new Transform({
            readableObjectMode: true,
            transform(chunk: Buffer | string, _encoding, callback) {
                try {
                    const text = typeof chunk === 'string' ? chunk : decoder.write(chunk);
                    if (text) {
                        for (const diag of extractor.push(text)) {
                            this.push(finalizeDiagnostic(diag, context));
                        }
                    }
                    callback();
                } catch (err) {
                    callback(err as Error);
                }
            },
            flush(callback) {
                try {
                    const tail = decoder.end();
                    if (tail) {
                        for (const diag of extractor.push(tail)) {
                            this.push(finalizeDiagnostic(diag, context));
                        }
                    }
                    for (const diag of extractor.flush()) {
                        this.push(finalizeDiagnostic(diag, context));
                    }
                    callback();
                } catch (err) {
                    callback(err as Error);
                }
            },
        });
    }

    /** Creates a standard Web `TransformStream<string, Diagnostic>` for streaming pipelines. */
    createWebTransform(): TransformStream<string, Diagnostic> {
        const extractor = this.createExtractor();
        const context = this.context;

        return new TransformStream<string, Diagnostic>({
            transform(chunk, controller) {
                for (const diag of extractor.push(chunk)) {
                    controller.enqueue(finalizeDiagnostic(diag, context));
                }
            },
            flush(controller) {
                for (const diag of extractor.flush()) {
                    controller.enqueue(finalizeDiagnostic(diag, context));
                }
            },
        });
    }

    /** Streams diagnostics asynchronously from any Node `Readable` (`child.stderr`, file stream, etc.). */
    async *fromReadable(readable: Readable): AsyncGenerator<Diagnostic> {
        const decoder = new StringDecoder('utf8');
        async function* decodedChunks(): AsyncGenerator<string> {
            for await (const chunk of readable) {
                const text = typeof chunk === 'string' ? chunk : decoder.write(chunk as Buffer);
                if (text) yield text;
            }
            const tail = decoder.end();
            if (tail) yield tail;
        }
        yield* this.parseAsyncChunks(decodedChunks());
    }

    /** Asynchronously yields diagnostics as chunks arrive from an `AsyncIterable<string>`. */
    async *parseAsyncChunks(chunks: AsyncIterable<string>): AsyncGenerator<Diagnostic> {
        if (this.spec.kind === 'async-stream-fn') {
            const effectiveCtx: DiagnosticParseContext = this.spec.source
                ? {...this.context, sourceName: this.context.sourceName ?? this.spec.source}
                : this.context;
            let emitted = 0;
            for await (const raw of this.spec.parse(chunks, effectiveCtx)) {
                if (emitted >= MAX_DIAGNOSTICS_PER_STREAM) return;
                yield finalizeDiagnostic({...raw, origin: raw.origin ?? 'stream'}, effectiveCtx);
                emitted++;
            }
            return;
        }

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
