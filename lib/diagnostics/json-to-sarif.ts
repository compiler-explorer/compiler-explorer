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
import {parseSarifDocument, SarifLog} from './sarif.js';
import {
    DiagnosticExtractorSpec,
    DiagnosticParseContext,
    DiagnosticStreamExtractor,
    MAX_DIAGNOSTICS_PER_STREAM,
    sanitizeHttpsUrl,
} from './types.js';

const MAX_JSON_BUFFER_BYTES = 16 * 1024 * 1024;
const FORBIDDEN_PATH_SEGMENTS = new Set(['__proto__', 'constructor', 'prototype']);

/**
 * Dot-separated field path (e.g. `'primary.line'`, `'spans.0.file_name'`, `'code.code'`)
 * or an ordered list of fallback paths (first non-nullish value wins).
 */
export type JsonFieldPath = string | readonly string[];

export type JsonLocationFieldMap = {
    file?: JsonFieldPath;
    line: JsonFieldPath;
    column?: JsonFieldPath;
    endLine?: JsonFieldPath;
    endColumn?: JsonFieldPath;
};

export type JsonRelatedFieldMap = JsonLocationFieldMap & {
    /** Path to the array of related location objects on each record. */
    items: JsonFieldPath;
    message?: JsonFieldPath;
};

export type JsonFixEditFieldMap = JsonLocationFieldMap & {
    replacement: JsonFieldPath;
};

export type JsonFixFieldMap = {
    /** Path to the array of fix objects on each record. */
    items: JsonFieldPath;
    title?: JsonFieldPath;
    edits: JsonFieldPath;
    edit: JsonFixEditFieldMap;
};

export type JsonSarifLevel = 'error' | 'warning' | 'note' | 'none';

/** Declarative field-name specification mapping arbitrary compiler/tool JSON directly to SARIF 2.1.0. */
export type JsonToSarifFieldMap = {
    /** Tool / driver name emitted in SARIF `runs[0].tool.driver.name`. */
    toolName: string;
    /** Optional path to the diagnostic array in a root JSON object (omit for root array or NDJSON). */
    records?: JsonFieldPath;
    /** Optional record filter (e.g. `{field: 'record', equals: 'diagnostic'}`). */
    when?: {field: JsonFieldPath; equals: string | number | boolean};
    /** Message field path on each record. */
    message: JsonFieldPath;
    /** Optional severity field path and optional value-to-SARIF-level lookup table. */
    severity?: JsonFieldPath;
    severityMap?: Readonly<Record<string, JsonSarifLevel>>;
    defaultSeverity?: JsonSarifLevel;
    /** Optional rule/error code field path plus optional direct URL path or `https://.../{code}` template. */
    code?: JsonFieldPath;
    codeUrl?: JsonFieldPath;
    codeUrlTemplate?: string;
    /** Primary location mapping; set `from` when location fields live on a nested object or span array. */
    location?: JsonLocationFieldMap & {
        from?: JsonFieldPath;
        /** When `from` resolves to an array (e.g. `spans`), select the first item where this path is truthy. */
        primaryWhen?: JsonFieldPath;
    };
    related?: JsonRelatedFieldMap;
    fixes?: JsonFixFieldMap;
};

/** Trait interface for mapping JSON compiler/tool outputs directly to SARIF 2.1.0 and `DiagnosticStreamExtractor`. */
export interface JsonToSarifMapper {
    readonly fieldMap: JsonToSarifFieldMap;
    /** Converts an already-parsed JSON document, array, or single record into a SARIF 2.1.0 log object. */
    toSarif(input: unknown): SarifLog;
    /** Creates a chunk-safe streaming extractor supporting both NDJSON and full JSON documents. */
    createExtractor(context?: DiagnosticParseContext, defaultSource?: string): DiagnosticStreamExtractor;
    /** Returns a `DiagnosticExtractorSpec` for direct use in `BaseCompiler.getDiagnosticExtractor()`. */
    toExtractorSpec(source?: string): DiagnosticExtractorSpec;
}

function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function readSinglePath(obj: unknown, pathExpr: string): unknown {
    if (obj === null || obj === undefined) return undefined;
    const segments = pathExpr.split('.');
    let current: unknown = obj;
    for (const seg of segments) {
        if (!seg || FORBIDDEN_PATH_SEGMENTS.has(seg)) return undefined;
        if (Array.isArray(current)) {
            const idx = Number.parseInt(seg, 10);
            if (!Number.isInteger(idx) || idx < 0 || idx >= current.length) return undefined;
            current = current[idx];
        } else if (isRecord(current)) {
            if (!Object.hasOwn(current, seg)) return undefined;
            current = current[seg];
        } else {
            return undefined;
        }
        if (current === null || current === undefined) return undefined;
    }
    return current;
}

/** Safely resolves a dot-path or fallback path list against a JSON value without prototype traversal. */
export function readJsonField(obj: unknown, fieldPath: JsonFieldPath | undefined): unknown {
    if (fieldPath === undefined) return undefined;
    if (typeof fieldPath === 'string') return readSinglePath(obj, fieldPath);
    for (const candidate of fieldPath) {
        const val = readSinglePath(obj, candidate);
        if (val !== undefined && val !== null) return val;
    }
    return undefined;
}

function readStringField(obj: unknown, fieldPath: JsonFieldPath | undefined): string | undefined {
    const val = readJsonField(obj, fieldPath);
    if (typeof val === 'string') {
        const trimmed = val.trim();
        return trimmed.length > 0 ? trimmed : undefined;
    }
    if (typeof val === 'number' || typeof val === 'boolean') return String(val);
    return undefined;
}

function readPositiveIntField(obj: unknown, fieldPath: JsonFieldPath | undefined): number | undefined {
    const val = readJsonField(obj, fieldPath);
    if (typeof val === 'number' && Number.isInteger(val) && val >= 1) return val;
    if (typeof val === 'string') {
        const trimmed = val.trim();
        if (!/^\d+$/.test(trimmed)) return undefined;
        const parsed = Number.parseInt(trimmed, 10);
        if (Number.isInteger(parsed) && parsed >= 1) return parsed;
    }
    return undefined;
}

function mapSarifLevel(
    raw: string | undefined,
    customMap: Readonly<Record<string, JsonSarifLevel>> | undefined,
    fallback: JsonSarifLevel,
): JsonSarifLevel {
    if (!raw) return fallback;
    const lowered = raw.trim().toLowerCase();
    if (customMap && Object.hasOwn(customMap, raw)) return customMap[raw];
    if (customMap && Object.hasOwn(customMap, lowered)) return customMap[lowered];
    if (lowered === 'error' || lowered === 'fatal' || lowered === 'fatal error' || lowered === 'err') return 'error';
    if (lowered === 'warning' || lowered === 'warn') return 'warning';
    if (
        lowered === 'note' ||
        lowered === 'info' ||
        lowered === 'information' ||
        lowered === 'help' ||
        lowered === 'hint'
    )
        return 'note';
    if (lowered === 'none') return 'none';
    return fallback;
}

function buildPhysicalLocation(obj: unknown, locMap: JsonLocationFieldMap) {
    const startLine = readPositiveIntField(obj, locMap.line);
    if (startLine === undefined) return undefined;
    const file = readStringField(obj, locMap.file);
    const startColumn = readPositiveIntField(obj, locMap.column);
    const endLine = readPositiveIntField(obj, locMap.endLine);
    const endColumn = readPositiveIntField(obj, locMap.endColumn);
    return {
        ...(file !== undefined && {artifactLocation: {uri: file}}),
        region: {
            startLine,
            ...(startColumn !== undefined && {startColumn}),
            ...(endLine !== undefined && {endLine}),
            ...(endColumn !== undefined && {endColumn}),
        },
    };
}

function selectLocationSource(record: unknown, locMap: NonNullable<JsonToSarifFieldMap['location']>): unknown {
    if (!locMap.from) return record;
    const target = readJsonField(record, locMap.from);
    if (!Array.isArray(target)) return target;
    if (locMap.primaryWhen) {
        const primary = target.find(item => Boolean(readJsonField(item, locMap.primaryWhen)));
        if (primary !== undefined) return primary;
    }
    return target[0];
}

function extractRecords(input: unknown, fieldMap: JsonToSarifFieldMap): unknown[] {
    if (fieldMap.records) {
        const nested = readJsonField(input, fieldMap.records);
        if (Array.isArray(nested)) return nested;
        if (isRecord(nested)) return [nested];
        return [];
    }
    if (Array.isArray(input)) return input;
    if (isRecord(input)) return [input];
    return [];
}

/**
 * Defines a reusable `JsonToSarifMapper` trait from declarative JSON field names.
 * Compilers and tools with JSON output can wire directly into SARIF 2.1.0 + CE's
 * diagnostic stream without writing bespoke parsing logic.
 */
export function defineJsonToSarifMapper(fieldMap: JsonToSarifFieldMap): JsonToSarifMapper {
    function toSarif(input: unknown): SarifLog {
        const records = extractRecords(input, fieldMap);
        const rulesById = new Map<string, {id: string; helpUri?: string}>();
        const results: NonNullable<NonNullable<SarifLog['runs']>[number]['results']> = [];

        for (const record of records) {
            if (results.length >= MAX_DIAGNOSTICS_PER_STREAM) break;
            if (!isRecord(record)) continue;

            if (fieldMap.when) {
                const actual = readJsonField(record, fieldMap.when.field);
                if (actual !== fieldMap.when.equals) continue;
            }

            const message = readStringField(record, fieldMap.message);
            if (!message) continue;

            const rawSeverity = readStringField(record, fieldMap.severity);
            const level = mapSarifLevel(rawSeverity, fieldMap.severityMap, fieldMap.defaultSeverity ?? 'error');

            const ruleId = readStringField(record, fieldMap.code);
            if (ruleId && !rulesById.has(ruleId)) {
                const rawUrl =
                    readStringField(record, fieldMap.codeUrl) ??
                    (fieldMap.codeUrlTemplate
                        ? fieldMap.codeUrlTemplate.replaceAll('{code}', encodeURIComponent(ruleId))
                        : undefined);
                const helpUri = sanitizeHttpsUrl(rawUrl);
                rulesById.set(ruleId, {id: ruleId, ...(helpUri && {helpUri})});
            }

            const primaryPhysical = fieldMap.location
                ? buildPhysicalLocation(selectLocationSource(record, fieldMap.location), fieldMap.location)
                : undefined;

            const relatedLocations: {
                physicalLocation: ReturnType<typeof buildPhysicalLocation>;
                message?: {text: string};
            }[] = [];
            if (fieldMap.related) {
                const rawRelated = readJsonField(record, fieldMap.related.items);
                if (Array.isArray(rawRelated)) {
                    for (const item of rawRelated) {
                        const phys = buildPhysicalLocation(item, fieldMap.related);
                        if (!phys) continue;
                        const relMsg = readStringField(item, fieldMap.related.message);
                        relatedLocations.push({
                            physicalLocation: phys,
                            ...(relMsg && {message: {text: relMsg}}),
                        });
                    }
                }
            }

            const fixes: NonNullable<(typeof results)[number]['fixes']> = [];
            if (fieldMap.fixes) {
                const rawFixes = readJsonField(record, fieldMap.fixes.items);
                if (Array.isArray(rawFixes)) {
                    for (const rawFix of rawFixes) {
                        const rawEdits = readJsonField(rawFix, fieldMap.fixes.edits);
                        if (!Array.isArray(rawEdits)) continue;
                        const changesByFile = new Map<
                            string,
                            {
                                deletedRegion: NonNullable<ReturnType<typeof buildPhysicalLocation>>['region'];
                                insertedContent: {text: string};
                            }[]
                        >();
                        for (const rawEdit of rawEdits) {
                            const phys = buildPhysicalLocation(rawEdit, fieldMap.fixes.edit);
                            if (!phys) continue;
                            const repVal = readJsonField(rawEdit, fieldMap.fixes.edit.replacement);
                            if (typeof repVal !== 'string') continue;
                            const fileUri = phys.artifactLocation?.uri ?? '';
                            const list = changesByFile.get(fileUri) ?? [];
                            list.push({deletedRegion: phys.region, insertedContent: {text: repVal}});
                            changesByFile.set(fileUri, list);
                        }
                        if (changesByFile.size > 0) {
                            const title = readStringField(rawFix, fieldMap.fixes.title) ?? 'Apply fix';
                            fixes.push({
                                description: {text: title},
                                artifactChanges: Array.from(changesByFile.entries()).map(([uri, replacements]) => ({
                                    ...(uri ? {artifactLocation: {uri}} : {}),
                                    replacements,
                                })),
                            });
                        }
                    }
                }
            }

            results.push({
                ...(ruleId && {ruleId}),
                level,
                message: {text: message},
                ...(primaryPhysical && {locations: [{physicalLocation: primaryPhysical}]}),
                ...(relatedLocations.length > 0 && {relatedLocations}),
                ...(fixes.length > 0 && {fixes}),
            });
        }

        return {
            version: '2.1.0',
            runs: [
                {
                    tool: {
                        driver: {
                            name: fieldMap.toolName,
                            rules: Array.from(rulesById.values()),
                        },
                    },
                    results,
                },
            ],
        };
    }

    function createExtractor(context: DiagnosticParseContext = {}, defaultSource?: string): DiagnosticStreamExtractor {
        let capturing = false;
        let awaitingFirstToken = false;
        let openChar: '{' | '[' = '{';
        let closeChar: '}' | ']' = '}';
        let atLineStart = true;
        let depth = 0;
        let inString = false;
        let escaped = false;
        let buffer = '';
        let emitted = 0;

        function reset() {
            capturing = false;
            awaitingFirstToken = false;
            depth = 0;
            inString = false;
            escaped = false;
            buffer = '';
        }

        function isValidFirstToken(ch: string): boolean {
            if (openChar === '{') return ch === '"' || ch === '}';
            return (
                ch === '{' ||
                ch === '[' ||
                ch === ']' ||
                ch === '"' ||
                ch === '-' ||
                (ch >= '0' && ch <= '9') ||
                ch === 't' ||
                ch === 'f' ||
                ch === 'n'
            );
        }

        function emitPayload(payload: string, out: Diagnostic[]) {
            try {
                const parsed: unknown = JSON.parse(payload);
                const sarif = toSarif(parsed);
                const diags = parseSarifDocument(sarif, context, defaultSource ?? fieldMap.toolName);
                for (const diag of diags) {
                    if (emitted >= MAX_DIAGNOSTICS_PER_STREAM) break;
                    out.push(diag);
                    emitted++;
                }
            } catch {
                // Ignore non-JSON lines cleanly
            }
        }

        return {
            push(chunk: string): Diagnostic[] {
                const out: Diagnostic[] = [];
                if (!chunk || emitted >= MAX_DIAGNOSTICS_PER_STREAM) return out;

                for (let i = 0; i < chunk.length; i++) {
                    const ch = chunk[i];

                    if (!capturing) {
                        if (ch === '\n' || ch === '\r') {
                            atLineStart = true;
                        } else if (atLineStart && (ch === ' ' || ch === '\t')) {
                            // Remain at line start
                        } else if (atLineStart && (ch === '{' || ch === '[')) {
                            capturing = true;
                            awaitingFirstToken = true;
                            openChar = ch;
                            closeChar = ch === '{' ? '}' : ']';
                            atLineStart = false;
                            depth = 1;
                            inString = false;
                            escaped = false;
                            buffer = ch;
                        } else {
                            atLineStart = false;
                        }
                        continue;
                    }

                    if (awaitingFirstToken) {
                        if (ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r') {
                            buffer += ch;
                            continue;
                        }
                        if (!isValidFirstToken(ch)) {
                            reset();
                            atLineStart = false;
                            continue;
                        }
                        awaitingFirstToken = false;
                    }

                    if (buffer.length >= MAX_JSON_BUFFER_BYTES) {
                        reset();
                        atLineStart = ch === '\n' || ch === '\r';
                        continue;
                    }

                    buffer += ch;

                    if (inString) {
                        if (ch === '\n' || ch === '\r') {
                            reset();
                            atLineStart = true;
                            continue;
                        }
                        if (escaped) {
                            escaped = false;
                        } else if (ch === '\\') {
                            escaped = true;
                        } else if (ch === '"') {
                            inString = false;
                        }
                        continue;
                    }

                    if (ch === '"') {
                        inString = true;
                    } else if (ch === openChar) {
                        depth++;
                    } else if (ch === closeChar) {
                        depth--;
                        if (depth === 0) {
                            const payload = buffer;
                            reset();
                            emitPayload(payload, out);
                            atLineStart = false;
                        }
                    }
                }

                return out;
            },

            flush(): Diagnostic[] {
                const out: Diagnostic[] = [];
                if (capturing && depth === 0 && buffer.length > 0) {
                    const payload = buffer;
                    reset();
                    emitPayload(payload, out);
                } else {
                    reset();
                }
                return out;
            },
        };
    }

    const mapper: JsonToSarifMapper = {
        fieldMap,
        toSarif,
        createExtractor,
        toExtractorSpec(source?: string): DiagnosticExtractorSpec {
            return {kind: 'json-sarif', mapper, ...(source && {source})};
        },
    };

    return mapper;
}
