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
    DiagnosticCode,
    DiagnosticFix,
    DiagnosticFixEdit,
    DiagnosticLocation,
    DiagnosticRelatedLocation,
    DiagnosticSeverity,
} from '../../types/diagnostics/diagnostics.interfaces.js';
import {
    DiagnosticParseContext,
    DiagnosticStreamExtractor,
    MAX_DIAGNOSTICS_PER_STREAM,
    mapSeverityName,
    normalizeDiagnosticFile,
    sanitizeHttpsUrl,
} from './types.js';

const MAX_SARIF_BUFFER_BYTES = 16 * 1024 * 1024;

type SarifMessage = {
    text?: string;
    markdown?: string;
    id?: string;
    arguments?: string[];
};

type SarifRegion = {
    startLine?: number;
    startColumn?: number;
    endLine?: number;
    endColumn?: number;
};

type SarifArtifactLocation = {
    uri?: string;
    uriBaseId?: string;
};

type SarifPhysicalLocation = {
    artifactLocation?: SarifArtifactLocation;
    region?: SarifRegion;
};

type SarifLocation = {
    id?: number;
    physicalLocation?: SarifPhysicalLocation;
    message?: SarifMessage;
};

type SarifThreadFlowLocation = {
    location?: SarifLocation;
};

type SarifCodeFlow = {
    message?: SarifMessage;
    threadFlows?: {locations?: SarifThreadFlowLocation[]}[];
};

type SarifReplacement = {
    deletedRegion?: SarifRegion;
    insertedContent?: {text?: string};
};

type SarifFix = {
    description?: SarifMessage;
    artifactChanges?: {
        artifactLocation?: SarifArtifactLocation;
        replacements?: SarifReplacement[];
    }[];
};

type SarifRule = {
    id?: string;
    name?: string;
    helpUri?: string;
    defaultConfiguration?: {level?: string};
    messageStrings?: Record<string, SarifMessage>;
};

type SarifResult = {
    ruleId?: string;
    ruleIndex?: number;
    level?: string;
    message?: SarifMessage;
    locations?: SarifLocation[];
    relatedLocations?: SarifLocation[];
    codeFlows?: SarifCodeFlow[];
    fixes?: SarifFix[];
    suppressions?: {status?: string}[];
};

type SarifRun = {
    tool?: {
        driver?: {
            name?: string;
            rules?: SarifRule[];
        };
        extensions?: {
            name?: string;
            rules?: SarifRule[];
        }[];
    };
    originalUriBaseIds?: Record<string, SarifArtifactLocation>;
    results?: SarifResult[];
};

export type SarifLog = {
    $schema?: string;
    version?: string;
    runs?: SarifRun[];
};

function isRecord(value: unknown): value is Record<string, unknown> {
    return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isPositiveInt(value: unknown): value is number {
    return typeof value === 'number' && Number.isInteger(value) && value >= 1;
}

function resolveArtifactUri(
    artifact: SarifArtifactLocation | undefined,
    uriBases: Record<string, SarifArtifactLocation> | undefined,
): string | undefined {
    if (!artifact?.uri) return undefined;
    if (!artifact.uriBaseId || !uriBases || !Object.hasOwn(uriBases, artifact.uriBaseId)) return artifact.uri;
    const baseObj = uriBases[artifact.uriBaseId];
    const base = isRecord(baseObj) && typeof baseObj.uri === 'string' ? baseObj.uri : undefined;
    if (!base) return artifact.uri;
    const normalizedBase = base.endsWith('/') ? base : `${base}/`;
    return `${normalizedBase}${artifact.uri}`;
}

function resolveMessage(message: SarifMessage | undefined, rule: SarifRule | undefined): string | undefined {
    if (!message || !isRecord(message)) return undefined;
    let text =
        typeof message.text === 'string'
            ? message.text
            : typeof message.markdown === 'string'
              ? message.markdown
              : undefined;
    if (
        !text &&
        typeof message.id === 'string' &&
        isRecord(rule?.messageStrings) &&
        Object.hasOwn(rule.messageStrings, message.id)
    ) {
        const template = rule.messageStrings[message.id];
        if (isRecord(template)) {
            text =
                typeof template.text === 'string'
                    ? template.text
                    : typeof template.markdown === 'string'
                      ? template.markdown
                      : undefined;
        }
    }
    if (!text) return undefined;
    if (Array.isArray(message.arguments) && message.arguments.length > 0) {
        text = text.replace(/\{(\d+)\}/g, (match, idxStr: string) => {
            const idx = Number.parseInt(idxStr, 10);
            const arg = idx >= 0 && idx < message.arguments!.length ? message.arguments![idx] : undefined;
            return typeof arg === 'string' ? arg : match;
        });
    }
    return text.trim();
}

function parsePhysicalLocation(
    physical: SarifPhysicalLocation | undefined,
    uriBases: Record<string, SarifArtifactLocation> | undefined,
    context: DiagnosticParseContext,
): DiagnosticLocation | undefined {
    if (!physical) return undefined;
    const region = physical.region;
    if (!isPositiveInt(region?.startLine)) return undefined;

    const rawUri = resolveArtifactUri(physical.artifactLocation, uriBases);
    const file = normalizeDiagnosticFile(rawUri, context);

    const location: DiagnosticLocation = {
        line: region.startLine,
        ...(file !== undefined && {file}),
        ...(isPositiveInt(region.startColumn) && {column: region.startColumn}),
        ...(isPositiveInt(region.endLine) && {endLine: region.endLine}),
        ...(isPositiveInt(region.endColumn) && {endColumn: region.endColumn}),
    };
    return location;
}

function parseSarifFixes(
    rawFixes: SarifFix[] | undefined,
    uriBases: Record<string, SarifArtifactLocation> | undefined,
    context: DiagnosticParseContext,
): DiagnosticFix[] | undefined {
    if (!Array.isArray(rawFixes) || rawFixes.length === 0) return undefined;
    const fixes: DiagnosticFix[] = [];

    for (const fix of rawFixes) {
        if (!isRecord(fix) || !Array.isArray(fix.artifactChanges)) continue;
        const edits: DiagnosticFixEdit[] = [];
        for (const change of fix.artifactChanges) {
            if (!isRecord(change) || !Array.isArray(change.replacements)) continue;
            const rawUri = resolveArtifactUri(change.artifactLocation, uriBases);
            const file = normalizeDiagnosticFile(rawUri, context);
            for (const rep of change.replacements) {
                if (!isRecord(rep)) continue;
                const region = rep.deletedRegion;
                if (!region || !isPositiveInt(region.startLine)) continue;
                edits.push({
                    ...(file !== undefined && {file}),
                    line: region.startLine,
                    ...(isPositiveInt(region.startColumn) && {column: region.startColumn}),
                    ...(isPositiveInt(region.endLine) && {endLine: region.endLine}),
                    ...(isPositiveInt(region.endColumn) && {endColumn: region.endColumn}),
                    replacement: typeof rep.insertedContent?.text === 'string' ? rep.insertedContent.text : '',
                });
            }
        }
        if (edits.length > 0) {
            const title = resolveMessage(fix.description, undefined) || 'Apply fix';
            fixes.push({title, edits});
        }
    }

    return fixes.length > 0 ? fixes : undefined;
}

function isSuppressed(result: SarifResult): boolean {
    if (!Array.isArray(result.suppressions) || result.suppressions.length === 0) return false;
    return result.suppressions.some(s => isRecord(s) && (s.status === undefined || s.status === 'accepted'));
}

function buildRuleLookup(run: SarifRun): {byId: Map<string, SarifRule>; byIndex: SarifRule[]} {
    const byId = new Map<string, SarifRule>();
    const driverRules = Array.isArray(run.tool?.driver?.rules) ? run.tool.driver.rules : [];
    for (const rule of driverRules) {
        if (isRecord(rule) && typeof rule.id === 'string') {
            byId.set(rule.id, rule);
        }
    }
    if (Array.isArray(run.tool?.extensions)) {
        for (const ext of run.tool.extensions) {
            if (!Array.isArray(ext?.rules)) continue;
            for (const rule of ext.rules) {
                if (isRecord(rule) && typeof rule.id === 'string' && !byId.has(rule.id)) {
                    byId.set(rule.id, rule);
                }
            }
        }
    }
    return {byId, byIndex: driverRules};
}

/** Checks whether a parsed JSON value is a valid SARIF 2.1.0 log object. */
export function isSarifLog(value: unknown): value is SarifLog {
    if (!isRecord(value)) return false;
    if (typeof value.version !== 'string' || !value.version.startsWith('2.1.')) return false;
    return Array.isArray(value.runs);
}

/** Parses an already-decoded SARIF 2.1.0 log object into typed `Diagnostic` entries. */
export function parseSarifDocument(
    doc: unknown,
    context: DiagnosticParseContext = {},
    defaultSource?: string,
): Diagnostic[] {
    if (!isSarifLog(doc)) return [];
    const diagnostics: Diagnostic[] = [];

    for (const run of doc.runs ?? []) {
        if (!isRecord(run) || !Array.isArray(run.results)) continue;
        const source =
            (typeof run.tool?.driver?.name === 'string' && run.tool.driver.name.trim()) ||
            defaultSource ||
            context.sourceName;
        const {byId, byIndex} = buildRuleLookup(run);
        const uriBases = isRecord(run.originalUriBaseIds) ? run.originalUriBaseIds : undefined;

        for (const result of run.results) {
            if (diagnostics.length >= MAX_DIAGNOSTICS_PER_STREAM) return diagnostics;
            if (!isRecord(result) || isSuppressed(result)) continue;

            const rule: SarifRule | undefined =
                (typeof result.ruleId === 'string' ? byId.get(result.ruleId) : undefined) ??
                (typeof result.ruleIndex === 'number' &&
                Number.isInteger(result.ruleIndex) &&
                result.ruleIndex >= 0 &&
                result.ruleIndex < byIndex.length
                    ? byIndex[result.ruleIndex]
                    : undefined);

            const message = resolveMessage(result.message, rule);
            if (!message) continue;

            const severity = mapSeverityName(
                result.level ?? rule?.defaultConfiguration?.level,
                DiagnosticSeverity.Warning,
            );

            const primaryLocation = Array.isArray(result.locations)
                ? parsePhysicalLocation(result.locations[0]?.physicalLocation, uriBases, context)
                : undefined;

            const ruleValue =
                (typeof result.ruleId === 'string' && result.ruleId.trim()) ||
                (typeof rule?.id === 'string' && rule.id.trim()) ||
                undefined;
            const ruleUrl = sanitizeHttpsUrl(rule?.helpUri);
            const code: DiagnosticCode | undefined = ruleValue
                ? {value: ruleValue, ...(ruleUrl && {url: ruleUrl})}
                : undefined;

            const related: DiagnosticRelatedLocation[] = [];
            if (Array.isArray(result.relatedLocations)) {
                for (const rel of result.relatedLocations) {
                    const loc = parsePhysicalLocation(rel?.physicalLocation, uriBases, context);
                    if (!loc) continue;
                    related.push({
                        ...loc,
                        message: resolveMessage(rel.message, rule) || 'related location',
                    });
                }
            }
            if (Array.isArray(result.codeFlows)) {
                for (const flow of result.codeFlows) {
                    if (!Array.isArray(flow?.threadFlows)) continue;
                    for (const threadFlow of flow.threadFlows) {
                        if (!Array.isArray(threadFlow?.locations)) continue;
                        for (const step of threadFlow.locations) {
                            const loc = parsePhysicalLocation(step?.location?.physicalLocation, uriBases, context);
                            if (!loc) continue;
                            related.push({
                                ...loc,
                                message: resolveMessage(step.location?.message, rule) || 'flow step',
                            });
                        }
                    }
                }
            }

            const fixes = parseSarifFixes(result.fixes, uriBases, context);

            diagnostics.push({
                severity,
                message,
                ...(primaryLocation && {location: primaryLocation}),
                ...(code && {code}),
                ...(source && {source}),
                origin: 'sarif',
                ...(related.length > 0 && {related}),
                ...(fixes && {fixes}),
            });
        }
    }

    return diagnostics;
}

/**
 * Chunk-safe streaming SARIF 2.1.0 extractor.
 * Extracts standalone or stderr-embedded SARIF JSON documents across arbitrary chunk boundaries
 * without swallowing surrounding plain-text compiler output.
 */
export function createSarifExtractor(
    context: DiagnosticParseContext = {},
    defaultSource?: string,
): DiagnosticStreamExtractor {
    let capturing = false;
    let awaitingFirstKey = false;
    let atLineStart = true;
    let depth = 0;
    let inString = false;
    let escaped = false;
    let buffer = '';
    let emitted = 0;

    function resetCapture() {
        capturing = false;
        awaitingFirstKey = false;
        depth = 0;
        inString = false;
        escaped = false;
        buffer = '';
    }

    function tryEmitBuffer(out: Diagnostic[]) {
        const payload = buffer;
        resetCapture();
        if (!payload.includes('"runs"') || !payload.includes('"version"')) return;
        try {
            const parsed: unknown = JSON.parse(payload);
            const items = parseSarifDocument(parsed, context, defaultSource);
            for (const item of items) {
                if (emitted >= MAX_DIAGNOSTICS_PER_STREAM) break;
                out.push(item);
                emitted++;
            }
        } catch {
            // Not valid JSON; ignore cleanly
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
                        // Stay at line start across leading whitespace
                    } else if (atLineStart && ch === '{') {
                        capturing = true;
                        awaitingFirstKey = true;
                        atLineStart = false;
                        depth = 1;
                        inString = false;
                        escaped = false;
                        buffer = '{';
                    } else {
                        atLineStart = false;
                    }
                    continue;
                }

                if (awaitingFirstKey) {
                    if (ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r') {
                        buffer += ch;
                        continue;
                    }
                    if (ch !== '"' && ch !== '}') {
                        resetCapture();
                        atLineStart = false;
                        continue;
                    }
                    awaitingFirstKey = false;
                }

                if (buffer.length >= MAX_SARIF_BUFFER_BYTES) {
                    resetCapture();
                    atLineStart = ch === '\n' || ch === '\r';
                    continue;
                }

                buffer += ch;

                if (inString) {
                    // RFC 8259 forbids unescaped control characters including raw newlines inside JSON strings;
                    // abort capture immediately so a stray quote in non-JSON stderr never swallows the stream.
                    if (ch === '\n' || ch === '\r') {
                        resetCapture();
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
                } else if (ch === '{') {
                    depth++;
                } else if (ch === '}') {
                    depth--;
                    if (depth === 0) {
                        tryEmitBuffer(out);
                        atLineStart = false;
                    }
                }
            }

            return out;
        },

        flush(): Diagnostic[] {
            const out: Diagnostic[] = [];
            if (capturing && depth === 0 && buffer.length > 0) {
                tryEmitBuffer(out);
            } else {
                resetCapture();
            }
            return out;
        },
    };
}
