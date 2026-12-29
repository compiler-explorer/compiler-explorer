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
    PROBLEM_MATCHER_SEVERITIES,
    type ProblemMatcher,
    type ProblemMatcherConfig,
    type ProblemMatcherConfigEntry,
    type ProblemMatcherSeverity,
    type SerializedProblemMatcher,
    type SerializedProblemPattern,
} from '../../types/diagnostics/diagnostics.interfaces.js';
import {assert} from '../assert.js';
import {canonicalizeProblemMatcherName, getProblemMatcherByName, getRegisteredProblemMatcherNames} from './matchers.js';

const ALLOWED_MATCHER_KEYS = new Set(['name', 'owner', 'severity', 'fileLocation', 'pattern']);
const ALLOWED_PATTERN_KEYS = new Set([
    'regexp',
    'kind',
    'file',
    'location',
    'line',
    'column',
    'endLine',
    'endColumn',
    'severity',
    'code',
    'message',
    'loop',
]);
const CAPTURE_GROUP_KEYS = [
    'file',
    'location',
    'line',
    'column',
    'endLine',
    'endColumn',
    'severity',
    'code',
    'message',
] as const;
const ALLOWED_FILE_LOCATIONS = new Set(['absolute', 'relative', 'autoDetect']);
const ALLOWED_PATTERN_KINDS = new Set(['file', 'location']);

function isPlainObject(value: unknown): value is Record<string, unknown> {
    return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isProblemMatcherSeverity(value: unknown): value is ProblemMatcherSeverity {
    return typeof value === 'string' && (PROBLEM_MATCHER_SEVERITIES as readonly string[]).includes(value);
}

function validateFileLocation(raw: unknown, context: string): SerializedProblemMatcher['fileLocation'] {
    if (typeof raw === 'string') {
        assert(
            ALLOWED_FILE_LOCATIONS.has(raw),
            `Invalid problemMatcher fileLocation "${raw}" for ${context}; expected "absolute", "relative", "autoDetect", or ["relative", "<base>"]`,
        );
        return raw as 'absolute' | 'relative' | 'autoDetect';
    }
    if (
        Array.isArray(raw) &&
        raw.length === 2 &&
        raw[0] === 'relative' &&
        typeof raw[1] === 'string' &&
        raw[1].trim().length > 0
    ) {
        return ['relative', raw[1]];
    }
    throw new Error(
        `Invalid problemMatcher fileLocation for ${context}; expected "absolute", "relative", "autoDetect", or ["relative", "<base>"]`,
    );
}

function validatePattern(
    raw: unknown,
    context: string,
    index: number,
    totalPatterns: number,
): SerializedProblemPattern {
    assert(isPlainObject(raw), `Invalid problemMatcher pattern[${index}] for ${context}: expected an object`);

    for (const key of Object.keys(raw)) {
        assert(ALLOWED_PATTERN_KEYS.has(key), `Unknown problemMatcher pattern key "${key}" for ${context}`);
    }

    assert(
        typeof raw.regexp === 'string' && raw.regexp.length > 0,
        `Invalid problemMatcher pattern[${index}].regexp for ${context}: expected a non-empty string`,
    );
    try {
        new RegExp(raw.regexp);
    } catch (err) {
        const reason = err instanceof Error ? err.message : String(err);
        throw new Error(`Invalid problemMatcher pattern[${index}].regexp for ${context}: ${reason}`);
    }

    const pattern: SerializedProblemPattern = {regexp: raw.regexp};

    if (raw.kind !== undefined) {
        assert(
            typeof raw.kind === 'string' && ALLOWED_PATTERN_KINDS.has(raw.kind),
            `Invalid problemMatcher pattern[${index}].kind for ${context}: expected "file" or "location"`,
        );
        pattern.kind = raw.kind as 'file' | 'location';
    }

    for (const groupKey of CAPTURE_GROUP_KEYS) {
        const val = raw[groupKey];
        if (val !== undefined) {
            assert(
                typeof val === 'number' && Number.isInteger(val) && val >= 1,
                `Invalid problemMatcher pattern[${index}].${groupKey} for ${context}: expected a positive integer capture group`,
            );
            pattern[groupKey] = val;
        }
    }

    if (raw.loop !== undefined) {
        assert(
            typeof raw.loop === 'boolean',
            `Invalid problemMatcher pattern[${index}].loop for ${context}: expected a boolean`,
        );
        if (raw.loop) {
            assert(
                totalPatterns > 1 && index === totalPatterns - 1,
                `Invalid problemMatcher pattern[${index}].loop for ${context}: loop is only supported on the final pattern of a multi-line pattern array`,
            );
        }
        pattern.loop = raw.loop;
    }

    return pattern;
}

function validateSerializedMatcher(raw: unknown, context: string): SerializedProblemMatcher {
    assert(isPlainObject(raw), `Invalid problemMatcher definition for ${context}: expected an object`);

    for (const key of Object.keys(raw)) {
        assert(ALLOWED_MATCHER_KEYS.has(key), `Unknown problemMatcher key "${key}" for ${context}`);
    }

    assert(raw.pattern !== undefined, `Invalid problemMatcher definition for ${context}: missing required "pattern"`);

    const rawPatterns = Array.isArray(raw.pattern) ? raw.pattern : [raw.pattern];
    assert(
        rawPatterns.length > 0,
        `Invalid problemMatcher definition for ${context}: "pattern" array must not be empty`,
    );

    const validatedPatterns = rawPatterns.map((p, idx) => validatePattern(p, context, idx, rawPatterns.length));
    assert(
        validatedPatterns.some(p => p.message !== undefined),
        `Invalid problemMatcher definition for ${context}: at least one pattern must specify a "message" capture group`,
    );

    const matcher: SerializedProblemMatcher = {
        pattern: Array.isArray(raw.pattern) ? validatedPatterns : validatedPatterns[0],
    };

    if (raw.name !== undefined) {
        assert(
            typeof raw.name === 'string' && raw.name.trim().length > 0,
            `Invalid problemMatcher.name for ${context}: expected a non-empty string`,
        );
        matcher.name = raw.name.trim();
    }

    if (raw.owner !== undefined) {
        assert(
            typeof raw.owner === 'string' && raw.owner.trim().length > 0,
            `Invalid problemMatcher.owner for ${context}: expected a non-empty string`,
        );
        matcher.owner = raw.owner.trim();
    }

    if (raw.severity !== undefined) {
        assert(
            isProblemMatcherSeverity(raw.severity),
            `Invalid problemMatcher.severity "${String(raw.severity)}" for ${context}; expected one of ${PROBLEM_MATCHER_SEVERITIES.join('|')}`,
        );
        matcher.severity = raw.severity;
    }

    if (raw.fileLocation !== undefined) {
        matcher.fileLocation = validateFileLocation(raw.fileLocation, context);
    }

    return matcher;
}

function resolveNamedEntry(rawName: string, compilerId: string): ProblemMatcherConfigEntry {
    const token = rawName.trim();
    assert(token.length > 0, `Invalid empty problemMatcher name for ${compilerId}`);
    const canonical = canonicalizeProblemMatcherName(token);
    if (!canonical) {
        const known = getRegisteredProblemMatcherNames().join(', ');
        throw new Error(
            `Unknown problemMatcher "${token}" for ${compilerId}; expected a VS Code problem matcher JSON definition or one of: ${known}`,
        );
    }
    return {kind: 'named', name: canonical};
}

/**
 * Parses and validates a compiler's `.properties` `problemMatcher` value at discovery time.
 *
 * Accepts:
 * - empty / `undefined` -> `undefined` (use compiler default matchers)
 * - a registered matcher name or `:`-separated list of names (e.g. `$gcc`, `msvc`, `$gcc:$ce-generic`, `$rustc`)
 * - a VS Code-compatible JSON `ProblemMatcher` object (`{...}`)
 * - a JSON array (`[...]`) of registered matcher names and/or VS Code-compatible `ProblemMatcher` objects
 */
export function parseProblemMatcherProperty(rawValue: unknown, compilerId: string): ProblemMatcherConfig | undefined {
    if (rawValue === undefined) return undefined;
    assert(
        typeof rawValue === 'string',
        `Invalid problemMatcher value for ${compilerId}: expected a string, got ${typeof rawValue} (${String(
            rawValue,
        )})`,
    );

    const trimmed = rawValue.trim();
    if (trimmed === '') return undefined;

    if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
        let parsed: unknown;
        try {
            parsed = JSON.parse(trimmed);
        } catch (err) {
            const reason = err instanceof Error ? err.message : String(err);
            throw new Error(`Invalid problemMatcher JSON for ${compilerId}: ${reason}`);
        }

        if (Array.isArray(parsed)) {
            assert(parsed.length > 0, `Invalid problemMatcher for ${compilerId}: JSON array must not be empty`);
            return parsed.map((item, idx): ProblemMatcherConfigEntry => {
                if (typeof item === 'string') {
                    return resolveNamedEntry(item, compilerId);
                }
                return {kind: 'custom', matcher: validateSerializedMatcher(item, `${compilerId}[${idx}]`)};
            });
        }

        return [{kind: 'custom', matcher: validateSerializedMatcher(parsed, compilerId)}];
    }

    const tokens = trimmed.split(':');
    return tokens.map(token => resolveNamedEntry(token, compilerId));
}

/**
 * Validates a deserialised `ProblemMatcherConfig` (e.g. from prediscovered compiler JSON)
 * so malformed or unknown matcher definitions fail loudly at startup.
 */
export function validateProblemMatcherConfig(config: unknown, compilerId: string): ProblemMatcherConfig {
    assert(
        Array.isArray(config) && config.length > 0,
        `Invalid prediscovered problemMatcher config for ${compilerId}: expected a non-empty array`,
    );
    return config.map((entry, idx): ProblemMatcherConfigEntry => {
        assert(
            isPlainObject(entry),
            `Invalid prediscovered problemMatcher entry[${idx}] for ${compilerId}: expected an object`,
        );
        if (entry.kind === 'named') {
            assert(
                typeof entry.name === 'string',
                `Invalid prediscovered problemMatcher entry[${idx}].name for ${compilerId}: expected a string`,
            );
            return resolveNamedEntry(entry.name, compilerId);
        }
        if (entry.kind === 'custom') {
            return {
                kind: 'custom',
                matcher: validateSerializedMatcher(entry.matcher, `${compilerId}[${idx}]`),
            };
        }
        throw new Error(
            `Invalid prediscovered problemMatcher entry[${idx}].kind "${String(entry.kind)}" for ${compilerId}`,
        );
    });
}

/** Expands a validated `ProblemMatcherConfig` into executable `ProblemMatcher` definitions. */
export function resolveProblemMatcherConfig(
    config: ProblemMatcherConfig,
    compilerId = '<unknown>',
): readonly ProblemMatcher[] {
    const resolved: ProblemMatcher[] = [];
    for (const entry of config) {
        switch (entry.kind) {
            case 'named': {
                const matchers = getProblemMatcherByName(entry.name);
                assert(
                    matchers !== undefined,
                    `Unknown problemMatcher "${entry.name}" for ${compilerId}; expected one of: ${getRegisteredProblemMatcherNames().join(', ')}`,
                );
                resolved.push(...matchers);
                break;
            }
            case 'custom':
                resolved.push(entry.matcher);
                break;
        }
    }
    return resolved;
}
