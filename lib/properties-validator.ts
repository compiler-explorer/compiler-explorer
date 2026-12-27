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

/**
 * Properties file validation module.
 *
 * This module provides validation functions for .properties files used in Compiler Explorer.
 * It operates in two modes:
 * - Raw file validation: Syntax and format checks on unparsed file content
 * - Semantic validation: Checking consistency using loaded CompilerProps
 */

import {parseProperties} from './properties.js';

export interface ValidationIssue {
    line: number;
    text: string;
    id?: string;
}

export interface ParsedProperty {
    key: string;
    value: string;
    line: number;
}

export interface ParsedPropertiesFile {
    filename: string;
    properties: ParsedProperty[];
    disabledIds: Set<string>;
    parseErrors: ValidationIssue[];
    // Overlays are loaded on top of a base file and may tweak compilers and groups that only the base defines.
    isOverlay: boolean;
}

export interface RawFileValidationResult {
    duplicateKeys: ValidationIssue[];
    emptyListElements: ValidationIssue[];
    typoCompilers: ValidationIssue[];
    invalidPropertyFormat: ValidationIssue[];
    suspiciousPaths: ValidationIssue[];
    duplicatedCompilerRefs: ValidationIssue[];
    duplicatedGroupRefs: ValidationIssue[];
    orphanedCompilerExe: ValidationIssue[];
    orphanedCompilerId: ValidationIssue[];
    orphanedGroups: ValidationIssue[];
    orphanedFormatterExe: ValidationIssue[];
    orphanedFormatterId: ValidationIssue[];
    orphanedToolExe: ValidationIssue[];
    orphanedToolId: ValidationIssue[];
    orphanedLibIds: ValidationIssue[];
    orphanedLibVersions: ValidationIssue[];
    invalidDefaultCompiler: ValidationIssue[];
    noCompilersList: boolean;
}

export interface RawValidatorOptions {
    checkSuspiciousPaths?: boolean;
}

// Regex patterns for property file validation
const PATTERNS = {
    property: /^([^#\s][^=]*)=(.*)$/,
    compilerId: /^compiler\.([^.]+)\./,
    typoCompilers: /^compilers\./,
    emptyList: /^.*(compilers|formatters|versions|tools|alias|exclude|libPath)=(.*::.*|:.*|.*:)$/,
    disabled: /^#\s*Disabled?:?\s*(.*)$/i,
    // Must be the file's first line, e.g. "# Overlay: tweaks c++.foo.properties for the foo-bar environment"
    overlay: /^#\s*Overlay\b/i,
};

// File patterns that are allowed to have no compilers list.
// These are non-language config files from the Python propscheck.py implementation.
const ALLOWED_EMPTY_COMPILERS_PATTERNS = [
    'execution.',
    'compiler-explorer.',
    'aws.',
    'asm-docs.',
    'builtin.',
    '.defaults.',
];

// Path prefixes considered valid for production config files.
// Anything outside these paths will be flagged as suspicious.
const VALID_PATH_PREFIXES = ['/opt/compiler-explorer', 'Z:/compilers'];

// Specific system paths that are always allowed. /usr/bin/ldd is used as a tool
// in many language configs to show shared library dependencies of compiled executables.
const ALLOWED_SYSTEM_PATHS = ['/usr/bin/ldd'];

function isSuspiciousPath(path: string): boolean {
    if (ALLOWED_SYSTEM_PATHS.includes(path)) return false;
    return !VALID_PATH_PREFIXES.some(prefix => path.startsWith(prefix));
}

/**
 * Parse a colon-separated list of compiler/group references.
 * Handles group references (&groupname), remote references (id@host), and regular IDs.
 */
export function parseCompilersList(value: string): string[] {
    if (!value?.trim()) return [];
    return value.split(':').filter(id => id.trim() !== '');
}

/**
 * Parse a properties file content into a structured format with line numbers.
 * Uses the main properties parser for error detection.
 */
export function parsePropertiesFileRaw(content: string, filename: string): ParsedPropertiesFile {
    const properties: ParsedProperty[] = [];
    const disabledIds = new Set<string>();
    const parseErrors: ValidationIssue[] = [];

    // Use the main parser to collect format errors via callback
    parseProperties(content, filename, {
        onError: error => parseErrors.push({line: error.line, text: error.text}),
    });

    // Also collect our own structured properties with line numbers
    const lines = content.split('\n');
    const isOverlay = PATTERNS.overlay.test(lines[0]?.trim() ?? '');
    for (let i = 0; i < lines.length; i++) {
        const lineNumber = i + 1;
        const text = lines[i].trim();

        if (!text) continue;

        // Check for Disabled: comments
        const disabledMatch = text.match(PATTERNS.disabled);
        if (disabledMatch) {
            const ids = disabledMatch[1].split(/\s+/).filter(id => id.trim() !== '');
            for (const id of ids) {
                disabledIds.add(id);
            }
            continue;
        }

        // Skip other comments
        if (text.startsWith('#')) continue;

        // Parse property line
        const match = text.match(PATTERNS.property);
        if (match) {
            properties.push({
                key: match[1].trim(),
                value: match[2].trim(),
                line: lineNumber,
            });
        }
    }

    return {filename, properties, disabledIds, parseErrors, isOverlay};
}

/** What a file lists of one kind of thing (compilers, tools, ...) and what it defines, each id with a line number. */
class Section {
    readonly listed = new Map<string, number>();
    readonly defined = new Map<string, number>();
    readonly exes = new Map<string, number>();

    list(ids: string[], line: number) {
        for (const id of ids) this.listed.set(id, line);
    }

    define(id: string, line: number) {
        if (!this.defined.has(id)) this.defined.set(id, line);
    }
}

/** The ids that are listed but not defined, and then those that are defined but not listed. */
function findOrphans(listed: Map<string, number>, defined: Map<string, number>): ValidationIssue[] {
    return [...[...listed].filter(([id]) => !defined.has(id)), ...[...defined].filter(([id]) => !listed.has(id))].map(
        ([id, line]) => ({line, text: id, id}),
    );
}

/**
 * Validate a parsed properties file for various issues.
 */
export function validateRawFile(
    parsed: ParsedPropertiesFile,
    options: RawValidatorOptions = {},
): RawFileValidationResult {
    const result: RawFileValidationResult = {
        duplicateKeys: [],
        emptyListElements: [],
        typoCompilers: [],
        invalidPropertyFormat: [...parsed.parseErrors], // Copy parse errors from library
        suspiciousPaths: [],
        duplicatedCompilerRefs: [],
        duplicatedGroupRefs: [],
        orphanedCompilerExe: [],
        orphanedCompilerId: [],
        orphanedGroups: [],
        orphanedFormatterExe: [],
        orphanedFormatterId: [],
        orphanedToolExe: [],
        orphanedToolId: [],
        orphanedLibIds: [],
        orphanedLibVersions: [],
        invalidDefaultCompiler: [],
        noCompilersList: false,
    };

    const seenKeys = new Set<string>();
    const compilers = new Section();
    const groups = new Section();
    const formatters = new Section();
    const tools = new Section();
    const libs = new Section();
    const libVersions = new Section(); // "libid version"
    const sections = new Map([
        ['compiler', compilers],
        ['group', groups],
        ['formatter', formatters],
        ['tools', tools],
    ]);
    const groupMembers = new Map<string, string[]>();

    let defaultCompiler: {id: string; line: number} | undefined;

    const checkSuspicious =
        options.checkSuspiciousPaths &&
        !parsed.filename.endsWith('.defaults.properties') &&
        !parsed.filename.endsWith('.local.properties');

    const listCompilers = (ids: string[], line: number) => {
        for (const id of ids) {
            if (id.startsWith('&')) {
                const groupName = id.slice(1);
                if (groups.listed.has(groupName)) {
                    result.duplicatedGroupRefs.push({line, text: groupName, id: groupName});
                }
                groups.listed.set(groupName, line);
            } else if (!id.includes('@')) {
                // Not a remote reference
                if (compilers.listed.has(id)) result.duplicatedCompilerRefs.push({line, text: id, id});
                compilers.listed.set(id, line);
            }
        }
    };

    // First pass: collect all data
    for (const {key, value, line} of parsed.properties) {
        const fullLine = `${key}=${value}`;

        if (seenKeys.has(key)) result.duplicateKeys.push({line, text: key, id: key});
        seenKeys.add(key);

        // Check for typo: compilers. instead of compiler.
        if (PATTERNS.typoCompilers.test(key)) {
            result.typoCompilers.push({line, text: fullLine, id: key});
        }

        if (PATTERNS.emptyList.test(fullLine)) {
            result.emptyListElements.push({line, text: fullLine});
        }

        switch (key) {
            case 'compilers':
                listCompilers(parseCompilersList(value), line);
                break;
            case 'alias':
                for (const id of parseCompilersList(value)) compilers.exes.set(id, line);
                break;
            case 'defaultCompiler':
                defaultCompiler = {id: value, line};
                break;
            case 'formatters':
                formatters.list(parseCompilersList(value), line);
                break;
            case 'tools':
                tools.list(parseCompilersList(value), line);
                break;
            case 'libs':
                libs.list(parseCompilersList(value), line);
                break;
        }

        // The rest are properties of one thing, such as compiler.X.exe or libs.X.versions.Y.version
        const [prefix, id, ...rest] = key.split('.');
        if (!id || rest.length === 0) continue;
        const property = rest.join('.');

        const section = sections.get(prefix);
        if (section) {
            section.define(id, line);
            if (property === 'exe') {
                section.exes.set(id, line);
                if (checkSuspicious && section !== groups && isSuspiciousPath(value)) {
                    result.suspiciousPaths.push({line, text: value, id});
                }
            }
        }

        if (prefix === 'group' && property === 'compilers') {
            const ids = parseCompilersList(value);
            groupMembers.set(id, ids);
            listCompilers(ids, line);
        }

        if (prefix === 'libs' && property === 'versions') {
            libs.define(id, line);
            const versions = parseCompilersList(value);
            libVersions.list(
                versions.map(version => `${id} ${version}`),
                line,
            );
        }

        if (prefix === 'libs' && rest[0] === 'versions' && rest[2] === 'version') {
            libVersions.define(`${id} ${rest[1]}`, line);
        }
    }

    // Second pass: compute symmetric differences (orphans)

    // Compilers inherit properties from their group and its parents, so a group.X.exe= counts as the exe of every
    // compiler in that group, including those in nested groups.
    const creditGroupExe = (groupName: string, line: number, visited: Set<string>) => {
        if (visited.has(groupName)) return;
        visited.add(groupName);
        for (const id of groupMembers.get(groupName) ?? []) {
            if (id.startsWith('&')) {
                creditGroupExe(id.slice(1), line, visited);
            } else if (!id.includes('@') && !compilers.exes.has(id)) {
                compilers.exes.set(id, line);
            }
        }
    };
    for (const groupName of groups.exes.keys()) {
        creditGroupExe(groupName, groups.listed.get(groupName) ?? 0, new Set());
    }

    if (!parsed.isOverlay) {
        if (compilers.exes.size > 0) result.orphanedCompilerExe = findOrphans(compilers.listed, compilers.exes);
        if (compilers.defined.size > 0) result.orphanedCompilerId = findOrphans(compilers.listed, compilers.defined);
        result.orphanedGroups = findOrphans(groups.listed, groups.defined);
    }
    result.orphanedFormatterExe = findOrphans(formatters.listed, formatters.exes);
    result.orphanedFormatterId = findOrphans(formatters.listed, formatters.defined);
    result.orphanedToolExe = findOrphans(tools.listed, tools.exes);
    result.orphanedToolId = findOrphans(tools.listed, tools.defined);
    // Only check libs if libs= is explicitly declared
    if (seenKeys.has('libs')) result.orphanedLibIds = findOrphans(libs.listed, libs.defined);
    result.orphanedLibVersions = findOrphans(libVersions.listed, libVersions.defined);

    // Invalid default compiler (default not in listed)
    // If defaultCompiler is set but doesn't appear in the compilers list, it's invalid
    // This matches Python behaviour where bad_default = default_compiler - listed_compilers
    // Skip if defaultCompiler is empty (some files have defaultCompiler= with no value)
    if (defaultCompiler?.id && !compilers.listed.has(defaultCompiler.id)) {
        result.invalidDefaultCompiler.push({
            line: defaultCompiler.line,
            text: defaultCompiler.id,
            id: defaultCompiler.id,
        });
    }

    // Check for missing compilers= in language files
    // A language file (e.g., c++.amazon.properties) should have either compilers= or group definitions
    const isAllowedEmpty = ALLOWED_EMPTY_COMPILERS_PATTERNS.some(pattern => parsed.filename.includes(pattern));
    const isLanguageFile = !parsed.isOverlay && !isAllowedEmpty && parsed.filename.endsWith('.properties');

    if (isLanguageFile) {
        const hasCompilersList = seenKeys.has('compilers');
        const hasGroups = groups.defined.size > 0 || groups.listed.size > 0;
        const hasCompilerDefinitions = compilers.exes.size > 0 || compilers.defined.size > 0;

        // If the file defines compilers but has no compilers= or groups, flag it
        if (hasCompilerDefinitions && !hasCompilersList && !hasGroups) {
            result.noCompilersList = true;
        }
    }

    return result;
}

/**
 * Filter out disabled IDs from validation issues.
 */
export function filterDisabled(result: RawFileValidationResult, disabledIds: Set<string>): RawFileValidationResult {
    const {noCompilersList, ...issueLists} = result;
    const filtered = {...result};
    for (const kind of Object.keys(issueLists) as (keyof typeof issueLists)[]) {
        filtered[kind] = issueLists[kind].filter(issue => !issue.id || !disabledIds.has(issue.id));
    }
    return filtered;
}

export interface CrossFileValidationResult {
    duplicateCompilerIds: Map<string, Array<{filename: string; line: number}>>;
}

/**
 * Check for compiler IDs defined in multiple files.
 * Takes parsed files rather than filenames to allow testing.
 */
export function validateCrossFileCompilerIds(
    files: Array<{filename: string; parsed: ParsedPropertiesFile}>,
): CrossFileValidationResult {
    const compilerIdLocations = new Map<string, Array<{filename: string; line: number}>>();

    for (const {filename, parsed} of files) {
        const seenInFile = new Set<string>();

        for (const prop of parsed.properties) {
            const match = prop.key.match(PATTERNS.compilerId);
            if (match) {
                const compilerId = match[1];
                if (!seenInFile.has(compilerId)) {
                    seenInFile.add(compilerId);
                    const locations = compilerIdLocations.get(compilerId) ?? [];
                    locations.push({filename, line: prop.line});
                    compilerIdLocations.set(compilerId, locations);
                }
            }
        }
    }

    // Filter to only those with duplicates
    const duplicateCompilerIds = new Map<string, Array<{filename: string; line: number}>>();
    for (const [id, locations] of compilerIdLocations) {
        if (locations.length > 1) {
            duplicateCompilerIds.set(id, locations);
        }
    }

    return {duplicateCompilerIds};
}
