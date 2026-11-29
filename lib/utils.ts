// Copyright (c) 2016, Compiler Explorer Authors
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

import crypto from 'node:crypto';
import * as fsSync from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Buffer} from 'buffer';

import {ComponentConfig, ItemConfigType} from 'golden-layout';
import semverParser from 'semver';
import _ from 'underscore';

import {maskRootdirKeepingAppPrefix} from '../shared/common-utils.js';
import type {ParsedAsmResultLine} from '../types/asmresult/asmresult.interfaces.js';
import type {CacheableValue} from '../types/cache.interfaces.js';
import {BasicExecutionResult, UnprocessedExecResult} from '../types/execution/execution.interfaces.js';
import {LanguageKey} from '../types/languages.interfaces.js';
import {
    DiagnosticSeverity,
    type Fix,
    type ResultLine,
    type ResultLineTag,
} from '../types/resultline/resultline.interfaces.js';

export {ce_temp_prefix, maskRootdirKeepingAppPrefix} from '../shared/common-utils.js';

const tabsRe = /\t/g;
const lineRe = /\r?\n/;

export function splitLines(text: string): string[] {
    if (!text) return [];
    const result = text.split(lineRe);
    if (result.length > 0 && result[result.length - 1] === '') return result.slice(0, -1);
    return result;
}

/**
 * Extracts text lines from either raw assembly string or parsed assembly objects.
 * Handles the union type safely without unsafe casting.
 */
export function extractTextLines(asm: string | ParsedAsmResultLine[]): string[] {
    if (typeof asm === 'string') {
        return splitLines(asm);
    }
    if (Array.isArray(asm)) {
        // Already parsed - extract text from each line object
        return asm.map(line => line.text);
    }
    throw new Error(`extractTextLines called with unexpected type: ${typeof asm}`);
}

/**
 * Converts assembly data to string format for parser consumption.
 * Handles the union type from CompilationInfo.asm safely.
 */
export function normalizeAsmToString(asm: string | ParsedAsmResultLine[] | undefined): string {
    if (!asm) return '';
    return typeof asm === 'string' ? asm : extractTextLines(asm).join('\n');
}

/**
 * Applies a function to each line of text split by `splitLines`
 */
export function eachLine(text: string, func: (line: string) => void): void {
    for (const line of splitLines(text)) {
        func(line);
    }
}

export function expandTabs(line: string): string {
    let extraChars = 0;
    return line.replaceAll(tabsRe, (match, offset) => {
        const total = offset + extraChars;
        const spacesNeeded = (total + 8) & 7;
        extraChars += spacesNeeded - 1;
        return '        '.substring(spacesNeeded);
    });
}

/**
 * Removes the root dir from the given filepath, so that it will match to the user's filenames used
 *  note: will keep /app/ if instead of filepath something like '-I/tmp/path' is used
 */
export function maskRootdir(filepath: string): string {
    // Same load-bearing guard as the function above: it hands a falsy argument straight
    // back, so an undefined that slipped through a type hole must not reach the strip.
    if (!filepath) return filepath;
    // The trailing /app/ strip is anchored (no backtracking) and must run regardless, as
    // paths may already be /app/-rooted from an earlier mask.
    return maskRootdirKeepingAppPrefix(filepath).replace(/^\/app\//, '');
}

export function changeExtension(filename: string, newExtension: string): string {
    const lastDot = filename.lastIndexOf('.');
    if (lastDot === -1) return filename + newExtension;
    return filename.substring(0, lastDot) + newExtension;
}

const ansiColoursRe = /\x1B\[[\d;]*[Km]/g;
const terminalHyperlinkEscapeRe = /\x1B]8;;.*?(\x1B\\|\x07)(.*?)\x1B]8;;\1/g;

export function filterEscapeSequences(line: string): string {
    return line.replaceAll(ansiColoursRe, '').replaceAll(terminalHyperlinkEscapeRe, '$2');
}

function _parseOutputLine(line: string, inputFilename?: string, pathPrefix?: string) {
    line = line.split('<stdin>').join('<source>');
    if (pathPrefix) line = line.replace(pathPrefix, '');
    if (inputFilename) {
        line = line.split(inputFilename).join('<source>');

        if (inputFilename.indexOf('./') === 0) {
            line = line.split('/home/ubuntu/' + inputFilename.substring(2)).join('<source>');
            line = line.split('/home/ce/' + inputFilename.substring(2)).join('<source>');
        }
    }
    return line;
}

export function parseSeverity(message: string): DiagnosticSeverity {
    if (message.startsWith('warning')) return DiagnosticSeverity.Warning;
    if (message.startsWith('note') || message.startsWith('help')) return DiagnosticSeverity.Note;
    return DiagnosticSeverity.Error;
}

const SOURCE_RE = /^\s*<source>[(:](\d+)(:?,?(\d+):?)?[):]*\s*(.*)/;
const SOURCE_WITH_FILENAME = /^\s*([\w.]*\.[\w.]+)[(:](\d+)(:?,?(\d+):?)?[):]*\s*(.*)/;
const ATFILELINE_RE = /\s*at ([\w-/.]+):(\d+)/;

export enum LineParseOption {
    SourceMasking = 0,
    RootMasking = 1,
    SourceWithLineMessage = 2,
    FileWithLineMessage = 3,
    AtFileLine = 4,
}

export type LineParseOptions = LineParseOption[];

export const DefaultLineParseOptions = [
    LineParseOption.SourceMasking,
    LineParseOption.RootMasking,
    LineParseOption.SourceWithLineMessage,
    LineParseOption.FileWithLineMessage,
];

function applyParse_SourceWithLine(lineObj: ResultLine, filteredLine: string, inputFilename?: string) {
    const match = filteredLine.match(SOURCE_RE);
    if (match) {
        const message = match[4].trim();
        lineObj.tag = {
            line: Number.parseInt(match[1], 10),
            column: Number.parseInt(match[3] || '0', 10),
            text: message,
            severity: parseSeverity(message),
            file: inputFilename ? path.basename(inputFilename) : undefined,
        };
    }
}

function applyParse_FileWithLine(lineObj: ResultLine, filteredLine: string) {
    const match = filteredLine.match(SOURCE_WITH_FILENAME);
    if (match) {
        const filename = match[1];
        const message = match[5].trim();
        lineObj.tag = {
            file: filename,
            line: Number.parseInt(match[2], 10),
            column: Number.parseInt(match[4] || '0', 10),
            text: message,
            severity: parseSeverity(message),
        };
    }
}

function applyParse_AtFileLine(lineObj: ResultLine, filteredLine: string) {
    const match = filteredLine.match(ATFILELINE_RE);
    if (match) {
        if (match[1].startsWith('/app/')) {
            lineObj.tag = {
                file: match[1].replace(/^\/app\//, ''),
                line: Number.parseInt(match[2], 10),
                column: 0,
                text: filteredLine,
                severity: DiagnosticSeverity.Error,
            };
        } else if (!match[1].startsWith('/')) {
            lineObj.tag = {
                file: match[1],
                line: Number.parseInt(match[2], 10),
                column: 0,
                text: filteredLine,
                severity: DiagnosticSeverity.Error,
            };
        }
    }
}

export function parseOutput(
    lines: string,
    inputFilename?: string,
    pathPrefix?: string,
    options: LineParseOptions = DefaultLineParseOptions,
): ResultLine[] {
    const result: ResultLine[] = [];
    eachLine(lines, line => {
        if (options.includes(LineParseOption.SourceMasking)) {
            line = _parseOutputLine(line, inputFilename, pathPrefix);
        }
        if (!inputFilename && options.includes(LineParseOption.RootMasking)) {
            line = maskRootdir(line);
        }
        if (line !== null) {
            const lineObj: ResultLine = {text: line};
            const filteredLine = filterEscapeSequences(line);

            if (options.includes(LineParseOption.SourceWithLineMessage))
                applyParse_SourceWithLine(lineObj, filteredLine, inputFilename);

            if (!lineObj.tag && options.includes(LineParseOption.FileWithLineMessage))
                applyParse_FileWithLine(lineObj, filteredLine);

            if (!lineObj.tag && options.includes(LineParseOption.AtFileLine))
                applyParse_AtFileLine(lineObj, filteredLine);

            result.push(lineObj);
        }
    });
    return result;
}

/**
 * The name the editor knows a diagnostic's file by: the path relative to the directory the compilation's sources were
 * written to, with `/` separators, which is the name a tree pane gives that file. Two files that share a basename,
 * such as a crate's `a/mod.rs` and `b/mod.rs`, stay distinct. A file outside that directory, such as the standard
 * library, keeps the `..` distance in its name, so it matches no file of the compilation and marks no editor.
 */
function diagnosticFile(filename: string, inputFilename?: string): string | undefined {
    if (!inputFilename) return filename === '<source>' ? undefined : filename;
    if (filename === '<source>') return path.basename(inputFilename);
    const root = path.dirname(inputFilename);
    return path.relative(root, path.resolve(root, filename)).split(path.sep).join('/');
}

export function parseRustOutput(lines: string, inputFilename?: string, pathPrefix?: string) {
    const quickfixes: {re: RegExp; makeFix: (match: string[]) => Fix | undefined}[] = [
        {
            re: / *help: add `#!\[feature\((.*?)\)]`/,
            makeFix: ([_, featureName]) => ({
                title: `Add feature flag \`${featureName}\``,
                edits: [
                    {
                        line: 1,
                        column: 1,
                        endline: 1,
                        endcolumn: 1,
                        text: `#![feature(${featureName})]\n`,
                    },
                ],
            }),
        },
        {
            re: / *(\d+) *\+ ( *)use (.*?);$/,
            makeFix: ([_, line, indentation, path]) => ({
                title: `Add import for \`${path}\``,
                edits: [
                    {
                        line: Number.parseInt(line, 10),
                        column: 1,
                        endline: Number.parseInt(line, 10),
                        endcolumn: 1,
                        text: `${indentation}use ${path};\n`,
                    },
                ],
            }),
        },
        {
            re: /consider adding a `main` function to `[^`]+`/,
            makeFix: ([_]) =>
                currentDiagnostic?.tag
                    ? {
                          title: 'Add a `main` function',
                          edits: [
                              {
                                  line: currentDiagnostic.tag.line,
                                  column: currentDiagnostic.tag.column,
                                  endline: currentDiagnostic.tag.line,
                                  endcolumn: currentDiagnostic.tag.column,
                                  text: '\n\npub fn main() {}',
                              },
                          ],
                      }
                    : undefined,
        },
    ];

    const primaryRe = /^\s+-->\s+(?<filename>.*):(?<line>\d+):(?<column>\d+)/;
    // a location in another file inside the snippet of the diagnostic above it, which has no headline of its own
    const secondaryRe = /^\s*:::\s+(?<filename>.*):(?<line>\d+):(?<column>\d+)/;
    // the underline under a related location's source line, and its label: `  | ------------- not found for this enum`
    const labelRe = /^\s*\|\s*[\^~+-]+\s+(?<label>\S.*?)\s*$/;
    const result: ResultLine[] = [];
    let currentDiagnostic: ResultLine | undefined;
    let relatedFrame: ResultLineTag | undefined;
    eachLine(lines, line => {
        line = _parseOutputLine(line, inputFilename, pathPrefix);
        if (line !== null) {
            const lineObj: ResultLine = {text: line};
            const filteredLine = filterEscapeSequences(line);
            const primary = filteredLine.match(primaryRe);
            const match = primary ?? filteredLine.match(secondaryRe);

            if (match?.groups) {
                const file = diagnosticFile(match.groups.filename, inputFilename);
                const line = Number.parseInt(match.groups.line, 10);
                const column = Number.parseInt(match.groups.column, 10);

                const headline = primary ? result.pop() : undefined;
                if (headline !== undefined) {
                    currentDiagnostic = headline;
                    const text = filterEscapeSequences(headline.text);
                    headline.tag = {
                        file,
                        line,
                        column,
                        text,
                        severity: parseSeverity(text),
                    };
                    result.push(headline);
                }

                lineObj.tag = {
                    file,
                    line,
                    column,
                    text: '', // Left empty so that it does not show up in the editor
                    severity: DiagnosticSeverity.Error,
                };
                relatedFrame = primary ? undefined : lineObj.tag;
            } else if (relatedFrame) {
                const label = filteredLine.match(labelRe);
                if (label?.groups) {
                    lineObj.tag = {...relatedFrame, text: label.groups.label, severity: DiagnosticSeverity.Note};
                    relatedFrame = undefined;
                } else if (/^[A-Za-z]/.test(filteredLine)) {
                    // the next headline: the related location had no label
                    relatedFrame = undefined;
                }
            }

            const fixes = quickfixes.flatMap(({re, makeFix}) => {
                const match = filteredLine.match(re);
                if (match) {
                    const fix = makeFix(match);
                    return fix ? [fix] : [];
                } else {
                    return [];
                }
            });

            if (currentDiagnostic?.tag && fixes.length !== 0) {
                lineObj.tag = {...currentDiagnostic.tag, fixes};
            }

            result.push(lineObj);
        }
    });
    return result;
}

/***
 * Anonymizes given IP.
 * For IPv4, it removes the last octet
 * For IPv6, it removes the last three hextets
 *
 * @param {string} ip - IP string, of either type (localhost|IPv4|IPv6)
 * @returns {string} Anonymized IP
 */
export function anonymizeIp(ip: string): string {
    if (ip.includes('localhost')) {
        return ip;
    }
    if (ip.includes(':')) {
        // An IPv4-mapped IPv6 address such as ::ffff:203.0.113.42, which is what req.ip looks
        // like for IPv4 clients of a dual-stack server
        if (ip.includes('.')) {
            return ip.replace(/\.\d{1,3}$/, '.0');
        }
        // IPv6
        return ip.replace(/(?::[\dA-Fa-f]{0,4}){3}$/, ':0:0:0');
    }
    // IPv4
    return ip.replace(/\.\d{1,3}$/, '.0');
}

/***
 *
 * @param {*} object
 * @returns {string}
 */
function objectToHashableString(object: CacheableValue): string {
    // See https://stackoverflow.com/questions/899574/which-is-best-to-use-typeof-or-instanceof/6625960#6625960
    return typeof object === 'string' ? object : JSON.stringify(object);
}

const DefaultHash = 'Compiler Explorer Default Version 1';

/***
 * Gets the hash (as a binary buffer) of the given object
 *
 * Limitation: object shall not have circular references
 * @param {*} object - Object to get hash from
 * @param {string} [HashVersion=DefaultHash] - Hash "version" key
 * @returns {Buffer} - Hash of object
 */
export function getBinaryHash(object: CacheableValue, HashVersion = DefaultHash): Buffer {
    return crypto.createHmac('sha256', HashVersion).update(objectToHashableString(object)).digest();
}

/***
 * Gets the hash (as a hex string) of the given object
 *
 * Limitation: object shall not have circular references
 * @param {*} object - Object to get hash from
 * @param {string} [HashVersion=DefaultHash] - Hash "version" key
 * @returns {string} - Hash of object
 */
export function getHash(object: CacheableValue, HashVersion = DefaultHash): string {
    return crypto.createHmac('sha256', HashVersion).update(objectToHashableString(object)).digest('hex');
}

interface glEditorMainContent {
    // Editor content
    source: string;
    // Editor syntax language
    language: LanguageKey;
}

interface glCompilerMainContent {
    // Compiler id
    compiler: string;
}

interface glContents {
    editors: glEditorMainContent[];
    compilers: glCompilerMainContent[];
}

/***
 * Gets every (source, lang) & (compilerId) available
 * @param {Array} content - GoldenLayout config topmost content field
 * @returns {glContents}
 */
export function glGetMainContents(content: ItemConfigType[] = []): glContents {
    const contents: glContents = {editors: [], compilers: []};
    _.each(content, element => {
        if (element.type === 'component') {
            const component = element as ComponentConfig;
            if (component.componentName === 'codeEditor') {
                contents.editors.push({
                    source: component.componentState.source,
                    language: component.componentState.lang as LanguageKey,
                });
            } else if (component.componentName === 'compiler') {
                contents.compilers.push({
                    compiler: component.componentState.compiler,
                });
            }
        } else {
            const subComponents = glGetMainContents(element.content);
            contents.editors = contents.editors.concat(subComponents.editors);
            contents.compilers = contents.compilers.concat(subComponents.compilers);
        }
    });
    return contents;
}

export function squashHorizontalWhitespace(line: string, atStart = true): string {
    if (line.trim().length === 0) {
        return '';
    }
    const splat = line.split(/\s+/);
    if (splat[0] === '' && atStart) {
        // An indented line: preserve a two-space indent (max)
        const intent = line[1] === ' ' ? '  ' : ' ';
        return intent + splat.slice(1).join(' ');
    }
    return splat.join(' ');
}

export function toProperty(prop: string): boolean | number | string {
    if (prop === 'true' || prop === 'yes') return true;
    if (prop === 'false' || prop === 'no') return false;
    if (/^-?(0|[1-9]\d*)$/.test(prop)) return Number.parseInt(prop, 10);
    if (/^-?\d*\.\d+$/.test(prop)) return Number.parseFloat(prop);
    return prop;
}

// Initially based on http://philzimmermann.com/docs/human-oriented-base-32-encoding.txt
const BASE32_ALPHABET = '13456789EGKMPTWYabcdefhjnoqrsvxz';

/***
 *  A Base32 encoding implementation valid for our needs.
 *  Of importance, note that there's no padding
 * @param {Buffer} buffer
 * @returns {string}
 */
export function base32Encode(buffer: Buffer): string {
    let output = '';
    // This can grow up to 12 bits
    let digest = 0;
    // How many bits are we actually using from digest
    let bits = 0;

    function encodeNewWord() {
        // Get first 5 bits
        const word = digest & 0b11111;
        const character = BASE32_ALPHABET[word];
        output += character;
        bits -= 5;
        // Shift out the newly processed word
        digest = digest >>> 5;
    }

    for (const byte of buffer) {
        // Append current byte to digest
        digest = (byte << bits) | digest;
        bits += 8;

        // Add characters until we run out of bits
        while (bits >= 5) {
            encodeNewWord();
        }
    }
    // Do we need a last pass?
    if (bits !== 0) {
        encodeNewWord();
    }

    return output;
}

// Splits a : separated list into its own array, or to default if input is undefined
export function splitIntoArray(input?: string, defaultArray: string[] = []): string[] {
    if (input === undefined) {
        return defaultArray;
    }
    return input.split(':');
}

/***
 * Absolute path to the root of the application
 */
export const APP_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

export function resolvePathFromAppRoot(...args: string[]) {
    return path.resolve(APP_ROOT, ...args);
}

/**
 * Whether `candidate` is strictly inside `dirPath`, compared a segment at a time: a string-prefix test would also
 * accept a sibling whose name merely starts with dirPath's. Compares paths and not what they point at, so a symlink
 * leading out of `dirPath` counts as inside.
 */
export function isPathInside(dirPath: string, candidate: string): boolean {
    const relative = path.relative(dirPath, candidate);
    return relative !== '' && relative !== '..' && !relative.startsWith(`..${path.sep}`) && !path.isAbsolute(relative);
}

/** Join user-supplied `filename` onto `dirPath`, throwing if the result would escape it. */
export function resolveWithinDir(dirPath: string, filename: string): string {
    const normalized = path.normalize(path.join(dirPath, filename));
    if (!isPathInside(dirPath, normalized)) throw new Error('Invalid filename');
    return normalized;
}

/**
 * Returns an error message if a request's `customOutputFilename` is not a string, or names a path that would leave the
 * compilation directory. `buildDir` is where the name is resolved from, relative to that directory: a CMake artifact
 * is named from `build`, so `../` reaches the project's own files.
 */
export function checkCustomOutputFilename(filename: unknown, buildDir = '.'): string | null {
    if (filename === undefined || filename === null || filename === '') return null;
    if (typeof filename !== 'string') return 'Invalid filename';
    // No directory exists yet when a request is parsed. Joining rather than normalising keeps a leading separator
    // from hiding a '..', as path.join(dir, '/../x') leaves dir.
    const relative = path.join(buildDir, filename);
    if (relative === '.' || relative === '..' || relative.startsWith('..' + path.sep)) return 'Invalid filename';
    return null;
}

export async function fileExists(filename: string): Promise<boolean> {
    try {
        const stat = await fs.stat(filename);
        return stat.isFile();
    } catch {
        return false;
    }
}

// Neither exists on Windows, which has no FIFOs, and whose symlinks need privileges to make.
const O_NONBLOCK = fsSync.constants.O_NONBLOCK ?? 0;
const O_NOFOLLOW = fsSync.constants.O_NOFOLLOW ?? 0;
const OUTPUT_OPEN_FLAGS = fsSync.constants.O_RDONLY | O_NONBLOCK | O_NOFOLLOW;
// What opening a path that is missing, or is a symlink (O_NOFOLLOW), a socket (ENXIO), or a directory (Windows) fails
// with.
const NOT_AN_OUTPUT = new Set(['ENOENT', 'ENOTDIR', 'ELOOP', 'ENXIO', 'EISDIR', 'EPERM', 'EACCES']);

function isNotAnOutput(e: unknown) {
    return NOT_AN_OUTPUT.has((e as NodeJS.ErrnoException)?.code ?? '');
}

/**
 * Read a file that something run in a request directory may have written, or replaced. The contents are returned only
 * if the path names a regular file; anything else, including a missing file, gives undefined. The open never blocks: a
 * FIFO opened non-blocking returns at once and then fails the check on the open handle, which can't be swapped for
 * something else between the check and the read. A symlink at the path itself is not followed.
 */
export async function readOutputFile(filename: string): Promise<Buffer | undefined>;
export async function readOutputFile(filename: string, encoding: BufferEncoding): Promise<string | undefined>;
export async function readOutputFile(
    filename: string,
    encoding?: BufferEncoding,
): Promise<Buffer | string | undefined> {
    return withRegularOutput<Buffer | string>(filename, readAll(encoding), true);
}

function readAll(encoding?: BufferEncoding) {
    return (handle: fs.FileHandle) => (encoding ? handle.readFile({encoding}) : handle.readFile());
}

// With `missingOk`, a path that can't be opened as an output, or isn't a regular file, gives undefined. Without it,
// a failed open throws as fs.readFile's would, and anything but a regular file throws too.
async function withRegularOutput<T>(
    filename: string,
    use: (handle: fs.FileHandle, stat: fsSync.Stats) => Promise<T>,
    missingOk: boolean,
): Promise<T | undefined> {
    let handle: fs.FileHandle;
    try {
        handle = await fs.open(filename, OUTPUT_OPEN_FLAGS);
    } catch (e) {
        if (missingOk && isNotAnOutput(e)) return undefined;
        throw e;
    }
    try {
        const stat = await handle.stat();
        if (!stat.isFile()) {
            if (missingOk) return undefined;
            throw new Error(`${path.basename(filename)} is not a regular file`);
        }
        return await use(handle, stat);
    } finally {
        await handle.close();
    }
}

/**
 * Copy an output, as readOutputFileOrThrow reads one, keeping its mode. The destination is in a request directory too,
 * so whatever is at it is removed first and the new file made exclusively, never opening a FIFO or following a symlink
 * left there. Copied in chunks, as fs.copyFile would, rather than read whole into memory.
 */
export async function copyOutputFile(from: string, to: string): Promise<void> {
    await withRegularOutput(
        from,
        async (source, stat) => {
            await fs.rm(to, {force: true});
            const flags =
                fsSync.constants.O_WRONLY |
                fsSync.constants.O_CREAT |
                fsSync.constants.O_EXCL |
                O_NONBLOCK |
                O_NOFOLLOW;
            const destination = await fs.open(to, flags, stat.mode & 0o7777);
            try {
                const buffer = Buffer.alloc(1024 * 1024);
                for (;;) {
                    const {bytesRead} = await source.read(buffer, 0, buffer.length, null);
                    if (bytesRead === 0) break;
                    for (let written = 0; written < bytesRead; ) {
                        written += (await destination.write(buffer, written, bytesRead - written)).bytesWritten;
                    }
                }
                // The mode given to open is reduced by the umask; fs.copyFile keeps it as it was.
                await destination.chmod(stat.mode & 0o7777);
            } finally {
                await destination.close();
            }
        },
        false,
    );
}

/**
 * As readOutputFile, for callers that treat a missing output as an error: a failed open throws as fs.readFile's
 * would, and anything but a regular file at the path throws too.
 */
export async function readOutputFileOrThrow(filename: string): Promise<Buffer>;
export async function readOutputFileOrThrow(filename: string, encoding: BufferEncoding): Promise<string>;
export async function readOutputFileOrThrow(filename: string, encoding?: BufferEncoding): Promise<Buffer | string> {
    // Never undefined: without missingOk every other outcome throws.
    return (await withRegularOutput<Buffer | string>(filename, readAll(encoding), false))!;
}

/** As readOutputFile, for the few callers that can't await. */
export function readOutputFileSync(filename: string): Buffer | undefined;
export function readOutputFileSync(filename: string, encoding: BufferEncoding): string | undefined;
export function readOutputFileSync(filename: string, encoding?: BufferEncoding): Buffer | string | undefined {
    let fd: number;
    try {
        fd = fsSync.openSync(filename, OUTPUT_OPEN_FLAGS);
    } catch (e) {
        if (isNotAnOutput(e)) return undefined;
        throw e;
    }
    try {
        if (!fsSync.fstatSync(fd).isFile()) return undefined;
        return encoding ? fsSync.readFileSync(fd, {encoding}) : fsSync.readFileSync(fd);
    } finally {
        fsSync.closeSync(fd);
    }
}

export async function dirExists(dir: string): Promise<boolean> {
    try {
        const stat = await fs.stat(dir);
        return stat.isDirectory();
    } catch {
        return false;
    }
}

export function countOccurrences<T>(collection: Iterable<T>, item: T): number {
    // _.reduce(collection, (total, value) => value === item ? total + 1 : total, 0) would work, but is probably slower
    let result = 0;
    for (const element of collection) {
        if (element === item) {
            result++;
        }
    }
    return result;
}

export enum magic_semver {
    trunk = '99999999.99999.999',
    non_trunk = '99999998.99999.999',
}

export function asSafeVer(semver: string | number | null | undefined): string {
    if (semver != null) {
        if (typeof semver === 'number') {
            semver = `${semver}`;
        }
        const splits = semver.split(' ');
        if (splits.length > 0) {
            let interestingPart = splits[0];
            let dotCount = countOccurrences(interestingPart, '.');
            for (; dotCount < 2; dotCount++) {
                interestingPart += '.0';
            }
            const validated: string | null = semverParser.valid(interestingPart, true);
            if (validated != null) {
                return validated;
            }
        }

        if (semver.includes('trunk') || semver.includes('main')) {
            return magic_semver.trunk;
        }
    }
    return magic_semver.non_trunk;
}

export function processExecutionResult(input: UnprocessedExecResult, inputFilename?: string): BasicExecutionResult {
    const start = performance.now();
    const stdout = parseOutput(input.stdout, inputFilename);
    const stderr = parseOutput(input.stderr, inputFilename);
    const end = performance.now();
    return {
        ...input,
        stdout,
        stderr,
        processExecutionResultTime: end - start,
    };
}

export function getEmptyExecutionResult(): BasicExecutionResult {
    return {
        code: -1,
        okToCache: false,
        filenameTransform: x => x,
        stdout: [],
        stderr: [],
        execTime: 0,
        timedOut: false,
    };
}

export function deltaTimeNanoToMili(startTime: bigint, endTime: bigint): number {
    return Number((endTime - startTime) / BigInt(1_000_000));
}

/**
 * Sleep for a number of milliseconds.
 */
export async function sleep(ms: number) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

export function resultLinesToText(lines: ResultLine[]): string {
    return lines.map(line => line.text).join('\n');
}

/**
 * Try and read a file as a utf-8 text file, returning its contents if present, or undefined if not.
 */
export async function tryReadTextFile(filename: string): Promise<string | undefined> {
    try {
        return await fs.readFile(filename, 'utf8');
    } catch {
        return undefined;
    }
}

/**
 * Try and read a file as a utf-8 json file, returning its contents if present, or undefined if not.
 */
export async function tryReadJsonFile(filename: string): Promise<any | undefined> {
    const text = await tryReadTextFile(filename);
    return text === undefined ? undefined : JSON.parse(text);
}

/**
 * Output a file, creating any necessary directories.
 */
export async function outputTextFile(filepath: string, contents: string): Promise<void> {
    await fs.mkdir(path.dirname(filepath), {recursive: true});
    await fs.writeFile(filepath, contents, 'utf-8');
}

/**
 * Create an empty file (and directories leading to it), leaving it alone if already present.
 */
export async function ensureFileExists(filepath: string): Promise<void> {
    await fs.mkdir(path.dirname(filepath), {recursive: true});
    await (await fs.open(filepath, 'a')).close();
}
