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

import {Fix, MessageWithLocation} from '../types/resultline/resultline.interfaces.js';

export type AnsiColor = {kind: 'palette'; index: number} | {kind: 'rgb'; css: string};

export interface AnsiStyleState {
    fg: AnsiColor | null;
    bg: AnsiColor | null;
    bold: boolean;
    dim: boolean;
    italic: boolean;
    underline: boolean;
    inverse: boolean;
    strike: boolean;
    link: string | null;
}

export interface StyledRun {
    text: string;
    style: AnsiStyleState;
}

export type ParsedEvent = {type: 'run'; run: StyledRun} | {type: 'newline'};

export interface SourceLocationEvent {
    line: number;
    column: number;
    filename: string;
    flow?: MessageWithLocation[];
}

export interface LineRenderOptions {
    lineNumber?: number;
    columnNumber?: number;
    filename?: string;
    fixes?: Fix[];
    flow?: MessageWithLocation[];
    extraClass?: string;
    defaultColorClass?: string;
    linkWholeLine?: boolean;
}

export interface StreamingOutputRendererOptions {
    container: HTMLElement;
    ansiColours?: boolean;
    maxLines?: number;
    blockSize?: number;
    linkifyPlainUrls?: boolean;
    knownFilenames?: () => ReadonlySet<string>;
    onSourceLinkClick?: (loc: SourceLocationEvent, event: MouseEvent) => void;
    onSourceLinkHover?: (loc: SourceLocationEvent, event: MouseEvent) => void;
    onSourceLinkLeave?: (event: MouseEvent) => void;
    onQuickfixClick?: (fixes: Fix[], filename: string, lineEl: HTMLElement, event: MouseEvent) => void;
}

const MAX_OSC_LENGTH = 2048;
const MAX_CSI_LENGTH = 256;
const DEFAULT_MAX_LINES = 25_000;
const DEFAULT_BLOCK_SIZE = 100;
const NEAR_BOTTOM_THRESHOLD_PX = 32;

enum ParserState {
    Ground = 0,
    Esc = 1,
    Csi = 2,
    Osc = 3,
    OscEsc = 4,
    OscOverflow = 5,
    OscOverflowEsc = 6,
}

function defaultStyle(): AnsiStyleState {
    return {
        fg: null,
        bg: null,
        bold: false,
        dim: false,
        italic: false,
        underline: false,
        inverse: false,
        strike: false,
        link: null,
    };
}

function cloneStyle(s: AnsiStyleState): AnsiStyleState {
    return {
        fg: s.fg,
        bg: s.bg,
        bold: s.bold,
        dim: s.dim,
        italic: s.italic,
        underline: s.underline,
        inverse: s.inverse,
        strike: s.strike,
        link: s.link,
    };
}

function clampByte(n: number): number {
    if (!Number.isFinite(n) || n <= 0) return 0;
    if (n >= 255) return 255;
    return n | 0;
}

function byteToHex(n: number): string {
    return clampByte(n).toString(16).padStart(2, '0');
}

function rgbToHex(r: number, g: number, b: number): string {
    return `#${byteToHex(r)}${byteToHex(g)}${byteToHex(b)}`;
}

function xterm256Color(index: number): AnsiColor | null {
    if (!Number.isInteger(index) || index < 0 || index > 255) {
        return null;
    }
    if (index < 16) {
        return {kind: 'palette', index};
    }
    if (index < 232) {
        const offset = index - 16;
        const rIdx = Math.floor(offset / 36);
        const gIdx = Math.floor((offset % 36) / 6);
        const bIdx = offset % 6;
        const r = rIdx > 0 ? rIdx * 40 + 55 : 0;
        const g = gIdx > 0 ? gIdx * 40 + 55 : 0;
        const b = bIdx > 0 ? bIdx * 40 + 55 : 0;
        return {kind: 'rgb', css: rgbToHex(r, g, b)};
    }
    const level = (index - 232) * 10 + 8;
    return {kind: 'rgb', css: rgbToHex(level, level, level)};
}

export function validateHttpsUrl(rawUrl: string): string | null {
    if (!rawUrl) return null;
    try {
        const parsed = new URL(rawUrl);
        if (parsed.protocol !== 'https:') {
            return null;
        }
        return parsed.href;
    } catch {
        return null;
    }
}

function validatePlainLinkUrl(rawUrl: string): string | null {
    if (!rawUrl) return null;
    try {
        const parsed = new URL(rawUrl);
        if (parsed.protocol !== 'https:' && parsed.protocol !== 'http:') {
            return null;
        }
        return parsed.href;
    } catch {
        return null;
    }
}

function parseNonNegativeInt(token: string): number {
    if (token === '') return 0;
    let value = 0;
    for (let i = 0; i < token.length; i++) {
        const code = token.charCodeAt(i);
        if (code < 48 || code > 57) return Number.NaN;
        value = value * 10 + (code - 48);
        if (value > 1_000_000) return Number.NaN;
    }
    return value;
}

/**
 * DOM-free, linear-time, chunk-safe ANSI SGR + OSC-8 hyperlink state machine.
 */
export class AnsiStreamParser {
    private state: ParserState = ParserState.Ground;
    private csiBuffer = '';
    private oscBuffer = '';
    private style: AnsiStyleState = defaultStyle();

    public reset(): void {
        this.state = ParserState.Ground;
        this.csiBuffer = '';
        this.oscBuffer = '';
        this.style = defaultStyle();
    }

    public getCurrentStyle(): Readonly<AnsiStyleState> {
        return cloneStyle(this.style);
    }

    public push(chunk: string): ParsedEvent[] {
        const events: ParsedEvent[] = [];
        let textStart = -1;

        const flushText = (end: number) => {
            if (textStart !== -1 && end > textStart) {
                events.push({
                    type: 'run',
                    run: {
                        text: chunk.slice(textStart, end),
                        style: cloneStyle(this.style),
                    },
                });
            }
            textStart = -1;
        };

        for (let i = 0; i < chunk.length; i++) {
            const ch = chunk.charCodeAt(i);

            switch (this.state) {
                case ParserState.Ground: {
                    if (ch === 0x1b) {
                        flushText(i);
                        this.state = ParserState.Esc;
                    } else if (ch === 0x0a) {
                        flushText(i);
                        events.push({type: 'newline'});
                    } else if (ch === 0x0d || ch === 0x08 || ch === 0x00) {
                        flushText(i);
                    } else if (textStart === -1) {
                        textStart = i;
                    }
                    break;
                }

                case ParserState.Esc: {
                    if (ch === 0x5b) {
                        // '[' -> CSI
                        this.csiBuffer = '';
                        this.state = ParserState.Csi;
                    } else if (ch === 0x5d) {
                        // ']' -> OSC
                        this.oscBuffer = '';
                        this.state = ParserState.Osc;
                    } else if (ch === 0x0a) {
                        this.state = ParserState.Ground;
                        events.push({type: 'newline'});
                    } else if (ch === 0x1b) {
                        // Stay in Esc
                    } else {
                        // Unrecognised 2-byte ESC sequence: drop it and return to Ground
                        this.state = ParserState.Ground;
                    }
                    break;
                }

                case ParserState.Csi: {
                    if (ch >= 0x40 && ch <= 0x7e) {
                        // Final byte of CSI sequence
                        if (ch === 0x6d) {
                            // 'm' -> SGR
                            this.applySgr(this.csiBuffer);
                        }
                        this.csiBuffer = '';
                        this.state = ParserState.Ground;
                    } else if (ch === 0x0a) {
                        // Malformed CSI interrupted by newline
                        this.csiBuffer = '';
                        this.state = ParserState.Ground;
                        events.push({type: 'newline'});
                    } else if (ch === 0x1b) {
                        this.csiBuffer = '';
                        this.state = ParserState.Esc;
                    } else if (ch >= 0x20 && ch <= 0x3f) {
                        if (this.csiBuffer.length < MAX_CSI_LENGTH) {
                            this.csiBuffer += chunk[i];
                        }
                    } else {
                        // Invalid byte inside CSI; abort sequence
                        this.csiBuffer = '';
                        this.state = ParserState.Ground;
                    }
                    break;
                }

                case ParserState.Osc: {
                    if (ch === 0x07) {
                        // BEL terminates OSC
                        this.applyOsc(this.oscBuffer);
                        this.oscBuffer = '';
                        this.state = ParserState.Ground;
                    } else if (ch === 0x1b) {
                        this.state = ParserState.OscEsc;
                    } else if (ch === 0x0a) {
                        // Malformed unclosed OSC: bail out cleanly and preserve the newline
                        this.oscBuffer = '';
                        this.state = ParserState.Ground;
                        events.push({type: 'newline'});
                    } else if (this.oscBuffer.length >= MAX_OSC_LENGTH) {
                        // Cap OSC buffer at 2048 chars and discard remainder until ST/BEL/newline
                        this.oscBuffer = '';
                        this.state = ParserState.OscOverflow;
                    } else {
                        this.oscBuffer += chunk[i];
                    }
                    break;
                }

                case ParserState.OscEsc: {
                    if (ch === 0x5c) {
                        // '\\' -> ST terminates OSC
                        this.applyOsc(this.oscBuffer);
                        this.oscBuffer = '';
                        this.state = ParserState.Ground;
                    } else if (ch === 0x0a) {
                        this.oscBuffer = '';
                        this.state = ParserState.Ground;
                        events.push({type: 'newline'});
                    } else {
                        // Not ST; bail out of OSC and interpret this ESC sequence
                        this.oscBuffer = '';
                        if (ch === 0x5b) {
                            this.csiBuffer = '';
                            this.state = ParserState.Csi;
                        } else if (ch === 0x5d) {
                            this.state = ParserState.Osc;
                        } else {
                            this.state = ParserState.Ground;
                        }
                    }
                    break;
                }

                case ParserState.OscOverflow: {
                    if (ch === 0x07) {
                        this.state = ParserState.Ground;
                    } else if (ch === 0x1b) {
                        this.state = ParserState.OscOverflowEsc;
                    } else if (ch === 0x0a) {
                        this.state = ParserState.Ground;
                        events.push({type: 'newline'});
                    }
                    break;
                }

                case ParserState.OscOverflowEsc: {
                    if (ch === 0x5c) {
                        this.state = ParserState.Ground;
                    } else if (ch === 0x0a) {
                        this.state = ParserState.Ground;
                        events.push({type: 'newline'});
                    } else if (ch === 0x5b) {
                        this.csiBuffer = '';
                        this.state = ParserState.Csi;
                    } else if (ch === 0x5d) {
                        this.oscBuffer = '';
                        this.state = ParserState.Osc;
                    } else {
                        this.state = ParserState.OscOverflow;
                    }
                    break;
                }
            }
        }

        flushText(chunk.length);
        return events;
    }

    private applyOsc(payload: string): void {
        if (!payload.startsWith('8;')) {
            return;
        }
        const secondSemi = payload.indexOf(';', 2);
        if (secondSemi === -1) {
            return;
        }
        const rawUrl = payload.slice(secondSemi + 1);
        if (rawUrl === '') {
            this.style.link = null;
            return;
        }
        this.style.link = validateHttpsUrl(rawUrl);
    }

    private applySgr(rawParams: string): void {
        if (rawParams === '') {
            this.resetSgrAttributes();
            return;
        }

        // Reject private/intermediate prefixes like '?' or '>'
        const firstCode = rawParams.charCodeAt(0);
        if (firstCode < 48 || firstCode > 59) {
            return;
        }

        const tokens = rawParams.split(';');
        for (let i = 0; i < tokens.length; i++) {
            const token = tokens[i];
            if (token.includes(':')) {
                this.applyColonSubparams(token);
                continue;
            }

            const code = parseNonNegativeInt(token);
            if (Number.isNaN(code)) continue;

            if (code === 38 || code === 48) {
                const isForeground = code === 38;
                const mode = i + 1 < tokens.length ? parseNonNegativeInt(tokens[i + 1]) : Number.NaN;
                if (mode === 5 && i + 2 < tokens.length) {
                    const idx = parseNonNegativeInt(tokens[i + 2]);
                    const color = xterm256Color(idx);
                    if (color) {
                        if (isForeground) this.style.fg = color;
                        else this.style.bg = color;
                    }
                    i += 2;
                } else if (mode === 2 && i + 4 < tokens.length) {
                    const r = parseNonNegativeInt(tokens[i + 2]);
                    const g = parseNonNegativeInt(tokens[i + 3]);
                    const b = parseNonNegativeInt(tokens[i + 4]);
                    if (!Number.isNaN(r) && !Number.isNaN(g) && !Number.isNaN(b)) {
                        const color: AnsiColor = {kind: 'rgb', css: rgbToHex(r, g, b)};
                        if (isForeground) this.style.fg = color;
                        else this.style.bg = color;
                    }
                    i += 4;
                }
                continue;
            }

            this.applySingleSgrCode(code);
        }
    }

    private applyColonSubparams(token: string): void {
        const parts = token.split(':');
        const head = parseNonNegativeInt(parts[0]);
        if (head !== 38 && head !== 48) {
            if (!Number.isNaN(head)) {
                this.applySingleSgrCode(head);
            }
            return;
        }

        const isForeground = head === 38;
        const mode = parts.length > 1 ? parseNonNegativeInt(parts[1]) : Number.NaN;

        if (mode === 5 && parts.length >= 3) {
            const idx = parseNonNegativeInt(parts[2]);
            const color = xterm256Color(idx);
            if (color) {
                if (isForeground) this.style.fg = color;
                else this.style.bg = color;
            }
            return;
        }

        if (mode === 2) {
            // ITU T.416 allows `38:2:<colorspace>:r:g:b` (parts.length >= 6) as well as `38:2:r:g:b` (parts.length === 5)
            let rIdx: number;
            let gIdx: number;
            let bIdx: number;
            if (parts.length >= 6) {
                rIdx = 3;
                gIdx = 4;
                bIdx = 5;
            } else if (parts.length === 5) {
                rIdx = 2;
                gIdx = 3;
                bIdx = 4;
            } else {
                return;
            }
            const r = parseNonNegativeInt(parts[rIdx]);
            const g = parseNonNegativeInt(parts[gIdx]);
            const b = parseNonNegativeInt(parts[bIdx]);
            if (!Number.isNaN(r) && !Number.isNaN(g) && !Number.isNaN(b)) {
                const color: AnsiColor = {kind: 'rgb', css: rgbToHex(r, g, b)};
                if (isForeground) this.style.fg = color;
                else this.style.bg = color;
            }
        }
    }

    private applySingleSgrCode(code: number): void {
        switch (code) {
            case 0:
                this.resetSgrAttributes();
                break;
            case 1:
                this.style.bold = true;
                break;
            case 2:
                this.style.dim = true;
                break;
            case 3:
                this.style.italic = true;
                break;
            case 4:
                this.style.underline = true;
                break;
            case 7:
                this.style.inverse = true;
                break;
            case 9:
                this.style.strike = true;
                break;
            case 22:
                this.style.bold = false;
                this.style.dim = false;
                break;
            case 23:
                this.style.italic = false;
                break;
            case 24:
                this.style.underline = false;
                break;
            case 27:
                this.style.inverse = false;
                break;
            case 29:
                this.style.strike = false;
                break;
            case 39:
                this.style.fg = null;
                break;
            case 49:
                this.style.bg = null;
                break;
            default:
                if (code >= 30 && code <= 37) {
                    this.style.fg = {kind: 'palette', index: code - 30};
                } else if (code >= 40 && code <= 47) {
                    this.style.bg = {kind: 'palette', index: code - 40};
                } else if (code >= 90 && code <= 97) {
                    this.style.fg = {kind: 'palette', index: 8 + (code - 90)};
                } else if (code >= 100 && code <= 107) {
                    this.style.bg = {kind: 'palette', index: 8 + (code - 100)};
                }
                break;
        }
    }

    private resetSgrAttributes(): void {
        const activeLink = this.style.link;
        this.style = defaultStyle();
        this.style.link = activeLink;
    }
}

interface TextSpanLink {
    start: number;
    end: number;
    kind: 'source' | 'url';
    file?: string;
    line?: number;
    col?: number;
    href?: string;
}

const SOURCE_LOC_RE =
    /(<source>|(?:[A-Za-z]:)?[A-Za-z0-9_./\\-]+\.[A-Za-z0-9_+]+)(?::(\d+)(?::(\d+))?|\((\d+)(?:,(\d+))?\))/g;

const PLAIN_URL_RE = /https?:\/\/[^\s<>"'`)\]]+/g;

function isWordOrUrlPrefix(text: string, index: number): boolean {
    if (index <= 0) return false;
    const prev = text.charCodeAt(index - 1);
    // Avoid matching inside a word or right after `://`
    if (
        (prev >= 48 && prev <= 57) ||
        (prev >= 65 && prev <= 90) ||
        (prev >= 97 && prev <= 122) ||
        prev === 95 ||
        prev === 58
    ) {
        return true;
    }
    if (index >= 3 && text.slice(index - 3, index) === '://') {
        return true;
    }
    return false;
}

function isUrlPrefixAt(text: string, index: number): boolean {
    if (index >= 8 && text.slice(index - 8, index) === 'https://') return true;
    if (index >= 7 && text.slice(index - 7, index) === 'http://') return true;
    return false;
}

function findSourceLocations(
    fullText: string,
    knownFilenames?: ReadonlySet<string>,
    linkifyPlainUrls?: boolean,
): TextSpanLink[] {
    const matches: TextSpanLink[] = [];

    SOURCE_LOC_RE.lastIndex = 0;
    let m: RegExpExecArray | null;
    while ((m = SOURCE_LOC_RE.exec(fullText)) !== null) {
        const start = m.index;
        const end = start + m[0].length;
        const file = m[1];
        if (isWordOrUrlPrefix(fullText, start) || isUrlPrefixAt(fullText, start)) {
            continue;
        }
        // Reject domain:port patterns that follow `://` earlier on the token
        if (start >= 3 && fullText.slice(Math.max(0, start - 8), start).includes('://')) {
            continue;
        }
        const lineStr = m[2] ?? m[4];
        const colStr = m[3] ?? m[5];
        const line = Number.parseInt(lineStr, 10);
        const col = colStr ? Number.parseInt(colStr, 10) : 1;
        if (!Number.isFinite(line) || line <= 0) continue;
        matches.push({
            start,
            end,
            kind: 'source',
            file,
            line,
            col: Number.isFinite(col) && col > 0 ? col : 1,
        });
    }

    if (knownFilenames && knownFilenames.size > 0) {
        for (const filename of knownFilenames) {
            if (!filename) continue;
            let searchFrom = 0;
            while (searchFrom < fullText.length) {
                const idx = fullText.indexOf(filename, searchFrom);
                if (idx === -1) break;
                searchFrom = idx + filename.length;
                if (isWordOrUrlPrefix(fullText, idx)) continue;
                const rest = fullText.slice(idx + filename.length);
                const locMatch = /^(?::(\d+)(?::(\d+))?|\((\d+)(?:,(\d+))?\))/.exec(rest);
                if (!locMatch) continue;
                const end = idx + filename.length + locMatch[0].length;
                const line = Number.parseInt(locMatch[1] ?? locMatch[3], 10);
                const col = Number.parseInt(locMatch[2] ?? locMatch[4] ?? '1', 10);
                if (line > 0 && !matches.some(existing => idx < existing.end && end > existing.start)) {
                    matches.push({
                        start: idx,
                        end,
                        kind: 'source',
                        file: filename,
                        line,
                        col: col > 0 ? col : 1,
                    });
                }
            }
        }
    }

    if (linkifyPlainUrls) {
        PLAIN_URL_RE.lastIndex = 0;
        while ((m = PLAIN_URL_RE.exec(fullText)) !== null) {
            let raw = m[0];
            while (raw.length > 0 && /[.,;:!?]$/.test(raw)) {
                raw = raw.slice(0, -1);
            }
            const href = validatePlainLinkUrl(raw);
            if (!href) continue;
            const start = m.index;
            const end = start + raw.length;
            if (!matches.some(existing => start < existing.end && end > existing.start)) {
                matches.push({start, end, kind: 'url', href});
            }
        }
    }

    if (matches.length > 1) {
        matches.sort((a, b) => a.start - b.start);
    }
    return matches;
}

function hasAnyAnsiStyle(style: AnsiStyleState): boolean {
    return (
        style.fg !== null ||
        style.bg !== null ||
        style.bold ||
        style.dim ||
        style.italic ||
        style.underline ||
        style.inverse ||
        style.strike
    );
}

function createStyledNode(run: StyledRun, ansiColours: boolean): Node {
    if (!ansiColours || !hasAnyAnsiStyle(run.style)) {
        return document.createTextNode(run.text);
    }

    const span = document.createElement('span');
    span.className = 'ce-ansi-run';
    const {style} = run;

    if (style.fg) {
        if (style.fg.kind === 'palette') {
            span.classList.add(`ce-ansi-fg-${style.fg.index}`);
        } else {
            span.style.color = style.fg.css;
        }
    }
    if (style.bg) {
        if (style.bg.kind === 'palette') {
            span.classList.add(`ce-ansi-bg-${style.bg.index}`);
        } else {
            span.style.backgroundColor = style.bg.css;
        }
    }
    if (style.bold) span.classList.add('ce-ansi-bold');
    if (style.dim) span.classList.add('ce-ansi-dim');
    if (style.italic) span.classList.add('ce-ansi-italic');
    if (style.underline) span.classList.add('ce-ansi-underline');
    if (style.inverse) span.classList.add('ce-ansi-inverse');
    if (style.strike) span.classList.add('ce-ansi-strike');

    span.appendChild(document.createTextNode(run.text));
    return span;
}

interface PositionedRun {
    start: number;
    end: number;
    run: StyledRun;
}

function buildLineContent(
    runs: StyledRun[],
    ansiColours: boolean,
    knownFilenames?: ReadonlySet<string>,
    linkifyPlainUrls?: boolean,
): DocumentFragment {
    const frag = document.createDocumentFragment();
    if (runs.length === 0) {
        return frag;
    }

    const positioned: PositionedRun[] = [];
    let fullText = '';
    for (const run of runs) {
        if (run.text.length === 0) continue;
        const start = fullText.length;
        fullText += run.text;
        positioned.push({start, end: fullText.length, run});
    }

    if (positioned.length === 0) {
        return frag;
    }

    const rawMatches = findSourceLocations(fullText, knownFilenames, linkifyPlainUrls);

    // Filter out matches that overlap any OSC-8 hyperlink run so we never produce nested <a> tags.
    const validMatches = rawMatches.filter(match => {
        for (const p of positioned) {
            if (p.end <= match.start) continue;
            if (p.start >= match.end) break;
            if (p.run.style.link !== null) return false;
        }
        return true;
    });

    // Collect sorted split boundaries from runs and valid matches
    const boundarySet = new Set<number>([0, fullText.length]);
    for (const p of positioned) {
        boundarySet.add(p.start);
        boundarySet.add(p.end);
    }
    for (const m of validMatches) {
        boundarySet.add(m.start);
        boundarySet.add(m.end);
    }
    const boundaries = Array.from(boundarySet).sort((a, b) => a - b);

    let runIdx = 0;
    let matchIdx = 0;
    let activeOscAnchor: HTMLAnchorElement | null = null;
    let activeOscHref: string | null = null;
    let activeMatchAnchor: HTMLAnchorElement | null = null;
    let activeMatchRef: TextSpanLink | null = null;

    const closeAnchors = () => {
        activeOscAnchor = null;
        activeOscHref = null;
        activeMatchAnchor = null;
        activeMatchRef = null;
    };

    for (let b = 0; b < boundaries.length - 1; b++) {
        const segStart = boundaries[b];
        const segEnd = boundaries[b + 1];
        if (segEnd <= segStart) continue;

        while (runIdx < positioned.length && positioned[runIdx].end <= segStart) {
            runIdx++;
        }
        while (matchIdx < validMatches.length && validMatches[matchIdx].end <= segStart) {
            matchIdx++;
        }

        const currentRun = positioned[runIdx];
        if (!currentRun) break;

        const subRun: StyledRun = {
            text: fullText.slice(segStart, segEnd),
            style: currentRun.run.style,
        };

        const currentMatch =
            matchIdx < validMatches.length &&
            validMatches[matchIdx].start <= segStart &&
            validMatches[matchIdx].end >= segEnd
                ? validMatches[matchIdx]
                : null;

        const oscHref = subRun.style.link;

        if (oscHref) {
            activeMatchAnchor = null;
            activeMatchRef = null;
            if (!activeOscAnchor || activeOscHref !== oscHref) {
                activeOscAnchor = document.createElement('a');
                activeOscAnchor.className = 'ce-osc8-link diagnostic-url';
                activeOscAnchor.href = oscHref;
                activeOscAnchor.target = '_blank';
                activeOscAnchor.rel = 'noopener noreferrer';
                activeOscHref = oscHref;
                frag.appendChild(activeOscAnchor);
            }
            activeOscAnchor.appendChild(createStyledNode(subRun, ansiColours));
        } else if (currentMatch) {
            activeOscAnchor = null;
            activeOscHref = null;
            if (!activeMatchAnchor || activeMatchRef !== currentMatch) {
                activeMatchAnchor = document.createElement('a');
                if (currentMatch.kind === 'source') {
                    activeMatchAnchor.className = 'ce-source-link';
                    activeMatchAnchor.href = '#';
                    activeMatchAnchor.dataset.line = String(currentMatch.line);
                    activeMatchAnchor.dataset.col = String(currentMatch.col);
                    activeMatchAnchor.dataset.file = currentMatch.file ?? '';
                } else {
                    activeMatchAnchor.className = 'ce-osc8-link';
                    activeMatchAnchor.href = currentMatch.href ?? '#';
                    activeMatchAnchor.target = '_blank';
                    activeMatchAnchor.rel = 'noopener noreferrer';
                }
                activeMatchRef = currentMatch;
                frag.appendChild(activeMatchAnchor);
            }
            activeMatchAnchor.appendChild(createStyledNode(subRun, ansiColours));
        } else {
            closeAnchors();
            frag.appendChild(createStyledNode(subRun, ansiColours));
        }
    }

    return frag;
}

interface QueuedLine {
    runs: StyledRun[];
    options?: LineRenderOptions;
}

interface QuickfixEntry {
    fixes: Fix[];
    filename: string;
}

/**
 * Zero-innerHTML batched DOM renderer for compiler/tool/program ANSI output.
 */
export class StreamingOutputRenderer {
    private readonly container: HTMLElement;
    private readonly parser = new AnsiStreamParser();
    private readonly maxLines: number;
    private readonly blockSize: number;
    private readonly linkifyPlainUrls: boolean;
    private readonly knownFilenames?: () => ReadonlySet<string>;
    private readonly onSourceLinkClick?: (loc: SourceLocationEvent, event: MouseEvent) => void;
    private readonly onSourceLinkHover?: (loc: SourceLocationEvent, event: MouseEvent) => void;
    private readonly onSourceLinkLeave?: (event: MouseEvent) => void;
    private readonly onQuickfixClick?: (fixes: Fix[], filename: string, lineEl: HTMLElement, event: MouseEvent) => void;

    private readonly abortController = new AbortController();
    private readonly quickfixes = new Map<string, QuickfixEntry>();
    private readonly flows = new Map<string, MessageWithLocation[]>();

    private ansiColours: boolean;
    private currentLineRuns: StyledRun[] = [];
    private pendingLines: QueuedLine[] = [];
    private rafId: number | null = null;
    private renderedLineCount = 0;
    private truncated = false;
    private currentBlock: HTMLDivElement | null = null;
    private currentBlockLineCount = 0;
    private nextEntryId = 1;
    private lastHoveredLink: HTMLElement | null = null;
    private disposed = false;

    public constructor(options: StreamingOutputRendererOptions) {
        this.container = options.container;
        this.ansiColours = options.ansiColours ?? true;
        this.maxLines = options.maxLines ?? DEFAULT_MAX_LINES;
        this.blockSize = options.blockSize ?? DEFAULT_BLOCK_SIZE;
        this.linkifyPlainUrls = options.linkifyPlainUrls ?? false;
        this.knownFilenames = options.knownFilenames;
        this.onSourceLinkClick = options.onSourceLinkClick;
        this.onSourceLinkHover = options.onSourceLinkHover;
        this.onSourceLinkLeave = options.onSourceLinkLeave;
        this.onQuickfixClick = options.onQuickfixClick;

        this.container.classList.add('ce-ansi-output');
        this.container.classList.toggle('ce-ansi-plain', !this.ansiColours);

        this.attachDelegatedListeners();
    }

    public setAnsiColours(enabled: boolean): void {
        this.ansiColours = enabled;
        this.container.classList.toggle('ce-ansi-plain', !enabled);
    }

    public resetAnsiState(): void {
        this.parser.reset();
    }

    public appendChunk(chunk: string, options?: LineRenderOptions): void {
        if (this.disposed || this.truncated) return;
        const events = this.parser.push(chunk);
        for (const ev of events) {
            if (ev.type === 'run') {
                this.currentLineRuns.push(ev.run);
            } else {
                this.pendingLines.push({
                    runs: this.currentLineRuns,
                    options,
                });
                this.currentLineRuns = [];
            }
        }
        if (this.pendingLines.length > 0) {
            this.scheduleFlush();
        }
    }

    public appendLine(text: string, options?: LineRenderOptions): void {
        if (this.disposed || this.truncated) return;
        if (this.currentLineRuns.length > 0) {
            this.pendingLines.push({runs: this.currentLineRuns});
            this.currentLineRuns = [];
        }
        if (text === '') {
            this.pendingLines.push({runs: [], options});
            this.scheduleFlush();
            return;
        }
        const events = this.parser.push(text);
        let lineRuns: StyledRun[] = [];
        for (const ev of events) {
            if (ev.type === 'run') {
                lineRuns.push(ev.run);
            } else {
                this.pendingLines.push({runs: lineRuns, options});
                lineRuns = [];
            }
        }
        this.pendingLines.push({runs: lineRuns, options});
        this.scheduleFlush();
    }

    public finishStream(options?: LineRenderOptions): void {
        if (this.disposed) return;
        if (this.currentLineRuns.length > 0) {
            this.pendingLines.push({runs: this.currentLineRuns, options});
            this.currentLineRuns = [];
        }
        this.flush();
    }

    public flush(): void {
        if (this.disposed) return;
        if (this.rafId !== null && typeof cancelAnimationFrame === 'function') {
            cancelAnimationFrame(this.rafId);
        }
        this.rafId = null;
        this.commitPendingLines();
    }

    public clear(): void {
        if (this.rafId !== null && typeof cancelAnimationFrame === 'function') {
            cancelAnimationFrame(this.rafId);
        }
        this.rafId = null;
        this.parser.reset();
        this.currentLineRuns = [];
        this.pendingLines = [];
        this.quickfixes.clear();
        this.flows.clear();
        this.renderedLineCount = 0;
        this.truncated = false;
        this.currentBlock = null;
        this.currentBlockLineCount = 0;
        this.lastHoveredLink = null;
        this.container.replaceChildren();
    }

    public dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        if (this.rafId !== null && typeof cancelAnimationFrame === 'function') {
            cancelAnimationFrame(this.rafId);
        }
        this.rafId = null;
        this.abortController.abort();
        this.pendingLines = [];
        this.currentLineRuns = [];
        this.quickfixes.clear();
        this.flows.clear();
        this.currentBlock = null;
        this.lastHoveredLink = null;
    }

    public getLineCount(): number {
        return this.renderedLineCount;
    }

    public isTruncated(): boolean {
        return this.truncated;
    }

    private isNearBottom(): boolean {
        const distance = this.container.scrollHeight - this.container.scrollTop - this.container.clientHeight;
        return distance <= NEAR_BOTTOM_THRESHOLD_PX;
    }

    private scheduleFlush(): void {
        if (this.rafId !== null) return;
        if (typeof requestAnimationFrame === 'function') {
            this.rafId = requestAnimationFrame(() => {
                this.rafId = null;
                this.commitPendingLines();
            });
        } else {
            this.commitPendingLines();
        }
    }

    private commitPendingLines(): void {
        if (this.disposed || this.pendingLines.length === 0) return;

        const shouldAutoScroll = this.isNearBottom();
        const batch = this.pendingLines;
        this.pendingLines = [];

        const knownFiles = this.knownFilenames?.();
        const outerFrag = document.createDocumentFragment();
        let existingBlockFrag: DocumentFragment | null = null;
        let existingBlockTarget: HTMLDivElement | null = null;

        for (const item of batch) {
            if (this.renderedLineCount >= this.maxLines) {
                if (!this.truncated) {
                    this.truncated = true;
                    const banner = document.createElement('div');
                    banner.className = 'ce-output-truncated';
                    banner.setAttribute('role', 'status');
                    banner.textContent = `Output truncated after ${this.maxLines.toLocaleString('en-US')} lines.`;
                    outerFrag.appendChild(banner);
                }
                break;
            }

            const lineEl = this.createLineElement(item.runs, item.options, knownFiles);
            this.renderedLineCount++;

            if (this.currentBlock && this.currentBlockLineCount < this.blockSize) {
                if (this.currentBlock.parentNode === this.container) {
                    if (!existingBlockFrag) {
                        existingBlockFrag = document.createDocumentFragment();
                        existingBlockTarget = this.currentBlock;
                    }
                    existingBlockFrag.appendChild(lineEl);
                } else {
                    this.currentBlock.appendChild(lineEl);
                }
                this.currentBlockLineCount++;
            } else {
                const block = document.createElement('div');
                block.className = 'ce-output-block';
                block.appendChild(lineEl);
                outerFrag.appendChild(block);
                this.currentBlock = block;
                this.currentBlockLineCount = 1;
            }
        }

        if (existingBlockTarget && existingBlockFrag) {
            existingBlockTarget.appendChild(existingBlockFrag);
        }
        if (outerFrag.childNodes.length > 0) {
            this.container.appendChild(outerFrag);
        }

        if (shouldAutoScroll) {
            this.container.scrollTop = this.container.scrollHeight;
        }
    }

    private createLineElement(
        runs: StyledRun[],
        options: LineRenderOptions | undefined,
        knownFiles: ReadonlySet<string> | undefined,
    ): HTMLDivElement {
        const lineDiv = document.createElement('div');
        lineDiv.className = 'ce-output-line';
        if (options?.extraClass) {
            lineDiv.classList.add(options.extraClass);
        }
        if (options?.defaultColorClass) {
            lineDiv.classList.add(options.defaultColorClass);
        }

        const contentFrag = buildLineContent(runs, this.ansiColours, knownFiles, this.linkifyPlainUrls);

        const shouldLinkWholeLine =
            options?.linkWholeLine !== false &&
            options?.lineNumber !== undefined &&
            options.lineNumber > 0 &&
            (options.filename !== undefined || options.columnNumber !== undefined);

        if (shouldLinkWholeLine && options?.lineNumber) {
            const span = document.createElement('span');
            span.className = 'linked-compiler-output-line';
            span.dataset.line = String(options.lineNumber);
            span.dataset.col = String(options.columnNumber ?? -1);
            span.dataset.file = options.filename ?? '';

            if (options.flow && options.flow.length > 0) {
                const flowId = String(this.nextEntryId++);
                this.flows.set(flowId, options.flow);
                span.dataset.flowId = flowId;
            }

            if (options.fixes && options.fixes.length > 0 && options.filename) {
                const qfId = String(this.nextEntryId++);
                this.quickfixes.set(qfId, {fixes: options.fixes, filename: options.filename});
                span.dataset.quickfixId = qfId;
                span.title = options.fixes[0].title;
                span.classList.add('quickfix-action');
            }

            span.appendChild(contentFrag);
            lineDiv.appendChild(span);
        } else if (contentFrag.childNodes.length === 0) {
            lineDiv.appendChild(document.createTextNode('\n'));
        } else {
            lineDiv.appendChild(contentFrag);
        }

        return lineDiv;
    }

    private hasActiveSelection(): boolean {
        const selection = window.getSelection();
        return !!(selection && !selection.isCollapsed);
    }

    private extractLocation(el: HTMLElement): SourceLocationEvent | null {
        const line = Number.parseInt(el.dataset.line ?? '', 10);
        if (!Number.isFinite(line) || line <= 0) return null;
        const col = Number.parseInt(el.dataset.col ?? '-1', 10);
        const filename = el.dataset.file ?? '';
        const flowId = el.dataset.flowId;
        const flow = flowId ? this.flows.get(flowId) : undefined;
        return {
            line,
            column: Number.isFinite(col) ? col : -1,
            filename,
            flow,
        };
    }

    private findInteractiveLink(target: EventTarget | null): HTMLElement | null {
        if (!(target instanceof Element)) return null;
        const sourceLink = target.closest<HTMLElement>('.ce-source-link');
        if (sourceLink && this.container.contains(sourceLink)) return sourceLink;
        const lineLink = target.closest<HTMLElement>('.linked-compiler-output-line');
        if (lineLink && this.container.contains(lineLink)) return lineLink;
        return null;
    }

    private attachDelegatedListeners(): void {
        const {signal} = this.abortController;

        this.container.addEventListener(
            'click',
            (event: MouseEvent) => {
                if (this.hasActiveSelection()) return;

                if (event.target instanceof Element) {
                    const oscLink = event.target.closest<HTMLAnchorElement>('.ce-osc8-link');
                    if (oscLink && this.container.contains(oscLink)) {
                        return;
                    }

                    const sourceLink = event.target.closest<HTMLElement>('.ce-source-link');
                    if (sourceLink && this.container.contains(sourceLink)) {
                        const loc = this.extractLocation(sourceLink);
                        if (loc && this.onSourceLinkClick) {
                            event.preventDefault();
                            event.stopPropagation();
                            this.onSourceLinkClick(loc, event);
                        }
                        return;
                    }

                    const lineLink = event.target.closest<HTMLElement>('.linked-compiler-output-line');
                    if (lineLink && this.container.contains(lineLink)) {
                        event.preventDefault();
                        event.stopPropagation();
                        const qfId = lineLink.dataset.quickfixId;
                        if (qfId) {
                            const entry = this.quickfixes.get(qfId);
                            if (entry && this.onQuickfixClick) {
                                this.quickfixes.delete(qfId);
                                delete lineLink.dataset.quickfixId;
                                lineLink.classList.remove('quickfix-action');
                                lineLink.removeAttribute('title');
                                this.onQuickfixClick(entry.fixes, entry.filename, lineLink, event);
                                return;
                            }
                        }
                        const loc = this.extractLocation(lineLink);
                        if (loc && this.onSourceLinkClick) {
                            this.onSourceLinkClick(loc, event);
                        }
                    }
                }
            },
            {signal},
        );

        this.container.addEventListener(
            'mouseover',
            (event: MouseEvent) => {
                const linkEl = this.findInteractiveLink(event.target);
                if (linkEl === this.lastHoveredLink) return;
                this.lastHoveredLink = linkEl;
                if (!linkEl || !this.onSourceLinkHover) return;
                const loc = this.extractLocation(linkEl);
                if (loc) {
                    this.onSourceLinkHover(loc, event);
                }
            },
            {signal},
        );

        this.container.addEventListener(
            'mouseleave',
            (event: MouseEvent) => {
                this.lastHoveredLink = null;
                this.onSourceLinkLeave?.(event);
            },
            {signal},
        );
    }
}
