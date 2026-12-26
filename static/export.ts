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

import {escapeHTML} from '../shared/common-utils.js';
import {ResultLineSource} from '../types/resultline/resultline.interfaces.js';

export type ExportFormat = 'text' | 'markdown' | 'html';

export type ExportAssemblyLine = {
    text: string;
    source?: ResultLineSource;
};

export type EditorExportItem = {
    key: string;
    id: number;
    type: 'editor';
    name: string;
    source: string;
    languageId?: string;
    colorizedLines?: string[];
};

export type CompilerExportItem = {
    key: string;
    id: number;
    type: 'compiler';
    name: string;
    compilerName?: string;
    compilerVersion?: string;
    options: string;
    assembly: ExportAssemblyLine[];
    colorizedLines?: string[];
};

export type ExportItem = EditorExportItem | CompilerExportItem;

export type ExportSourceHub = {
    editors: ReadonlyArray<{getExportData(): EditorExportItem}>;
    getCompilers(): ReadonlyArray<{getExportData(): CompilerExportItem}>;
};

export function collectExportItems(hub: ExportSourceHub): ExportItem[] {
    return [...hub.editors.map(editor => editor.getExportData()), ...hub.getCompilers().map(c => c.getExportData())];
}

export function formatToPlainText(items: ReadonlyArray<ExportItem>): string {
    return items
        .map(item => {
            const lines: string[] = [`=== ${item.name} ===`];
            if (item.type === 'editor') {
                if (item.languageId) {
                    lines.push(`Language: ${item.languageId}`);
                }
                lines.push('', item.source);
            } else {
                if (item.compilerName) {
                    const version = item.compilerVersion ? ` (${item.compilerVersion})` : '';
                    lines.push(`Compiler: ${item.compilerName}${version}`);
                }
                if (item.options) {
                    lines.push(`Options: ${item.options}`);
                }
                if (item.assembly.length > 0) {
                    lines.push('', ...item.assembly.map(asm => asm.text));
                }
            }
            return lines.join('\n');
        })
        .join('\n\n');
}

const HTML_STYLES = `
:root {
    --bg: #f8f9fa;
    --pane-bg: #ffffff;
    --header-bg: #f1f3f5;
    --border: #dee2e6;
    --text: #212529;
    --muted: #495057;
    --gutter: #868e96;
    --badge-bg: #e9ecef;
    --hl-bg: rgba(255, 212, 59, 0.35);
    --hl-pin: #f08c00;
}
[data-theme="dark"] {
    --bg: #181a1b;
    --pane-bg: #1e2022;
    --header-bg: #25282a;
    --border: #343a40;
    --text: #e9ecef;
    --muted: #adb5bd;
    --gutter: #6c757d;
    --badge-bg: #343a40;
    --hl-bg: rgba(255, 212, 59, 0.18);
    --hl-pin: #fcc419;
}
* { box-sizing: border-box; }
body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
.topbar { display: flex; justify-content: space-between; align-items: center; padding: 10px 20px; background: var(--pane-bg); border-bottom: 1px solid var(--border); }
.topbar-title { margin: 0; font-size: 1rem; font-weight: 600; }
.topbar-hint { font-size: 0.8rem; color: var(--muted); }
.theme-btn { padding: 4px 10px; font-size: 0.8rem; border: 1px solid var(--border); border-radius: 4px; background: var(--header-bg); color: var(--text); cursor: pointer; }
.export-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; padding: 16px; align-items: start; }
.pane { background: var(--pane-bg); border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }
.pane-header { padding: 10px 14px; background: var(--header-bg); border-bottom: 1px solid var(--border); }
.pane-title { margin: 0; font-size: 0.95rem; font-weight: 600; }
.pane-meta { margin: 6px 0 0; display: flex; flex-wrap: wrap; gap: 6px; font-size: 0.8rem; color: var(--muted); }
.badge { padding: 2px 6px; border-radius: 4px; background: var(--badge-bg); font-family: Consolas, 'Liberation Mono', Courier, monospace; }
.code-scroll { overflow-x: auto; padding: 8px 0; font-family: Consolas, 'Liberation Mono', Courier, monospace; font-size: 0.85rem; line-height: 1.45; }
.code-line, .asm-line { display: flex; padding: 0 12px 0 0; white-space: pre; transition: background-color 80ms ease; }
.code-line[data-line], .asm-line[data-source-line] { cursor: pointer; }
.gutter { min-width: 3.2em; padding: 0 10px 0 8px; text-align: right; color: var(--gutter); user-select: none; }
.line-text { flex: 1; }
.is-highlighted { background: var(--hl-bg); }
.is-pinned { box-shadow: inset 3px 0 0 var(--hl-pin); }
[data-theme="light"] .mtk1 { color: #000000; }
[data-theme="light"] .mtk4 { color: #0000ff; }
[data-theme="light"] .mtk5 { color: #008000; }
[data-theme="light"] .mtk6 { color: #0000ff; }
[data-theme="light"] .mtk7 { color: #098658; }
[data-theme="light"] .mtk8 { color: #a31515; }
[data-theme="light"] .mtk9 { color: #0451a5; }
[data-theme="light"] .mtk10 { color: #af00db; }
[data-theme="light"] .mtk11 { color: #795e26; }
[data-theme="light"] .mtk12 { color: #267f99; }
[data-theme="light"] .mtk20 { color: #001080; }
[data-theme="dark"] .mtk1 { color: #d4d4d4; }
[data-theme="dark"] .mtk4 { color: #569cd6; }
[data-theme="dark"] .mtk5 { color: #6a9955; }
[data-theme="dark"] .mtk6 { color: #569cd6; }
[data-theme="dark"] .mtk7 { color: #b5cea8; }
[data-theme="dark"] .mtk8 { color: #ce9178; }
[data-theme="dark"] .mtk9 { color: #9cdcfe; }
[data-theme="dark"] .mtk10 { color: #c586c0; }
[data-theme="dark"] .mtk11 { color: #dcdcaa; }
[data-theme="dark"] .mtk12 { color: #4ec9b0; }
[data-theme="dark"] .mtk20 { color: #9cdcfe; }
`.trim();

const HTML_SCRIPT = `
(() => {
    const root = document.documentElement;
    const themeBtn = document.getElementById('theme-toggle');
    if (themeBtn) {
        themeBtn.addEventListener('click', () => {
            const dark = root.getAttribute('data-theme') === 'dark';
            root.setAttribute('data-theme', dark ? 'light' : 'dark');
            themeBtn.textContent = dark ? 'Dark theme' : 'Light theme';
        });
    }

    let pinnedLine = null;
    function setHighlight(line, pin) {
        document.querySelectorAll('.is-highlighted, .is-pinned').forEach(el => {
            el.classList.remove('is-highlighted', 'is-pinned');
        });
        if (line === null) return;
        const n = Number.parseInt(String(line), 10);
        if (!Number.isFinite(n)) return;
        document.querySelectorAll('.code-line[data-line="' + n + '"], .asm-line[data-source-line="' + n + '"]').forEach(el => {
            el.classList.add('is-highlighted');
            if (pin) el.classList.add('is-pinned');
        });
    }

    function lineFromTarget(target) {
        const row = target.closest('.code-line[data-line], .asm-line[data-source-line]');
        if (!row) return null;
        return row.getAttribute('data-line') || row.getAttribute('data-source-line');
    }

    document.addEventListener('mouseover', event => {
        if (pinnedLine !== null) return;
        const line = lineFromTarget(event.target);
        if (line !== null) setHighlight(line, false);
    });

    document.addEventListener('mouseout', event => {
        if (pinnedLine !== null) return;
        if (lineFromTarget(event.target) !== null) setHighlight(null, false);
    });

    document.addEventListener('click', event => {
        const line = lineFromTarget(event.target);
        if (line === null) return;
        pinnedLine = pinnedLine === line ? null : line;
        setHighlight(pinnedLine, pinnedLine !== null);
    });

    document.addEventListener('keydown', event => {
        if (event.key === 'Escape' && pinnedLine !== null) {
            pinnedLine = null;
            setHighlight(null, false);
        }
    });
})();
`.trim();

function formatLineHtml(plainText: string, colorizedLine?: string): string {
    if (colorizedLine && colorizedLine.length > 0) return colorizedLine;
    return plainText.length > 0 ? escapeHTML(plainText) : '&nbsp;';
}

function renderEditorHtml(item: Extract<ExportItem, {type: 'editor'}>): string {
    const metaHtml = item.languageId
        ? `<div class="pane-meta"><span class="badge">${escapeHTML(item.languageId)}</span></div>`
        : '';
    const lines = item.source.split('\n');
    const linesHtml = lines
        .map((line, idx) => {
            const lineNum = idx + 1;
            const content = formatLineHtml(line, item.colorizedLines?.[idx]);
            return `<div class="code-line" data-line="${lineNum}"><span class="gutter">${lineNum}</span><span class="line-text">${content}</span></div>`;
        })
        .join('\n');

    return [
        '<section class="pane">',
        `  <header class="pane-header"><h2 class="pane-title">${escapeHTML(item.name)}</h2>${metaHtml}</header>`,
        `  <div class="code-scroll">${linesHtml}</div>`,
        '</section>',
    ].join('\n');
}

function renderCompilerHtml(item: Extract<ExportItem, {type: 'compiler'}>): string {
    const badges: string[] = [];
    if (item.compilerName) {
        const version = item.compilerVersion ? ` (${escapeHTML(item.compilerVersion)})` : '';
        badges.push(`<span class="badge">${escapeHTML(item.compilerName)}${version}</span>`);
    }
    if (item.options) {
        badges.push(`<span class="badge">${escapeHTML(item.options)}</span>`);
    }
    const metaHtml = badges.length > 0 ? `<div class="pane-meta">${badges.join('')}</div>` : '';

    const linesHtml = item.assembly
        .map((asm, idx) => {
            const srcLine = asm.source?.line;
            const srcAttr = srcLine ? ` data-source-line="${srcLine}"` : '';
            const gutter = srcLine ? `L${srcLine}` : '';
            const content = formatLineHtml(asm.text, item.colorizedLines?.[idx]);
            return `<div class="asm-line"${srcAttr}><span class="gutter">${gutter}</span><span class="line-text">${content}</span></div>`;
        })
        .join('\n');

    return [
        '<section class="pane">',
        `  <header class="pane-header"><h2 class="pane-title">${escapeHTML(item.name)}</h2>${metaHtml}</header>`,
        item.assembly.length > 0 ? `  <div class="code-scroll">${linesHtml}</div>` : '',
        '</section>',
    ]
        .filter(Boolean)
        .join('\n');
}

export function formatToHtml(items: ReadonlyArray<ExportItem>): string {
    const sections = items
        .map(item => (item.type === 'editor' ? renderEditorHtml(item) : renderCompilerHtml(item)))
        .join('\n');

    return [
        '<!DOCTYPE html>',
        '<html lang="en" data-theme="light">',
        '<head>',
        '<meta charset="UTF-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1.0">',
        '<title>Compiler Explorer Export</title>',
        `<style>${HTML_STYLES}</style>`,
        '</head>',
        '<body>',
        '<header class="topbar">',
        '  <div><h1 class="topbar-title">Compiler Explorer Export</h1><span class="topbar-hint">Hover or click a line to highlight linked source and assembly</span></div>',
        '  <button type="button" class="theme-btn" id="theme-toggle">Dark theme</button>',
        '</header>',
        '<main class="export-grid">',
        sections,
        '</main>',
        `<script>${HTML_SCRIPT}</script>`,
        '</body>',
        '</html>',
    ].join('\n');
}

function fenceFor(content: string): string {
    return content.includes('```') ? '````' : '```';
}

function formatAsmSourceRef(asm: ExportAssemblyLine): string {
    if (!asm.source?.line) return '';
    const ref = asm.source.file ? `${asm.source.file}:${asm.source.line}` : `L${asm.source.line}`;
    return ` ; ${ref}`;
}

export function formatToMarkdown(items: ReadonlyArray<ExportItem>): string {
    return items
        .map(item => {
            const lines: string[] = [`## ${item.name}`];
            if (item.type === 'editor') {
                const fence = fenceFor(item.source);
                lines.push('', `${fence}${item.languageId ?? ''}`, item.source, fence);
            } else {
                const meta: string[] = [];
                if (item.compilerName) {
                    const version = item.compilerVersion ? ` (${item.compilerVersion})` : '';
                    meta.push(`- **Compiler:** ${item.compilerName}${version}`);
                }
                if (item.options) {
                    meta.push(`- **Options:** \`${item.options}\``);
                }
                if (meta.length > 0) {
                    lines.push('', ...meta);
                }
                if (item.assembly.length > 0) {
                    const asmText = item.assembly.map(asm => `${asm.text}${formatAsmSourceRef(asm)}`).join('\n');
                    const fence = fenceFor(asmText);
                    lines.push('', `${fence}asm`, asmText, fence);
                }
            }
            return lines.join('\n');
        })
        .join('\n\n---\n\n');
}

export function formatExport(items: ReadonlyArray<ExportItem>, format: ExportFormat): string {
    switch (format) {
        case 'text':
            return formatToPlainText(items);
        case 'markdown':
            return formatToMarkdown(items);
        case 'html':
            return formatToHtml(items);
    }
}

export function getExportFileMeta(format: ExportFormat): {extension: string; mimeType: string} {
    switch (format) {
        case 'text':
            return {extension: 'txt', mimeType: 'text/plain;charset=utf-8'};
        case 'markdown':
            return {extension: 'md', mimeType: 'text/markdown;charset=utf-8'};
        case 'html':
            return {extension: 'html', mimeType: 'text/html;charset=utf-8'};
    }
}
