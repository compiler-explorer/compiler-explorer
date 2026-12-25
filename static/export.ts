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
};

export type ExportItem = EditorExportItem | CompilerExportItem;

export type ExportSourceHub = {
    editors: ReadonlyArray<{getExportData(): EditorExportItem}>;
    getCompilers(): ReadonlyArray<{getExportData(): CompilerExportItem}>;
};

export class NotImplementedExportFormatError extends Error {
    public readonly format: ExportFormat;

    constructor(format: ExportFormat) {
        super(`Export format "${format}" is not implemented yet.`);
        this.name = 'NotImplementedExportFormatError';
        this.format = format;
    }
}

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
body { font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #f8f9fa; color: #212529; }
.export-container { max-width: 1100px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }
.pane { background: #fff; border: 1px solid #dee2e6; border-radius: 6px; overflow: hidden; }
.pane-header { padding: 10px 14px; background: #f1f3f5; border-bottom: 1px solid #dee2e6; }
.pane-title { margin: 0; font-size: 1rem; font-weight: 600; }
.pane-meta { margin: 4px 0 0; font-size: 0.85rem; color: #495057; }
pre { margin: 0; padding: 14px; overflow-x: auto; font-family: Consolas, 'Liberation Mono', Courier, monospace; font-size: 0.875rem; line-height: 1.45; }
`.trim();

export function formatToHtml(items: ReadonlyArray<ExportItem>): string {
    const sections = items
        .map(item => {
            const metaParts: string[] = [];
            if (item.type === 'editor') {
                if (item.languageId) {
                    metaParts.push(`Language: ${escapeHTML(item.languageId)}`);
                }
            } else {
                if (item.compilerName) {
                    const version = item.compilerVersion ? ` (${escapeHTML(item.compilerVersion)})` : '';
                    metaParts.push(`Compiler: ${escapeHTML(item.compilerName)}${version}`);
                }
                if (item.options) {
                    metaParts.push(`Options: <code>${escapeHTML(item.options)}</code>`);
                }
            }

            const metaHtml = metaParts.length > 0 ? `<p class="pane-meta">${metaParts.join(' | ')}</p>` : '';
            const codeText = item.type === 'editor' ? item.source : item.assembly.map(asm => asm.text).join('\n');
            const bodyHtml = codeText ? `<pre><code>${escapeHTML(codeText)}</code></pre>` : '';

            return [
                '<section class="pane">',
                `  <header class="pane-header"><h2 class="pane-title">${escapeHTML(item.name)}</h2>${metaHtml}</header>`,
                bodyHtml ? `  ${bodyHtml}` : '',
                '</section>',
            ]
                .filter(Boolean)
                .join('\n');
        })
        .join('\n');

    return [
        '<!DOCTYPE html>',
        '<html lang="en">',
        '<head>',
        '<meta charset="UTF-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1.0">',
        '<title>Compiler Explorer Export</title>',
        `<style>${HTML_STYLES}</style>`,
        '</head>',
        '<body>',
        '<main class="export-container">',
        sections,
        '</main>',
        '</body>',
        '</html>',
    ].join('\n');
}

export function formatExport(items: ReadonlyArray<ExportItem>, format: ExportFormat): string {
    switch (format) {
        case 'text':
            return formatToPlainText(items);
        case 'html':
            return formatToHtml(items);
        case 'markdown':
            throw new NotImplementedExportFormatError(format);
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
