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

import {describe, expect, it} from 'vitest';

import {
    collectExportItems,
    ExportItem,
    ExportSourceHub,
    formatExport,
    formatToHtml,
    formatToMarkdown,
    formatToPlainText,
    getExportFileMeta,
} from '../export.js';

describe('export service', () => {
    it('collects editors and compilers with distinct keys even when numeric ids collide', () => {
        const hub: ExportSourceHub = {
            editors: [
                {
                    getExportData: () => ({
                        key: 'editor:1',
                        id: 1,
                        type: 'editor',
                        name: 'C++ source #1',
                        source: 'int main() {}',
                        languageId: 'c++',
                    }),
                },
            ],
            getCompilers: () => [
                {
                    getExportData: () => ({
                        key: 'compiler:1',
                        id: 1,
                        type: 'compiler',
                        name: 'x86-64 gcc 13.2',
                        compilerName: 'x86-64 gcc 13.2',
                        compilerVersion: '13.2',
                        options: '-O2',
                        assembly: [{text: 'main:'}, {text: '  ret'}],
                    }),
                },
            ],
        };

        const items = collectExportItems(hub);
        expect(items).toHaveLength(2);
        expect(items[0].key).toBe('editor:1');
        expect(items[1].key).toBe('compiler:1');
    });

    it('formats editor and compiler panes to plain text matching web view content', () => {
        const items: ExportItem[] = [
            {
                key: 'editor:1',
                id: 1,
                type: 'editor',
                name: 'C++ source #1',
                source: 'int square(int x) {\n    return x * x;\n}',
                languageId: 'c++',
            },
            {
                key: 'compiler:1',
                id: 1,
                type: 'compiler',
                name: 'x86-64 gcc 13.2',
                compilerName: 'x86-64 gcc 13.2',
                compilerVersion: '13.2',
                options: '-O2',
                assembly: [
                    {text: 'square(int):'},
                    {text: '  imul edi, edi'},
                    {text: '  mov eax, edi'},
                    {text: '  ret'},
                ],
            },
        ];

        const text = formatToPlainText(items);
        expect(text).toContain('=== C++ source #1 ===\nLanguage: c++\n\nint square(int x) {');
        expect(text).toContain(
            '=== x86-64 gcc 13.2 ===\nCompiler: x86-64 gcc 13.2 (13.2)\nOptions: -O2\n\nsquare(int):',
        );
        expect(text).toContain('  imul edi, edi\n  mov eax, edi\n  ret');
    });

    it('omits empty options and assembly sections cleanly', () => {
        const items: ExportItem[] = [
            {
                key: 'compiler:2',
                id: 2,
                type: 'compiler',
                name: 'clang',
                compilerName: 'clang',
                options: '',
                assembly: [],
            },
        ];

        expect(formatToPlainText(items)).toBe('=== clang ===\nCompiler: clang');
    });

    it('formats interactive standalone HTML with linked line attributes and escaped content', () => {
        const items: ExportItem[] = [
            {
                key: 'editor:1',
                id: 1,
                type: 'editor',
                name: 'Main <script>alert(1)</script>',
                source: '#include <iostream>\nint main() { return 1 < 2 && 3 > 2; }',
                languageId: 'c++',
            },
            {
                key: 'compiler:1',
                id: 1,
                type: 'compiler',
                name: 'gcc & clang',
                compilerName: 'gcc',
                compilerVersion: '13.2',
                options: '-O2 -DFOO="bar"',
                assembly: [{text: 'mov eax, <sym>', source: {file: null, line: 2, mainsource: true}}],
            },
        ];

        const html = formatToHtml(items);
        expect(html).toMatch(/^<!DOCTYPE html>/);
        expect(html).toContain('<style>');
        expect(html).toContain('id="theme-toggle"');
        expect(html).toContain('class="export-grid"');
        expect(html).toContain('data-line="2"');
        expect(html).toContain('data-source-line="2"');
        expect(html).toContain('Main &lt;script&gt;alert(1)&lt;/script&gt;');
        expect(html).toContain('#include &lt;iostream&gt;');
        expect(html).toContain('1 &lt; 2 &amp;&amp; 3 &gt; 2');
        expect(html).toContain('gcc &amp; clang');
        expect(html).toContain('-O2 -DFOO=&quot;bar&quot;');
        expect(html).toContain('mov eax, &lt;sym&gt;');
    });

    it('preserves Monaco colorized spans and includes theme token styles when provided', () => {
        const items: ExportItem[] = [
            {
                key: 'editor:1',
                id: 1,
                type: 'editor',
                name: 'Editor #1',
                source: 'int main() {}',
                colorizedLines: ['<span class="mtk6">int</span><span class="mtk1"> main() {}</span>'],
            },
        ];

        const html = formatToHtml(items);
        expect(html).toContain('[data-theme="light"] .mtk6');
        expect(html).toContain('[data-theme="dark"] .mtk6');
        expect(html).toContain('<span class="mtk6">int</span><span class="mtk1"> main() {}</span>');
    });

    it('formats editors and compilers to Markdown with fenced blocks and line refs', () => {
        const items: ExportItem[] = [
            {
                key: 'editor:1',
                id: 1,
                type: 'editor',
                name: 'C++ source #1',
                source: 'int main() {\n    return 0;\n}',
                languageId: 'c++',
            },
            {
                key: 'compiler:1',
                id: 1,
                type: 'compiler',
                name: 'x86-64 gcc 13.2',
                compilerName: 'gcc',
                compilerVersion: '13.2',
                options: '-O2',
                assembly: [
                    {text: 'main:', source: {file: null, line: 1, mainsource: true}},
                    {text: '  xor eax, eax', source: {file: 'helper.hpp', line: 4}},
                ],
            },
        ];

        const md = formatToMarkdown(items);
        expect(md).toContain('## C++ source #1\n\n```c++\nint main() {\n    return 0;\n}\n```');
        expect(md).toContain('\n\n---\n\n');
        expect(md).toContain('- **Compiler:** gcc (13.2)');
        expect(md).toContain('- **Options:** `-O2`');
        expect(md).toContain('```asm\nmain: ; L1\n  xor eax, eax ; helper.hpp:4\n```');
    });

    it('dispatches all three formats via formatExport', () => {
        const items: ExportItem[] = [
            {
                key: 'editor:1',
                id: 1,
                type: 'editor',
                name: 'Editor #1',
                source: 'int main() {}',
                languageId: 'c++',
            },
        ];

        expect(formatExport(items, 'text')).toContain('=== Editor #1 ===');
        expect(formatExport(items, 'markdown')).toContain('## Editor #1');
        expect(formatExport(items, 'html')).toContain('<!DOCTYPE html>');
    });

    it('returns appropriate file extensions and MIME types', () => {
        expect(getExportFileMeta('text')).toEqual({extension: 'txt', mimeType: 'text/plain;charset=utf-8'});
        expect(getExportFileMeta('markdown')).toEqual({extension: 'md', mimeType: 'text/markdown;charset=utf-8'});
        expect(getExportFileMeta('html')).toEqual({extension: 'html', mimeType: 'text/html;charset=utf-8'});
    });
});
