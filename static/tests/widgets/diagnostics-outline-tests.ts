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

import {describe, expect, it, vi} from 'vitest';

import {Diagnostic, DiagnosticLocation, DiagnosticSeverity} from '../../../types/diagnostics/diagnostics.interfaces.js';
import {DiagnosticsOutline, updateOutputButtonDiagnostics} from '../../widgets/diagnostics-outline.js';

function createPanelHost() {
    const root = document.createElement('div');
    const panelEl = document.createElement('div');
    panelEl.className = 'diagnostics-outline';
    root.appendChild(panelEl);
    document.body.appendChild(root);
    return {root, panelEl};
}

function createOutputButton() {
    const buttonEl = document.createElement('button');
    buttonEl.type = 'button';
    buttonEl.className = 'output-btn';
    buttonEl.setAttribute('aria-label', 'Show compiler output');
    buttonEl.innerHTML =
        '<span class="output-count d-none">(<span class="text-count">0</span>/<span class="err-count">0</span>)</span>' +
        '<span class="output-diag-ok d-none"><span class="fas fa-check-circle"></span></span>' +
        '<span class="output-diag-counts d-none">' +
        '<span class="diag-count-group diag-count-errors"><span class="diag-err-count">0</span></span>' +
        '<span class="diag-count-group diag-count-warnings"><span class="diag-warn-count">0</span></span>' +
        '<span class="diag-count-group diag-count-notes d-none"><span class="diag-note-count">0</span></span>' +
        '</span>';
    return buttonEl;
}

describe('updateOutputButtonDiagnostics', () => {
    it('shows severity icons on diagnostics, success checkmark on clean compile, and (stdout/stderr) only for raw output fallback', () => {
        const buttonEl = createOutputButton();

        updateOutputButtonDiagnostics(buttonEl, {errors: 2, warnings: 1, notes: 0, total: 3});
        expect(buttonEl.querySelector('.output-count')?.classList.contains('d-none')).toBe(true);
        expect(buttonEl.querySelector('.output-diag-ok')?.classList.contains('d-none')).toBe(true);
        expect(buttonEl.querySelector('.output-diag-counts')?.classList.contains('d-none')).toBe(false);
        expect(buttonEl.querySelector('.diag-err-count')?.textContent).toBe('2');
        expect(buttonEl.querySelector('.diag-warn-count')?.textContent).toBe('1');
        expect(buttonEl.querySelector('.diag-count-notes')?.classList.contains('d-none')).toBe(true);
        expect(buttonEl.classList.contains('has-errors')).toBe(true);
        expect(buttonEl.classList.contains('has-warnings')).toBe(true);
        expect(buttonEl.classList.contains('has-notes')).toBe(false);
        expect(buttonEl.getAttribute('aria-label')).toBe('Show compiler output: 2 errors, 1 warning');

        updateOutputButtonDiagnostics(buttonEl, {errors: 0, warnings: 0, notes: 1, total: 1});
        expect(buttonEl.querySelector('.diag-count-notes')?.classList.contains('d-none')).toBe(false);
        expect(buttonEl.querySelector('.diag-note-count')?.textContent).toBe('1');
        expect(buttonEl.classList.contains('has-notes')).toBe(true);
        expect(buttonEl.getAttribute('aria-label')).toBe('Show compiler output: 0 errors, 0 warnings, 1 note');

        // Clean compile: shows success checkmark instead of reverting to (0/0)
        updateOutputButtonDiagnostics(buttonEl, {errors: 0, warnings: 0, notes: 0, total: 0});
        expect(buttonEl.querySelector('.output-count')?.classList.contains('d-none')).toBe(true);
        expect(buttonEl.querySelector('.output-diag-ok')?.classList.contains('d-none')).toBe(false);
        expect(buttonEl.querySelector('.output-diag-counts')?.classList.contains('d-none')).toBe(true);
        expect(buttonEl.classList.contains('has-errors')).toBe(false);
        expect(buttonEl.classList.contains('has-warnings')).toBe(false);
        expect(buttonEl.classList.contains('has-notes')).toBe(false);
        expect(buttonEl.getAttribute('aria-label')).toBe('Show compiler output: no diagnostics');

        // Unparsed raw output / failed compile with 0 structured diagnostics: falls back to (stdout/stderr)
        updateOutputButtonDiagnostics(buttonEl, {errors: 0, warnings: 0, notes: 0, total: 0}, {hasRawOutput: true});
        expect(buttonEl.querySelector('.output-count')?.classList.contains('d-none')).toBe(false);
        expect(buttonEl.querySelector('.output-diag-ok')?.classList.contains('d-none')).toBe(true);
        expect(buttonEl.querySelector('.output-diag-counts')?.classList.contains('d-none')).toBe(true);
        expect(buttonEl.getAttribute('aria-label')).toBe('Show compiler output');
    });
});

describe('DiagnosticsOutline widget', () => {
    it('keeps docked panel visible when empty, collapses/expands, filters by severity, and jumps on click', () => {
        const {root, panelEl} = createPanelHost();
        const jumped: DiagnosticLocation[] = [];
        const highlighted: DiagnosticLocation[] = [];
        const onResize = vi.fn();

        const outline = new DiagnosticsOutline({
            panelEl,
            onJumpToLocation: loc => jumped.push(loc),
            onHighlightLocation: loc => highlighted.push(loc),
            onResize,
        });

        expect(outline.isVisible()).toBe(true);
        expect(panelEl.classList.contains('d-none')).toBe(false);
        expect(panelEl.querySelector('.diagnostics-outline-empty')?.textContent).toBe('No diagnostics');

        const diagnostics: Diagnostic[] = [
            {
                severity: DiagnosticSeverity.Error,
                message: 'expected `;` before `}`',
                location: {file: 'example.cpp', line: 5, column: 12},
                code: {value: 'E001', url: 'https://docs.example.com/E001'},
                origin: 'sarif',
                related: [{file: 'example.cpp', line: 2, column: 1, message: 'declared here'}],
            },
            {
                severity: DiagnosticSeverity.Warning,
                message: "unused variable 'x'",
                location: {file: 'example.cpp', line: 3, column: 9},
                code: {value: '-Wunused-variable'},
                origin: 'problem-matcher',
            },
        ];

        outline.setDiagnostics(diagnostics);
        expect(outline.isVisible()).toBe(true);
        expect(panelEl.classList.contains('d-none')).toBe(false);
        expect(panelEl.querySelector('.diagnostics-sarif-badge')?.classList.contains('d-none')).toBe(false);

        // Click primary diagnostic row -> jumps to line 5 col 12 (and code link is NOT nested inside <button>)
        const firstRowBtn = panelEl.querySelector<HTMLButtonElement>('.diag-outline-row-btn');
        expect(firstRowBtn?.querySelector('a')).toBeNull();
        expect(panelEl.querySelector('a.diag-code-link')?.closest('button')).toBeNull();
        firstRowBtn?.dispatchEvent(new MouseEvent('mouseover', {bubbles: true}));
        firstRowBtn?.click();
        expect(highlighted).toEqual([{file: 'example.cpp', line: 5, column: 12}]);
        expect(jumped).toEqual([{file: 'example.cpp', line: 5, column: 12}]);

        // Click related location -> jumps to line 2 col 1
        const relRow = panelEl.querySelector<HTMLButtonElement>('.diag-related-row');
        relRow?.click();
        expect(jumped[1]).toEqual({file: 'example.cpp', line: 2, column: 1, message: 'declared here'});

        // Collapse via header toggle button, then selecting a filter tab expands again
        const toggleBtn = panelEl.querySelector<HTMLButtonElement>('[data-cy="diagnostics-outline-toggle"]');
        toggleBtn?.click();
        expect(outline.isCollapsed()).toBe(true);
        expect(panelEl.querySelector('.diagnostics-outline-list')?.classList.contains('d-none')).toBe(true);

        panelEl.querySelector<HTMLButtonElement>('[data-filter="warning"]')?.click();
        expect(outline.isCollapsed()).toBe(false);
        expect(panelEl.querySelectorAll('[data-cy="diag-outline-item"]')).toHaveLength(1);
        expect(panelEl.textContent).toContain("unused variable 'x'");

        // Streaming append updates counts and list live
        outline.appendDiagnostics([
            {
                severity: DiagnosticSeverity.Warning,
                message: 'second streamed warning',
                location: {file: 'example.cpp', line: 8, column: 4},
            },
        ]);
        expect(outline.getCounts()).toEqual({errors: 1, warnings: 2, notes: 0, total: 3});
        expect(panelEl.querySelectorAll('[data-cy="diag-outline-item"]')).toHaveLength(2);

        // Clearing diagnostics keeps the docked panel visible with its empty state (no layout jump)
        outline.clear();
        expect(outline.isVisible()).toBe(true);
        expect(panelEl.classList.contains('d-none')).toBe(false);
        expect(panelEl.querySelector('.diagnostics-outline-empty')?.textContent).toBe('No diagnostics');
        expect(onResize).toHaveBeenCalled();

        outline.dispose();
        root.remove();
    });

    it('renders untrusted diagnostic messages strictly as text (zero innerHTML XSS) and blocks non-https links', () => {
        const {root, panelEl} = createPanelHost();
        const outline = new DiagnosticsOutline({
            panelEl,
            onJumpToLocation: () => {},
        });

        outline.setDiagnostics([
            {
                severity: DiagnosticSeverity.Error,
                message: '<img src=x onerror=window.__xss=1>',
                location: {file: 'example.cpp', line: 1, column: 1},
                code: {value: 'XSS', url: 'javascript:alert(1)'},
            },
        ]);

        expect(panelEl.querySelector('img')).toBeNull();
        expect(panelEl.querySelector('a.diag-code-link')).toBeNull();
        expect(panelEl.querySelector('.diag-message')?.textContent).toBe('<img src=x onerror=window.__xss=1>');

        outline.dispose();
        root.remove();
    });

    it('accepts piped diagnostics via createWritableStream()', async () => {
        const {root, panelEl} = createPanelHost();
        const outline = new DiagnosticsOutline({
            panelEl,
            onJumpToLocation: () => {},
        });

        const source = new ReadableStream<Diagnostic>({
            start(controller) {
                controller.enqueue({
                    severity: DiagnosticSeverity.Error,
                    message: 'streamed error 1',
                    location: {file: 'example.cpp', line: 1, column: 1},
                });
                controller.enqueue({
                    severity: DiagnosticSeverity.Warning,
                    message: 'streamed warning 1',
                    location: {file: 'example.cpp', line: 2, column: 1},
                });
                controller.close();
            },
        });

        await source.pipeTo(outline.createWritableStream());

        expect(outline.isVisible()).toBe(true);
        expect(panelEl.classList.contains('d-none')).toBe(false);
        expect(outline.getCounts()).toEqual({errors: 1, warnings: 1, notes: 0, total: 2});
        expect(panelEl.querySelectorAll('[data-cy="diag-outline-item"]')).toHaveLength(2);

        outline.dispose();
        root.remove();
    });
});
