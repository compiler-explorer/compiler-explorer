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
    DiagnosticCounts,
    DiagnosticLocation,
    DiagnosticSeverity,
} from '../../types/diagnostics/diagnostics.interfaces.js';
import {countDiagnostics, sanitizeDiagnosticUrl} from '../diagnostics.js';

export type DiagnosticFilter = 'all' | 'error' | 'warning' | 'note';

export type DiagnosticsOutlineOptions = {
    panelEl: HTMLElement;
    onJumpToLocation: (location: DiagnosticLocation) => void;
    onHighlightLocation?: (location: DiagnosticLocation) => void;
    onClearHighlight?: () => void;
    onResize?: () => void;
};

export type OutputButtonDiagnosticsOptions = {
    hasRawOutput?: boolean;
    failed?: boolean;
};

/**
 * Updates the merged Output button in the compiler bottom bar:
 * - structured diagnostics present -> severity icons (`errors / warnings [/ notes]`)
 * - clean compile (no diagnostics, no raw output, not failed) -> success checkmark
 * - raw output or failed compile with no structured diagnostics -> `(stdout/stderr)` fallback
 */
export function updateOutputButtonDiagnostics(
    buttonEl: HTMLElement,
    counts: DiagnosticCounts,
    options: OutputButtonDiagnosticsOptions = {},
): void {
    const rawCountEl = buttonEl.querySelector<HTMLElement>('.output-count');
    const okEl = buttonEl.querySelector<HTMLElement>('.output-diag-ok');
    const diagCountsEl = buttonEl.querySelector<HTMLElement>('.output-diag-counts');
    const errCountEl = buttonEl.querySelector<HTMLElement>('.diag-err-count');
    const warnCountEl = buttonEl.querySelector<HTMLElement>('.diag-warn-count');
    const noteGroupEl = buttonEl.querySelector<HTMLElement>('.diag-count-notes');
    const noteCountEl = buttonEl.querySelector<HTMLElement>('.diag-note-count');

    const {errors, warnings, notes, total} = counts;
    const hasDiagnostics = total > 0;
    const showRawFallback = !hasDiagnostics && Boolean(options.hasRawOutput || options.failed);
    const showOk = !hasDiagnostics && !showRawFallback;

    if (rawCountEl) rawCountEl.classList.toggle('d-none', !showRawFallback);
    if (okEl) okEl.classList.toggle('d-none', !showOk);
    if (diagCountsEl) diagCountsEl.classList.toggle('d-none', !hasDiagnostics);

    if (errCountEl) errCountEl.textContent = String(errors);
    if (warnCountEl) warnCountEl.textContent = String(warnings);
    if (noteCountEl) noteCountEl.textContent = String(notes);
    if (noteGroupEl) noteGroupEl.classList.toggle('d-none', notes === 0);

    buttonEl.classList.toggle('has-errors', errors > 0);
    buttonEl.classList.toggle('has-warnings', warnings > 0);
    buttonEl.classList.toggle('has-notes', notes > 0);

    if (hasDiagnostics) {
        const parts = [
            `${errors} ${errors === 1 ? 'error' : 'errors'}`,
            `${warnings} ${warnings === 1 ? 'warning' : 'warnings'}`,
        ];
        if (notes > 0) parts.push(`${notes} ${notes === 1 ? 'note' : 'notes'}`);
        buttonEl.setAttribute('aria-label', `Show compiler output: ${parts.join(', ')}`);
    } else if (showOk) {
        buttonEl.setAttribute('aria-label', 'Show compiler output: no diagnostics');
    } else {
        buttonEl.setAttribute('aria-label', 'Show compiler output');
    }
}

type SeverityMeta = {
    key: Exclude<DiagnosticFilter, 'all'>;
    iconClass: string;
    rowClass: string;
    label: string;
};

function severityMeta(severity: DiagnosticSeverity): SeverityMeta {
    switch (severity) {
        case DiagnosticSeverity.Warning:
            return {
                key: 'warning',
                iconClass: 'fas fa-triangle-exclamation',
                rowClass: 'diag-item-warning',
                label: 'Warning',
            };
        case DiagnosticSeverity.Note:
            return {
                key: 'note',
                iconClass: 'fas fa-info-circle',
                rowClass: 'diag-item-note',
                label: 'Note',
            };
        default:
            return {
                key: 'error',
                iconClass: 'fas fa-times-circle',
                rowClass: 'diag-item-error',
                label: 'Error',
            };
    }
}

function formatLocation(loc: DiagnosticLocation): string {
    const file = loc.file || '<source>';
    return loc.column ? `${file}:${loc.line}:${loc.column}` : `${file}:${loc.line}`;
}

/**
 * Zero-`innerHTML`, streaming-ready Diagnostics Outline widget docked at the bottom
 * of the Output pane so raw output scrolls independently while structured diagnostics
 * stay pinned in place.
 */
export class DiagnosticsOutline {
    private readonly panelEl: HTMLElement;
    private readonly onJumpToLocation: (location: DiagnosticLocation) => void;
    private readonly onHighlightLocation?: (location: DiagnosticLocation) => void;
    private readonly onClearHighlight?: () => void;
    private readonly onResize?: () => void;

    private readonly headerEl: HTMLElement;
    private readonly filtersEl: HTMLElement;
    private readonly sarifBadgeEl: HTMLElement;
    private readonly toggleBtnEl: HTMLButtonElement;
    private readonly toggleIconEl: HTMLElement;
    private readonly listEl: HTMLElement;
    private readonly emptyEl: HTMLElement;

    private readonly filterButtons = new Map<DiagnosticFilter, HTMLButtonElement>();
    private readonly abortController = new AbortController();

    private diagnostics: Diagnostic[] = [];
    private activeFilter: DiagnosticFilter = 'all';
    private collapsed = false;
    private disposed = false;
    private hasSarif = false;
    private counts: DiagnosticCounts = {errors: 0, warnings: 0, notes: 0, total: 0};

    constructor(options: DiagnosticsOutlineOptions) {
        this.panelEl = options.panelEl;
        this.onJumpToLocation = options.onJumpToLocation;
        this.onHighlightLocation = options.onHighlightLocation;
        this.onClearHighlight = options.onClearHighlight;
        this.onResize = options.onResize;

        // Build drawer shell strictly via DOM APIs (zero innerHTML)
        this.panelEl.textContent = '';

        this.headerEl = document.createElement('div');
        this.headerEl.className = 'diagnostics-outline-header';

        const titleEl = document.createElement('span');
        titleEl.className = 'diagnostics-outline-title';
        titleEl.textContent = 'Problems';
        this.headerEl.appendChild(titleEl);

        this.filtersEl = document.createElement('div');
        this.filtersEl.className = 'diagnostics-outline-filters';
        this.filtersEl.setAttribute('role', 'tablist');
        this.filtersEl.setAttribute('aria-label', 'Filter diagnostics by severity');

        const filterDefs: {id: DiagnosticFilter; label: string}[] = [
            {id: 'all', label: 'All'},
            {id: 'error', label: 'Errors'},
            {id: 'warning', label: 'Warnings'},
            {id: 'note', label: 'Notes'},
        ];
        for (const def of filterDefs) {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'diagnostics-filter-btn';
            btn.dataset.filter = def.id;
            btn.dataset.cy = `diag-filter-${def.id}`;
            btn.setAttribute('role', 'tab');
            btn.setAttribute('aria-selected', def.id === 'all' ? 'true' : 'false');
            btn.textContent = def.label;
            if (def.id === 'all') btn.classList.add('active');
            this.filterButtons.set(def.id, btn);
            this.filtersEl.appendChild(btn);
        }
        this.headerEl.appendChild(this.filtersEl);

        this.sarifBadgeEl = document.createElement('span');
        this.sarifBadgeEl.className = 'diagnostics-sarif-badge d-none';
        this.sarifBadgeEl.textContent = 'SARIF';
        this.sarifBadgeEl.title = 'Diagnostics extracted from SARIF 2.1.0';
        this.headerEl.appendChild(this.sarifBadgeEl);

        this.toggleBtnEl = document.createElement('button');
        this.toggleBtnEl.type = 'button';
        this.toggleBtnEl.className = 'diagnostics-outline-toggle';
        this.toggleBtnEl.dataset.cy = 'diagnostics-outline-toggle';
        this.toggleBtnEl.title = 'Collapse diagnostics outline';
        this.toggleBtnEl.setAttribute('aria-label', 'Collapse diagnostics outline');
        this.toggleBtnEl.setAttribute('aria-expanded', 'true');
        this.toggleIconEl = document.createElement('span');
        this.toggleIconEl.className = 'fas fa-chevron-down';
        this.toggleIconEl.setAttribute('aria-hidden', 'true');
        this.toggleBtnEl.appendChild(this.toggleIconEl);
        this.headerEl.appendChild(this.toggleBtnEl);

        this.listEl = document.createElement('div');
        this.listEl.className = 'diagnostics-outline-list';
        this.listEl.setAttribute('role', 'list');

        this.emptyEl = document.createElement('div');
        this.emptyEl.className = 'diagnostics-outline-empty';
        this.emptyEl.textContent = 'No diagnostics';

        this.panelEl.appendChild(this.headerEl);
        this.panelEl.appendChild(this.listEl);

        this.bindEvents();
        this.syncVisibilityAndCounts();
        this.renderList();
    }

    private bindEvents(): void {
        const {signal} = this.abortController;

        this.toggleBtnEl.addEventListener(
            'click',
            () => {
                this.setCollapsed(!this.collapsed);
            },
            {signal},
        );

        this.filtersEl.addEventListener(
            'click',
            event => {
                const target = (event.target as HTMLElement | null)?.closest<HTMLButtonElement>('button[data-filter]');
                if (!target) return;
                const filter = target.dataset.filter as DiagnosticFilter | undefined;
                if (filter) {
                    if (this.collapsed) this.setCollapsed(false);
                    this.setFilter(filter);
                }
            },
            {signal},
        );

        // Single delegated click & hover handlers for diagnostic items and related locations
        this.listEl.addEventListener(
            'click',
            event => {
                const anchor = (event.target as HTMLElement | null)?.closest<HTMLAnchorElement>('a.diag-code-link');
                if (anchor) {
                    event.stopPropagation();
                    return;
                }
                const loc = this.resolveLocationFromTarget(event.target as HTMLElement | null);
                if (loc) {
                    this.onJumpToLocation(loc);
                }
            },
            {signal},
        );

        this.listEl.addEventListener(
            'mouseover',
            event => {
                if (!this.onHighlightLocation) return;
                const loc = this.resolveLocationFromTarget(event.target as HTMLElement | null);
                if (loc) {
                    this.onHighlightLocation(loc);
                }
            },
            {signal},
        );

        this.listEl.addEventListener(
            'mouseleave',
            () => {
                this.onClearHighlight?.();
            },
            {signal},
        );

        this.panelEl.addEventListener(
            'keydown',
            event => {
                if (event.key === 'Escape' && !this.collapsed) {
                    this.setCollapsed(true);
                    this.toggleBtnEl.focus();
                }
            },
            {signal},
        );
    }

    private resolveLocationFromTarget(target: HTMLElement | null): DiagnosticLocation | undefined {
        const relEl = target?.closest<HTMLElement>('[data-related-index]');
        if (relEl) {
            const diagIdx = Number.parseInt(relEl.dataset.diagIndex ?? '', 10);
            const relIdx = Number.parseInt(relEl.dataset.relatedIndex ?? '', 10);
            return this.diagnostics[diagIdx]?.related?.[relIdx];
        }
        const itemEl = target?.closest<HTMLElement>('[data-diag-index]');
        if (itemEl) {
            const diagIdx = Number.parseInt(itemEl.dataset.diagIndex ?? '', 10);
            return this.diagnostics[diagIdx]?.location;
        }
        return undefined;
    }

    public isVisible(): boolean {
        return !this.disposed && this.counts.total > 0;
    }

    public isCollapsed(): boolean {
        return this.collapsed;
    }

    public setCollapsed(collapsed: boolean): void {
        if (this.disposed || this.collapsed === collapsed) return;
        this.collapsed = collapsed;
        this.listEl.classList.toggle('d-none', collapsed);
        this.panelEl.classList.toggle('is-collapsed', collapsed);
        this.toggleBtnEl.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
        const label = collapsed ? 'Expand diagnostics outline' : 'Collapse diagnostics outline';
        this.toggleBtnEl.title = label;
        this.toggleBtnEl.setAttribute('aria-label', label);
        this.toggleIconEl.className = collapsed ? 'fas fa-chevron-up' : 'fas fa-chevron-down';
        this.onResize?.();
    }

    public getCounts(): DiagnosticCounts {
        return {...this.counts};
    }

    public setFilter(filter: DiagnosticFilter): void {
        if (this.disposed || this.activeFilter === filter) return;
        this.activeFilter = filter;
        for (const [id, btn] of this.filterButtons) {
            const active = id === filter;
            btn.classList.toggle('active', active);
            btn.setAttribute('aria-selected', active ? 'true' : 'false');
        }
        this.renderList();
        this.onResize?.();
    }

    public clear(): void {
        if (this.disposed) return;
        this.diagnostics = [];
        this.counts = {errors: 0, warnings: 0, notes: 0, total: 0};
        this.hasSarif = false;
        this.syncVisibilityAndCounts();
        this.renderList();
        this.onResize?.();
    }

    public setDiagnostics(diagnostics: readonly Diagnostic[]): void {
        if (this.disposed) return;
        this.diagnostics = diagnostics.slice();
        this.counts = countDiagnostics(this.diagnostics);
        this.hasSarif = this.diagnostics.some(d => d.origin === 'sarif');
        this.syncVisibilityAndCounts();
        this.renderList();
        this.onResize?.();
    }

    /** Appends newly-arrived streaming diagnostics incrementally without tearing down existing rows. */
    public appendDiagnostics(newDiagnostics: readonly Diagnostic[]): void {
        if (this.disposed || newDiagnostics.length === 0) return;
        const startIndex = this.diagnostics.length;
        for (const diag of newDiagnostics) {
            this.diagnostics.push(diag);
            if (diag.severity === DiagnosticSeverity.Warning) {
                this.counts.warnings++;
            } else if (diag.severity === DiagnosticSeverity.Note) {
                this.counts.notes++;
            } else {
                this.counts.errors++;
            }
            this.counts.total++;
            if (diag.origin === 'sarif') {
                this.hasSarif = true;
            }
        }
        this.syncVisibilityAndCounts();

        const frag = document.createDocumentFragment();
        let addedRows = 0;
        for (let i = startIndex; i < this.diagnostics.length; i++) {
            const diag = this.diagnostics[i];
            if (!this.matchesFilter(diag)) continue;
            frag.appendChild(this.buildItemNode(diag, i));
            addedRows++;
        }
        if (addedRows > 0) {
            if (this.emptyEl.parentNode === this.listEl) {
                this.emptyEl.remove();
            }
            this.listEl.appendChild(frag);
            this.onResize?.();
        }
    }

    /** Creates a Web `WritableStream<Diagnostic>` sink so streaming responses can pipe directly into the outline. */
    public createWritableStream(): WritableStream<Diagnostic> {
        return new WritableStream<Diagnostic>({
            write: diag => {
                this.appendDiagnostics([diag]);
            },
        });
    }

    private matchesFilter(diag: Diagnostic): boolean {
        if (this.activeFilter === 'all') return true;
        return severityMeta(diag.severity).key === this.activeFilter;
    }

    private syncVisibilityAndCounts(): void {
        const {errors, warnings, notes, total} = this.counts;
        this.panelEl.classList.toggle('d-none', total === 0);

        this.updateFilterLabel('all', 'All', total);
        this.updateFilterLabel('error', 'Errors', errors);
        this.updateFilterLabel('warning', 'Warnings', warnings);
        this.updateFilterLabel('note', 'Notes', notes);

        this.sarifBadgeEl.classList.toggle('d-none', !this.hasSarif);
    }

    private updateFilterLabel(id: DiagnosticFilter, label: string, count: number): void {
        const btn = this.filterButtons.get(id);
        if (btn) {
            btn.textContent = `${label} (${count})`;
        }
    }

    private renderList(): void {
        this.listEl.textContent = '';
        const frag = document.createDocumentFragment();
        let visibleCount = 0;

        for (let i = 0; i < this.diagnostics.length; i++) {
            const diag = this.diagnostics[i];
            if (!this.matchesFilter(diag)) continue;
            frag.appendChild(this.buildItemNode(diag, i));
            visibleCount++;
        }

        if (visibleCount === 0) {
            this.emptyEl.textContent =
                this.diagnostics.length === 0 ? 'No diagnostics' : `No ${this.activeFilter} diagnostics`;
            this.listEl.appendChild(this.emptyEl);
        } else {
            this.listEl.appendChild(frag);
        }
    }

    private buildItemNode(diag: Diagnostic, index: number): HTMLElement {
        const meta = severityMeta(diag.severity);
        const wrapper = document.createElement('div');
        wrapper.className = `diag-outline-entry ${meta.rowClass}`;
        wrapper.setAttribute('role', 'listitem');
        wrapper.dataset.cy = 'diag-outline-item';

        const row = document.createElement('div');
        row.className = 'diag-outline-row';
        row.dataset.diagIndex = String(index);
        if (!diag.location) {
            row.classList.add('diag-no-location');
        }

        const rowBtn = document.createElement('button');
        rowBtn.type = 'button';
        rowBtn.className = 'diag-outline-row-btn';
        if (!diag.location) {
            rowBtn.classList.add('diag-no-location');
        }

        const icon = document.createElement('span');
        icon.className = `diag-severity-icon ${meta.iconClass}`;
        icon.setAttribute('aria-label', meta.label);
        rowBtn.appendChild(icon);

        if (diag.location) {
            const locEl = document.createElement('span');
            locEl.className = 'diag-location';
            locEl.textContent = formatLocation(diag.location);
            rowBtn.appendChild(locEl);
        }

        const msgEl = document.createElement('span');
        msgEl.className = 'diag-message';
        msgEl.textContent = diag.message;
        rowBtn.appendChild(msgEl);

        row.appendChild(rowBtn);

        if (diag.code?.value) {
            const safeUrl = sanitizeDiagnosticUrl(diag.code.url);
            if (safeUrl) {
                const link = document.createElement('a');
                link.className = 'diag-code-badge diag-code-link';
                link.href = safeUrl;
                link.target = '_blank';
                link.rel = 'noopener noreferrer';
                link.textContent = diag.code.value;
                row.appendChild(link);
            } else {
                const badge = document.createElement('span');
                badge.className = 'diag-code-badge';
                badge.textContent = diag.code.value;
                row.appendChild(badge);
            }
        }

        if (diag.fixes && diag.fixes.length > 0) {
            const fixBadge = document.createElement('span');
            fixBadge.className = 'diag-fix-badge';
            fixBadge.textContent = diag.fixes.length === 1 ? 'quick fix' : `${diag.fixes.length} fixes`;
            row.appendChild(fixBadge);
        }

        wrapper.appendChild(row);

        if (diag.related && diag.related.length > 0) {
            for (let r = 0; r < diag.related.length; r++) {
                const rel = diag.related[r];
                const relRow = document.createElement('button');
                relRow.type = 'button';
                relRow.className = 'diag-related-row';
                relRow.dataset.diagIndex = String(index);
                relRow.dataset.relatedIndex = String(r);

                const arrow = document.createElement('span');
                arrow.className = 'diag-related-arrow';
                arrow.setAttribute('aria-hidden', 'true');
                arrow.textContent = '\u21B3';
                relRow.appendChild(arrow);

                const relLoc = document.createElement('span');
                relLoc.className = 'diag-location';
                relLoc.textContent = formatLocation(rel);
                relRow.appendChild(relLoc);

                const relMsg = document.createElement('span');
                relMsg.className = 'diag-message';
                relMsg.textContent = rel.message;
                relRow.appendChild(relMsg);

                wrapper.appendChild(relRow);
            }
        }

        return wrapper;
    }

    public dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        this.collapsed = false;
        this.hasSarif = false;
        this.diagnostics = [];
        this.counts = {errors: 0, warnings: 0, notes: 0, total: 0};
        this.abortController.abort();
        this.panelEl.textContent = '';
    }
}
