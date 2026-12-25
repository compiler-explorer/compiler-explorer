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

import {saveAs} from 'file-saver';
import $ from 'jquery';

import {unwrap} from '../../shared/assert.js';
import * as BootstrapUtils from '../bootstrap-utils.js';
import {
    collectExportItems,
    ExportFormat,
    ExportItem,
    ExportSourceHub,
    formatExport,
    getExportFileMeta,
    NotImplementedExportFormatError,
} from '../export.js';
import {Alert} from './alert.js';

export class ExportDialog {
    private readonly dialogElement: HTMLElement;
    private readonly dialog: JQuery;
    private readonly exportItems: JQuery;
    private readonly emptyState: JQuery;
    private readonly exportFormat: JQuery;
    private readonly copyButton: JQuery;
    private readonly downloadButton: JQuery;
    private readonly alertSystem: Alert;

    private items: ExportItem[] = [];
    private readonly checkedByKey = new Map<string, boolean>();

    constructor(private readonly hub: ExportSourceHub) {
        this.dialogElement = unwrap(document.getElementById('exportDialog'), 'Export modal element not found');
        this.dialog = $(this.dialogElement);
        this.exportItems = this.dialog.find('#exportItems');
        this.emptyState = this.dialog.find('#exportEmptyState');
        this.exportFormat = this.dialog.find('#exportFormat');
        this.copyButton = this.dialog.find('#copyExport');
        this.downloadButton = this.dialog.find('#downloadExport');
        this.alertSystem = new Alert();

        this.initHandlers();
    }

    private initHandlers(): void {
        $('#shareExport').on('click', () => {
            BootstrapUtils.showModal(this.dialogElement);
        });

        this.dialogElement.addEventListener('show.bs.modal', () => {
            this.refreshItems();
        });

        this.dialog.find('#selectAll').on('click', () => {
            this.setAllChecked(true);
        });

        this.dialog.find('#deselectAll').on('click', () => {
            this.setAllChecked(false);
        });

        this.exportItems.on('change', 'input[type="checkbox"]', event => {
            const checkbox = $(event.currentTarget);
            const key = checkbox.closest('li').attr('data-key');
            if (key) {
                this.checkedByKey.set(key, checkbox.prop('checked'));
            }
        });

        this.exportItems.on('click', '.btn-move-up', event => {
            const index = $(event.currentTarget).closest('li').index();
            if (index > 0) {
                this.swapItems(index, index - 1);
            }
        });

        this.exportItems.on('click', '.btn-move-down', event => {
            const index = $(event.currentTarget).closest('li').index();
            if (index >= 0 && index < this.items.length - 1) {
                this.swapItems(index, index + 1);
            }
        });

        this.copyButton.on('click', () => {
            void this.handleCopy();
        });

        this.downloadButton.on('click', () => {
            this.handleDownload();
        });
    }

    public refreshItems(): void {
        const currentItems = collectExportItems(this.hub);
        const currentByKey = new Map(currentItems.map(item => [item.key, item]));

        // Keep existing order for panes still open, then append newly opened panes.
        const ordered: ExportItem[] = [];
        for (const existing of this.items) {
            const updated = currentByKey.get(existing.key);
            if (updated) {
                ordered.push(updated);
                currentByKey.delete(existing.key);
            } else {
                this.checkedByKey.delete(existing.key);
            }
        }
        for (const added of currentByKey.values()) {
            ordered.push(added);
            if (!this.checkedByKey.has(added.key)) {
                this.checkedByKey.set(added.key, true);
            }
        }

        this.items = ordered;
        this.renderItems();
    }

    private setAllChecked(checked: boolean): void {
        for (const item of this.items) {
            this.checkedByKey.set(item.key, checked);
        }
        this.exportItems.find('input[type="checkbox"]').prop('checked', checked);
    }

    private swapItems(a: number, b: number): void {
        const temp = this.items[a];
        this.items[a] = this.items[b];
        this.items[b] = temp;
        this.renderItems();
    }

    private renderItems(): void {
        this.exportItems.empty();
        this.emptyState.toggleClass('d-none', this.items.length > 0);

        this.items.forEach((item, index) => {
            const checked = this.checkedByKey.get(item.key) !== false;
            const checkbox = $('<input>', {
                type: 'checkbox',
                class: 'form-check-input me-2',
                checked,
            });
            const label = $('<label>', {class: 'form-check-label d-flex align-items-center flex-grow-1 mb-0'});
            label.append(checkbox);
            label.append($('<span>').text(item.name));

            const upBtn = $('<button>', {
                type: 'button',
                class: 'btn btn-outline-secondary btn-move-up',
                title: 'Move up',
                'aria-label': 'Move up',
                disabled: index === 0,
            }).append($('<span>', {class: 'fas fa-chevron-up'}));

            const downBtn = $('<button>', {
                type: 'button',
                class: 'btn btn-outline-secondary btn-move-down',
                title: 'Move down',
                'aria-label': 'Move down',
                disabled: index === this.items.length - 1,
            }).append($('<span>', {class: 'fas fa-chevron-down'}));

            const controls = $('<div>', {class: 'btn-group btn-group-sm'}).append(upBtn, downBtn);
            const li = $('<li>', {
                class: 'list-group-item d-flex align-items-center justify-content-between gap-2',
                'data-key': item.key,
            }).append(label, controls);

            this.exportItems.append(li);
        });
    }

    private getSelectedFormat(): ExportFormat {
        const val = this.exportFormat.val();
        if (val === 'markdown' || val === 'html' || val === 'text') {
            return val;
        }
        return 'text';
    }

    private tryBuildOutput(): {content: string; format: ExportFormat} | null {
        const selected = this.items.filter(item => this.checkedByKey.get(item.key) !== false);
        if (selected.length === 0) {
            this.alertSystem.alert('Export', 'Please select at least one pane to export.');
            return null;
        }

        const format = this.getSelectedFormat();
        try {
            return {content: formatExport(selected, format), format};
        } catch (err) {
            if (err instanceof NotImplementedExportFormatError) {
                const label = format === 'markdown' ? 'Markdown' : 'Standalone HTML';
                this.alertSystem.alert('Not Implemented', `${label} export is not implemented yet.`);
                return null;
            }
            throw err;
        }
    }

    private async handleCopy(): Promise<void> {
        const result = this.tryBuildOutput();
        if (!result) return;

        if (navigator.clipboard?.writeText) {
            try {
                await navigator.clipboard.writeText(result.content);
                BootstrapUtils.flashTooltip(this.copyButton, 'Copied to clipboard');
                return;
            } catch {
                // Fall back to execCommand below when clipboard API is denied
            }
        }

        const textArea = document.createElement('textarea');
        textArea.value = result.content;
        document.body.appendChild(textArea);
        textArea.select();
        try {
            document.execCommand('copy');
            BootstrapUtils.flashTooltip(this.copyButton, 'Copied to clipboard');
        } finally {
            document.body.removeChild(textArea);
        }
    }

    private handleDownload(): void {
        const result = this.tryBuildOutput();
        if (!result) return;

        const meta = getExportFileMeta(result.format);
        const blob = new Blob([result.content], {type: meta.mimeType});
        saveAs(blob, `export.${meta.extension}`);
    }
}
