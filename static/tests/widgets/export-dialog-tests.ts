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
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {CompilerExportItem, EditorExportItem, ExportSourceHub} from '../../export.js';
import {Alert} from '../../widgets/alert.js';
import {ExportDialog} from '../../widgets/export-dialog.js';

vi.mock('file-saver', () => ({
    saveAs: vi.fn(),
}));

function setupDom() {
    document.body.innerHTML = `
        <button id="shareExport" type="button">Export...</button>
        <div id="exportDialog" class="modal">
            <button id="selectAll" type="button">Select All</button>
            <button id="deselectAll" type="button">Deselect All</button>
            <p id="exportEmptyState" class="d-none"></p>
            <ul id="exportItems"></ul>
            <select id="exportFormat">
                <option value="text" selected>Plain Text</option>
                <option value="markdown">Markdown</option>
                <option value="html">Standalone HTML</option>
            </select>
            <button id="copyExport" type="button">Copy</button>
            <button id="downloadExport" type="button">Download</button>
        </div>
        <div id="alert" class="modal">
            <h5 class="modal-title"></h5>
            <div class="modal-body"></div>
        </div>
        <div id="yes-no" class="modal">
            <button class="yes"></button>
            <button class="no"></button>
        </div>
    `;
}

describe('ExportDialog', () => {
    let editors: Array<{getExportData(): EditorExportItem}>;
    let compilers: Array<{getExportData(): CompilerExportItem}>;
    let hub: ExportSourceHub;

    beforeEach(() => {
        setupDom();
        editors = [
            {
                getExportData: () => ({
                    key: 'editor:1',
                    id: 1,
                    type: 'editor',
                    name: 'C++ source #1',
                    source: 'int main() { return 0; }',
                    languageId: 'c++',
                }),
            },
        ];
        compilers = [
            {
                getExportData: () => ({
                    key: 'compiler:1',
                    id: 1,
                    type: 'compiler',
                    name: 'gcc 13.2',
                    compilerName: 'gcc 13.2',
                    options: '-O2',
                    assembly: [{text: 'main:'}, {text: '  xor eax, eax'}, {text: '  ret'}],
                }),
            },
        ];
        hub = {
            get editors() {
                return editors;
            },
            getCompilers: () => compilers,
        };
    });

    afterEach(() => {
        vi.restoreAllMocks();
        document.body.innerHTML = '';
    });

    it('populates active editors and compilers when opened and refreshes on reopen', () => {
        const dialog = new ExportDialog(hub);
        expect($('#exportItems li')).toHaveLength(0);

        document.getElementById('exportDialog')!.dispatchEvent(new Event('show.bs.modal'));
        expect($('#exportItems li')).toHaveLength(2);
        expect($('#exportItems li').eq(0).text()).toContain('C++ source #1');
        expect($('#exportItems li').eq(1).text()).toContain('gcc 13.2');
        expect($('#exportItems input[type="checkbox"]:checked')).toHaveLength(2);

        editors.push({
            getExportData: () => ({
                key: 'editor:2',
                id: 2,
                type: 'editor',
                name: '<img src=x onerror=alert(1)>',
                source: 'void foo() {}',
            }),
        });
        document.getElementById('exportDialog')!.dispatchEvent(new Event('show.bs.modal'));
        expect($('#exportItems li')).toHaveLength(3);
        expect($('#exportItems li').eq(2).find('img')).toHaveLength(0);
        expect($('#exportItems li').eq(2).text()).toContain('<img src=x onerror=alert(1)>');
        expect(dialog).toBeDefined();
    });

    it('supports Select All, Deselect All, and Move Up / Move Down reordering', () => {
        new ExportDialog(hub);
        document.getElementById('exportDialog')!.dispatchEvent(new Event('show.bs.modal'));

        $('#deselectAll').trigger('click');
        expect($('#exportItems input[type="checkbox"]:checked')).toHaveLength(0);

        $('#selectAll').trigger('click');
        expect($('#exportItems input[type="checkbox"]:checked')).toHaveLength(2);

        // Move second item up
        $('#exportItems li').eq(1).find('.btn-move-up').trigger('click');
        expect($('#exportItems li').eq(0).attr('data-key')).toBe('compiler:1');
        expect($('#exportItems li').eq(1).attr('data-key')).toBe('editor:1');
        expect($('#exportItems li').eq(0).find('.btn-move-up').prop('disabled')).toBe(true);
        expect($('#exportItems li').eq(1).find('.btn-move-down').prop('disabled')).toBe(true);
    });

    it('shows Alert when no panes are selected', () => {
        const alertSpy = vi.spyOn(Alert.prototype, 'alert').mockReturnValue($('#alert'));
        new ExportDialog(hub);
        document.getElementById('exportDialog')!.dispatchEvent(new Event('show.bs.modal'));

        $('#deselectAll').trigger('click');
        $('#downloadExport').trigger('click');

        expect(alertSpy).toHaveBeenCalledWith('Export', 'Please select at least one pane to export.');
        expect(saveAs).not.toHaveBeenCalled();
    });

    it('downloads plain text, markdown, and HTML', async () => {
        new ExportDialog(hub);
        document.getElementById('exportDialog')!.dispatchEvent(new Event('show.bs.modal'));

        $('#downloadExport').trigger('click');
        expect(saveAs).toHaveBeenCalledTimes(1);
        const [textBlob, textFilename] = vi.mocked(saveAs).mock.calls[0];
        expect(textFilename).toBe('export.txt');
        expect(await (textBlob as Blob).text()).toContain('=== C++ source #1 ===');

        $('#exportFormat').val('markdown');
        $('#downloadExport').trigger('click');
        expect(saveAs).toHaveBeenCalledTimes(2);
        const [mdBlob, mdFilename] = vi.mocked(saveAs).mock.calls[1];
        expect(mdFilename).toBe('export.md');
        expect(await (mdBlob as Blob).text()).toContain('## C++ source #1');

        $('#exportFormat').val('html');
        $('#downloadExport').trigger('click');
        expect(saveAs).toHaveBeenCalledTimes(3);
        const [htmlBlob, htmlFilename] = vi.mocked(saveAs).mock.calls[2];
        expect(htmlFilename).toBe('export.html');
        expect(await (htmlBlob as Blob).text()).toContain('<!DOCTYPE html>');
    });
});
