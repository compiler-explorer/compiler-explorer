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

import TomSelect from 'tom-select';
import {describe, expect, it} from 'vitest';

import {highlightBestMatchOnSearch} from '../tom-select-utils.js';

describe('highlightBestMatchOnSearch', () => {
    it('highlights the best match rather than a current selection that still matches', () => {
        const select = document.createElement('select');
        document.body.append(select);
        const picker = new TomSelect(select, {
            valueField: 'id',
            labelField: 'name',
            searchField: ['name'],
            sortField: 'name',
            options: [
                {id: 'c', name: 'C'},
                {id: 'c++', name: 'C++'},
                {id: 'objc++', name: 'Objective-C++'},
            ],
            items: ['objc++'],
            refreshThrottle: 0,
        });
        highlightBestMatchOnSearch(picker);

        picker.focus();
        picker.setTextboxValue('C');
        picker._onInput();

        expect(picker.activeOption?.dataset.value).toBe('c');
    });

    it('highlights the best-scoring match when the picker is not sorted by score', () => {
        const select = document.createElement('select');
        document.body.append(select);
        const picker = new TomSelect(select, {
            valueField: 'id',
            labelField: 'name',
            searchField: ['name'],
            sortField: [{field: '$order'}, {field: '$score'}, {field: 'name'}],
            options: [
                {id: 'arm', name: 'ARM gcc 9.3 (legacy toolchain)'},
                {id: 'gcc', name: 'gcc'},
            ],
            items: ['arm'],
            refreshThrottle: 0,
        });
        highlightBestMatchOnSearch(picker);

        picker.focus();
        picker.setTextboxValue('gcc');
        picker._onInput();

        expect((picker.selectable()[0] as HTMLElement).dataset.value).toBe('arm');
        expect(picker.activeOption?.dataset.value).toBe('gcc');
    });

    it('refreshes a stale list before Enter picks', () => {
        const select = document.createElement('select');
        document.body.append(select);
        const picker = new TomSelect(select, {
            valueField: 'id',
            labelField: 'name',
            searchField: ['name'],
            sortField: 'name',
            options: [
                {id: 'c', name: 'C'},
                {id: 'objc++', name: 'Objective-C++'},
            ],
            items: ['objc++'],
        });
        highlightBestMatchOnSearch(picker);

        picker.focus();
        picker.open();
        // Typed, but tom-select's 300ms refresh hasn't run yet.
        picker.setTextboxValue('C');
        picker.focus_node.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', keyCode: 13, bubbles: true}));

        expect(picker.items).toEqual(['c']);
    });
});
