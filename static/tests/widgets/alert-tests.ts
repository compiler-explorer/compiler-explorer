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

import $ from 'jquery';
import {beforeEach, describe, expect, it, vi} from 'vitest';

import {Alert} from '../../widgets/alert.js';

vi.mock('../../bootstrap-utils.js', () => ({showModal: vi.fn(), setElementEventHandler: vi.fn()}));

const answer = (button: 'yes' | 'no') => $(`#yes-no button.${button}`).trigger('click');

describe('Alert questions', () => {
    beforeEach(() => {
        $('#yes-no').remove();
        $('body').append(`<div id="yes-no">
            <h5 class="modal-title"></h5><div class="modal-body"></div>
            <div class="modal-footer"><button class="no"></button><button class="yes"></button></div>
        </div>`);
    });

    it("answers only the last to ask, so a dismissed question isn't answered by a later one", () => {
        const dismissed = {yes: vi.fn(), no: vi.fn()};
        const later = {yes: vi.fn(), no: vi.fn()};

        new Alert().ask('Close tree', 'Close it?', dismissed);
        new Alert().ask('Delete file', 'Delete it?', later);
        answer('yes');

        expect(later.yes).toHaveBeenCalledOnce();
        expect(dismissed.yes).not.toHaveBeenCalled();
        expect(dismissed.no).not.toHaveBeenCalled();
    });

    it('answers a question once', () => {
        const alert = new Alert();
        const no = vi.fn();
        alert.ask('Close tree', 'Close it?', {no});

        answer('no');
        answer('no');

        expect(no).toHaveBeenCalledOnce();
    });

    it('leaves open a question that an answer asks in turn', () => {
        const first = new Alert();
        const second = new Alert();
        const overwrite = vi.fn();
        first.ask('Overwrite file', 'a.cpp exists', {
            yes: () => second.ask('Overwrite file', 'b.cpp exists', {yes: overwrite}),
        });

        answer('yes');
        expect(overwrite).not.toHaveBeenCalled();
        answer('yes');
        expect(overwrite).toHaveBeenCalledOnce();
    });
});

describe('Alert text prompts', () => {
    beforeEach(() => {
        $('#enter-something').remove();
        $('body').append(`<div id="enter-something">
            <h5 class="modal-title"></h5>
            <div class="modal-body"><div class="question"></div><input class="question-answer"></div>
            <div class="modal-footer"><button class="no"></button><button class="yes"></button></div>
        </div>`);
    });

    it("answers only the last to ask, so a dismissed prompt isn't answered by a later one", () => {
        const dismissed = {yes: vi.fn(), no: vi.fn()};
        const later = {yes: vi.fn(), no: vi.fn()};

        new Alert().enterSomething('Rename file', 'New filename', 'a.cpp', dismissed);
        new Alert().enterSomething('Rename pane', 'New pane name', 'Tree #1', later);
        $('#enter-something .question-answer').val('My tree');
        $('#enter-something button.yes').trigger('click');

        expect(later.yes).toHaveBeenCalledExactlyOnceWith('My tree');
        expect(dismissed.yes).not.toHaveBeenCalled();
        expect(dismissed.no).not.toHaveBeenCalled();
    });
});
