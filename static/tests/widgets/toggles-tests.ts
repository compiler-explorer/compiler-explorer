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
import {describe, expect, it} from 'vitest';

import {Toggles} from '../../widgets/toggles.js';

function makeToggles(state: Record<string, boolean>) {
    const root = $('<div>');
    for (const bind of ['binaryObject', 'binary', 'execute']) {
        root.append(`<div class="button-checkbox"><button data-bind="${bind}"></button><input type="checkbox"></div>`);
    }
    const toggles = new Toggles(root, state);
    toggles.makeExclusive(['binaryObject', 'binary']);
    const changes: Record<string, boolean>[][] = [];
    toggles.on('change', (before, after) => changes.push([before, after]));
    const click = (bind: string) => root.find(`[data-bind="${bind}"]`).trigger('click');
    const isActive = (bind: string) => {
        const button = root.find(`[data-bind="${bind}"]`);
        expect(button.attr('aria-pressed')).toBe(button.hasClass('active') ? 'true' : 'false');
        return button.hasClass('active');
    };
    return {toggles, changes, click, isActive};
}

describe('Toggles exclusive groups', () => {
    it('unticks the other member of the group in a single change', () => {
        const {toggles, changes, click, isActive} = makeToggles({binaryObject: true, binary: false, execute: true});
        click('binary');
        expect(toggles.get()).toEqual({binaryObject: false, binary: true, execute: true});
        expect(changes).toEqual([
            [
                {binaryObject: true, binary: false, execute: true},
                {binaryObject: false, binary: true, execute: true},
            ],
        ]);
        expect(isActive('binaryObject')).toBe(false);
        expect(isActive('binary')).toBe(true);
    });

    it('leaves the rest of the group alone when a member is unticked', () => {
        const {toggles, click} = makeToggles({binaryObject: false, binary: true, execute: false});
        click('binary');
        expect(toggles.get()).toEqual({binaryObject: false, binary: false, execute: false});
    });

    it('does not affect toggles outside the group', () => {
        const {toggles, click} = makeToggles({binaryObject: true, binary: false, execute: false});
        click('execute');
        expect(toggles.get()).toEqual({binaryObject: true, binary: false, execute: true});
    });
});
