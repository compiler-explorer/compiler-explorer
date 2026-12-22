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

import {CompilerOverrideType} from '../../../types/compilation/compiler-overrides.interfaces.js';
import type {CompilerInfo} from '../../../types/compiler.interfaces.js';
import {compilersService} from '../../services/compilers.service.js';
import {CompilerOverridesWidget} from '../../widgets/compiler-overrides.js';

vi.mock('../../services/compilers.service.js', () => ({
    compilersService: {
        getCompilersForLang: vi.fn(),
    },
}));

vi.mock('../../bootstrap-utils.js', () => ({
    showModal: vi.fn(),
    setElementEventHandler: vi.fn(),
}));

function makeCompiler(id: string, lang: string, name: CompilerOverrideType, defaultValue?: string): CompilerInfo {
    return {
        id,
        lang,
        possibleOverrides: [
            {
                type: 'options',
                name,
                display_title: name,
                description: '',
                flags: [],
                values: [
                    {name: 'one', value: 'one'},
                    {name: 'two', value: 'two'},
                ],
                default: defaultValue,
            },
        ],
    } as unknown as CompilerInfo;
}

const compilersByLang: Record<string, Record<string, CompilerInfo>> = {
    rust: {r1970: makeCompiler('r1970', 'rust', CompilerOverrideType.edition, 'two')},
    'c++': {g152: makeCompiler('g152', 'c++', CompilerOverrideType.stdver)},
    c: {cg152: makeCompiler('cg152', 'c', CompilerOverrideType.stdver, 'two')},
};

function addModalToDocument() {
    $('body').html(`
        <div id="overrides-selection">
            <textarea class="envvars"></textarea>
            <div class="possible-overrides"></div>
            <div class="overrides-favorites"></div>
        </div>
        <div id="possible-override">
            <div class="card">
                <span class="override-name"></span>
                <span class="override"><select></select></span>
                <p class="override-description"></p>
                <button class="override-fav-button"><span class="override-fav-btn-icon far"></span></button>
            </div>
        </div>`);
}

describe('CompilerOverridesWidget defaults', () => {
    let widget: CompilerOverridesWidget;

    async function switchTo(compilerId: string, lang: string) {
        widget.set([]);
        await widget.setCompiler(compilerId, lang, new AbortController().signal);
    }

    function clearInUI(name: CompilerOverrideType) {
        widget.show();
        $(`#overrides-selection select[name="${name}"]`).val('').trigger('change');
    }

    beforeEach(() => {
        vi.mocked(compilersService.getCompilersForLang).mockImplementation(async lang => compilersByLang[lang]);
        addModalToDocument();
        widget = new CompilerOverridesWidget($('<button>'), () => {});
    });

    it("seeds a language's default although the user cleared that override in another language", async () => {
        await switchTo('g152', 'c++');
        clearInUI(CompilerOverrideType.stdver);

        await switchTo('cg152', 'c');

        expect(widget.get()).toEqual([{name: CompilerOverrideType.stdver, value: 'two'}]);
    });

    it('does not seed a default the user cleared when coming back to its language', async () => {
        await switchTo('r1970', 'rust');
        expect(widget.get()).toEqual([{name: CompilerOverrideType.edition, value: 'two'}]);
        clearInUI(CompilerOverrideType.edition);

        await switchTo('g152', 'c++');
        await switchTo('r1970', 'rust');

        expect(widget.get()).toEqual([]);
    });
});
