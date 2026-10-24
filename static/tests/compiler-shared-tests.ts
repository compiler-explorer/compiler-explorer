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

import {CompilerOverrideType, type ConfiguredOverrides} from '../../types/compilation/compiler-overrides.interfaces.js';
import type {CompilerInfo} from '../../types/compiler.interfaces.js';
import {CompilerShared} from '../compiler-shared.js';
import {compilersService} from '../services/compilers.service.js';
import {deserialiseState} from '../url.js';

vi.mock('../services/compilers.service.js', () => ({
    compilersService: {
        getCompilersForLang: vi.fn(),
    },
}));

// Fragment of a link whose overrides (edition, arch) were dropped on load.
// See PR#9047
// Reduced to the row -> stack -> compiler-component skeleton with only the componentState fields the widget path reads.
const urlHash =
    "g:!((g:!((g:!((h:compiler,i:(compiler:r1970,lang:rust,overrides:!((name:edition,value:'2021'),(name:arch,value:aarch64-unknown-linux-musl))),l:'5')),l:'4')),l:'2')),version:4";

const rustc1970 = {
    id: 'r1970',
    lang: 'rust',
    possibleOverrides: [
        {
            type: 'options',
            name: CompilerOverrideType.edition,
            display_title: 'Edition',
            description: '',
            flags: ['--edition', '<value>'],
            values: [
                {name: '2015', value: '2015'},
                {name: '2018', value: '2018'},
                {name: '2021', value: '2021'},
                {name: '2024', value: '2024'},
            ],
            default: '2024',
        },
        {
            type: 'options',
            name: CompilerOverrideType.arch,
            display_title: 'Architecture',
            description: '',
            flags: ['--target=<value>'],
            values: [
                {name: 'x86_64-unknown-linux-gnu', value: 'x86_64-unknown-linux-gnu'},
                {name: 'aarch64-unknown-linux-musl', value: 'aarch64-unknown-linux-musl'},
            ],
        },
    ],
} as unknown as CompilerInfo;

const gcc152 = {
    id: 'g152',
    lang: 'c++',
    possibleOverrides: [
        {
            type: 'options',
            name: CompilerOverrideType.stdver,
            display_title: 'Std version',
            description: '',
            flags: ['-std=<value>'],
            values: [{name: 'c++17', value: 'c++17'}],
        },
    ],
} as unknown as CompilerInfo;

function makeRustc(id: string, editions: string[], defaultEdition?: string): CompilerInfo {
    return {
        id,
        lang: 'rust',
        possibleOverrides: [
            {
                type: 'options',
                name: CompilerOverrideType.edition,
                display_title: 'Edition',
                description: '',
                flags: ['--edition', '<value>'],
                values: editions.map(edition => ({name: edition, value: edition})),
                default: defaultEdition,
            },
        ],
    } as unknown as CompilerInfo;
}

// rustc also lists the editions it only supports as unstable, so 1.84 offers 2024 but defaults to 2021.
const rustc1840 = makeRustc('r1840', ['2015', '2018', '2021', '2024'], '2021');
const rustc1300 = makeRustc('r1300', ['2015', '2018']);

const urlOverrides = [
    {name: 'edition', value: '2021'},
    {name: 'arch', value: 'aarch64-unknown-linux-musl'},
];

function findComponent(content: any[], name: string): any {
    for (const item of content) {
        if (item.componentName === name) {
            return item;
        }

        if (item.content && Array.isArray(item.content)) {
            const found = findComponent(item.content, name);

            if (found) {
                return found;
            }
        }
    }
    return null;
}

function mockRustAndGcc() {
    const compilersByLang: Record<string, Record<string, CompilerInfo>> = {
        rust: {r1970: rustc1970},
        'c++': {g152: gcc152},
    };
    vi.mocked(compilersService.getCompilersForLang).mockImplementation(async lang => compilersByLang[lang]);
}

function makeDomRoot(): JQuery {
    return $('<div><button class="btn show-overrides"></button></div>');
}

describe('CompilerShared override restoration', () => {
    beforeEach(() => {
        vi.mocked(compilersService.getCompilersForLang).mockReset();
    });

    it('deserialises the overrides from the URL fragment', () => {
        const state = deserialiseState(urlHash);
        const compiler = findComponent(state.content, 'compiler');

        expect(compiler.componentState.compiler).toBe('r1970');
        expect(compiler.componentState.lang).toBe('rust');
        expect(compiler.componentState.overrides).toEqual(urlOverrides);
    });

    it('applies the URL overrides instead of the compiler defaults', async () => {
        vi.mocked(compilersService.getCompilersForLang).mockResolvedValue({r1970: rustc1970});

        const state = deserialiseState(urlHash);
        const componentState = findComponent(state.content, 'compiler').componentState;
        const shared = new CompilerShared(makeDomRoot(), () => {});

        await shared.updateState(componentState);

        expect(shared.getOverrides()).toEqual(urlOverrides);
    });

    it('seeds the compiler defaults when the state has no overrides', async () => {
        vi.mocked(compilersService.getCompilersForLang).mockResolvedValue({r1970: rustc1970});

        const shared = new CompilerShared(makeDomRoot(), () => {});

        await shared.updateState({compiler: 'r1970', lang: 'rust'} as any);

        expect(shared.getOverrides()).toEqual([{name: 'edition', value: '2024'}]);
    });

    it('keeps the URL overrides when the pane echoes its state back', async () => {
        vi.mocked(compilersService.getCompilersForLang).mockResolvedValue({r1970: rustc1970});

        const state = deserialiseState(urlHash);
        const componentState = findComponent(state.content, 'compiler').componentState;
        const shared = new CompilerShared(makeDomRoot(), () => {});

        await shared.updateState(componentState);

        await shared.updateState({...componentState, overrides: shared.getOverrides()});

        expect(shared.getOverrides()).toEqual(urlOverrides);
    });

    it('keeps the URL overrides when the pane echoes its state back before the compiler list arrives', async () => {
        let resolveRust!: (value: Record<string, CompilerInfo>) => void;

        const rustPromise = new Promise<Record<string, CompilerInfo>>(resolve => {
            resolveRust = resolve;
        });

        vi.mocked(compilersService.getCompilersForLang).mockReturnValue(rustPromise);

        const state = deserialiseState(urlHash);
        const componentState = findComponent(state.content, 'compiler').componentState;
        const shared = new CompilerShared(makeDomRoot(), () => {});

        const first = shared.updateState(componentState);

        // A pane opening during layout init (e.g. the flags view) makes the compiler pane
        // echo getCurrentState() back synchronously, while the compiler list is still loading.
        const second = shared.updateState({...componentState, overrides: shared.getOverrides()});

        resolveRust({r1970: rustc1970});

        await Promise.all([first, second]);

        expect(shared.getOverrides()).toEqual(urlOverrides);
    });

    it('ignores a stale compiler-list fetch that resolves after a newer call', async () => {
        let resolveRust!: (value: Record<string, CompilerInfo>) => void;

        const rustPromise = new Promise<Record<string, CompilerInfo>>(resolve => {
            resolveRust = resolve;
        });

        vi.mocked(compilersService.getCompilersForLang).mockImplementation(lang =>
            lang === 'rust' ? rustPromise : Promise.resolve({g152: gcc152}),
        );

        const shared = new CompilerShared(makeDomRoot(), () => {});

        const stale = shared.updateState({
            compiler: 'r1970',
            lang: 'rust',
            overrides: [{name: 'edition', value: '2018'}],
        } as any);

        const fresh = shared.updateState({
            compiler: 'g152',
            lang: 'c++',
            overrides: [{name: 'stdver', value: 'c++17'}],
        } as any);

        await fresh;

        resolveRust({r1970: rustc1970});

        await stale;

        expect(shared.getOverrides()).toEqual([{name: 'stdver', value: 'c++17'}]);
    });

    it('drops the overrides the new compiler does not support', async () => {
        mockRustAndGcc();

        const domRoot = makeDomRoot();
        const shared = new CompilerShared(domRoot, () => {});

        await shared.updateState({compiler: 'r1970', lang: 'rust', overrides: urlOverrides} as any);
        await shared.updateState({compiler: 'g152', lang: 'c++', overrides: shared.getOverrides()} as any);

        expect(shared.getOverrides()).toEqual([]);
        expect(domRoot.find('.show-overrides').hasClass('btn-success')).toBe(false);
    });

    it('applies set overrides that only the next compiler supports', async () => {
        mockRustAndGcc();

        const shared = new CompilerShared(makeDomRoot(), () => {});

        await shared.updateState({compiler: 'g152', lang: 'c++', overrides: []} as any);
        shared.setOverrides(urlOverrides as ConfiguredOverrides);
        await shared.updateState({compiler: 'r1970', lang: 'rust', overrides: shared.getOverrides()} as any);

        expect(shared.getOverrides()).toEqual(urlOverrides);
    });
});

describe('CompilerShared overrides when switching compiler', () => {
    beforeEach(() => {
        vi.mocked(compilersService.getCompilersForLang).mockReset();
        vi.mocked(compilersService.getCompilersForLang).mockResolvedValue({
            r1970: rustc1970,
            r1840: rustc1840,
            r1300: rustc1300,
        });
    });

    // The compiler pane passes its current overrides along with the newly selected compiler.
    async function switchCompiler(shared: CompilerShared, compiler: string) {
        await shared.updateState({compiler, lang: 'rust', overrides: shared.getOverrides()} as any);
    }

    it('replaces the default of the previous compiler with the default of the new one', async () => {
        const shared = new CompilerShared(makeDomRoot(), () => {});
        await shared.updateState({compiler: 'r1970', lang: 'rust'} as any);

        await switchCompiler(shared, 'r1840');
        expect(shared.getOverrides()).toEqual([{name: 'edition', value: '2021'}]);

        await switchCompiler(shared, 'r1970');
        expect(shared.getOverrides()).toEqual([{name: 'edition', value: '2024'}]);
    });

    it('drops the default of the previous compiler when the new one has no default', async () => {
        const shared = new CompilerShared(makeDomRoot(), () => {});
        await shared.updateState({compiler: 'r1970', lang: 'rust'} as any);

        await switchCompiler(shared, 'r1300');
        expect(shared.getOverrides()).toEqual([]);
    });

    it('keeps a configured value that the new compiler accepts', async () => {
        const shared = new CompilerShared(makeDomRoot(), () => {});
        await shared.updateState({
            compiler: 'r1970',
            lang: 'rust',
            overrides: [{name: 'edition', value: '2018'}],
        } as any);

        await switchCompiler(shared, 'r1840');
        expect(shared.getOverrides()).toEqual([{name: 'edition', value: '2018'}]);
    });

    it('drops a configured value that the new compiler does not accept', async () => {
        const shared = new CompilerShared(makeDomRoot(), () => {});
        await shared.updateState({
            compiler: 'r1970',
            lang: 'rust',
            overrides: [{name: 'edition', value: '2021'}],
        } as any);

        await switchCompiler(shared, 'r1300');
        expect(shared.getOverrides()).toEqual([]);
    });
});
