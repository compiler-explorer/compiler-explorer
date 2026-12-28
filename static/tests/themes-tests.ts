// Copyright (c) 2026, Compiler Explorer Authors
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     Redistributions of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//     Redistributions in binary form must reproduce the above copyright
//     notice, this list of conditions and the following disclaimer in the
//     documentation and/or other materials provided with the distribution.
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

import GoldenLayout from 'golden-layout';
import $ from 'jquery';
import * as monaco from 'monaco-editor';
import {afterEach, describe, expect, it, vi} from 'vitest';

import {Compiler} from '../panes/compiler.js';
import {Executor} from '../panes/executor.js';
import {SiteSettings} from '../settings.js';
import {allThemesStylesheet, Themer, themes} from '../themes.js';

function makeEventHub() {
    const on = vi.fn();
    const off = vi.fn();
    const emit = vi.fn();
    return {eventHub: {on, off, emit} as unknown as GoldenLayout.EventEmitter, on, off, emit};
}

describe('Themer', () => {
    afterEach(() => vi.restoreAllMocks());

    it('announces the theme it applies', () => {
        const {eventHub, emit} = makeEventHub();

        new Themer(eventHub, {theme: 'onedark'} as SiteSettings);

        expect(emit).toHaveBeenCalledWith('themeChange', themes.onedark);
        expect(document.documentElement.dataset.theme).toBe('one-dark');
    });

    it.each([
        ['default', 'default'],
        ['dark', 'dark'],
        ['darkplus', 'dark'],
        ['real-dark', 'dark'],
        ['onedark', 'one-dark'],
        ['pink', 'pink'],
    ] as const)('synchronises document.documentElement.dataset.theme for %s', (themeId, expectedPath) => {
        const {eventHub} = makeEventHub();

        new Themer(eventHub, {theme: themeId} as SiteSettings);

        expect(document.documentElement.dataset.theme).toBe(expectedPath);
    });

    it.each([
        [true, themes.dark],
        [false, themes.default],
    ])('announces the system theme as the one it resolved to when dark is preferred is %s', (prefersDark, theme) => {
        vi.spyOn(window, 'matchMedia').mockReturnValue({matches: prefersDark} as MediaQueryList);
        const {eventHub, emit} = makeEventHub();

        new Themer(eventHub, {theme: 'system'} as SiteSettings);

        expect(emit).toHaveBeenCalledWith('themeChange', theme);
        expect(document.documentElement.dataset.theme).toBe(theme.path);
    });

    it.each([
        [true, themes.dark],
        [false, themes.default],
    ])('respects system prefers-color-scheme when no theme setting is stored (dark=%s)', (prefersDark, theme) => {
        vi.spyOn(window, 'matchMedia').mockReturnValue({matches: prefersDark} as MediaQueryList);
        const {eventHub, emit} = makeEventHub();

        new Themer(eventHub, {} as SiteSettings);

        expect(emit).toHaveBeenCalledWith('themeChange', theme);
        expect(document.documentElement.dataset.theme).toBe(theme.path);
    });

    it('updates data-theme live when OS colour scheme changes under system theme and cleans up on dispose', () => {
        let matches = false;
        let changeListener: (() => void) | undefined;
        const removeEventListener = vi.fn(() => {
            changeListener = undefined;
        });
        vi.spyOn(window, 'matchMedia').mockImplementation(
            () =>
                ({
                    get matches() {
                        return matches;
                    },
                    addEventListener: (_event: string, listener: () => void) => {
                        changeListener = listener;
                    },
                    removeEventListener,
                }) as unknown as MediaQueryList,
        );
        const {eventHub, emit} = makeEventHub();

        const themer = new Themer(eventHub, {theme: 'system'} as SiteSettings);
        expect(document.documentElement.dataset.theme).toBe('default');

        matches = true;
        changeListener?.();

        expect(document.documentElement.dataset.theme).toBe('dark');
        expect(emit).toHaveBeenLastCalledWith('themeChange', themes.dark);

        themer.dispose();
        expect(removeEventListener).toHaveBeenCalledWith('change', expect.any(Function));
    });

    it('unregisters settingsChange and requestTheme eventHub listeners on dispose', () => {
        const {eventHub, on, off} = makeEventHub();

        const themer = new Themer(eventHub, {theme: 'default'} as SiteSettings);

        const settingsChangeCall = on.mock.calls.find(([event]) => event === 'settingsChange');
        const requestThemeCall = on.mock.calls.find(([event]) => event === 'requestTheme');
        expect(settingsChangeCall).toBeDefined();
        expect(requestThemeCall).toBeDefined();

        themer.dispose();
        themer.dispose();

        expect(off).toHaveBeenCalledTimes(2);
        expect(off).toHaveBeenCalledWith('settingsChange', settingsChangeCall?.[1], themer);
        expect(off).toHaveBeenCalledWith('requestTheme', requestThemeCall?.[1], themer);
    });

    it('activates an already-loaded media="print" all-themes stylesheet synchronously without JS chunk loads', () => {
        const loadSpy = vi.spyOn(allThemesStylesheet, 'load').mockResolvedValue({});
        vi.spyOn(allThemesStylesheet, 'isLoaded').mockReturnValue(false);

        const allLink = document.createElement('link');
        allLink.rel = 'stylesheet';
        allLink.media = 'print';
        allLink.setAttribute('data-ce-theme', 'all');
        Object.defineProperty(allLink, 'sheet', {value: {}, configurable: true});
        document.head.append(allLink);
        try {
            const {eventHub} = makeEventHub();
            const themer = new Themer(eventHub, {theme: 'onedark'} as SiteSettings);

            expect(allLink.media).toBe('all');
            expect(loadSpy).not.toHaveBeenCalled();

            themer.setTheme(themes.pink);
            expect(loadSpy).not.toHaveBeenCalled();
            themer.dispose();
        } finally {
            allLink.remove();
        }
    });

    it('promotes an in-flight media="print" all-themes link on load and aborts its listener on dispose', () => {
        const loadSpy = vi.spyOn(allThemesStylesheet, 'load').mockResolvedValue({});
        vi.spyOn(allThemesStylesheet, 'isLoaded').mockReturnValue(false);

        const allLink = document.createElement('link');
        allLink.rel = 'stylesheet';
        allLink.media = 'print';
        allLink.setAttribute('data-ce-theme', 'all');
        document.head.append(allLink);
        try {
            const {eventHub, emit} = makeEventHub();
            const themer = new Themer(eventHub, {theme: 'default'} as SiteSettings);
            expect(allLink.media).toBe('print');

            allLink.dispatchEvent(new Event('load'));
            expect(allLink.media).toBe('all');
            expect(emit).toHaveBeenCalledWith('resize');
            expect(loadSpy).not.toHaveBeenCalled();
            themer.dispose();

            // A disposed Themer must not react to late load events.
            allLink.media = 'print';
            const {eventHub: eventHub2} = makeEventHub();
            const themer2 = new Themer(eventHub2, {theme: 'default'} as SiteSettings);
            themer2.dispose();
            allLink.dispatchEvent(new Event('load'));
            expect(allLink.media).toBe('print');
        } finally {
            allLink.remove();
        }
    });

    it('falls back to loading the batched all-themes JS chunk when the head link is absent', async () => {
        const loadSpy = vi.spyOn(allThemesStylesheet, 'load').mockResolvedValue({});
        vi.spyOn(allThemesStylesheet, 'isLoaded').mockReturnValue(false);

        const activeLink = document.createElement('link');
        activeLink.rel = 'stylesheet';
        activeLink.setAttribute('data-ce-theme', 'default');
        Object.defineProperty(activeLink, 'sheet', {value: {}, configurable: true});
        document.head.append(activeLink);
        try {
            const {eventHub, emit} = makeEventHub();
            const themer = new Themer(eventHub, {theme: 'default'} as SiteSettings);
            expect(loadSpy).not.toHaveBeenCalled();

            themer.setTheme(themes.pink);
            await Promise.resolve();

            expect(loadSpy).toHaveBeenCalledTimes(1);
            expect(emit).toHaveBeenCalledWith('resize');
            themer.dispose();
        } finally {
            activeLink.remove();
        }
    });
});

describe('Monaco editor containers', () => {
    afterEach(() => vi.restoreAllMocks());

    it('are marked as Monaco components so the context menu inherits the theme colours', () => {
        // happy-dom has no 2D canvas, which Monaco reads the device pixel ratio from.
        vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({} as CanvasRenderingContext2D);
        const container = document.createElement('div');

        const editor = monaco.editor.create(container);
        try {
            expect(container.classList).toContain('monaco-component');
        } finally {
            editor.dispose();
        }
    });
});

describe.each([
    ['Compiler', Compiler.prototype],
    ['Executor', Executor.prototype],
])('%s pane on a theme change', (_name, prototype) => {
    afterEach(() => vi.restoreAllMocks());

    function makePane(supportsDarkBackgroundColours: boolean) {
        const pane = Object.create(prototype) as Compiler | Executor;
        const compileFromEditorSource = vi.fn();
        Object.assign(pane, {
            compiler: {supportsDarkBackgroundColours},
            darkBackgroundColours: false,
            deferCompiles: false,
            sourceTreeId: null,
            compileInfoLabel: $('<span>'),
            compileTimeLabel: $('<span>'),
            compilerShared: {getOverrides: () => [], getRuntimeTools: () => undefined},
            getEffectiveFilters: () => ({}),
            getActiveTools: () => [],
            getCurrentState: () => ({}),
            compileFromEditorSource,
            openOutputViews: {},
            optPipelineViewOpenCount: vi.fn(),
            hub: {derivedEditorId: () => undefined},
        });
        const sentDarkBackgroundColours = () =>
            compileFromEditorSource.mock.calls.map(([options]) => options.compilerOptions.darkBackgroundColours);
        return {pane, sentDarkBackgroundColours};
    }

    it('recompiles for a compiler that colours for the background when light and dark swap', () => {
        const {pane, sentDarkBackgroundColours} = makePane(true);

        pane.onThemeChange(themes.dark);
        pane.onThemeChange(themes.onedark);
        pane.onThemeChange(themes.pink);

        expect(sentDarkBackgroundColours()).toEqual([true, false]);
    });

    it('neither recompiles for nor sends the background to a compiler that ignores it', () => {
        const {pane, sentDarkBackgroundColours} = makePane(false);

        pane.onThemeChange(themes.dark);
        expect(sentDarkBackgroundColours()).toEqual([]);

        pane.compile();
        expect(sentDarkBackgroundColours()).toEqual([undefined]);
    });
});
