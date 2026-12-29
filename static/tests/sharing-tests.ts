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

import {Tooltip} from 'bootstrap';
import GoldenLayout from 'golden-layout';
import $ from 'jquery';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {options} from '../options.js';
import {LAYOUT_SETTLE_MS, LinkType, Sharing, SharingBase} from '../sharing.js';

// A layout that only does what SharingBase asks of it: hand over a config and let
// something subscribe to `stateChanged`.
class FakeLayout {
    private handler: (() => void) | null = null;
    public config: any;
    public eventHub = {
        on: vi.fn(),
    };

    constructor(config: any) {
        this.config = config;
    }

    on(event: string, handler: () => void): void {
        if (event === 'stateChanged') this.handler = handler;
    }

    toConfig(): any {
        return this.config;
    }

    /** What GoldenLayout does when a pane writes to its own state. */
    change(config: any): void {
        this.config = config;
        if (this.handler) this.handler();
    }
}

// The state a compiler pane is in before it has finished initialising, and after.
const DURING_INIT = {
    content: [{componentName: 'compiler', componentState: {}, title: ' No compiler set (Tree #undefined)'}],
};
const AFTER_INIT = {
    content: [
        {
            componentName: 'compiler',
            componentState: {filters: {binary: false}, libs: [], options: '', overrides: []},
            title: ' g++ default (Editor #1)',
        },
    ],
};
const USER_EDITED = {
    content: [
        {
            componentName: 'compiler',
            componentState: {filters: {binary: false}, libs: [], options: '-O2', overrides: []},
            title: ' g++ default (Editor #1)',
        },
    ],
};
// Too large for any link.
const HUGE_STATE = {
    content: [{componentName: 'codeEditor', componentState: {id: 1, source: 'x'.repeat(9 * 1024 * 1024)}}],
};

describe('SharingBase URL freshness', () => {
    let replaceState: ReturnType<typeof vi.fn>;

    let wasEmbedded: unknown;

    beforeEach(() => {
        vi.useFakeTimers();
        replaceState = vi.fn();
        window.history.replaceState = replaceState as any;
        window.httpRoot = '/';
        window.history.pushState(null, '', '/z/abc123');
        wasEmbedded = options.embedded;
        options.embedded = false;
    });

    afterEach(() => {
        // Settling removes the instance's document listeners, so none outlive the test.
        vi.runOnlyPendingTimers();
        vi.useRealTimers();
        options.embedded = wasEmbedded;
        document.body.innerHTML = '';
    });

    function newSharing(config: any): FakeLayout {
        const layout = new FakeLayout(config);
        new SharingBase(layout as unknown as GoldenLayout);
        return layout;
    }

    it('keeps a shortlink URL through pane initialisation', () => {
        const layout = newSharing(DURING_INIT);

        layout.change(DURING_INIT);
        layout.change(AFTER_INIT);
        vi.advanceTimersByTime(LAYOUT_SETTLE_MS);

        expect(replaceState).not.toHaveBeenCalled();
    });

    it('drops the shortlink URL once the state really changes', () => {
        const layout = newSharing(DURING_INIT);

        layout.change(AFTER_INIT);
        vi.advanceTimersByTime(LAYOUT_SETTLE_MS);
        layout.change(USER_EDITED);

        expect(replaceState).toHaveBeenCalledWith(null, '', '/');
    });

    it('leaves the URL alone when the settled state comes back unchanged', () => {
        const layout = newSharing(DURING_INIT);

        layout.change(AFTER_INIT);
        vi.advanceTimersByTime(LAYOUT_SETTLE_MS);
        layout.change(AFTER_INIT);

        expect(replaceState).not.toHaveBeenCalled();
    });

    it('drops the shortlink URL when the user edits before the layout settles', () => {
        const layout = newSharing(DURING_INIT);

        layout.change(AFTER_INIT);
        // Well inside the window, someone starts typing. What follows is theirs, so the
        // link stops describing the page and has to go.
        vi.advanceTimersByTime(LAYOUT_SETTLE_MS / 4);
        document.body.dispatchEvent(new KeyboardEvent('keydown', {key: 'a', bubbles: true}));
        layout.change(USER_EDITED);

        expect(replaceState).toHaveBeenCalledWith(null, '', '/');
    });

    it('drops the shortlink URL when a file is dropped in before the layout settles', () => {
        const layout = newSharing(DURING_INIT);

        layout.change(AFTER_INIT);
        vi.advanceTimersByTime(LAYOUT_SETTLE_MS / 4);
        document.body.dispatchEvent(new Event('drop', {bubbles: true}));
        layout.change(USER_EDITED);

        expect(replaceState).toHaveBeenCalledWith(null, '', '/');
    });

    it('only arms the settle timer where the URL can actually be rewritten', () => {
        newSharing(DURING_INIT);
        expect(vi.getTimerCount()).toBe(1);

        vi.runOnlyPendingTimers();
        options.embedded = true;
        newSharing(DURING_INIT);

        expect(vi.getTimerCount()).toBe(0);
    });

    it('does not rewrite a URL that is already the root', () => {
        window.history.pushState(null, '', '/');
        const layout = newSharing(DURING_INIT);

        layout.change(AFTER_INIT);
        vi.advanceTimersByTime(LAYOUT_SETTLE_MS);
        layout.change(USER_EDITED);

        expect(replaceState).not.toHaveBeenCalled();
    });

    it('keeps the embedded link when the state grows too large for one', () => {
        options.embedded = true;
        document.body.innerHTML = '<a class="link"></a>';
        const link = document.querySelector('a.link')!;
        const layout = newSharing(DURING_INIT);
        layout.change(AFTER_INIT);
        const lastLink = link.getAttribute('href');

        expect(() => layout.change(HUGE_STATE)).not.toThrow();
        expect(lastLink).toMatch(/^\/z\/#/);
        expect(link.getAttribute('href')).toBe(lastLink);
    });
});

describe('Sharing.getLinks', () => {
    it.each([
        ['a full', LinkType.Full],
        ['an embed', LinkType.Embed],
    ])('reports a state too large for %s link', (_, type) => {
        const done = vi.fn();
        Sharing.getLinks(HUGE_STATE, type, done);
        expect(done).toHaveBeenCalledExactlyOnceWith('This is too large to share as a link', null);
    });
});

describe('Sharing modal clipboard copy', () => {
    let originalClipboardDescriptor: PropertyDescriptor | undefined;
    let originalExecCommandDescriptor: PropertyDescriptor | undefined;
    let wasEmbedded: unknown;
    let wasSharingEnabled: boolean;

    beforeEach(() => {
        vi.useFakeTimers();
        originalClipboardDescriptor = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
        originalExecCommandDescriptor = Object.getOwnPropertyDescriptor(document, 'execCommand');
        wasEmbedded = options.embedded;
        wasSharingEnabled = options.sharingEnabled;
        options.embedded = false;
        options.sharingEnabled = false;
        window.httpRoot = '/';

        document.body.innerHTML = `
            <div id="share"></div>
            <div id="share-tooltip-target"></div>
            <a id="shareShort" data-bind="Short"></a>
            <a id="shareFull" data-bind="Full"></a>
            <a id="shareEmbed" data-bind="Embed"></a>
            <div id="sharelinkdialog">
                <input class="permalink" type="text" readonly />
                <button class="btn clippy" type="button"></button>
                <div id="embedsettings"></div>
                <div class="socialsharing"></div>
            </div>
        `;
    });

    afterEach(() => {
        const permalink = document.querySelector<HTMLElement>('#sharelinkdialog .permalink');
        if (permalink) Tooltip.getInstance(permalink)?.dispose();
        vi.runOnlyPendingTimers();
        vi.useRealTimers();
        $(window).off('blur');

        if (originalClipboardDescriptor) {
            Object.defineProperty(navigator, 'clipboard', originalClipboardDescriptor);
        } else {
            delete (navigator as {clipboard?: Clipboard}).clipboard;
        }
        if (originalExecCommandDescriptor) {
            Object.defineProperty(document, 'execCommand', originalExecCommandDescriptor);
        } else {
            delete (document as {execCommand?: Document['execCommand']}).execCommand;
        }

        options.embedded = wasEmbedded;
        options.sharingEnabled = wasSharingEnabled;
        document.body.innerHTML = '';
    });

    function setNavigatorClipboard(value: {writeText: (text: string) => Promise<void>} | undefined): void {
        Object.defineProperty(navigator, 'clipboard', {
            value,
            configurable: true,
        });
    }

    function openShareModal(): {dialog: HTMLElement; permalink: HTMLInputElement; clippyButton: HTMLButtonElement} {
        const dialog = document.getElementById('sharelinkdialog')!;
        const trigger = document.getElementById('shareFull')!;
        const event = new Event('show.bs.modal');
        Object.defineProperty(event, 'relatedTarget', {value: trigger});
        dialog.dispatchEvent(event);

        return {
            dialog,
            permalink: dialog.querySelector<HTMLInputElement>('.permalink')!,
            clippyButton: dialog.querySelector<HTMLButtonElement>('button.clippy')!,
        };
    }

    function closeShareModal(dialog: HTMLElement): void {
        dialog.dispatchEvent(new Event('hidden.bs.modal'));
    }

    async function flushMicrotasks(): Promise<void> {
        for (let i = 0; i < 4; i++) {
            await Promise.resolve();
        }
    }

    function tooltipText(): string | null | undefined {
        return document.querySelector('.tooltip .tooltip-inner')?.textContent;
    }

    it('copies the permalink via navigator.clipboard.writeText on click', async () => {
        const writeText = vi.fn().mockResolvedValue(undefined);
        setNavigatorClipboard({writeText});

        new Sharing(new FakeLayout(AFTER_INIT) as unknown as GoldenLayout);
        const {permalink, clippyButton} = openShareModal();

        clippyButton.dispatchEvent(new MouseEvent('click'));
        await flushMicrotasks();

        expect(writeText).toHaveBeenCalledExactlyOnceWith(permalink.value);
        expect(tooltipText()).toBe('Link copied to clipboard');
    });

    it('shows an error tooltip when navigator.clipboard.writeText rejects', async () => {
        const writeText = vi.fn().mockRejectedValue(new Error('Permission denied'));
        setNavigatorClipboard({writeText});

        new Sharing(new FakeLayout(AFTER_INIT) as unknown as GoldenLayout);
        const {permalink, clippyButton} = openShareModal();

        clippyButton.dispatchEvent(new MouseEvent('click'));
        await flushMicrotasks();

        expect(writeText).toHaveBeenCalledExactlyOnceWith(permalink.value);
        expect(tooltipText()).toBe('Error copying to clipboard');
    });

    it.each([
        ['succeeds', () => true, 'Link copied to clipboard'],
        ['returns false', () => false, 'Error copying to clipboard'],
        [
            'throws',
            () => {
                throw new Error('copy failed');
            },
            'Error copying to clipboard',
        ],
    ])('falls back to document.execCommand when navigator.clipboard is undefined and %s', async (_, impl, expected) => {
        setNavigatorClipboard(undefined);
        const execCommand = vi.fn(impl);
        Object.defineProperty(document, 'execCommand', {
            value: execCommand,
            configurable: true,
        });

        new Sharing(new FakeLayout(AFTER_INIT) as unknown as GoldenLayout);
        const {permalink, clippyButton} = openShareModal();
        const selectSpy = vi.spyOn(permalink, 'select');

        clippyButton.dispatchEvent(new MouseEvent('click'));
        await flushMicrotasks();

        expect(selectSpy).toHaveBeenCalledOnce();
        expect(execCommand).toHaveBeenCalledExactlyOnceWith('copy');
        expect(tooltipText()).toBe(expected);
    });

    it('removes the click listener when the modal closes and avoids duplicate copies on reopen', async () => {
        const writeText = vi.fn().mockResolvedValue(undefined);
        setNavigatorClipboard({writeText});

        new Sharing(new FakeLayout(AFTER_INIT) as unknown as GoldenLayout);
        const {dialog, clippyButton} = openShareModal();

        closeShareModal(dialog);
        clippyButton.dispatchEvent(new MouseEvent('click'));
        await flushMicrotasks();
        expect(writeText).not.toHaveBeenCalled();

        const {permalink} = openShareModal();
        clippyButton.dispatchEvent(new MouseEvent('click'));
        await flushMicrotasks();
        expect(writeText).toHaveBeenCalledExactlyOnceWith(permalink.value);
    });
});
