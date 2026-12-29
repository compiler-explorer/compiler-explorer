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
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {Hub} from '../../hub.js';
import {Alert} from '../../widgets/alert.js';
import {PaneRenaming} from '../../widgets/pane-renaming.js';

// GoldenLayout picks up jQuery from the window when it is loaded
await vi.hoisted(async () => {
    const {default: jQuery} = await import('jquery');
    Object.assign(window, {$: jQuery, jQuery});
});

class TestPane {
    updateTitle = vi.fn();
    getPaneName = () => 'Pane';

    constructor(public container: GoldenLayout.Container) {
        new PaneRenaming(this, {}, {} as Hub);
    }
}

describe('PaneRenaming', () => {
    let root: HTMLElement;
    let layout: GoldenLayout;

    beforeEach(() => {
        vi.spyOn(Alert.prototype, 'enterSomething').mockReturnValue($());
        root = document.createElement('div');
        document.body.append(root);
        layout = new GoldenLayout({content: [{type: 'component', componentName: 'pane', componentState: {}}]}, root);
        layout.registerComponent('pane', TestPane);
        layout.init();
    });

    afterEach(() => {
        layout.destroy();
        root.remove();
        vi.restoreAllMocks();
    });

    function touchStart(selector: string) {
        const event = new Event('touchstart', {bubbles: true, cancelable: true});
        Object.assign(event, {touches: [{pageX: 0, pageY: 0}]});
        root.querySelector(selector)!.dispatchEvent(event);
        return event;
    }

    it('asks for the new name when the pencil is clicked', () => {
        root.querySelector<HTMLElement>('.lm_modify_tab_title')!.click();

        expect(Alert.prototype.enterSomething).toHaveBeenCalledTimes(1);
    });

    it('lets a tap on the pencil become a click', () => {
        expect(touchStart('.lm_modify_tab_title').defaultPrevented).toBe(false);
    });

    it('still lets the rest of the tab be dragged by touch', () => {
        expect(touchStart('.lm_title').defaultPrevented).toBe(true);
    });

    it('adds a single rename pencil when attached after the tab event has already fired (lazy panes)', () => {
        const lazyRoot = document.createElement('div');
        document.body.append(lazyRoot);
        let capturedContainer: GoldenLayout.Container | undefined;
        const lazyLayout = new GoldenLayout(
            {content: [{type: 'component', componentName: 'lazyPane', componentState: {}}]},
            lazyRoot,
        );
        lazyLayout.registerComponentFactoryFunction('lazyPane', (container: GoldenLayout.Container) => {
            capturedContainer = container;
            return {};
        });
        lazyLayout.init();
        try {
            expect(lazyRoot.querySelectorAll('.lm_modify_tab_title')).toHaveLength(0);
            expect(capturedContainer?.tab).toBeDefined();

            const pane = {
                container: capturedContainer!,
                updateTitle: vi.fn(),
                getPaneName: () => 'Lazy Pane',
            };
            new PaneRenaming(pane, {}, {} as Hub);
            new PaneRenaming(pane, {}, {} as Hub);

            const pencils = lazyRoot.querySelectorAll<HTMLElement>('.lm_modify_tab_title');
            expect(pencils).toHaveLength(1);
            pencils[0].click();
            expect(Alert.prototype.enterSomething).toHaveBeenCalledTimes(1);
        } finally {
            lazyLayout.destroy();
            lazyRoot.remove();
        }
    });
});
