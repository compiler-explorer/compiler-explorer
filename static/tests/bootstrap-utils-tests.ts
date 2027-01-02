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

import fs from 'node:fs';
import path from 'node:path';

import {Dropdown, Modal, Popover, Tooltip} from 'bootstrap';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {
    flashTooltip,
    getDropdownToggleForMenu,
    getPopoverInstance,
    hideDropdown,
    hideDropdownContaining,
    setHtmlPopoverContent,
} from '../bootstrap-utils.js';

describe('setHtmlPopoverContent', () => {
    let trigger: HTMLElement;

    beforeEach(() => {
        vi.useFakeTimers();
        trigger = document.createElement('div');
        document.body.append(trigger);
    });

    afterEach(() => {
        vi.useRealTimers();
        getPopoverInstance(trigger)?.dispose();
        trigger.remove();
    });

    function tip(): HTMLElement | null {
        return document.querySelector('.popover');
    }

    it('creates an HTML popover on first use', () => {
        const popover = setHtmlPopoverContent(trigger, {body: '<b>hi</b>', className: 'extra'});
        expect(popover).toBeInstanceOf(Popover);
        popover?.show();
        expect(tip()?.querySelector('.popover-body')?.innerHTML).toBe('<b>hi</b>');
        expect(tip()?.classList.contains('extra')).toBe(true);
    });

    it('updates the existing popover instead of replacing it', () => {
        const first = setHtmlPopoverContent(trigger, {body: 'one'});
        const second = setHtmlPopoverContent(trigger, {body: 'two', className: 'later'});
        expect(second).toBe(first);
        second?.show();
        expect(tip()?.querySelector('.popover-body')?.textContent).toBe('two');
        expect(tip()?.classList.contains('later')).toBe(true);
    });

    it('applies a changed title and body to a popover that is already open', () => {
        const popover = setHtmlPopoverContent(trigger, {title: 'old title', body: 'old'});
        popover?.show();
        vi.advanceTimersByTime(1000);
        setHtmlPopoverContent(trigger, {title: 'new title', body: 'new'});
        expect(tip()?.querySelector('.popover-header')?.textContent).toBe('new title');
        expect(tip()?.querySelector('.popover-body')?.textContent).toBe('new');
    });

    it('applies a changed class after the popover has been shown', () => {
        const popover = setHtmlPopoverContent(trigger, {body: 'x', className: 'a'});
        popover?.show();
        vi.advanceTimersByTime(1000);
        popover?.hide();
        vi.advanceTimersByTime(1000);
        setHtmlPopoverContent(trigger, {body: 'y', className: 'b'});
        popover?.show();
        expect(tip()?.classList.contains('b')).toBe(true);
        expect(tip()?.classList.contains('a')).toBe(false);
    });

    it('applies a changed class to a popover that is already open', () => {
        const popover = setHtmlPopoverContent(trigger, {body: 'x', className: 'a'});
        popover?.show();
        vi.advanceTimersByTime(1000);
        setHtmlPopoverContent(trigger, {body: 'y', className: 'b'});
        expect(tip()?.classList.contains('b')).toBe(true);
        expect(tip()?.classList.contains('a')).toBe(false);
    });

    it('can drop the class again', () => {
        const popover = setHtmlPopoverContent(trigger, {body: 'x', className: 'a'});
        popover?.show();
        vi.advanceTimersByTime(1000);
        popover?.hide();
        vi.advanceTimersByTime(1000);
        setHtmlPopoverContent(trigger, {body: 'y'});
        popover?.show();
        expect(tip()?.classList.contains('a')).toBe(false);
    });

    it('keeps the same popover element on screen when updating an open popover', () => {
        const popover = setHtmlPopoverContent(trigger, {title: 'old title', body: 'old', className: 'before'});
        popover?.show();
        vi.advanceTimersByTime(1000);
        const shownTip = tip();
        const hideSpy = vi.spyOn(popover as Popover, 'hide');

        setHtmlPopoverContent(trigger, {title: 'new title', body: '<i>new</i>', className: 'after'});

        // Same element (no remove and re-show, which is what flickers), still visible, with the new content
        expect(tip()).toBe(shownTip);
        expect(document.querySelectorAll('.popover')).toHaveLength(1);
        expect(shownTip?.classList.contains('show')).toBe(true);
        expect(hideSpy).not.toHaveBeenCalled();
        expect(shownTip?.querySelector('.popover-header')?.textContent).toBe('new title');
        expect(shownTip?.querySelector('.popover-body')?.innerHTML).toBe('<i>new</i>');
        expect(shownTip?.classList.contains('before')).toBe(false);
        expect(shownTip?.classList.contains('after')).toBe(true);
    });

    it('updates in place when the header comes from the element title attribute', () => {
        trigger.setAttribute('title', 'All options');
        const popover = setHtmlPopoverContent(trigger, {body: 'old'});
        popover?.show();
        vi.advanceTimersByTime(1000);
        const shownTip = tip();
        expect(shownTip?.querySelector('.popover-header')?.textContent).toBe('All options');

        setHtmlPopoverContent(trigger, {body: 'new'});

        expect(tip()).toBe(shownTip);
        expect(shownTip?.querySelector('.popover-header')?.textContent).toBe('All options');
        expect(shownTip?.querySelector('.popover-body')?.textContent).toBe('new');
    });

    it('renders HTML written into an open popover exactly as Bootstrap renders a new popover', () => {
        const html = '<b onclick="alert(1)">ok</b><script>alert(2)</script><a href="javascript:alert(3)">x</a><i>y</i>';
        const other = document.createElement('button');
        document.body.append(other);

        const fresh = setHtmlPopoverContent(other, {body: html});
        fresh?.show();
        vi.advanceTimersByTime(1000);
        const expected = document
            .getElementById(other.getAttribute('aria-describedby') ?? '')
            ?.querySelector('.popover-body')?.innerHTML;
        getPopoverInstance(other)?.dispose();
        other.remove();

        const popover = setHtmlPopoverContent(trigger, {body: 'old'});
        popover?.show();
        vi.advanceTimersByTime(1000);
        setHtmlPopoverContent(trigger, {body: html});

        expect(expected).toContain('<i>y</i>');
        expect(expected).not.toContain('<script');
        expect(tip()?.querySelector('.popover-body')?.innerHTML).toBe(expected);
    });

    it('leaves nothing behind from rendering an update', () => {
        const popover = setHtmlPopoverContent(trigger, {body: 'old'});
        popover?.show();
        vi.advanceTimersByTime(1000);
        const before = document.body.children.length;
        const events: string[] = [];
        trigger.addEventListener('show.bs.popover', () => events.push('show'));
        trigger.addEventListener('hide.bs.popover', () => events.push('hide'));

        setHtmlPopoverContent(trigger, {body: 'new'});
        vi.advanceTimersByTime(1000);

        expect(document.body.children.length).toBe(before);
        expect(document.querySelectorAll('.popover')).toHaveLength(1);
        expect(events).toEqual([]);
    });

    it('falls back to setContent when the title appears while the popover is open', () => {
        const popover = setHtmlPopoverContent(trigger, {body: 'old'});
        popover?.show();
        vi.advanceTimersByTime(1000);
        setHtmlPopoverContent(trigger, {title: 'now with title', body: 'new'});
        expect(tip()?.querySelector('.popover-header')?.textContent).toBe('now with title');
        expect(tip()?.querySelector('.popover-body')?.textContent).toBe('new');
    });

    it('can drop the title again', () => {
        const popover = setHtmlPopoverContent(trigger, {title: 'a title', body: 'x'});
        setHtmlPopoverContent(trigger, {body: 'y'});
        popover?.show();
        expect(tip()?.querySelector('.popover-header')).toBeNull();
    });

    it('returns null when the element does not exist', () => {
        expect(setHtmlPopoverContent('#does-not-exist', {body: 'x'})).toBeNull();
    });

    it('survives being updated while the popover is fading out', () => {
        const popover = setHtmlPopoverContent(trigger, {body: 'before'});
        popover?.show();
        vi.advanceTimersByTime(1000);
        popover?.hide();
        setHtmlPopoverContent(trigger, {body: 'after'});
        expect(() => vi.advanceTimersByTime(1000)).not.toThrow();
    });
});

describe('flashTooltip', () => {
    let target: HTMLElement;

    beforeEach(() => {
        vi.useFakeTimers();
        target = document.createElement('div');
        document.body.append(target);
    });

    afterEach(() => {
        vi.useRealTimers();
        Tooltip.getInstance(target)?.dispose();
        target.remove();
    });

    function tipText(): string | null | undefined {
        return document.querySelector('.tooltip')?.querySelector('.tooltip-inner')?.textContent;
    }

    it('shows the message and hides it after the given time', () => {
        flashTooltip(target, 'copied', 1500);
        expect(tipText()).toBe('copied');
        vi.advanceTimersByTime(1499);
        expect(tipText()).toBe('copied');
        vi.advanceTimersByTime(100);
        expect(document.querySelector('.tooltip')).toBeNull();
    });

    it('replaces a message that is still showing', () => {
        flashTooltip(target, 'first');
        flashTooltip(target, 'second');
        expect(tipText()).toBe('second');
        expect(document.querySelectorAll('.tooltip')).toHaveLength(1);
    });

    it('restarts the countdown for a later message', () => {
        flashTooltip(target, 'first', 1500);
        vi.advanceTimersByTime(1000);
        flashTooltip(target, 'second', 1500);
        vi.advanceTimersByTime(1000);
        expect(tipText()).toBe('second');
    });

    it('survives a new message while the previous one is fading out', () => {
        flashTooltip(target, 'first', 1500);
        vi.advanceTimersByTime(1501);
        flashTooltip(target, 'second', 1500);
        expect(() => vi.advanceTimersByTime(2000)).not.toThrow();
    });

    it('does nothing when the element does not exist', () => {
        expect(() => flashTooltip('#does-not-exist', 'x')).not.toThrow();
    });
});

describe('dropdown helpers', () => {
    let root: HTMLElement;

    beforeEach(() => {
        root = document.createElement('div');
        root.innerHTML = `
            <div class="btn-group first">
                <button class="toggle" data-bs-toggle="dropdown">Add new...</button>
                <div class="dropdown-menu"><button class="dropdown-item item">Stack Usage</button></div>
            </div>
            <div class="btn-group second">
                <div class="dropdown-menu"><button class="dropdown-item item">Tool</button></div>
                <button class="toggle" data-bs-toggle="dropdown">Add tool...</button>
            </div>
            <button class="not-in-a-menu">Output</button>`;
        document.body.append(root);
    });

    afterEach(() => {
        for (const toggle of root.querySelectorAll<HTMLElement>('.toggle')) Dropdown.getInstance(toggle)?.dispose();
        root.remove();
    });

    function find(selector: string): HTMLElement {
        const element = root.querySelector<HTMLElement>(selector);
        if (!element) throw new Error(`No ${selector}`);
        return element;
    }

    function open(group: string): HTMLElement {
        const toggle = find(`.${group} .toggle`);
        Dropdown.getOrCreateInstance(toggle).show();
        expect(find(`.${group} .dropdown-menu`).classList.contains('show')).toBe(true);
        return toggle;
    }

    it('finds the toggle for a menu that follows it', () => {
        expect(getDropdownToggleForMenu(find('.first .dropdown-menu'))).toBe(find('.first .toggle'));
    });

    it('finds the toggle for a menu that precedes it', () => {
        expect(getDropdownToggleForMenu(find('.second .dropdown-menu'))).toBe(find('.second .toggle'));
    });

    it('hides a dropdown given its toggle', () => {
        const toggle = open('first');
        hideDropdown(toggle);
        expect(find('.first .dropdown-menu').classList.contains('show')).toBe(false);
    });

    it('hides a dropdown given its menu', () => {
        open('first');
        hideDropdown(find('.first .dropdown-menu'));
        expect(find('.first .dropdown-menu').classList.contains('show')).toBe(false);
    });

    it('hides only the dropdown whose menu holds the element', () => {
        open('second');
        hideDropdownContaining(find('.first .item'));
        expect(find('.second .dropdown-menu').classList.contains('show')).toBe(true);
        hideDropdownContaining(find('.second .item'));
        expect(find('.second .dropdown-menu').classList.contains('show')).toBe(false);
    });

    it('ignores an element that is not in a menu', () => {
        open('first');
        hideDropdownContaining(find('.not-in-a-menu'));
        expect(find('.first .dropdown-menu').classList.contains('show')).toBe(true);
    });

    it('ignores a menu that was never opened', () => {
        expect(() => hideDropdownContaining(find('.first .item'))).not.toThrow();
    });
});

describe('closing a modal', () => {
    let modal: HTMLElement;

    beforeEach(() => {
        document.body.innerHTML = `
            <div class="modal" tabindex="-1">
                <div class="modal-dialog">
                    <div class="modal-content"><button class="btn-close" data-bs-dismiss="modal"></button></div>
                </div>
            </div>`;
        modal = document.querySelector('.modal')!;
    });

    afterEach(() => {
        Modal.getInstance(modal)?.dispose();
        document.body.innerHTML = '';
        vi.restoreAllMocks();
    });

    // Browsers refuse aria-hidden on an element that holds the focus, and warn about it.
    it('gives up the focus inside the modal before Bootstrap hides it from screen readers', async () => {
        const instance = new Modal(modal);
        instance.show();
        const button = modal.querySelector('button')!;
        button.focus();
        expect(document.activeElement).toBe(button);

        let focusInsideWhenHidden: boolean | undefined;
        const setAttribute = modal.setAttribute.bind(modal);
        vi.spyOn(modal, 'setAttribute').mockImplementation((name, value) => {
            if (name === 'aria-hidden') focusInsideWhenHidden = modal.contains(document.activeElement);
            setAttribute(name, value);
        });
        instance.hide();

        await vi.waitFor(() => expect(focusInsideWhenHidden).toBeDefined());
        expect(focusInsideWhenHidden).toBe(false);
    });

    it('does not hide a popup button from screen readers', () => {
        const folder = path.resolve(import.meta.dirname, '../../views/popups');
        const hidden = fs
            .readdirSync(folder)
            .filter(file => /^\s*button\b.*aria-hidden/m.test(fs.readFileSync(path.join(folder, file), 'utf8')));
        expect(hidden).toEqual([]);
    });
});
