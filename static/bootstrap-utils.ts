// Copyright (c) 2025, Compiler Explorer Authors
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

/**
 * Bootstrap Utilities
 *
 * This module provides utilities that bridge Bootstrap 5's vanilla JavaScript API
 * with jQuery-based code in the Compiler Explorer codebase. It centralizes Bootstrap
 * API interactions to provide consistent behavior across the application.
 *
 * Key benefits:
 * - Handles conversion between jQuery objects and DOM elements
 * - Provides simplified event handling compatible with jQuery patterns
 * - Maintains consistent API for Bootstrap components
 * - Simplifies Bootstrap component initialization and management
 */

import $ from 'jquery';

import 'bootstrap';

import {Dropdown, Modal, Popover, Toast, Tooltip} from 'bootstrap';

// Golden Layout clips each pane's content to the pane, so dropdown menus inside a pane are positioned
// with `position: fixed` to let them extend past the pane's edges.
Dropdown.Default.popperConfig = {strategy: 'fixed'};

// Bootstrap sets aria-hidden on a modal once it has closed, while the button that closed it may still have the
// focus, which browsers refuse ("Blocked aria-hidden on an element because its descendant retained focus").
// Bootstrap itself gives the focus back to the button that opened the modal.
document.addEventListener('hide.bs.modal', event => {
    const focused = document.activeElement;
    if (event.defaultPrevented || !(focused instanceof HTMLElement)) return;
    if ((event.target as HTMLElement).contains(focused)) focused.blur();
});

// Private event listener tracking map
const eventListenerMap = new WeakMap<HTMLElement, Map<string, EventListener>>();

/**
 * Helper method to get an HTMLElement from various input types
 *
 * This is a core utility function that bridges jQuery objects with native DOM elements,
 * allowing our codebase to work with both paradigms while the Bootstrap 5 API requires
 * native DOM elements.
 *
 * @param elementOrSelector Element, jQuery object, or selector
 * @returns HTMLElement or null
 */
function getElement(elementOrSelector: string | HTMLElement | JQuery): HTMLElement | null {
    if (!elementOrSelector) return null;

    if (typeof elementOrSelector === 'string') {
        return document.querySelector(elementOrSelector as string);
    }

    if (elementOrSelector instanceof HTMLElement) {
        return elementOrSelector;
    }

    if (elementOrSelector instanceof $) {
        return (elementOrSelector as JQuery)[0] as HTMLElement;
    }

    return null;
}

/**
 * Private helper that sets an event handler on a single DOM element
 * Handles the removal of existing handlers and tracking of the new one
 *
 * @param domElement The DOM element to attach the event to
 * @param eventName The event name (e.g., 'hidden.bs.modal', 'shown.bs.modal', 'click', etc.)
 * @param handler The event handler function
 */
function setDomElementEventHandler(domElement: HTMLElement, eventName: string, handler: (event: Event) => void): void {
    // Initialize nested map structure if needed
    if (!eventListenerMap.has(domElement)) {
        eventListenerMap.set(domElement, new Map());
    }

    const elementEvents = eventListenerMap.get(domElement)!;

    // Remove existing handler if present
    if (elementEvents.has(eventName)) {
        const oldHandler = elementEvents.get(eventName)!;
        domElement.removeEventListener(eventName, oldHandler);
    }

    // Store and add new handler
    elementEvents.set(eventName, handler);
    domElement.addEventListener(eventName, handler);
}

/**
 * Registers an event handler on element(s), removing any previous handler for the same event
 * Similar to jQuery's off().on() pattern
 * Works with both single elements and jQuery collections with multiple elements
 *
 * @param element The element(s) or jQuery object to attach the event to
 * @param eventName The event name (e.g., 'hidden.bs.modal', 'shown.bs.modal', 'click', etc.)
 * @param handler The event handler function
 */
export function setElementEventHandler(
    element: JQuery<HTMLElement> | HTMLElement,
    eventName: string,
    handler: (event: Event) => void,
): void {
    // If jQuery object with potentially multiple elements
    if (!(element instanceof HTMLElement)) {
        // Loop through all elements in the jQuery collection
        element.each((_index, domElement) => {
            setDomElementEventHandler(domElement, eventName, handler);
        });
        return;
    }

    // Otherwise it's a single DOM element
    setDomElementEventHandler(element, eventName, handler);
}

/**
 * Get an existing modal instance for an element
 * @param elementOrSelector Element or selector for the modal
 * @returns Existing modal instance or null if not found
 */
export function getModalInstance(elementOrSelector: string | HTMLElement | JQuery): Modal | null {
    const element = getElement(elementOrSelector);
    if (!element) return null;

    return Modal.getInstance(element);
}

/**
 * Show a modal
 * @param elementOrSelector Element or selector for the modal
 * @param relatedTarget Optional related target element
 *
 * Note: When possible, prefer direct Bootstrap 5 API:
 * ```
 * const modal = Modal.getInstance(element) || new Modal(element);
 * modal.show(relatedTarget);
 * ```
 */
export function showModal(elementOrSelector: string | HTMLElement | JQuery, relatedTarget?: HTMLElement): void {
    const element = getElement(elementOrSelector);
    if (!element) return;

    const modal = Modal.getInstance(element) || new Modal(element);
    modal.show(relatedTarget);
}

/**
 * Hide a modal
 * @param elementOrSelector Element or selector for the modal
 */
export function hideModal(elementOrSelector: string | HTMLElement | JQuery): void {
    const element = getElement(elementOrSelector);
    if (!element) return;

    const modal = Modal.getInstance(element);
    if (modal) modal.hide();
}

/**
 * Show a toast
 * @param elementOrSelector Element or selector for the toast
 * @param options Optional Toast options if a new instance needs to be created
 */
export function showToast(elementOrSelector: string | HTMLElement | JQuery, options?: Partial<Toast.Options>): void {
    const element = getElement(elementOrSelector);
    if (!element) return;

    const toast = Toast.getInstance(element) || new Toast(element, options);
    toast.show();
}

/**
 * Hide a toast
 * @param elementOrSelector Element or selector for the toast
 *
 * Note: When possible, prefer direct Bootstrap 5 API:
 * `const toast = Toast.getInstance(element); if (toast) toast.hide();`
 */
export function hideToast(elementOrSelector: string | HTMLElement | JQuery): void {
    const element = getElement(elementOrSelector);
    if (!element) return;

    const toast = Toast.getInstance(element);
    if (toast) toast.hide();
}

/**
 * Get an existing dropdown instance for an element
 * @param elementOrSelector Element or selector for the dropdown
 * @returns Existing dropdown instance or null if not found
 */
export function getDropdownInstance(elementOrSelector: string | HTMLElement | JQuery): Dropdown | null {
    const element = getElement(elementOrSelector);
    if (!element) return null;

    return Dropdown.getInstance(element);
}

/**
 * Get the dropdown instance for an element, creating it with the given options if needed
 *
 * Prefer this over `data-bs-*` attributes whenever a dropdown needs non-default options.
 * Bootstrap merges an element's data attributes on top of its defaults, so if a browser
 * enumerates `data-bs-foo` but hands back `undefined` when reading it via `element.dataset`,
 * the option ends up `undefined` and Bootstrap's config type check throws. An explicit
 * config object is merged last and always wins, which makes that failure impossible.
 *
 * @param elementOrSelector Element or selector for the dropdown
 * @param config Dropdown options to use if the instance does not exist yet
 * @returns The dropdown instance, or null if the element could not be found
 */
export function getOrCreateDropdownInstance(
    elementOrSelector: string | HTMLElement | JQuery,
    config?: Partial<Dropdown.Options>,
): Dropdown | null {
    const element = getElement(elementOrSelector);
    if (!element) return null;

    return Dropdown.getOrCreateInstance(element, config);
}

/**
 * Show a dropdown
 * @param elementOrSelector Element or selector for the dropdown
 */
export function showDropdown(elementOrSelector: string | HTMLElement | JQuery): void {
    const element = getElement(elementOrSelector);
    if (!element) return;

    const dropdown = Dropdown.getInstance(element) || new Dropdown(element);
    dropdown.show();
}

function firstSiblingMatching(element: Element, selector: string, forwards: boolean): Element | null {
    let sibling = forwards ? element.nextElementSibling : element.previousElementSibling;
    while (sibling) {
        if (sibling.matches(selector)) return sibling;
        sibling = forwards ? sibling.nextElementSibling : sibling.previousElementSibling;
    }
    return null;
}

// The same lookup Bootstrap's Dropdown constructor does to find the menu a toggle controls.
function menuForToggle(toggle: Element): Element | null {
    return (
        firstSiblingMatching(toggle, '.dropdown-menu', true) ??
        firstSiblingMatching(toggle, '.dropdown-menu', false) ??
        toggle.parentElement?.querySelector('.dropdown-menu') ??
        null
    );
}

/**
 * Find the toggle that controls a dropdown menu
 *
 * Bootstrap 5 keeps the Dropdown instance on the toggle, not on the `.dropdown-menu`, so anything
 * holding the menu has to go through its toggle to open or close it.
 *
 * @param menu The `.dropdown-menu` element
 * @returns The toggle, or null if no toggle controls this menu
 */
export function getDropdownToggleForMenu(menu: HTMLElement): HTMLElement | null {
    const parent = menu.parentElement;
    if (!parent) return null;
    for (const toggle of parent.querySelectorAll<HTMLElement>('[data-bs-toggle="dropdown"]')) {
        if (menuForToggle(toggle) === menu) return toggle;
    }
    return null;
}

/**
 * Hide a dropdown
 * @param elementOrSelector The dropdown's toggle, or its `.dropdown-menu`
 */
export function hideDropdown(elementOrSelector: string | HTMLElement | JQuery): void {
    const element = getElement(elementOrSelector);
    if (!element) return;

    const toggle = element.matches('.dropdown-menu') ? getDropdownToggleForMenu(element) : element;
    if (!toggle) return;
    Dropdown.getInstance(toggle)?.hide();
}

/**
 * Hide the dropdown whose menu contains an element, if there is one
 *
 * Use this when an item in a menu does its work without a click, for example when it is dragged.
 * Bootstrap only closes a menu on a click, and a drag that ends away from where it started
 * produces no click.
 *
 * @param elementOrSelector An element that may be inside a dropdown menu
 */
export function hideDropdownContaining(elementOrSelector: string | HTMLElement | JQuery): void {
    const menu = getElement(elementOrSelector)?.closest<HTMLElement>('.dropdown-menu');
    if (menu) hideDropdown(menu);
}

/**
 * Initialize a popover
 * @param elementOrSelector Element or selector for the popover
 * @param options Popover options
 * @returns Popover instance
 * @throws Error if the element cannot be found
 */
export function initPopover(
    elementOrSelector: string | HTMLElement | JQuery,
    options?: Partial<Popover.Options>,
): Popover {
    const element = getElement(elementOrSelector);
    if (!element) throw new Error(`Failed to find element for popover: ${elementOrSelector}`);

    return new Popover(element, options);
}

/**
 * Initialize a popover if the element exists, returning null otherwise
 * @param elementOrSelector Element or selector for the popover
 * @param options Popover options
 * @returns Popover instance or null if the element cannot be found
 */
export function initPopoverIfExists(
    elementOrSelector: string | HTMLElement | JQuery,
    options?: Partial<Popover.Options>,
): Popover | null {
    const element = getElement(elementOrSelector);
    if (!element) return null;

    return new Popover(element, options);
}

const HTML_POPOVER_TEMPLATE =
    '<div class="popover" role="tooltip"><div class="arrow"></div>' +
    '<h3 class="popover-header"></h3><div class="popover-body"></div></div>';

export type HtmlPopoverContent = {
    title?: string | Element;
    body: string | Element;
    className?: string;
};

const htmlPopoverContents = new WeakMap<HTMLElement, HtmlPopoverContent>();

function htmlPopoverOptions(getContent: () => HtmlPopoverContent | undefined): Partial<Popover.Options> {
    return {
        html: true,
        title: () => getContent()?.title ?? '',
        content: () => getContent()?.body ?? '',
        template: HTML_POPOVER_TEMPLATE,
    };
}

/**
 * Have Bootstrap render (and sanitize) some popover content, by showing a throwaway popover with it, so we don't need
 * our own copy of Bootstrap's HTML sanitizer. Bootstrap doesn't export one, nor any way to update a visible popover.
 *
 * @param use Called with the rendered header and body, either of which is null if Bootstrap left it out because it is
 * empty. They are only valid during the call.
 */
function withRenderedPopover<T>(
    content: HtmlPopoverContent,
    originalTitle: string,
    use: (header: Element | null, body: Element | null) => T,
): T {
    const scratch = document.createElement('span');
    if (originalTitle) scratch.setAttribute('data-bs-original-title', originalTitle);
    document.body.append(scratch);
    const popover = new Popover(scratch, {...htmlPopoverOptions(() => content), animation: false, trigger: 'manual'});
    try {
        popover.show();
        const tipId = scratch.getAttribute('aria-describedby');
        const tip = tipId ? document.getElementById(tipId) : null;
        return use(tip?.querySelector('.popover-header') ?? null, tip?.querySelector('.popover-body') ?? null);
    } finally {
        popover.dispose();
        scratch.remove();
    }
}

/**
 * Bootstrap's setContent() on a visible popover removes the popover element and calls show() again, so the popover
 * visibly fades out and back in. Instead, move the newly rendered title and body into the element that is on screen.
 *
 * @returns false if the popover isn't currently shown, or its structure would change (title or body appearing or
 * disappearing); the caller should then fall back to setContent()
 */
function updateShownPopover(element: HTMLElement, content: HtmlPopoverContent, previous?: HtmlPopoverContent): boolean {
    const tipId = element.getAttribute('aria-describedby');
    const tip = tipId ? document.getElementById(tipId) : null;
    if (!tip?.classList.contains('popover') || !tip.classList.contains('show')) return false;

    const header = tip.querySelector('.popover-header');
    const body = tip.querySelector('.popover-body');
    // Bootstrap falls back to the element's original title attribute (plain text) when no title is given
    const originalTitle = element.getAttribute('data-bs-original-title') || '';
    const updated = withRenderedPopover(content, originalTitle, (newHeader, newBody) => {
        if (!body || !newBody || !!header !== !!newHeader) return false;
        header?.replaceChildren(...(newHeader?.childNodes ?? []));
        body.replaceChildren(...newBody.childNodes);
        return true;
    });
    if (!updated) return false;

    for (const cls of (previous?.className ?? '').split(' ').filter(Boolean)) tip.classList.remove(cls);
    for (const cls of (content.className ?? '').split(' ').filter(Boolean)) tip.classList.add(cls);
    return true;
}

/**
 * Set the content of an HTML popover, creating it on first use and updating it in place afterwards (including while
 * it is visible, without flicker).
 *
 * Replacing a popover with dispose() + new Popover() is unsafe: if it is still fading out, Bootstrap's queued
 * transition callback runs against the disposed instance and throws (https://github.com/twbs/bootstrap/issues/37474).
 *
 * @param elementOrSelector Element or selector for the popover
 * @param content Title, body and extra CSS class for the popover
 * @returns Popover instance or null if the element cannot be found
 */
export function setHtmlPopoverContent(
    elementOrSelector: string | HTMLElement | JQuery,
    content: HtmlPopoverContent,
): Popover | null {
    const element = getElement(elementOrSelector);
    if (!element) return null;

    const previous = htmlPopoverContents.get(element);
    htmlPopoverContents.set(element, content);
    const existing = Popover.getInstance(element);
    if (existing) {
        if (updateShownPopover(element, content, previous)) {
            existing.update();
        } else {
            existing.setContent();
        }
        return existing;
    }

    // Not customClass: Bootstrap resolves that once, and reuses it for every tip it builds afterwards.
    element.addEventListener('inserted.bs.popover', () => {
        const classes = htmlPopoverContents.get(element)?.className?.split(' ').filter(Boolean) ?? [];
        const tipId = element.getAttribute('aria-describedby');
        if (tipId) document.getElementById(tipId)?.classList.add(...classes);
    });
    return new Popover(
        element,
        htmlPopoverOptions(() => htmlPopoverContents.get(element)),
    );
}

const flashTooltipHideTimers = new WeakMap<HTMLElement, ReturnType<typeof setTimeout>>();

/**
 * Briefly show a message in a tooltip below an element, replacing any message already showing there.
 *
 * The tooltip is not animated: Bootstrap runs an animated tooltip's hide callback after the fade, and if the tooltip has
 * been disposed by then (to show the next message) the callback throws (https://github.com/twbs/bootstrap/issues/37474).
 * Reusing the tooltip instead does not work either, since showing a manual tooltip that is already visible hides it.
 *
 * @param elementOrSelector Element or selector to attach the tooltip to
 * @param message Text to show
 * @param durationMs How long the tooltip stays up
 */
export function flashTooltip(
    elementOrSelector: string | HTMLElement | JQuery,
    message: string,
    durationMs = 1500,
): void {
    const element = getElement(elementOrSelector);
    if (!element) return;

    clearTimeout(flashTooltipHideTimers.get(element));
    Tooltip.getInstance(element)?.dispose();
    const tooltip = new Tooltip(element, {
        placement: 'bottom',
        trigger: 'manual',
        title: message,
        animation: false,
    });
    tooltip.show();
    flashTooltipHideTimers.set(
        element,
        setTimeout(() => tooltip.hide(), durationMs),
    );
}

/**
 * Get an existing popover instance for an element
 * @param elementOrSelector Element or selector for the popover
 * @returns Existing popover instance or null if not found
 */
export function getPopoverInstance(elementOrSelector: string | HTMLElement | JQuery): Popover | null {
    const element = getElement(elementOrSelector);
    if (!element) return null;

    return Popover.getInstance(element);
}

/**
 * Hide an existing popover if it exists
 * @param elementOrSelector Element or selector for the popover
 */
export function hidePopover(elementOrSelector: string | HTMLElement | JQuery): void {
    const popover = getPopoverInstance(elementOrSelector);
    if (popover) popover.hide();
}
