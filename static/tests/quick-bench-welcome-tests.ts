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
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {localStorage} from '../../static/local.js';
import {isQuickBenchPage, showQuickBenchWelcome, templateUrl} from '../../static/quick-bench-welcome.js';
import {SiteTemplateConfiguration} from '../../types/features/site-templates.interfaces.js';

// Stands in for the shared #alert modal, which needs Bootstrap and the page's markup.
const {modal, alertSpy} = vi.hoisted(() => {
    const modal = document.createElement('div');
    const alertSpy = vi.fn((_title: string, body: string) => {
        modal.innerHTML = body;
        return modal;
    });
    return {modal, alertSpy};
});
vi.mock('../../static/widgets/alert.js', () => ({
    Alert: class {
        alert(title: string, body: string) {
            return $(alertSpy(title, body));
        }
    },
}));

describe('isQuickBenchPage', () => {
    it('matches a saved link', () => {
        expect(isQuickBenchPage('/qb/G2OKF6rgwYz7SeJ2lVpz_MW9N2s', '/')).toBe(true);
    });

    it('matches the page a #state link is posted to', () => {
        expect(isQuickBenchPage('/qb/', '/')).toBe(true);
        expect(isQuickBenchPage('/qb', '/')).toBe(true);
    });

    it('allows for an environment prefix', () => {
        expect(isQuickBenchPage('/staging/qb/G2OKF6rgwYz7SeJ2lVpz_MW9N2s', '/staging/')).toBe(true);
        expect(isQuickBenchPage('/staging/qb/', '/staging/')).toBe(true);
    });

    it("doesn't match other pages", () => {
        expect(isQuickBenchPage('/', '/')).toBe(false);
        expect(isQuickBenchPage('/z/abcdef', '/')).toBe(false);
        expect(isQuickBenchPage('/qbe/thing', '/')).toBe(false);
        expect(isQuickBenchPage('/staging/z/qb/', '/staging/')).toBe(false);
    });

    it("doesn't match another environment's page", () => {
        expect(isQuickBenchPage('/qb/G2OKF6rgwYz7SeJ2lVpz_MW9N2s', '/staging/')).toBe(false);
    });
});

describe('showQuickBenchWelcome', () => {
    const originalPath = window.location.pathname;

    const fetchSpy = vi.fn();

    beforeEach(() => {
        fetchSpy.mockReset();
        fetchSpy.mockResolvedValue(new Response('', {status: 404}));
        vi.stubGlobal('fetch', fetchSpy);
        localStorage.remove('quickBenchWelcomeDismissed');
        alertSpy.mockClear();
        window.httpRoot = '/';
    });

    afterEach(() => {
        window.history.replaceState(null, '', originalPath);
        vi.unstubAllGlobals();
    });

    it('offers the Google Benchmark template once it knows where it is', async () => {
        window.history.replaceState(null, '', '/qb/');
        fetchSpy.mockResolvedValue(
            Response.json({
                meta: {},
                templates: [{name: 'Google Benchmark', id: 'Google-Benchmark', reference: 'g:x'}],
            }),
        );
        showQuickBenchWelcome(() => {});
        const button = $(modal).find('.quick-bench-welcome-try');
        expect(button.hasClass('d-none')).toBe(true);
        await vi.waitFor(() => expect(button.hasClass('d-none')).toBe(false));
        expect(button.attr('href')).toEqual(window.location.origin + '/#g:x');
    });

    it("keeps the button hidden when the templates can't be fetched", async () => {
        window.history.replaceState(null, '', '/qb/');
        fetchSpy.mockRejectedValue(new Error('offline'));
        showQuickBenchWelcome(() => {});
        await vi.waitFor(() => expect(fetchSpy).toHaveBeenCalled());
        await Promise.resolve();
        expect($(modal).find('.quick-bench-welcome-try').hasClass('d-none')).toBe(true);
    });

    it("shows the welcome on a Quick Bench page, and carries on once it's closed with the box ticked", () => {
        window.history.replaceState(null, '', '/qb/G2OKF6rgwYz7SeJ2lVpz_MW9N2s');
        const then = vi.fn();
        showQuickBenchWelcome(then);
        expect(alertSpy).toHaveBeenCalledOnce();
        expect(then).not.toHaveBeenCalled();

        $(modal).find('.quick-bench-welcome-hide').prop('checked', true);
        modal.dispatchEvent(new Event('hidden.bs.modal'));
        expect(then).toHaveBeenCalledOnce();
        expect(localStorage.get('quickBenchWelcomeDismissed', '')).toBeTruthy();

        // The handler is gone, so a later alert closing doesn't run the queued popups again.
        modal.dispatchEvent(new Event('hidden.bs.modal'));
        expect(then).toHaveBeenCalledOnce();
    });

    it('shows the welcome again next time unless "Don\'t show this again" was ticked', () => {
        window.history.replaceState(null, '', '/qb/');
        const then = vi.fn();
        showQuickBenchWelcome(then);
        modal.dispatchEvent(new Event('hidden.bs.modal'));
        expect(then).toHaveBeenCalledOnce();
        expect(localStorage.get('quickBenchWelcomeDismissed', '')).toBeFalsy();
    });

    it("doesn't show the welcome again once it has been turned off", () => {
        window.history.replaceState(null, '', '/qb/');
        localStorage.set('quickBenchWelcomeDismissed', 'true');
        const then = vi.fn();
        showQuickBenchWelcome(then);
        expect(alertSpy).not.toHaveBeenCalled();
        expect(then).toHaveBeenCalledOnce();
    });

    it("doesn't show the welcome elsewhere", () => {
        window.history.replaceState(null, '', '/z/abcdef');
        const then = vi.fn();
        showQuickBenchWelcome(then);
        expect(alertSpy).not.toHaveBeenCalled();
        expect(then).toHaveBeenCalledOnce();
    });
});

describe('templateUrl', () => {
    const meta = {} as SiteTemplateConfiguration['meta'];

    it('is the link the Templates menu uses for the Google Benchmark template', () => {
        const config = {meta, templates: [{name: 'Google Benchmark', id: 'Google-Benchmark', reference: 'g:!(abc)'}]};
        expect(templateUrl(config, '/staging/')).toEqual(window.location.origin + '/staging/#g:!(abc)');
    });

    it("is undefined when the site doesn't have that template", () => {
        expect(templateUrl({meta, templates: [{name: 'Other', id: 'Other', reference: 'g:!()'}]}, '/')).toBeUndefined();
    });
});
