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

import {SiteTemplateConfiguration} from '../types/features/site-templates.interfaces.js';
import {localStorage} from './local.js';
import {Alert} from './widgets/alert.js';

// People arriving from quick-bench.com land on /qb/<id> (a saved link) or /qb/ (a #state link the redirector posts
// here). Either way they've been moved to a site they may never have heard of, so say why.

const DISMISSED_KEY = 'quickBenchWelcomeDismissed';

const TITLE = 'Quick Bench is now part of Compiler Explorer';

const BODY =
    '<p>Quick Bench was created and run by Fred Tingaud. When he closed it in 2026, he handed it over to Compiler ' +
    'Explorer, along with its saved benchmarks, so that links like yours keep working. Fred explains why he closed ' +
    'it in <a href="https://www.patreon.com/FredTingaud/posts/closing-quick-175993917" target="_blank" ' +
    'rel="noopener noreferrer">his note on Patreon</a>.</p>' +
    "<p>Your benchmark is in the Benchmark pane, which runs it on Compiler Explorer's own machines. For a saved " +
    'link, the pane first shows the results Quick Bench recorded, and its buttons switch between those and the new ' +
    'run. The machines differ, so compare which benchmark is faster rather than the times themselves.</p>' +
    '<p><strong>Start a new benchmark:</strong> in Compiler Explorer, choose <strong>Templates \u2192 Google ' +
    'Benchmark</strong>. <a class="btn btn-sm btn-primary ms-1 d-none quick-bench-welcome-try" target="_blank" ' +
    'rel="noopener">Try it now \u2192</a></p>' +
    '<div class="form-check mt-3"><input class="form-check-input quick-bench-welcome-hide" type="checkbox" ' +
    'id="quick-bench-welcome-hide"><label class="form-check-label" for="quick-bench-welcome-hide">' +
    "Don't show this again</label></div>";

// Its id in etc/config/site-templates.yaml.
const TEMPLATE_ID = 'Google-Benchmark';

/** Where the Templates menu would take you for that template, or undefined if the site doesn't have it. */
export function templateUrl(config: SiteTemplateConfiguration, httpRoot: string): string | undefined {
    const template = config.templates.find(t => t.id === TEMPLATE_ID);
    return template ? window.location.origin + httpRoot + '#' + template.reference : undefined;
}

// The button opens the template in a new tab, so the benchmark the person arrived with stays put. It's only shown
// once we know where it goes: a site without the template (or a failed fetch) just has the menu directions.
async function offerTemplate(modal: JQuery) {
    try {
        const response = await fetch(window.location.origin + window.httpRoot + 'api/siteTemplates');
        if (!response.ok) return;
        const url = templateUrl(await response.json(), window.httpRoot);
        if (url) modal.find('.quick-bench-welcome-try').attr('href', url).removeClass('d-none');
    } catch {
        // Nothing to offer; the directions in the text still stand.
    }
}

/** True for the pages the quick-bench.com redirector sends people to. */
export function isQuickBenchPage(pathname: string, httpRoot: string): boolean {
    if (!pathname.startsWith(httpRoot)) return false;
    return /^qb(\/|$)/.test(pathname.slice(httpRoot.length));
}

/**
 * Shows the welcome on a Quick Bench page, unless it was once closed with "Don't show this again" ticked, and calls
 * `then` once it's closed. Anything else that opens a modal at load, like the privacy policy, must wait for `then`:
 * they share one modal, so it would replace the welcome.
 */
export function showQuickBenchWelcome(then: () => void) {
    if (!isQuickBenchPage(window.location.pathname, window.httpRoot) || localStorage.get(DISMISSED_KEY, '')) {
        then();
        return;
    }
    const modal = new Alert().alert(TITLE, BODY);
    void offerTemplate(modal);
    modal[0].addEventListener(
        'hidden.bs.modal',
        () => {
            if (modal.find('.quick-bench-welcome-hide').is(':checked')) localStorage.set(DISMISSED_KEY, 'true');
            then();
        },
        {once: true},
    );
}
