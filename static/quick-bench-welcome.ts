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
    '<p>To start a new benchmark later, open <strong>Templates</strong> at the top of the page and pick ' +
    '<strong>Google Benchmark</strong>.</p>' +
    '<div class="form-check mt-3"><input class="form-check-input quick-bench-welcome-hide" type="checkbox" ' +
    'id="quick-bench-welcome-hide"><label class="form-check-label" for="quick-bench-welcome-hide">' +
    "Don't show this again</label></div>";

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
    modal[0].addEventListener(
        'hidden.bs.modal',
        () => {
            if (modal.find('.quick-bench-welcome-hide').is(':checked')) localStorage.set(DISMISSED_KEY, 'true');
            then();
        },
        {once: true},
    );
}
