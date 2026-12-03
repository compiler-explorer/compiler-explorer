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

import {localStorage} from './local.js';
import {Alert} from './widgets/alert.js';

// People arriving from quick-bench.com land on /qb/<id> (a saved link) or /qb/ (a #state link the redirector posts
// here). Either way they've been moved to a site they may never have heard of, so say why.

const DISMISSED_KEY = 'quickBenchWelcomeDismissed';

const TITLE = 'Quick Bench is now part of Compiler Explorer';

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
    // The body is views/templates/widgets/quick-bench-welcome-tpl.pug.
    const modal = new Alert().alert(TITLE, $('#quick-bench-welcome-tpl').html());
    modal[0].addEventListener(
        'hidden.bs.modal',
        () => {
            if (modal.find('.quick-bench-welcome-hide').is(':checked')) localStorage.set(DISMISSED_KEY, 'true');
            then();
        },
        {once: true},
    );
}
