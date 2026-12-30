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

import {beforeEach, describe, expect, it} from 'vitest';

import {FetchStatusError} from '../services/fetch-json.js';
import {showStartupFailure} from '../startup-failure.js';

describe('showStartupFailure', () => {
    beforeEach(() => {
        document.body.innerHTML = '<div id="root"><noscript>Without Javascript...</noscript></div>';
    });

    function shown() {
        const alerts = document.querySelectorAll('#root > .alert');
        expect(alerts).toHaveLength(1);
        expect(document.querySelector('#root noscript')).toBeNull();
        return alerts[0].textContent;
    }

    it('asks a rate-limited user to wait before reloading', () => {
        showStartupFailure(new FetchStatusError('Failed to fetch /api/languages (status 429)', 429));
        expect(shown()).toContain('wait a few minutes');
    });

    it('asks to reload after any other failure', () => {
        showStartupFailure(new FetchStatusError('Failed to fetch /api/languages (status 503)', 503));
        expect(shown()).toContain('check your connection');
        showStartupFailure(new TypeError('Failed to fetch'));
        expect(shown()).toContain('check your connection');
    });
});
