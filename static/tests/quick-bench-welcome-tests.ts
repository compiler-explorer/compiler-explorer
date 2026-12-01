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

import {describe, expect, it} from 'vitest';

import {isQuickBenchPage} from '../../static/quick-bench-welcome.js';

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
