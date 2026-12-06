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

import {afterEach, describe, expect, it, vi} from 'vitest';

import * as fetchJson from '../../services/fetch-json.js';
import {LibsService} from '../../services/libs.service.js';

afterEach(() => vi.restoreAllMocks());

describe('LibsService', () => {
    it('does not fetch libraries without a language', async () => {
        const fetch = vi.spyOn(fetchJson, 'fetchJson').mockResolvedValue([]);
        await expect(new LibsService().getLibsForLang('')).resolves.toEqual({});
        expect(fetch).not.toHaveBeenCalled();
    });

    it.each([null, {}, {error: 'Unknown language'}])('handles a non-array response: %j', async response => {
        vi.spyOn(fetchJson, 'fetchJson').mockResolvedValue(response);
        await expect(new LibsService().getLibsForLang('unknown')).resolves.toEqual({});
    });

    it('converts libraries and versions to records and caches the result', async () => {
        const version = {id: '1', version: '1.0'};
        const fetch = vi.spyOn(fetchJson, 'fetchJson').mockResolvedValue([{id: 'fmt', versions: [version]}]);
        const service = new LibsService();
        const expected = {fmt: {id: 'fmt', versions: {'1': version}}};
        await expect(service.getLibsForLang('c++')).resolves.toEqual(expected);
        await expect(service.getLibsForLang('c++')).resolves.toEqual(expected);
        expect(fetch).toHaveBeenCalledTimes(1);
    });

    it('retries after a failed request', async () => {
        const fetch = vi
            .spyOn(fetchJson, 'fetchJson')
            .mockRejectedValueOnce(new Error('Network error'))
            .mockResolvedValueOnce([]);
        const service = new LibsService();
        await expect(service.getLibsForLang('c++')).rejects.toThrow('Network error');
        await expect(service.getLibsForLang('c++')).resolves.toEqual({});
        expect(fetch).toHaveBeenCalledTimes(2);
    });
});
