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

import {afterEach, beforeEach, describe, expect, it, type Mock, vi} from 'vitest';

import {FetchStatusError, fetchJson} from '../services/fetch-json.js';

function respond(status: number, body: string) {
    return new Response(body, {status, headers: {'content-type': 'application/json'}});
}

describe('fetchJson', () => {
    let fetchMock: Mock<typeof fetch>;

    beforeEach(() => {
        fetchMock = vi.fn<typeof fetch>();
        vi.stubGlobal('fetch', fetchMock);
    });

    afterEach(() => {
        vi.unstubAllGlobals();
    });

    it('returns the parsed body without retrying', async () => {
        fetchMock.mockResolvedValueOnce(respond(200, '[1,2]'));
        await expect(fetchJson('/api/x')).resolves.toEqual([1, 2]);
        expect(fetchMock).toHaveBeenCalledTimes(1);
    });

    it('retries a bad response once, bypassing the browser cache', async () => {
        fetchMock.mockResolvedValueOnce(respond(200, '')).mockResolvedValueOnce(respond(200, '[3]'));
        await expect(fetchJson('/api/x')).resolves.toEqual([3]);
        expect(fetchMock).toHaveBeenCalledTimes(2);
        expect(fetchMock.mock.calls[1][1]?.cache).toBe('reload');
    });

    it('carries the status of a failed response', async () => {
        fetchMock.mockImplementation(async () => respond(503, '<html>'));
        const result = fetchJson('/api/x');
        await expect(result).rejects.toBeInstanceOf(FetchStatusError);
        await expect(result).rejects.toMatchObject({status: 503, message: expect.stringContaining('status 503')});
        expect(fetchMock).toHaveBeenCalledTimes(2);
    });

    it("doesn't retry a rate-limited request", async () => {
        fetchMock.mockImplementation(async () => respond(429, 'Your request has hit our rate limit.'));
        const result = fetchJson('/api/x');
        await expect(result).rejects.toBeInstanceOf(FetchStatusError);
        await expect(result).rejects.toMatchObject({status: 429});
        expect(fetchMock).toHaveBeenCalledTimes(1);
    });
});
