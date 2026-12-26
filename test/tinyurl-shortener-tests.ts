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

import express from 'express';
import request from 'supertest';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {CompilerProps, fakeProps} from '../lib/properties.js';
import {TinyUrlShortener} from '../lib/shortener/tinyurl.js';
import {StorageNull} from '../lib/storage/index.js';

describe('TinyUrlShortener', () => {
    let app: express.Express;

    beforeEach(() => {
        vi.spyOn(globalThis, 'fetch').mockImplementation(async () => new Response('https://tinyurl.com/abc'));
        const shortener = new TinyUrlShortener(new StorageNull('/', new CompilerProps({}, fakeProps({}))));
        app = express();
        app.use(express.json());
        app.post('/api/shortener', shortener.handle.bind(shortener));
    });

    afterEach(() => vi.restoreAllMocks());

    it('shortens a link to the config', async () => {
        await request(app)
            .post('/api/shortener')
            .set('Host', 'ce.example')
            .send({config: 'some-state'})
            .expect(200, {url: 'https://tinyurl.com/abc'});
        expect(fetch).toHaveBeenCalledExactlyOnceWith(
            `https://tinyurl.com/api-create.php?url=${encodeURIComponent('http://ce.example#some-state')}`,
        );
    });

    it('rejects a body without config with 400', async () => {
        await request(app).post('/api/shortener').send({}).expect(400, 'Missing config parameter');
        expect(fetch).not.toHaveBeenCalled();
    });

    it('rejects a body not sent as JSON with 400', async () => {
        await request(app)
            .post('/api/shortener')
            .type('text/plain')
            .send(JSON.stringify({config: 'some-state'}))
            .expect(400, 'Missing config parameter');
        expect(fetch).not.toHaveBeenCalled();
    });
});
