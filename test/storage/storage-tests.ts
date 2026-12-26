// Copyright (c) 2018, Compiler Explorer Authors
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

import {once} from 'node:events';
import type {Server} from 'node:http';
import type {AddressInfo} from 'node:net';

import express from 'express';
import request from 'supertest';
import {afterAll, beforeAll, describe, expect, it} from 'vitest';

import * as properties from '../../lib/properties.js';
import {
    configFor,
    encodeBuffer,
    getSafeHash,
    isCleanText,
    StorageBase,
    StorageNull,
    StorageRemote,
} from '../../lib/storage/index.js';

describe('Hash tests', () => {
    // afterEach(() => restore());
    it('should never generate invalid characters', () => {
        for (let i = 0; i < 256; ++i) {
            const buf = Buffer.of(i);
            const as64 = encodeBuffer(buf);
            expect(as64).not.toContain('/');
            expect(as64).not.toContain('+');
        }
    });
    const badResult = 'R0Buttabcdefghio1327698asdhjkJJklQp'.toLowerCase(); // Butt hash, see https://github.com/compiler-explorer/compiler-explorer/issues/1297
    it('should detect profanities in hashes', () => {
        expect(isCleanText('I am the very model of a major general')).toBe(true);
        expect(isCleanText(badResult)).toBe(false);
    });
    // it('should avoid profanities and illegible characters in hashes', () => {
    //     const testCase = {some: 'test'};
    //     const goodResult = 'uy3AkJTC9PRg8LfxqcxuUgKrCb-OatsRW7FAAVi3-4M'; // L in 13th place: OK
    //     const callback = stub()
    //         .onFirstCall()
    //         .returns(badResult)
    //         .onSecondCall()
    //         .returns(badResult) // force nonce to update a couple of times
    //         .returns(goodResult);
    //     replace(StorageBase, 'encodeBuffer', callback);
    //     const {config, configHash} = getSafeHash(testCase);
    //     configHash.should.not.equal(badResult);
    //     configHash.should.equal(goodResult);
    //     const asObj = JSON.parse(config);
    //     should.exist(asObj.nonce);
    //     asObj.nonce.should.equal(2);
    // });

    it('should not modify ok hashes', () => {
        const testCase = {some: 'test'};
        const {config} = getSafeHash(testCase);
        const asObj = JSON.parse(config);
        expect(asObj).not.toHaveProperty('nonce');
    });

    it('should reject non-object inputs', () => {
        // Spread of a string would silently produce {0:'h',1:'i',...} and hash that.
        // Spread of null/undefined would yield {} and hash an empty object. Reject loudly.
        expect(() => getSafeHash('hello' as any)).toThrow(/expected a non-null object/);
        expect(() => getSafeHash(null as any)).toThrow(/expected a non-null object/);
        expect(() => getSafeHash(undefined as any)).toThrow(/expected a non-null object/);
        expect(() => getSafeHash(42 as any)).toThrow(/expected a non-null object/);
        expect(() => getSafeHash([1, 2, 3] as any)).toThrow(/expected a non-null object/);
    });

    it('should not mutate the input object', () => {
        const testCase: any = {some: 'test'};
        const before = JSON.stringify(testCase);
        getSafeHash(testCase);
        expect(JSON.stringify(testCase)).toBe(before);
        expect(testCase).not.toHaveProperty('nonce');
    });
});

describe('configFor', () => {
    it('unwraps a config-wrapped state object', () => {
        const state = {content: [{type: 'column', content: []}]};
        expect(configFor({body: {config: state}} as any)).toBe(state);
    });

    it('accepts a bare ClientState', () => {
        const body = {sessions: [{id: 1}]};
        expect(configFor({body} as any)).toBe(body);
    });

    it('accepts a bare GoldenLayout', () => {
        const body = {content: [{type: 'column', content: []}]};
        expect(configFor({body} as any)).toBe(body);
    });

    it('returns null when no recognizable state is present', () => {
        expect(configFor({body: {}} as any)).toBeNull();
        expect(configFor({body: {something: 'else'}} as any)).toBeNull();
    });
});

function shortenerApp(storage: StorageBase) {
    const app = express();
    app.use(express.json());
    app.post('/api/shortener', (req, res) => storage.handler(req, res));
    return app;
}

describe('StorageBase.handler', () => {
    const app = shortenerApp(new StorageNull('/', properties.fakeProps({})));

    it('stores a config-wrapped state object', async () => {
        await request(app)
            .post('/api/shortener')
            .send({config: {sessions: []}})
            .expect(200)
            .expect(res => expect(res.body.url).toMatch(/\/z\/null$/));
    });

    it('rejects a JSON-encoded string config with 400', async () => {
        await request(app)
            .post('/api/shortener')
            .send({config: JSON.stringify({sessions: []})})
            .expect(400, /config must be a JSON object, not a string; post the state object itself/);
    });

    it('rejects an array config with 400', async () => {
        await request(app)
            .post('/api/shortener')
            .send({config: [{sessions: []}]})
            .expect(400, 'config must be a JSON object, not an array');
    });

    it('rejects a body without state with 400', async () => {
        await request(app).post('/api/shortener').send({something: 'else'}).expect(400, 'Missing config parameter');
    });

    it('rejects a body not sent as JSON with 400', async () => {
        await request(app)
            .post('/api/shortener')
            .type('text/plain')
            .send(JSON.stringify({config: {sessions: []}}))
            .expect(400, 'Missing config parameter');
    });
});

describe('StorageRemote.handler', () => {
    let remote: Server;
    let app: express.Express;

    beforeAll(async () => {
        remote = shortenerApp(new StorageNull('/', properties.fakeProps({}))).listen(0, '127.0.0.1');
        await once(remote, 'listening');
        const {port} = remote.address() as AddressInfo;
        const compilerProps = {ceProps: properties.fakeProps({remoteStorageServer: `http://127.0.0.1:${port}`})};
        app = shortenerApp(new StorageRemote('/', compilerProps as any));
    });

    afterAll(() => new Promise<void>(resolve => remote.close(() => resolve())));

    it('returns a short link on this host for the remote one', async () => {
        await request(app)
            .post('/api/shortener')
            .send({config: {sessions: []}})
            .expect(200)
            .expect(res => expect(res.body.url).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/z\/null$/));
    });

    it("passes on the remote's 400 for a string config", async () => {
        await request(app)
            .post('/api/shortener')
            .send({config: JSON.stringify({sessions: []})})
            .expect(400, /config must be a JSON object, not a string/);
    });

    it("passes on the remote's 400 for a body without state", async () => {
        await request(app).post('/api/shortener').send({something: 'else'}).expect(400, 'Missing config parameter');
    });

    it("passes on the remote's 400 for a body not sent as JSON", async () => {
        await request(app)
            .post('/api/shortener')
            .type('text/plain')
            .send(JSON.stringify({config: {sessions: []}}))
            .expect(400, 'Missing config parameter');
    });
});
