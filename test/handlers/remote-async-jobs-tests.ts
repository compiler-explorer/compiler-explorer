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

import type {Server} from 'node:http';
import type {AddressInfo} from 'node:net';
import {gzipSync} from 'node:zlib';

import {register} from '@prometheus-io/client';
import express from 'express';
import request from 'supertest';
import {afterAll, beforeAll, describe, expect, it} from 'vitest';

import {CompilationEnvironment} from '../../lib/compilation-env.js';
import {CompilationQueue} from '../../lib/compilation-queue.js';
import {CompileHandler, SetTestMode} from '../../lib/handlers/compile.js';
import {CompilerProps, fakeProps} from '../../lib/properties.js';

SetTestMode();

function makeApp(asyncRequests: boolean) {
    // Each handler registers its own metrics.
    register.clear();
    const compilationEnvironment = new CompilationEnvironment(
        new CompilerProps({'c++': {id: 'c++', name: 'C++'}} as any, fakeProps({asyncRequests})),
        fakeProps({}),
        new CompilationQueue(1, 10_000, 100_000),
        undefined as any,
    );
    const compileHandler = new CompileHandler(compilationEnvironment, fakeProps({}));
    const api = express.Router();
    api.post(
        '/compiler/:compiler/compile',
        express.text({type: () => true}),
        compileHandler.handle.bind(compileHandler),
    );
    api.get('/job/:jobId', compileHandler.handleJob.bind(compileHandler));
    const app = express();
    app.use(express.json());
    app.use('/api', api);
    return {app, compileHandler};
}

async function addRemoteCompiler(compileHandler: CompileHandler, target: string) {
    await compileHandler.setCompilers(
        [
            {
                id: 'remote',
                lang: 'c++',
                compilerType: 'not-registered',
                exe: '/dev/null',
                version: 'remote 1.0',
                remote: {target, path: '/remote-env/api/compiler/remote/compile', cmakePath: ''},
            } as any,
        ],
        null as any,
    );
}

describe('Compiles handed on to a remote', () => {
    let remote: Server;
    let target: string;
    let seenPrefer: (string | undefined)[];
    let seenText: {type: string | undefined; source: string; query: unknown}[];
    let polls: number;
    let pollStatuses: number[];
    let pollQuery: unknown;
    let jobLocation = '/remote-env/api/job/remote-id';

    beforeAll(async () => {
        // A remote that answers every compile asynchronously, and is done on the second poll.
        const remoteApp = express();
        remoteApp.use(express.json());
        remoteApp.use(express.text({type: () => true}));
        remoteApp.post('/remote-env/api/compiler/remote/compile', (req, res) => {
            seenPrefer.push(req.get('Prefer'));
            if (typeof req.body === 'string') {
                seenText.push({type: req.get('Content-Type'), source: req.body, query: req.query});
                res.type('text').send('compiled by the remote');
                return;
            }
            if (req.headers.prefer) {
                res.status(202).set('Location', jobLocation).set('Cache-Control', 'no-store').end();
            } else {
                res.json({code: 0, sync: true});
            }
        });
        remoteApp.get('/remote-env/api/job/:jobId', (req, res) => {
            if (req.params.jobId !== 'remote-id') {
                res.status(404).end();
                return;
            }
            polls++;
            pollQuery = req.query;
            const status = pollStatuses.shift() ?? 200;
            if (status === 202) res.status(202).set('Location', '/remote-env/api/job/remote-id').end();
            else if (status === 200) res.json({code: 0, async: true});
            else res.status(status).end();
        });
        remote = remoteApp.listen(0, '127.0.0.1');
        await new Promise<void>(resolve => remote.once('listening', () => resolve()));
        target = `http://127.0.0.1:${(remote.address() as AddressInfo).port}`;
    });

    afterAll(() => {
        remote.close();
    });

    it('lets the remote answer asynchronously and passes the polls on', async () => {
        seenPrefer = [];
        polls = 0;
        pollStatuses = [202];
        const {app, compileHandler} = makeApp(true);
        await addRemoteCompiler(compileHandler, target);

        const accepted = await request(app)
            .post('/api/compiler/remote/compile')
            .set('Prefer', 'respond-async, wait=20')
            .send({source: 'x', options: {}})
            .expect(202);
        expect(seenPrefer).toEqual(['respond-async, wait=20']);
        const location = accepted.headers.location;
        expect(location).toEqual('/api/job/remote-id');

        const pending = await request(app).get(location).expect(202);
        expect(pending.headers.location).toEqual(location);
        const done = await request(app).get(location).expect(200);
        expect(done.body).toEqual({code: 0, async: true});

        // Still passed on, for a poll whose answer was lost on the way.
        await request(app).get(location).expect(200);
        expect(polls).toEqual(3);
    });

    it('keeps the job when a poll gets a gateway error', async () => {
        polls = 0;
        pollStatuses = [502];
        const {app, compileHandler} = makeApp(true);
        await addRemoteCompiler(compileHandler, target);

        const accepted = await request(app)
            .post('/api/compiler/remote/compile')
            .set('Prefer', 'respond-async, wait=20')
            .send({source: 'x', options: {}})
            .expect(202);
        await request(app).get(accepted.headers.location).expect(502);
        const done = await request(app).get(accepted.headers.location).expect(200);
        expect(done.body).toEqual({code: 0, async: true});
    });

    it('takes the preference off when it does not do async itself', async () => {
        seenPrefer = [];
        const {app, compileHandler} = makeApp(false);
        await addRemoteCompiler(compileHandler, target);

        const res = await request(app)
            .post('/api/compiler/remote/compile')
            .set('Prefer', 'respond-async, wait=20')
            .send({source: 'x', options: {}})
            .expect(200);
        expect(seenPrefer).toEqual([undefined]);
        expect(res.body).toEqual({code: 0, sync: true});
    });

    it('passes on a plain text request as it came, with its query string', async () => {
        seenText = [];
        const {app, compileHandler} = makeApp(false);
        await addRemoteCompiler(compileHandler, target);

        const res = await request(app)
            .post('/api/compiler/remote/compile?options=-O2&filters=intel')
            .set('Content-Type', 'application/x-www-form-urlencoded')
            .send('int foo() { return 1; }')
            .expect(200);
        expect(res.type).toEqual('text/plain');
        expect(res.text).toEqual('compiled by the remote');
        expect(seenText).toEqual([
            {
                type: 'application/x-www-form-urlencoded',
                source: 'int foo() { return 1; }',
                query: {options: '-O2', filters: 'intel'},
            },
        ]);
    });

    it('passes on a plain text request sent as text/plain', async () => {
        seenText = [];
        const {app, compileHandler} = makeApp(false);
        await addRemoteCompiler(compileHandler, target);

        const res = await request(app)
            .post('/api/compiler/remote/compile')
            .set('Content-Type', 'text/plain')
            .send('int foo() { return 1; }')
            .expect(200);
        expect(res.text).toEqual('compiled by the remote');
        expect(seenText).toMatchObject([{type: 'text/plain', source: 'int foo() { return 1; }'}]);
    });

    it('labels a decoded plain text request as the UTF-8 it is passed on as', async () => {
        seenText = [];
        const {app, compileHandler} = makeApp(false);
        await addRemoteCompiler(compileHandler, target);

        const source = 'int foo() { return 1; } // é';
        const res = await request(app)
            .post('/api/compiler/remote/compile')
            .set('Content-Type', 'text/plain; charset=utf-16le')
            .send(Buffer.from(source, 'utf16le'))
            .expect(200);
        expect(res.text).toEqual('compiled by the remote');
        expect(seenText).toMatchObject([{type: 'text/plain; charset=utf-8', source}]);
    });

    it('passes on a compressed plain text request', async () => {
        seenText = [];
        const {app, compileHandler} = makeApp(false);
        await addRemoteCompiler(compileHandler, target);

        const res = await request(app)
            .post('/api/compiler/remote/compile')
            .set('Content-Type', 'text/plain')
            .set('Content-Encoding', 'gzip')
            .send(gzipSync('int foo() { return 1; }'))
            .expect(200);
        expect(res.text).toEqual('compiled by the remote');
        expect(seenText).toMatchObject([{source: 'int foo() { return 1; }'}]);
    });

    it('passes on a chunked plain text request', async () => {
        seenText = [];
        const {app, compileHandler} = makeApp(false);
        await addRemoteCompiler(compileHandler, target);

        // Writing before the end leaves the length unknown, so the request is sent chunked.
        const req = request(app).post('/api/compiler/remote/compile').set('Content-Type', 'text/plain');
        req.write('int foo() { return 1; }');
        const res = await req.expect(200);
        expect(res.text).toEqual('compiled by the remote');
        expect(seenText).toMatchObject([{source: 'int foo() { return 1; }'}]);
    });

    it('passes on a chunked and compressed JSON request', async () => {
        seenPrefer = [];
        const {app, compileHandler} = makeApp(false);
        await addRemoteCompiler(compileHandler, target);

        const req = request(app)
            .post('/api/compiler/remote/compile')
            .set('Content-Type', 'application/json')
            .set('Content-Encoding', 'gzip');
        req.write(gzipSync(JSON.stringify({source: 'x', options: {}})) as any);
        const res = await req.expect(200);
        expect(res.body).toEqual({code: 0, sync: true});
    });

    it("adds a poll's query to the one the remote gave the job", async () => {
        polls = 0;
        pollStatuses = [];
        const {app, compileHandler} = makeApp(true);
        await addRemoteCompiler(compileHandler, target);

        jobLocation = '/remote-env/api/job/remote-id?token=abc';
        try {
            const accepted = await request(app)
                .post('/api/compiler/remote/compile')
                .set('Prefer', 'respond-async, wait=20')
                .send({source: 'x', options: {}})
                .expect(202);
            await request(app).get(`${accepted.headers.location}?cacheBust=1`).expect(200);
        } finally {
            jobLocation = '/remote-env/api/job/remote-id';
        }
        expect(pollQuery).toEqual({token: 'abc', cacheBust: '1'});
    });
});
