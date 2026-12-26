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
import {describe, expect, it} from 'vitest';

import {currentCancelSignal} from '../../lib/cancellation.js';
import {AsyncJobs, asyncWaitSecs, RenderedResponse} from '../../lib/handlers/async-jobs.js';

function appFor(jobs: AsyncJobs, work: () => Promise<RenderedResponse>) {
    const api = express.Router();
    api.post('/compile', (req, res, next) => jobs.respond(req, res, next, work));
    api.get('/job/:jobId', jobs.handleGet.bind(jobs));
    api.delete('/job/:jobId', jobs.handleDelete.bind(jobs));
    const app = express();
    app.use('/api', api);
    return app;
}

function deferred() {
    let resolve: (r: RenderedResponse) => void = () => {};
    let reject: (e: Error) => void = () => {};
    const promise = new Promise<RenderedResponse>((res, rej) => {
        resolve = res;
        reject = rej;
    });
    return {promise, resolve, reject};
}

const done: RenderedResponse = {status: 200, type: 'json', body: '{"code":0}'};

describe('Prefer header parsing', () => {
    it('finds respond-async and its wait', () => {
        expect(asyncWaitSecs(undefined)).toBeUndefined();
        expect(asyncWaitSecs('wait=5')).toBeUndefined();
        expect(asyncWaitSecs('respond-async')).toEqual(Number.POSITIVE_INFINITY);
        expect(asyncWaitSecs('Respond-Async, wait=20')).toEqual(20);
        expect(asyncWaitSecs('wait="3", handling=lenient, respond-async; foo=bar')).toEqual(3);
        expect(asyncWaitSecs('respond-async, wait=soon')).toEqual(Number.POSITIVE_INFINITY);
    });
});

describe('Async jobs', () => {
    it('answers synchronously when the work finishes within the wait', async () => {
        const app = appFor(new AsyncJobs(true, 1000, 1000), () => Promise.resolve(done));
        const res = await request(app).post('/api/compile').set('Prefer', 'respond-async, wait=1').expect(200);
        expect(res.text).toEqual(done.body);
        expect(res.headers['preference-applied']).toBeUndefined();
    });

    it('hands out a job once the wait runs out, then the response it would have sent', async () => {
        const work = deferred();
        const app = appFor(new AsyncJobs(true, 10, 1000), () => work.promise);
        const accepted = await request(app).post('/api/compile').set('Prefer', 'respond-async, wait=20').expect(202);
        expect(accepted.headers['preference-applied']).toEqual('respond-async');
        expect(accepted.headers['cache-control']).toEqual('no-store');
        const location = accepted.headers.location;
        expect(location).toEqual(`/api/job/${accepted.body.jobId}`);

        await request(app).get(location).expect(202, {jobId: accepted.body.jobId, state: 'pending'});
        work.resolve({status: 200, type: 'text', body: 'plain text'});
        await work.promise;
        const finished = await request(app).get(location).expect(200);
        expect(finished.text).toEqual('plain text');
        expect(finished.headers['content-type']).toEqual('text/plain; charset=utf-8');
        expect(finished.headers['cache-control']).toEqual('no-store');
        // Still there, for a poll whose answer was lost on the way.
        await request(app).get(location).expect(200);
    });

    it('ignores the header when turned off, and without respond-async', async () => {
        const work = deferred();
        const app = appFor(new AsyncJobs(false, 10, 1000), () => work.promise);
        const pending = request(app)
            .post('/api/compile')
            .set('Prefer', 'respond-async')
            .then(r => r);
        setTimeout(() => work.resolve(done), 50);
        expect((await pending).status).toEqual(200);

        const app2 = appFor(new AsyncJobs(true, 10, 1000), () => new Promise(r => setTimeout(() => r(done), 50)));
        await request(app2).post('/api/compile').set('Prefer', 'wait=0').expect(200);
    });

    it('reports work that fails after the 202 as a server error', async () => {
        const work = deferred();
        const app = appFor(new AsyncJobs(true, 0, 1000), () => work.promise);
        const accepted = await request(app).post('/api/compile').set('Prefer', 'respond-async').expect(202);
        work.reject(new Error('boom'));
        await work.promise.catch(() => {});
        await new Promise(r => setImmediate(r));
        await request(app).get(accepted.headers.location).expect(500);
    });

    it('forgets results nobody collects, and 404s unknown ones', async () => {
        const app = appFor(new AsyncJobs(true, 0, 10), () => new Promise(r => setTimeout(() => r(done), 5)));
        const accepted = await request(app).post('/api/compile').set('Prefer', 'respond-async').expect(202);
        await new Promise(r => setTimeout(r, 50));
        await request(app).get(accepted.headers.location).expect(404);
        await request(app).get('/api/job/not-a-job').expect(404);
    });

    it('cancels a job, telling its work and forgetting it', async () => {
        const work = deferred();
        let signal: AbortSignal | undefined;
        const app = appFor(new AsyncJobs(true, 0, 1000), () => {
            signal = currentCancelSignal();
            return work.promise;
        });
        const accepted = await request(app).post('/api/compile').set('Prefer', 'respond-async').expect(202);
        expect(signal?.aborted).toBe(false);
        await request(app).delete(accepted.headers.location).expect(204);
        expect(signal?.aborted).toBe(true);
        await request(app).get(accepted.headers.location).expect(404);
        await request(app).delete(accepted.headers.location).expect(404);

        // What the work comes to after that is nobody's.
        work.resolve(done);
        await work.promise;
        await request(app).get(accepted.headers.location).expect(404);
    });

    it('404s cancelling an unknown job', async () => {
        const app = appFor(new AsyncJobs(true, 0, 1000), () => Promise.resolve(done));
        await request(app).delete('/api/job/not-a-job').expect(404);
    });
});
