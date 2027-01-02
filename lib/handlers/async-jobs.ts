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

import crypto from 'node:crypto';

import express from 'express';

import {withCancelSignal} from '../cancellation.js';
import {logger, quoteRequestId} from '../logger.js';
import {SentryCapture} from '../sentry.js';

/** A response worked out in full before it is sent, so that a job can hand it out later exactly as it would have been. */
export type RenderedResponse = {
    status: number;
    type: 'json' | 'text';
    body: string;
};

export function sendRendered(res: express.Response, response: RenderedResponse) {
    // Bodies echo user source, so never leave the type for a browser to guess.
    if (response.type === 'json') {
        res.status(response.status).set('Content-Type', 'application/json; charset=utf-8').send(response.body);
    } else {
        res.status(response.status).set('Content-Type', 'text/plain; charset=utf-8').send(response.body);
    }
}

/**
 * How long a request's `Prefer` header (RFC 7240) asks us to wait before answering asynchronously, in seconds: `wait`
 * if it was given, or Infinity if it only said `respond-async`. Undefined if it didn't ask for an asynchronous answer.
 */
export function asyncWaitSecs(prefer: string | undefined): number | undefined {
    if (!prefer) return undefined;
    let respondAsync = false;
    let wait = Number.POSITIVE_INFINITY;
    for (const preference of prefer.split(',')) {
        // Parameters after a ';' don't matter for either preference we understand.
        const [name, value] = preference
            .split(';')[0]
            .split('=')
            .map(part => part.trim().toLowerCase());
        if (name === 'respond-async') respondAsync = true;
        if (name === 'wait' && value !== undefined) {
            const secs = Number.parseInt(value.replaceAll('"', ''), 10);
            if (secs >= 0) wait = secs;
        }
    }
    return respondAsync ? wait : undefined;
}

type Job = {response?: RenderedResponse; controller: AbortController};

/**
 * Lets a single instance answer compile and build requests asynchronously. A request that asks for it with
 * `Prefer: respond-async` and isn't finished within its wait gets a 202 pointing at `GET /api/job/{jobId}`, which
 * answers 202 while the work goes on and then the response the request would have had. `DELETE` on the same path cancels
 * the job. Knowing its id, a random UUID, is all the authorisation either needs. Jobs live in this process's
 * memory, so this only works where every request reaches the same instance; installs with several instances and no
 * shared job store turn it off and stay synchronous.
 */
export class AsyncJobs {
    private readonly jobs = new Map<string, Job>();

    constructor(
        private readonly enabled: boolean,
        private readonly maxWaitMs: number,
        private readonly retentionMs: number,
    ) {}

    /**
     * Send the response of the work that `start` starts, or a 202 for a job if the request asked for that and the work
     * takes longer than its wait. If the work rejects before anything was sent, the error goes to `next` as it always has.
     */
    async respond(
        req: express.Request,
        res: express.Response,
        next: express.NextFunction,
        start: () => Promise<RenderedResponse>,
    ) {
        const waitSecs = this.enabled ? asyncWaitSecs(req.get('Prefer')) : undefined;
        if (waitSecs === undefined) {
            start().then(response => sendRendered(res, response), next);
            return;
        }
        const controller = new AbortController();
        const work = withCancelSignal(controller.signal, start);

        let timer: NodeJS.Timeout | undefined;
        const waited = new Promise<undefined>(resolve => {
            timer = setTimeout(() => resolve(undefined), Math.min(waitSecs * 1000, this.maxWaitMs));
        });
        let response: RenderedResponse | undefined;
        try {
            response = await Promise.race([work, waited]);
        } catch (e) {
            next(e);
            return;
        } finally {
            clearTimeout(timer);
        }
        if (response) {
            sendRendered(res, response);
            return;
        }

        const jobId = crypto.randomUUID();
        const job: Job = {controller};
        this.jobs.set(jobId, job);
        work.catch(e => {
            SentryCapture(e, 'async job');
            logger.error(`Async job ${jobId} failed: `, e);
            return {
                status: 500,
                type: 'json' as const,
                body: JSON.stringify({error: true, message: quoteRequestId('Internal Compiler Explorer error')}),
            };
        }).then(finished => {
            job.response = finished;
            // Kept for a while even once collected, so that a poll whose answer was lost on the way can ask again.
            // Work that never finishes is bounded by the compilation queue's own timeout (compilationEnvTimeoutMs).
            setTimeout(() => this.jobs.delete(jobId), this.retentionMs).unref();
        });
        res.status(202)
            .set({
                Location: `${req.baseUrl}/job/${jobId}`,
                'Retry-After': '1',
                'Preference-Applied': 'respond-async',
                'Cache-Control': 'no-store',
            })
            .send({jobId, state: 'pending'});
    }

    handleGet(req: express.Request, res: express.Response) {
        const jobId = req.params.jobId as string;
        const job = this.jobs.get(jobId);
        res.set('Cache-Control', 'no-store');
        if (!job) {
            // Unknown and expired look the same on purpose.
            res.status(404).send({error: true, message: 'No such job: it may have expired'});
        } else if (job.response) {
            sendRendered(res, job.response);
        } else {
            res.status(202).set('Retry-After', '1').send({jobId, state: 'pending'});
        }
    }

    /** Forgets a job, and stops its work where that can be done. */
    handleDelete(req: express.Request, res: express.Response) {
        const jobId = req.params.jobId as string;
        const job = this.jobs.get(jobId);
        res.set('Cache-Control', 'no-store');
        if (!job) {
            res.status(404).send({error: true, message: 'No such job: it may have expired'});
            return;
        }
        this.jobs.delete(jobId);
        job.controller.abort();
        res.status(204).end();
    }
}
