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
import {afterEach, describe, expect, it, vi} from 'vitest';

import {CompilerService, describeRequestStatus, executionStatusWording, PendingJob} from '../compiler-service.js';
import {options} from '../options.js';

describe('Describing how a request is getting on', () => {
    const benchmark = {host: 'a benchmark host', run: 'benchmark'};

    it('says how many runs were queued ahead of it', () => {
        expect(describeRequestStatus({state: 'waiting-for-host', queueDepth: 3}, benchmark)).toEqual(
            'Waiting for a benchmark host, 3 queued...',
        );
    });

    it('leaves out an empty or unknown queue', () => {
        expect(describeRequestStatus({state: 'waiting-for-host', queueDepth: 0}, benchmark)).toEqual(
            'Waiting for a benchmark host...',
        );
        expect(describeRequestStatus({state: 'waiting-for-host'}, executionStatusWording)).toEqual(
            'Waiting for an execution host...',
        );
    });

    it('says when it is waiting for a compiler, and compiling', () => {
        expect(describeRequestStatus({state: 'queued', queueDepth: 2}, executionStatusWording)).toEqual(
            'Waiting for a compiler, 2 queued...',
        );
        expect(describeRequestStatus({state: 'compiling'}, executionStatusWording)).toEqual('Compiling...');
    });

    it('says when the run has started', () => {
        expect(describeRequestStatus({state: 'running'}, benchmark)).toEqual('Running the benchmark...');
        expect(describeRequestStatus({state: 'running'}, executionStatusWording)).toEqual('Running the program...');
    });

    it('says nothing of a state it does not know', () => {
        expect(describeRequestStatus({state: 'something-new'} as any, benchmark)).toBeUndefined();
    });
});

describe('A request answered asynchronously', () => {
    afterEach(() => vi.restoreAllMocks());

    function answer(settings: any, status: number, body: any, headers: Record<string, string> = {}) {
        settings.success(body, 'success', {status, getResponseHeader: (name: string) => headers[name] ?? null});
    }

    it('asks for a short wait, and hands on the status of each pending answer', async () => {
        vi.useFakeTimers();
        try {
            const calls: any[] = [];
            vi.spyOn($, 'ajax').mockImplementation(((settings: any) => {
                calls.push(settings);
                return undefined as any;
            }) as any);
            const statuses: any[] = [];
            const service = new CompilerService({on: () => {}} as any);
            const done = service.submit(
                {compiler: 'g', source: 'x', bypassCache: 1},
                {onStatus: status => statuses.push(status)},
            );

            expect(calls[0].headers.Prefer).toEqual('respond-async, wait=2');
            answer(
                calls[0],
                202,
                {jobId: 'j', state: 'pending', status: {state: 'waiting-for-host', queueDepth: 3}},
                {
                    Location: '/api/job/j',
                    'Retry-After': '1',
                },
            );
            await vi.advanceTimersByTimeAsync(1000);
            answer(calls[1], 202, {jobId: 'j', state: 'pending', status: {state: 'running'}});
            await vi.advanceTimersByTimeAsync(1000);
            answer(calls[2], 200, {code: 0});

            expect(((await done) as any).result).toEqual({code: 0});
            expect(statuses).toEqual([{state: 'waiting-for-host', queueDepth: 3}, {state: 'running'}]);
        } finally {
            vi.useRealTimers();
        }
    });

    it('quotes the request id the router gave with an error', async () => {
        let call: any;
        vi.spyOn($, 'ajax').mockImplementation(((settings: any) => {
            call = settings;
        }) as any);
        const done = new CompilerService({on: () => {}} as any).submit({compiler: 'g', source: 'x', bypassCache: 1});
        call.error({status: 408, responseJSON: {error: 'too slow', requestId: 'an-id'}}, 'error', '');
        await expect(done).rejects.toThrow('Request failed: HTTP error code 408 (request id an-id)');
    });

    it('asks again when a poll is lost on the way, but not when the job is gone', async () => {
        vi.useFakeTimers();
        try {
            const calls: any[] = [];
            vi.spyOn($, 'ajax').mockImplementation(((settings: any) => {
                calls.push(settings);
                return undefined as any;
            }) as any);
            const service = new CompilerService({on: () => {}} as any);
            const done = service.submit({compiler: 'g', source: 'x', bypassCache: 1});
            answer(calls[0], 202, {jobId: 'j', state: 'pending'}, {Location: '/api/job/j', 'Retry-After': '1'});
            await vi.advanceTimersByTimeAsync(1000);
            calls[1].error({status: 0}, 'error', '');
            await vi.advanceTimersByTimeAsync(1000);
            calls[2].error({status: 502}, 'error', 'Bad Gateway');
            await vi.advanceTimersByTimeAsync(2000);
            answer(calls[3], 200, {code: 0});
            expect(((await done) as any).result).toEqual({code: 0});

            const lost = service.submit({compiler: 'g', source: 'y', bypassCache: 1});
            lost.catch(() => {});
            answer(calls[4], 202, {jobId: 'k', state: 'pending'}, {Location: '/api/job/k', 'Retry-After': '1'});
            await vi.advanceTimersByTimeAsync(1000);
            calls[5].error({status: 404, responseText: ''}, 'error', 'Not Found');
            await expect(lost).rejects.toBeDefined();
            expect(calls).toHaveLength(6);
        } finally {
            vi.useRealTimers();
        }
    });

    it.each([
        ['stops polling once the job is cancelled', true],
        ['goes on polling when the server cannot cancel', false],
    ])('%s', async (_name, serverCancels) => {
        vi.useFakeTimers();
        try {
            const calls: any[] = [];
            vi.spyOn($, 'ajax').mockImplementation(((settings: any) => {
                calls.push(settings);
                return undefined as any;
            }) as any);
            const onCancelled = vi.fn();
            const job = new PendingJob(onCancelled);
            const settled = vi.fn();
            new CompilerService({on: () => {}} as any)
                .submit(
                    {compiler: 'g', source: 'x', bypassCache: 1},
                    {onStatus: () => {}, onJob: cancel => job.started(cancel)},
                )
                .then(settled, settled);

            // Superseded before there is a job to cancel, so the cancel goes out with the 202.
            job.supersede();
            job.supersede();
            expect(calls).toHaveLength(1);
            answer(calls[0], 202, {jobId: 'j', state: 'pending'}, {Location: '/api/job/j', 'Retry-After': '1'});
            expect(calls).toHaveLength(2);
            expect(calls[1].type).toEqual('DELETE');
            expect(calls[1].url).toMatch(/\/api\/job\/j$/);

            // A poll finds the job gone before the cancel is answered.
            await vi.advanceTimersByTimeAsync(1000);
            if (serverCancels) {
                calls[2].error({status: 404}, 'error', 'Not Found');
                calls[1].success();
                await vi.advanceTimersByTimeAsync(60_000);
                expect(onCancelled).toHaveBeenCalledOnce();
                expect(settled).not.toHaveBeenCalled();
                expect(calls).toHaveLength(3);
            } else {
                calls[1].error({status: 405}, 'error', 'Method Not Allowed');
                answer(calls[2], 200, {code: 0});
                await vi.advanceTimersByTimeAsync(0);
                expect(onCancelled).not.toHaveBeenCalled();
                expect(settled.mock.calls[0][0].result).toEqual({code: 0});
            }
        } finally {
            vi.useRealTimers();
        }
    });

    it('drops the answer to a poll that was on its way when the job was cancelled', async () => {
        vi.useFakeTimers();
        try {
            const calls: any[] = [];
            vi.spyOn($, 'ajax').mockImplementation(((settings: any) => {
                calls.push(settings);
                return undefined as any;
            }) as any);
            const job = new PendingJob(() => {});
            const settled = vi.fn();
            new CompilerService({on: () => {}} as any)
                .submit(
                    {compiler: 'g', source: 'x', bypassCache: 1},
                    {onStatus: () => {}, onJob: cancel => job.started(cancel)},
                )
                .then(settled, settled);
            answer(calls[0], 202, {jobId: 'j', state: 'pending'}, {Location: '/api/job/j', 'Retry-After': '1'});
            await vi.advanceTimersByTimeAsync(1000);
            job.supersede();
            calls[2].success();
            answer(calls[1], 200, {code: 0});
            await vi.advanceTimersByTimeAsync(0);
            expect(settled).not.toHaveBeenCalled();
        } finally {
            vi.useRealTimers();
        }
    });

    it('gives up after five lost polls in a row', async () => {
        vi.useFakeTimers();
        try {
            const calls: any[] = [];
            vi.spyOn($, 'ajax').mockImplementation(((settings: any) => {
                calls.push(settings);
                return undefined as any;
            }) as any);
            const done = new CompilerService({on: () => {}} as any).submit({
                compiler: 'g',
                source: 'x',
                bypassCache: 1,
            });
            done.catch(() => {});
            answer(calls[0], 202, {jobId: 'j', state: 'pending'}, {Location: '/api/job/j', 'Retry-After': '1'});
            await vi.advanceTimersByTimeAsync(1000);
            for (const status of [503, 504, 0, 502, 503]) {
                calls.at(-1).error({status}, 'error', '');
                await vi.advanceTimersByTimeAsync(8000);
            }
            expect(calls).toHaveLength(7);
            calls[6].error({status: 504, responseText: ''}, 'error', 'Gateway Timeout');
            await expect(done).rejects.toBeDefined();
            await vi.advanceTimersByTimeAsync(60_000);
            expect(calls).toHaveLength(7);
        } finally {
            vi.useRealTimers();
        }
    });
});

describe('The browser cache', () => {
    const doCache = options.doCache;
    afterEach(() => {
        options.doCache = doCache;
        vi.restoreAllMocks();
    });

    async function requestsForTwoSubmits(result: any) {
        options.doCache = true;
        const ajax = vi.spyOn($, 'ajax').mockImplementation(((settings: any) => {
            settings.success(result, 'success', {status: 200});
        }) as any);
        const service = new CompilerService({on: () => {}} as any);
        await service.submit({compiler: 'g', source: 'x'});
        await service.submit({compiler: 'g', source: 'x'});
        return ajax.mock.calls.length;
    }

    it.each([
        ['compilation', {okToCache: true}],
        ['run', {okToCache: true, execResult: {okToCache: true, code: 1}}],
    ])('answers a repeated %s', async (_name, result) => {
        expect(await requestsForTwoSubmits(result)).toEqual(1);
    });

    it.each([
        ['run', {execResult: {okToCache: false}}],
        ["run's build", {execResult: {buildResult: {okToCache: false}}}],
        ["executor pane's build", {buildResult: {okToCache: false}}],
    ])('does not keep a %s that failed in a way that may not happen again', async (_name, result) => {
        expect(await requestsForTwoSubmits({okToCache: true, ...result})).toEqual(2);
    });
});
