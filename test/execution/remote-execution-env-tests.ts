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

import {BaseExecutionTriple, ExecutionSpecialty} from '../../lib/execution/base-execution-triple.js';
import {EventsWsWaiter, RemoteExecutionTimeoutError} from '../../lib/execution/events-websocket.js';
import {
    RemoteExecutionEnvironment,
    remoteExecutionLimits,
    remoteExecutionTimeoutMessage,
} from '../../lib/execution/remote-execution-env.js';
import {fakeProps} from '../../lib/properties.js';

function tripleFor(specialty: ExecutionSpecialty): BaseExecutionTriple {
    const triple = new BaseExecutionTriple();
    triple.parse(`amd64-linux-${specialty}`);
    return triple;
}

describe('Remote execution failure reporting', () => {
    function makeEnv(specialty: ExecutionSpecialty) {
        const env = Object.create(RemoteExecutionEnvironment.prototype) as any;
        env.guid = 'a-guid';
        env.environment = {ceProps: fakeProps({'execqueue.events_url': 'ws://events.invalid'})};
        env.triple = tripleFor(specialty);
        env.limits = {timeoutMs: 20_000, waitMs: 22_500};
        env.queueRemoteExecution = vi.fn();
        return env as RemoteExecutionEnvironment;
    }

    function failWaiterWith(error: unknown) {
        vi.spyOn(EventsWsWaiter.prototype, 'subscribe').mockResolvedValue();
        vi.spyOn(EventsWsWaiter.prototype, 'data').mockRejectedValue(error);
        vi.spyOn(EventsWsWaiter.prototype, 'close').mockResolvedValue();
    }

    it('reports a timeout as hosts that may still be starting', async () => {
        failWaiterWith(new RemoteExecutionTimeoutError());

        const result = await makeEnv(ExecutionSpecialty.profile).execute({} as any);

        expect(result.stderr[0].text).toEqual(remoteExecutionTimeoutMessage);
        expect(result.okToCache).toBe(false);
    });

    it('keeps the internal error text for failures that are not timeouts', async () => {
        failWaiterWith('Unable to complete remote execution due to unexpected situation');

        const result = await makeEnv(ExecutionSpecialty.profile).execute({} as any);

        expect(result.stderr[0].text).toEqual('Internal error while trying to remotely execute');
    });
});

describe('Remote execution limits', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    const props = fakeProps({
        binaryExecTimeoutMs: 20_000,
        benchmarkExecTimeoutMs: 30_000,
        'execqueue.benchmark_specialty': 'profile',
    });

    it('gives a benchmark on the benchmark hosts the benchmark limit, and more slack', () => {
        expect(remoteExecutionLimits(props, tripleFor(ExecutionSpecialty.profile))).toEqual({
            timeoutMs: 30_000,
            waitMs: 35_000,
        });
    });

    it('gives anything else the ordinary limit', () => {
        expect(remoteExecutionLimits(props, tripleFor(ExecutionSpecialty.cpu))).toEqual({
            timeoutMs: 20_000,
            waitMs: 22_500,
        });
    });

    it('treats nothing as a benchmark when benchmarks are not sent anywhere', () => {
        const unrouted = fakeProps({binaryExecTimeoutMs: 20_000, benchmarkExecTimeoutMs: 30_000});
        expect(remoteExecutionLimits(unrouted, tripleFor(ExecutionSpecialty.profile))).toEqual({
            timeoutMs: 20_000,
            waitMs: 22_500,
        });
    });

    it('gives a benchmark the ordinary run limit when it has none of its own', () => {
        const noBenchmarkLimit = fakeProps({binaryExecTimeoutMs: 20_000, 'execqueue.benchmark_specialty': 'profile'});
        expect(remoteExecutionLimits(noBenchmarkLimit, tripleFor(ExecutionSpecialty.profile))).toEqual({
            timeoutMs: 20_000,
            waitMs: 25_000,
        });
    });

    it('refuses a benchmark limit that would mean no limit at all', () => {
        for (const bad of [0, 'thirty']) {
            const misconfigured = fakeProps({benchmarkExecTimeoutMs: bad, 'execqueue.benchmark_specialty': 'profile'});
            expect(() => remoteExecutionLimits(misconfigured, tripleFor(ExecutionSpecialty.profile))).toThrow(
                'benchmarkExecTimeoutMs must be a positive number of milliseconds',
            );
        }
    });

    it('works out its limits from where it sends the run', () => {
        const environment = {
            ceProps: fakeProps({
                binaryExecTimeoutMs: 20_000,
                benchmarkExecTimeoutMs: 30_000,
                'execqueue.benchmark_specialty': 'profile',
                'execqueue.queue_url': 'https://sqs.invalid/queue',
            }),
            awsProps: fakeProps({region: 'us-east-1'}),
        } as any;
        const benchmark = new RemoteExecutionEnvironment(environment, tripleFor(ExecutionSpecialty.profile), 'h');
        const ordinary = new RemoteExecutionEnvironment(environment, tripleFor(ExecutionSpecialty.cpu), 'h');

        expect((benchmark as any).limits).toEqual({timeoutMs: 30_000, waitMs: 35_000});
        expect((ordinary as any).limits).toEqual({timeoutMs: 20_000, waitMs: 22_500});
    });

    it('tells the worker the limits and waits for as long as it said', async () => {
        const push = vi.fn();
        const env = Object.create(RemoteExecutionEnvironment.prototype) as any;
        env.guid = 'a-guid';
        env.packageHash = 'a-hash';
        env.triple = tripleFor(ExecutionSpecialty.profile);
        env.limits = {timeoutMs: 30_000, waitMs: 35_000};
        env.execQueue = {push};
        env.environment = {ceProps: fakeProps({'execqueue.events_url': 'ws://events.invalid'})};
        const waiterTimeouts: number[] = [];
        vi.spyOn(EventsWsWaiter.prototype, 'subscribe').mockImplementation(async function (this: any) {
            waiterTimeouts.push(this.timeout);
        });
        vi.spyOn(EventsWsWaiter.prototype, 'data').mockRejectedValue(new RemoteExecutionTimeoutError());
        vi.spyOn(EventsWsWaiter.prototype, 'close').mockResolvedValue();

        await (env as RemoteExecutionEnvironment).execute({args: []});

        expect(push).toHaveBeenCalledWith(env.triple, {
            guid: 'a-guid',
            hash: 'a-hash',
            params: {args: []},
            timeoutMs: 30_000,
            waitMs: 35_000,
        });
        expect(waiterTimeouts).toEqual([35_000]);
    });
});
