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

import * as PromClient from 'prom-client';
import {afterEach, describe, expect, it, vi} from 'vitest';

import {BaseExecutionTriple, ExecutionSpecialty} from '../../lib/execution/base-execution-triple.js';
import {EventsWsWaiter, RemoteExecutionTimeoutError} from '../../lib/execution/events-websocket.js';
import {
    RemoteExecutionEnvironment,
    remoteExecutionBusyMessage,
    remoteExecutionTimeoutMessage,
} from '../../lib/execution/remote-execution-env.js';
import {fakeProps} from '../../lib/properties.js';

function tripleFor(specialty: ExecutionSpecialty): BaseExecutionTriple {
    const triple = new BaseExecutionTriple();
    triple.parse(`amd64-linux-${specialty}`);
    return triple;
}

describe('Remote execution limits', () => {
    it('gives benchmarks sent to the benchmark hosts benchmarkExecTimeoutMs', async () => {
        const ceProps = fakeProps({
            binaryExecTimeoutMs: 20_000,
            benchmarkExecTimeoutMs: 30_000,
            benchmarkQueueWaitMs: 60_000,
            'execqueue.benchmark_specialty': 'profile',
            'execqueue.queue_url': 'https://sqs/prod-execqueue',
        });
        const limitsFor = (specialty: ExecutionSpecialty) => {
            const env = new RemoteExecutionEnvironment(
                {ceProps, awsProps: fakeProps({region: 'us-east-1'})} as any,
                tripleFor(specialty),
                'h',
            ) as any;
            return [env.timeoutMs, env.queueWaitMs];
        };

        expect(limitsFor(ExecutionSpecialty.profile)).toEqual([30_000, 60_000]);
        expect(limitsFor(ExecutionSpecialty.cpu)).toEqual([20_000, 0]);
    });
});

describe('Remote execution failure reporting', () => {
    function makeEnv(specialty: ExecutionSpecialty) {
        const env = Object.create(RemoteExecutionEnvironment.prototype) as any;
        env.guid = 'a-guid';
        env.environment = {ceProps: fakeProps({'execqueue.events_url': 'ws://events.invalid'})};
        env.triple = tripleFor(specialty);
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

    it('turns a benchmark away, queueing nothing, while the queue is full', async () => {
        const env = makeEnv(ExecutionSpecialty.profile) as any;
        env.maxQueued = 20;
        env.execQueue = {queued: vi.fn(async () => 20)};

        const result = await (env as RemoteExecutionEnvironment).execute({} as any);

        expect(result.stderr[0].text).toEqual(remoteExecutionBusyMessage);
        expect(env.queueRemoteExecution).not.toHaveBeenCalled();
    });

    it('keeps the internal error text for failures that are not timeouts', async () => {
        failWaiterWith('Unable to complete remote execution due to unexpected situation');

        const result = await makeEnv(ExecutionSpecialty.profile).execute({} as any);

        expect(result.stderr[0].text).toEqual('Internal error while trying to remotely execute');
    });
});

describe('Starting a remote execution', () => {
    afterEach(() => vi.restoreAllMocks());

    async function waiting() {
        const gauge = PromClient.register.getSingleMetric('ce_remote_executions_waiting') as PromClient.Gauge;
        return (await gauge.get()).values[0].value;
    }

    function startWith(data: Promise<unknown>) {
        const calls: string[] = [];
        vi.spyOn(EventsWsWaiter.prototype, 'subscribe').mockResolvedValue();
        vi.spyOn(EventsWsWaiter.prototype, 'data').mockImplementation(() => {
            calls.push('listen');
            return data as any;
        });
        const close = vi.spyOn(EventsWsWaiter.prototype, 'close').mockResolvedValue();
        const env = Object.create(RemoteExecutionEnvironment.prototype) as any;
        env.guid = 'a-guid';
        env.environment = {ceProps: fakeProps({'execqueue.events_url': 'ws://events.invalid'})};
        env.queueRemoteExecution = vi.fn(async () => calls.push('push'));
        return {calls, close, started: (env as RemoteExecutionEnvironment).start({} as any)};
    }

    it('queues the job, then times the wait, and counts it until the result arrives', async () => {
        const {calls, close, started} = startWith(Promise.resolve({code: 0, execTime: 1, stdout: [], stderr: []}));
        const {result} = await started;

        expect(calls).toEqual(['push', 'listen']);
        expect((await result).code).toEqual(0);
        expect(await waiting()).toEqual(0);
        expect(close).toHaveBeenCalledOnce();
    });

    it('settles a result nobody is going to get when it is cancelled', async () => {
        const {close, started} = startWith(new Promise(() => {}));
        const {result, cancel} = await started;

        expect(await waiting()).toEqual(1);
        cancel();

        expect((await result).stderr[0].text).toEqual('Internal error while trying to remotely execute');
        expect(await waiting()).toEqual(0);
        expect(close).toHaveBeenCalledOnce();
    });
});

describe('Following a remote execution', () => {
    afterEach(() => vi.restoreAllMocks());

    function startBenchmark(reportsStatus: boolean, maxQueued: number) {
        let deliver!: (frame: any) => void;
        let finishRun!: (result: any) => void;
        vi.spyOn(EventsWsWaiter.prototype, 'subscribe').mockResolvedValue();
        vi.spyOn(EventsWsWaiter.prototype, 'data').mockImplementation(function (this: EventsWsWaiter) {
            deliver = status => this.onStatus?.(status);
            return new Promise(resolve => {
                finishRun = resolve;
            });
        });
        vi.spyOn(EventsWsWaiter.prototype, 'close').mockResolvedValue();
        const env = Object.create(RemoteExecutionEnvironment.prototype) as any;
        env.guid = 'a-guid';
        env.environment = {ceProps: fakeProps({'execqueue.events_url': 'ws://events.invalid'})};
        env.triple = tripleFor(ExecutionSpecialty.profile);
        env.reportsStatus = reportsStatus;
        env.maxQueued = maxQueued;
        env.execQueue = {queued: vi.fn(async () => 3), push: vi.fn(async () => {})};
        return {
            env,
            started: (env as RemoteExecutionEnvironment).start({} as any),
            deliver: (status: any) => deliver(status),
            finishRun: (result: any) => finishRun(result),
        };
    }

    it('asks a benchmark host for statuses, and reports the queue it joined and then the run', async () => {
        const {env, started, deliver, finishRun} = startBenchmark(true, 20);
        const {watch, result} = await started;
        const statuses: any[] = [];
        watch(status => statuses.push(status));
        deliver({state: 'running'});
        finishRun({code: 0, execTime: 1, stdout: [], stderr: []});
        await result;
        deliver({state: 'running'});

        expect(env.execQueue.push.mock.calls[0][1].wantsStatus).toBe(true);
        expect(statuses).toEqual([{state: 'waiting-for-host', queueDepth: 3}, {state: 'running'}]);
    });

    it('does not count the queue just to report it', async () => {
        const {env, started} = startBenchmark(true, 0);
        const {watch, cancel} = await started;
        const statuses: any[] = [];
        watch(status => statuses.push(status));
        cancel();

        expect(env.execQueue.queued).not.toHaveBeenCalled();
        expect(statuses).toEqual([{state: 'waiting-for-host'}]);
    });

    it('asks other hosts for nothing, and reports only that it is waiting', async () => {
        const {env, started} = startBenchmark(false, 0);
        const {watch, cancel} = await started;
        const statuses: any[] = [];
        watch(status => statuses.push(status));
        cancel();

        expect(env.execQueue.queued).not.toHaveBeenCalled();
        expect(env.execQueue.push.mock.calls[0][1].wantsStatus).toBeUndefined();
        expect(statuses).toEqual([{state: 'waiting-for-host'}]);
    });
});
