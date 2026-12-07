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

import {SqsCompilationWorkerMode} from '../lib/compilation/sqs-compilation-queue.js';
import {CompilationEnvironment} from '../lib/compilation-env.js';
import {LocalExecutionEnvironment} from '../lib/execution/base-execution-env.js';
import {BaseExecutionTriple} from '../lib/execution/base-execution-triple.js';
import {
    doOneExecution,
    executionWorkerThreads,
    maxExecTimeoutMs,
    messageRunTimeoutMs,
    messageTimeLeftMs,
    messageWaitMs,
    resultToSend,
    runWorkerLoop,
    SqsExecuteRequester,
    SqsWorkerMode,
    tryOneExecution,
} from '../lib/execution/sqs-execution-queue.js';
import {fakeProps} from '../lib/properties.js';
import {WEBSOCKET_SIZE_THRESHOLD} from '../types/compilation/compilation.interfaces.js';

function makeProps(values: Record<string, string>) {
    return ((key: string, defaultValue?: any) => values[key] ?? defaultValue) as any;
}

function makeFakeSqs(message?: {Body: string; Attributes?: Record<string, string>}) {
    const calls: {op: string; params: any}[] = [];
    return {
        calls,
        sqs: {
            receiveMessage: async (params: any) => {
                calls.push({op: 'receive', params});
                return {Messages: message ? [{ReceiptHandle: 'handle-1', ...message}] : []};
            },
            deleteMessage: async (params: any) => calls.push({op: 'delete', params}),
            changeMessageVisibility: async (params: any) => calls.push({op: 'changeVisibility', params}),
            sendMessage: async (params: any) => calls.push({op: 'send', params}),
        },
    };
}

const awsProps = makeProps({region: 'us-east-1'});

function makeCompilationQueue(fake: ReturnType<typeof makeFakeSqs>) {
    const queue = new SqsCompilationWorkerMode(
        makeProps({'compilequeue.queue_url': 'https://sqs/prod-compilation-queue.fifo'}),
        awsProps,
    );
    (queue as any).sqs = fake.sqs;
    return queue;
}

function makeExecutionWorker(fake: ReturnType<typeof makeFakeSqs>) {
    const queue = new SqsWorkerMode(makeProps({'execqueue.queue_url': 'https://sqs/prod-execqueue'}), awsProps);
    (queue as any).sqs = fake.sqs;
    return queue;
}

describe('A compilation worker receiving a message', () => {
    it('deletes it and hands it on while running normally', async () => {
        const fake = makeFakeSqs({Body: JSON.stringify({guid: 'g1'})});
        const msg = await makeCompilationQueue(fake).pop();

        expect(msg?.guid).toEqual('g1');
        expect(fake.calls.map(call => call.op)).toEqual(['receive', 'delete']);
    });

    it('puts it straight back on the queue while draining', async () => {
        const fake = makeFakeSqs({Body: JSON.stringify({guid: 'g1'})});
        const queue = makeCompilationQueue(fake);
        queue.startDraining();

        expect(await queue.pop()).toBeUndefined();
        expect(fake.calls.map(call => call.op)).toEqual(['receive', 'changeVisibility']);
        expect(fake.calls[1].params).toMatchObject({ReceiptHandle: 'handle-1', VisibilityTimeout: 0});
    });

    it('records how many times SQS has delivered it', async () => {
        const fake = makeFakeSqs({Body: JSON.stringify({guid: 'g1'}), Attributes: {ApproximateReceiveCount: '2'}});
        const queue = makeCompilationQueue(fake);

        expect((await queue.pop())?.receiveCount).toEqual(2);
        expect(fake.calls[0].params.MessageSystemAttributeNames).toContain('ApproximateReceiveCount');
    });
});

describe('An execution worker receiving a message', () => {
    it('deletes it and hands it on while running normally', async () => {
        const fake = makeFakeSqs({Body: JSON.stringify({guid: 'g1'})});
        const msg = await makeExecutionWorker(fake).pop();

        expect(msg?.guid).toEqual('g1');
        expect(fake.calls.map(call => call.op)).toEqual(['receive', 'delete']);
    });

    it('puts it straight back on the queue while draining', async () => {
        const fake = makeFakeSqs({Body: JSON.stringify({guid: 'g1'})});
        const queue = makeExecutionWorker(fake);
        queue.startDraining();

        expect(await queue.pop()).toBeUndefined();
        expect(fake.calls.map(call => call.op)).toEqual(['receive', 'changeVisibility']);
        expect(fake.calls[1].params).toMatchObject({ReceiptHandle: 'handle-1', VisibilityTimeout: 0});
    });
});

describe('An execution worker thread', () => {
    afterEach(() => vi.useRealTimers());

    it('survives a failed SQS receive and reports the failure', async () => {
        const fake = makeFakeSqs();
        fake.sqs.receiveMessage = async () => {
            throw new Error('SQS is down');
        };
        const sender = {isReadyForNewMessages: () => true} as any;

        const ok = await tryOneExecution(makeExecutionWorker(fake), {} as any, sender, {} as any);

        expect(ok).toBe(false);
    });

    it('tries again after the error backoff, not the usual delay, and stops once draining', async () => {
        vi.useFakeTimers();
        const queue = makeExecutionWorker(makeFakeSqs());
        const results = [false, true];
        const runOnePass = vi.fn(async () => results.shift() ?? true);

        const loop = runWorkerLoop(queue, 0, runOnePass);
        await vi.advanceTimersByTimeAsync(1);
        expect(runOnePass).toHaveBeenCalledTimes(1);

        await vi.advanceTimersByTimeAsync(1000);
        expect(runOnePass).toHaveBeenCalledTimes(1);
        await vi.advanceTimersByTimeAsync(4000);
        expect(runOnePass).toHaveBeenCalledTimes(2);

        queue.startDraining();
        await vi.advanceTimersByTimeAsync(200);
        await loop;
        const callsWhenDrained = runOnePass.mock.calls.length;
        await vi.advanceTimersByTimeAsync(1000);
        expect(runOnePass).toHaveBeenCalledTimes(callsWhenDrained);
    });
});

describe('Queueing an execution request', () => {
    it('gives each request its own FIFO message group', async () => {
        const fake = makeFakeSqs();
        const requester = new SqsExecuteRequester(
            makeProps({'execqueue.queue_url': 'https://sqs/prod-execqueue'}),
            awsProps,
        );
        (requester as any).sqs = fake.sqs;

        await requester.push(new BaseExecutionTriple(), {guid: 'g1', hash: 'h', params: {}} as any);
        await requester.push(new BaseExecutionTriple(), {guid: 'g2', hash: 'h', params: {}} as any);

        expect(fake.calls.map(call => call.params.MessageGroupId)).toEqual(['g1', 'g2']);
    });
});

describe('How many executions a worker runs at once', () => {
    const propsWith = (values: Record<string, unknown>) =>
        ((key: string, defaultValue?: unknown) => values[key] ?? defaultValue) as any;

    it('defaults to two', () => {
        expect(executionWorkerThreads(propsWith({}))).toEqual(2);
    });

    it('takes what the property says', () => {
        expect(executionWorkerThreads(propsWith({'execqueue.worker_threads': 1}))).toEqual(1);
    });

    it('refuses a count it cannot run', () => {
        for (const bad of [0, -1, 1.5, 'two']) {
            expect(() => executionWorkerThreads(propsWith({'execqueue.worker_threads': bad}))).toThrow(
                'execqueue.worker_threads must be a positive whole number',
            );
        }
    });
});

describe('Run limits for remote execution messages', () => {
    const sentAt = 1_000_000;
    const message = {guid: 'g', hash: 'h', params: {} as any};
    const ordinaryHost = fakeProps({binaryExecTimeoutMs: 20_000});
    const benchmarkHost = fakeProps({binaryExecTimeoutMs: 20_000, 'execqueue.max_exec_timeout_ms': 30_000});
    const benchmark = {...message, timeoutMs: 30_000, waitMs: 35_000, sentTimestampMs: sentAt};

    it("runs a message that asks for nothing for this host's own limit", () => {
        expect(messageRunTimeoutMs(message, benchmarkHost, sentAt)).toEqual(20_000);
    });

    it('runs a message for as long as it asks, up to the cap', () => {
        expect(messageRunTimeoutMs({...message, timeoutMs: 25_000}, benchmarkHost, sentAt)).toEqual(25_000);
        expect(messageRunTimeoutMs({...message, timeoutMs: 120_000}, benchmarkHost, sentAt)).toEqual(30_000);
        expect(messageRunTimeoutMs({...message, timeoutMs: 5_000}, ordinaryHost, sentAt)).toEqual(5_000);
    });

    it('holds every message to the cap, even one that asks for nothing', () => {
        const lowCap = fakeProps({binaryExecTimeoutMs: 20_000, 'execqueue.max_exec_timeout_ms': 10_000});
        expect(messageRunTimeoutMs(message, lowCap, sentAt)).toEqual(10_000);
        expect(messageRunTimeoutMs({...message, timeoutMs: 15_000}, lowCap, sentAt)).toEqual(10_000);
    });

    it('holds a host that sets no cap to its own limit', () => {
        expect(messageRunTimeoutMs({...message, timeoutMs: 30_000}, ordinaryHost, sentAt)).toEqual(20_000);
    });

    it('ignores a limit that is not a positive number', () => {
        for (const bad of [0, -1, Number.NaN, Number.POSITIVE_INFINITY, '30000']) {
            expect(messageRunTimeoutMs({...message, timeoutMs: bad as any}, benchmarkHost, sentAt)).toEqual(20_000);
        }
    });

    it('gives a message that has just arrived its whole limit', () => {
        expect(messageRunTimeoutMs(benchmark, benchmarkHost, sentAt + 200)).toEqual(30_000);
        const ordinary = {...message, timeoutMs: 20_000, waitMs: 22_500, sentTimestampMs: sentAt};
        expect(messageRunTimeoutMs(ordinary, ordinaryHost, sentAt + 200)).toEqual(20_000);
    });

    it('gives a message that queued only the time its requester has left', () => {
        expect(messageRunTimeoutMs(benchmark, benchmarkHost, sentAt + 14_000)).toEqual(20_000);
    });

    it("times a message from an older requester by this host's own wait", () => {
        const old = {...message, sentTimestampMs: sentAt};
        expect(messageRunTimeoutMs(old, ordinaryHost, sentAt + 10_000)).toEqual(11_500);
    });

    it('never gives a run no limit at all, however late it starts', () => {
        expect(messageRunTimeoutMs(benchmark, benchmarkHost, sentAt + 34_000)).toEqual(1);
        expect(messageRunTimeoutMs(benchmark, benchmarkHost, sentAt + 60_000)).toEqual(1);
    });

    it('knows when the requester has stopped waiting', () => {
        expect(messageTimeLeftMs(benchmark, benchmarkHost, sentAt + 33_999)).toBeGreaterThan(0);
        expect(messageTimeLeftMs(benchmark, benchmarkHost, sentAt + 34_000)).toBeLessThanOrEqual(0);
    });

    it('runs a message whose send time is unknown', () => {
        expect(messageTimeLeftMs({...message}, benchmarkHost, sentAt + 999_999)).toEqual(Number.POSITIVE_INFINITY);
        expect(messageRunTimeoutMs({...message, timeoutMs: 30_000}, benchmarkHost, sentAt + 999_999)).toEqual(30_000);
    });

    it('waits as long as the requester says it does', () => {
        expect(messageWaitMs({...message, waitMs: 35_000}, ordinaryHost)).toEqual(35_000);
    });

    it('assumes a requester that does not say waits as this host would', () => {
        expect(messageWaitMs(message, ordinaryHost)).toEqual(22_500);
        expect(messageWaitMs({...message, waitMs: -5 as any}, ordinaryHost)).toEqual(22_500);
    });

    it('refuses a cap that would mean no limit at all', () => {
        for (const bad of [0, -1, 'thirty']) {
            expect(() => maxExecTimeoutMs(fakeProps({'execqueue.max_exec_timeout_ms': bad}))).toThrow(
                'execqueue.max_exec_timeout_ms must be a positive number of milliseconds',
            );
        }
        expect(maxExecTimeoutMs(benchmarkHost)).toEqual(30_000);
        expect(maxExecTimeoutMs(ordinaryHost)).toEqual(20_000);
    });
});

describe('An execution worker running a message', () => {
    afterEach(() => {
        vi.restoreAllMocks();
        vi.useRealTimers();
    });

    function setUp(message: Record<string, unknown>, downloadMs = 3_000, downloadFails = false) {
        const queue = {pop: async () => message} as any;
        const sender = {isReadyForNewMessages: () => true, getPendingAckCount: () => 0, send: vi.fn()} as any;
        const pool = {run: async (fn: () => Promise<unknown>) => fn()} as any;
        const environment = {
            ceProps: fakeProps({binaryExecTimeoutMs: 20_000, 'execqueue.max_exec_timeout_ms': 30_000}),
        } as unknown as CompilationEnvironment;
        const limits: number[] = [];
        const download = vi
            .spyOn(LocalExecutionEnvironment.prototype, 'downloadExecutablePackage')
            .mockImplementation(async () => {
                vi.advanceTimersByTime(downloadMs);
                if (downloadFails) throw new Error('download failed');
            });
        vi.spyOn(LocalExecutionEnvironment.prototype, 'execute').mockImplementation(async function (this: any) {
            limits.push(this.timeoutMs);
            return {code: 0, stdout: [], stderr: [], okToCache: true, timedOut: false, execTime: 1} as any;
        });
        vi.spyOn(LocalExecutionEnvironment.prototype, 'cleanup').mockResolvedValue();
        return {run: () => doOneExecution(queue, environment, sender, pool), sender, download, limits};
    }

    it('runs a message for the time its requester has left after the download', async () => {
        vi.useFakeTimers({now: 1_000_000 + 10_000});
        const worker = setUp({
            guid: 'g',
            hash: 'h',
            params: {},
            timeoutMs: 30_000,
            waitMs: 35_000,
            sentTimestampMs: 1_000_000,
        });

        await worker.run();

        // 35s wait, 10s queued, 3s downloading and 1s kept back for the reply.
        expect(worker.limits).toEqual([21_000]);
        expect(worker.sender.send).toHaveBeenCalledOnce();
    });

    it('does not run or answer a message whose requester stopped waiting during the download', async () => {
        vi.useFakeTimers({now: 1_000_000 + 10_000});
        const worker = setUp(
            {guid: 'g', hash: 'h', params: {}, timeoutMs: 30_000, waitMs: 35_000, sentTimestampMs: 1_000_000},
            24_000,
        );

        await worker.run();

        expect(worker.download).toHaveBeenCalledOnce();
        expect(worker.limits).toEqual([]);
        expect(worker.sender.send).not.toHaveBeenCalled();
    });

    it('answers with an error when the download fails while the requester is still waiting', async () => {
        vi.useFakeTimers({now: 1_000_000 + 10_000});
        const worker = setUp(
            {guid: 'g', hash: 'h', params: {}, timeoutMs: 30_000, waitMs: 35_000, sentTimestampMs: 1_000_000},
            3_000,
            true,
        );

        await worker.run();

        expect(worker.limits).toEqual([]);
        expect(worker.sender.send).toHaveBeenCalledOnce();
    });

    it('sends no error for a failed download once the requester has stopped waiting', async () => {
        vi.useFakeTimers({now: 1_000_000 + 10_000});
        const worker = setUp(
            {guid: 'g', hash: 'h', params: {}, timeoutMs: 30_000, waitMs: 35_000, sentTimestampMs: 1_000_000},
            24_000,
            true,
        );

        await worker.run();

        expect(worker.sender.send).not.toHaveBeenCalled();
    });

    it('drops a message its requester has stopped waiting for without downloading it', async () => {
        vi.useFakeTimers({now: 1_000_000 + 40_000});
        const worker = setUp({
            guid: 'g',
            hash: 'h',
            params: {},
            timeoutMs: 30_000,
            waitMs: 35_000,
            sentTimestampMs: 1_000_000,
        });

        await worker.run();

        expect(worker.download).not.toHaveBeenCalled();
        expect(worker.limits).toEqual([]);
        expect(worker.sender.send).not.toHaveBeenCalled();
    });
});

describe('Remote execution results too large for the websocket', () => {
    const small = {
        code: 0,
        stdout: [{text: 'hello'}],
        stderr: [],
        okToCache: true,
        timedOut: false,
        filenameTransform: (f: string) => f,
        execTime: 12,
    };
    const large = {...small, stdout: [{text: 'x'.repeat(WEBSOCKET_SIZE_THRESHOLD)}]};

    function envStoring(storedAs: string | undefined) {
        const puts: {key: unknown; json: string}[] = [];
        const env = {
            tempCachePutWithTTL: async (key: unknown, json: string) => {
                puts.push({key, json});
                return storedAs;
            },
        } as unknown as CompilationEnvironment;
        return {env, puts};
    }

    it('sends a small result as it is', async () => {
        const {env, puts} = envStoring('temp/abc');
        expect(await resultToSend(env, 'g', small)).toBe(small);
        expect(puts).toEqual([]);
    });

    it('stores a large result and sends where to fetch it', async () => {
        const {env, puts} = envStoring('temp/abc');
        const sent = await resultToSend(env, 'g', large);
        expect(sent.s3Key).toEqual('temp/abc');
        expect(sent.code).toEqual(-1);
        expect(sent.stderr[0].text).toContain('stored as temp/abc');
        expect(JSON.stringify(sent).length).toBeLessThan(WEBSOCKET_SIZE_THRESHOLD);
        expect(JSON.parse(puts[0].json).stdout).toEqual(large.stdout);
    });

    it('counts bytes, not characters', async () => {
        const {env, puts} = envStoring('temp/abc');
        const wide = {...small, stdout: [{text: '\u{fffd}'.repeat(WEBSOCKET_SIZE_THRESHOLD / 2)}]};
        expect((await resultToSend(env, 'g', wide)).s3Key).toEqual('temp/abc');
        expect(puts.length).toEqual(1);
    });

    it('reports a large result it could not store, rather than sending it', async () => {
        const {env} = envStoring(undefined);
        const sent = await resultToSend(env, 'g', large);
        expect(sent.s3Key).toBeUndefined();
        expect(sent.code).toEqual(-1);
        expect(sent.okToCache).toBe(false);
        expect(sent.stderr[0].text).toContain('too large to return');
    });
});
