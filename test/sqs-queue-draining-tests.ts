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

import {SQS} from '@aws-sdk/client-sqs';
import {afterEach, describe, expect, it, vi} from 'vitest';

import {SqsCompilationWorkerMode} from '../lib/compilation/sqs-compilation-queue.js';
import {CompilationEnvironment} from '../lib/compilation-env.js';
import {LocalExecutionEnvironment} from '../lib/execution/base-execution-env.js';
import {BaseExecutionTriple} from '../lib/execution/base-execution-triple.js';
import {
    executionWorkerThreads,
    isAbandoned,
    resultToSend,
    runWorkerLoop,
    SqsExecuteRequester,
    SqsWorkerMode,
    tryOneExecution,
} from '../lib/execution/sqs-execution-queue.js';
import {currentRequestId, withRequestId} from '../lib/logger.js';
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
                return {$metadata: {}, Messages: message ? [{ReceiptHandle: 'handle-1', ...message}] : []};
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

describe('A compilation worker receiving a request too large for the queue', () => {
    it('fetches it from S3 under its request id', async () => {
        const overflow = {type: 's3-overflow', guid: 'g1', requestId: 'an-id', s3Bucket: 'b', s3Key: 'k'};
        const queue = makeCompilationQueue(makeFakeSqs({Body: JSON.stringify(overflow)}));
        let id: string | undefined;
        (queue as any).s3 = {
            getObject: async () => {
                id = currentRequestId();
                return {Body: {transformToString: async () => JSON.stringify({guid: 'g1'})}};
            },
        };

        expect((await queue.pop())?.guid).toEqual('g1');
        expect(id).toEqual('an-id');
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

describe.each([
    ['A compilation worker', makeCompilationQueue],
    ['An execution worker', makeExecutionWorker],
])('%s when the SDK retries its receive', (_, makeQueue) => {
    it('gets the message the retry would otherwise strand until the visibility timeout', async () => {
        // SQS dequeued the message for the first attempt, but its response was lost; the SDK then retries.
        const bodies: string[] = [];
        const requestHandler = {
            handle: async (request: any) => {
                bodies.push(request.body);
                if (bodies.length === 1) throw Object.assign(new Error('socket hang up'), {code: 'ECONNRESET'});
                const body = JSON.stringify({Messages: [{ReceiptHandle: 'h', Body: JSON.stringify({guid: 'g1'})}]});
                return {response: {statusCode: 200, headers: {}, body: Buffer.from(body)}};
            },
        };
        const queue = makeQueue(makeFakeSqs());
        const credentials = {accessKeyId: 'a', secretAccessKey: 's'};
        const sqs = new SQS({region: 'us-east-1', credentials, requestHandler, md5: false});
        (queue as any).sqs = Object.assign(sqs, {deleteMessage: async () => {}});

        expect((await queue.pop())?.guid).toEqual('g1');
        const [first, retry] = bodies.map(body => JSON.parse(body).ReceiveRequestAttemptId);
        expect(first).toBeTruthy();
        expect(retry).toEqual(first);
    });
});

describe('An execution worker thread', () => {
    afterEach(() => {
        vi.restoreAllMocks();
        vi.useRealTimers();
    });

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

    it('runs a message for the limit it asks for, cut to what its requester will still wait', async () => {
        vi.useFakeTimers({now: 1_000_000});
        const limits: number[] = [];
        vi.spyOn(LocalExecutionEnvironment.prototype, 'downloadExecutablePackage').mockImplementation(async () => {
            vi.advanceTimersByTime(1_000);
        });
        vi.spyOn(LocalExecutionEnvironment.prototype, 'execute').mockImplementation(async function (this: any) {
            limits.push(this.timeoutMs);
            return {code: 0, stdout: [], stderr: [], okToCache: true, timedOut: false, execTime: 1} as any;
        });
        vi.spyOn(LocalExecutionEnvironment.prototype, 'cleanup').mockResolvedValue();
        const sender = {isReadyForNewMessages: () => true, send: vi.fn()} as any;
        const environment = {ceProps: makeProps({binaryExecTimeoutMs: 20_000 as any})} as any;
        const pool = {run: async (fn: () => Promise<unknown>) => fn()} as any;
        const run = (sentTimestampMs: number, queueWaitMs?: number) =>
            tryOneExecution(
                {
                    pop: async () => ({
                        guid: 'g',
                        hash: 'h',
                        params: {},
                        timeoutMs: 30_000,
                        queueWaitMs,
                        sentTimestampMs,
                    }),
                } as any,
                environment,
                sender,
                pool,
            );

        await run(Date.now());
        // Queued for 10s: 32.5s wait, less 10s queued, 1s downloading and 1s for the reply.
        await run(Date.now() - 10_000);
        // Queued so long that the download used up the rest of the wait: not run, and nothing sent.
        await run(Date.now() - 32_000);
        // Queued for 10s of a 60s allowance: the whole run is left.
        await run(Date.now() - 10_000, 60_000);
        // Queued for 80s of a 60s allowance: 92.5s wait, less 80s queued, 1s downloading and 1s for the reply.
        await run(Date.now() - 80_000, 60_000);

        expect(limits).toEqual([30_000, 20_500, 30_000, 10_500]);
        expect(sender.send).toHaveBeenCalledTimes(4);
    });

    it('says it is running before it runs, only to a requester that asked, and marks its log lines', async () => {
        const order: string[] = [];
        vi.spyOn(LocalExecutionEnvironment.prototype, 'downloadExecutablePackage').mockResolvedValue();
        vi.spyOn(LocalExecutionEnvironment.prototype, 'execute').mockImplementation(async () => {
            order.push(`execute ${currentRequestId()}`);
            return {code: 0, stdout: [], stderr: [], okToCache: true, timedOut: false, execTime: 1} as any;
        });
        vi.spyOn(LocalExecutionEnvironment.prototype, 'cleanup').mockResolvedValue();
        const sender = {
            isReadyForNewMessages: () => true,
            send: vi.fn(),
            sendStatus: (guid: string, status: any) => order.push(`${guid} ${status.state}`),
        } as any;
        const environment = {ceProps: makeProps({})} as any;
        const pool = {run: async (fn: () => Promise<unknown>) => fn()} as any;
        const run = (guid: string, extra: {wantsStatus?: boolean; requestId?: string}) =>
            tryOneExecution(
                {pop: async () => ({guid, hash: 'h', params: {}, timeoutMs: 1000, ...extra})} as any,
                environment,
                sender,
                pool,
            );

        await run('asked', {wantsStatus: true, requestId: 'an-id'});
        await run('did-not-ask', {});

        expect(order).toEqual(['asked running', 'execute an-id', 'execute did-not-ask']);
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

describe('Abandoned remote executions', () => {
    const sentAt = 1_000_000;
    const message = {guid: 'g', hash: 'h', params: {} as any, sentTimestampMs: sentAt};

    it('drops a message only once its requester has stopped waiting', () => {
        expect(isAbandoned(message, sentAt + 22_500, 22_500)).toBe(false);
        expect(isAbandoned(message, sentAt + 22_501, 22_500)).toBe(true);
    });

    it('runs a message whose send time is unknown', () => {
        expect(isAbandoned({...message, sentTimestampMs: undefined}, sentAt + 999_999, 22_500)).toBe(false);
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
        const sent = await withRequestId('an-id', () => resultToSend(env, 'g', large));
        expect(sent.s3Key).toBeUndefined();
        expect(sent.code).toEqual(-1);
        expect(sent.okToCache).toBe(false);
        expect(sent.stderr[0].text).toContain('too large to return (request id an-id)');
    });
});
