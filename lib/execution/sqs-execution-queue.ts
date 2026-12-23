// Copyright (c) 2024, Compiler Explorer Authors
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

import {SQS} from '@aws-sdk/client-sqs';

import {ExecutionParams, WEBSOCKET_SIZE_THRESHOLD} from '../../types/compilation/compilation.interfaces.js';
import {BasicExecutionResult} from '../../types/execution/execution.interfaces.js';
import {awsCredentials} from '../aws.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {asRequestId, logger, quoteRequestId, withRequestId} from '../logger.js';
import {Graceful} from '../node-graceful.js';
import {PropertyGetter} from '../properties.interfaces.js';
import {SentryCapture} from '../sentry.js';
import {SlotPool} from '../slot-pool.js';
import {getHash, sleep} from '../utils.js';
import {LocalExecutionEnvironment} from './_all.js';
import {BaseExecutionTriple} from './base-execution-triple.js';
import {frameBytes, PersistentEventsSender, remoteExecutionWaitMs, storeInTempCache} from './events-websocket.js';
import {ExecutablePackageCacheMiss} from './execution-env.interfaces.js';
import {getExecutionTriplesForCurrentHost} from './execution-triple.js';

export type RemoteExecutionMessage = {
    guid: string;
    /** The id of the request this run is for, to mark our log lines with. */
    requestId?: string;
    hash: string;
    params: ExecutionParams;
    /** SQS SentTimestamp, so the result sender can tell when the caller stops waiting. */
    sentTimestampMs?: number;
    /** How long the run may take. Requesters from before this field leave it out. */
    timeoutMs?: number;
    /** How long the requester waits for the message to be picked up, on top of the run's own limit. */
    queueWaitMs?: number;
    /** Whether the requester wants to be told when the run starts. Requesters from before this field can't take it. */
    wantsStatus?: boolean;
};

export class SqsExecuteQueueBase {
    protected sqs: SQS;
    protected queue_url: string;

    constructor(props: PropertyGetter, awsProps: PropertyGetter) {
        const region = awsProps<string>('region', '');
        this.sqs = new SQS({region: region, credentials: awsCredentials()});
        this.queue_url = props<string>('execqueue.queue_url', '');
        if (this.queue_url === '') throw new Error('execqueue.queue_url property required');
    }

    getSqsQueueUrl(triple: BaseExecutionTriple) {
        return this.queue_url + '-' + triple.toString() + '.fifo';
    }
}

export class SqsExecuteRequester extends SqsExecuteQueueBase {
    private async sendMsg(url: string, body: string, groupId: string) {
        try {
            return await this.sqs.sendMessage({
                QueueUrl: url,
                MessageBody: body,
                // One group per request: FIFO hands out nothing more from a group while one of its messages is in
                // flight, so a shared group would let a single stranded message stall every execution on the queue.
                MessageGroupId: groupId,
                MessageDeduplicationId: getHash(body),
            });
        } catch (e) {
            logger.error(`Error sending message to queue with URL: ${url}`);
            throw e;
        }
    }

    async push(triple: BaseExecutionTriple, message: RemoteExecutionMessage): Promise<any> {
        const body = JSON.stringify(message);
        const url = this.getSqsQueueUrl(triple);

        return this.sendMsg(url, body, message.guid);
    }

    /** How many executions are waiting to be picked up. */
    async queued(triple: BaseExecutionTriple): Promise<number> {
        const attributes = await this.sqs.getQueueAttributes({
            QueueUrl: this.getSqsQueueUrl(triple),
            AttributeNames: ['ApproximateNumberOfMessages'],
        });
        return Number.parseInt(attributes.Attributes?.ApproximateNumberOfMessages ?? '0', 10);
    }
}

export class SqsWorkerMode extends SqsExecuteQueueBase {
    protected triples: BaseExecutionTriple[];
    private draining = false;

    constructor(props: PropertyGetter, awsProps: PropertyGetter) {
        super(props, awsProps);
        this.triples = getExecutionTriplesForCurrentHost();
    }

    startDraining() {
        this.draining = true;
    }

    isDraining() {
        return this.draining;
    }

    private async receiveMsg(url: string) {
        try {
            const response = await this.sqs.receiveMessage({
                QueueUrl: url,
                MaxNumberOfMessages: 1,
                WaitTimeSeconds: 20, // Long polling - wait up to 20 seconds for a message
                MessageSystemAttributeNames: ['SentTimestamp'],
                // So the SDK's retry of a receive whose response was lost gets the message SQS already dequeued for it,
                // rather than nothing while that message stays invisible for the whole visibility timeout (#10035).
                ReceiveRequestAttemptId: crypto.randomUUID(),
            });
            const attempts = response.$metadata.attempts ?? 1;
            if (attempts > 1) logger.warn(`Received from ${url} after ${attempts} attempts`);
            return response;
        } catch (e) {
            logger.error(`Error retreiving message from queue with URL: ${url}`);
            throw e;
        }
    }

    async pop(): Promise<RemoteExecutionMessage | undefined> {
        const url = this.getSqsQueueUrl(this.triples[0]);

        const queued_messages = await this.receiveMsg(url);

        if (queued_messages.Messages && queued_messages.Messages.length === 1) {
            const queued_message = queued_messages.Messages[0];

            // A long poll that started before shutdown can still be handed a message: put it straight back rather
            // than leave it invisible until the visibility timeout expires.
            if (this.draining) {
                await this.makeVisibleAgain(url, queued_message.ReceiptHandle);
                return undefined;
            }

            try {
                if (queued_message.Body) {
                    const json = queued_message.Body;
                    const parsed = JSON.parse(json) as RemoteExecutionMessage;
                    const sentTimestamp = queued_message.Attributes?.SentTimestamp;
                    if (sentTimestamp) parsed.sentTimestampMs = Number.parseInt(sentTimestamp, 10);
                    return parsed;
                }
                return undefined;
            } finally {
                if (queued_message.ReceiptHandle) {
                    await this.sqs.deleteMessage({
                        QueueUrl: url,
                        ReceiptHandle: queued_message.ReceiptHandle,
                    });
                }
            }
        }

        return undefined;
    }

    private async makeVisibleAgain(url: string, receiptHandle: string | undefined) {
        if (!receiptHandle) return;
        try {
            await this.sqs.changeMessageVisibility({
                QueueUrl: url,
                ReceiptHandle: receiptHandle,
                VisibilityTimeout: 0,
            });
            logger.info('Returned an execution message to the queue while draining');
        } catch (e) {
            logger.error(
                `Failed to return an execution message to the queue while draining: ${e instanceof Error ? e.message : String(e)}`,
            );
        }
    }
}

/** An execution result as sent over the events websocket: either whole, or where to fetch it. */
export type SentExecutionResult = BasicExecutionResult & {s3Key?: string};

/**
 * The result to send for an execution. Over WEBSOCKET_SIZE_THRESHOLD, API Gateway closes the connection rather
 * than refusing the frame, and that connection carries every result this worker has in flight, so a large result
 * is stored and the requester is sent its key instead.
 */
export async function resultToSend(
    compilationEnvironment: CompilationEnvironment,
    guid: string,
    result: BasicExecutionResult,
): Promise<SentExecutionResult> {
    const json = JSON.stringify(result);
    const bytes = frameBytes(json);
    if (bytes <= WEBSOCKET_SIZE_THRESHOLD) return result;

    const s3Key = await storeInTempCache(compilationEnvironment, `${guid}_execution`, json);
    const stub = {
        code: -1,
        stdout: [],
        okToCache: false,
        timedOut: result.timedOut,
        filenameTransform: (f: string) => f,
        execTime: result.execTime,
    };
    // A requester that fetches the stored result never shows this. One too old to know about s3Key shows it
    // as it is, so it says what happened rather than looking like a run that printed nothing.
    if (s3Key)
        return {...stub, stderr: [{text: `The execution's output (${bytes} bytes) was stored as ${s3Key}`}], s3Key};
    return {
        ...stub,
        stderr: [{text: quoteRequestId(`The execution's output (${bytes} bytes) was too large to return`)}],
    };
}

async function sendResultViaWebsocket(
    persistentSender: PersistentEventsSender,
    compilationEnvironment: CompilationEnvironment,
    guid: string,
    result: BasicExecutionResult,
    totalTimeMs?: number,
) {
    try {
        // No deadline: the run was trimmed to fit its requester's wait, and that wait only starts once the request is
        // queued, so a deadline from the SentTimestamp would stop retries while the requester is still listening.
        await persistentSender.send(guid, await resultToSend(compilationEnvironment, guid, result));
        const timingInfo = totalTimeMs !== undefined ? ` (total time: ${totalTimeMs}ms)` : '';
        logger.info(`Successfully sent execution result for ${guid} via WebSocket${timingInfo}`);
    } catch (error) {
        logger.error('WebSocket send error:', error);
    }
}

/** Whether the requester has stopped waiting for this execution, so running it would be for nobody. */
export function isAbandoned(message: RemoteExecutionMessage, nowMs: number, waitMs: number): boolean {
    return message.sentTimestampMs !== undefined && nowMs - message.sentTimestampMs > waitMs;
}

async function doOneExecution(
    queue: SqsWorkerMode,
    compilationEnvironment: CompilationEnvironment,
    persistentSender: PersistentEventsSender,
    executePool: SlotPool,
) {
    if (!persistentSender.isReadyForNewMessages()) {
        logger.debug(
            `Skipping execution message pull - WebSocket not ready or has ${persistentSender.getPendingAckCount()} pending acknowledgments`,
        );
        return;
    }

    const msg = await queue.pop();
    if (!msg?.guid) return;
    await withRequestId(asRequestId(msg.requestId) ?? msg.guid, () =>
        runExecution(msg, compilationEnvironment, persistentSender, executePool),
    );
}

async function runExecution(
    msg: RemoteExecutionMessage,
    compilationEnvironment: CompilationEnvironment,
    persistentSender: PersistentEventsSender,
    executePool: SlotPool,
) {
    // A requester from before timeoutMs doesn't send it, and runs by its own binaryExecTimeoutMs, assumed to be this host's.
    const timeoutMs = msg.timeoutMs ?? compilationEnvironment.ceProps<number>('binaryExecTimeoutMs', 2000);
    const waitMs = remoteExecutionWaitMs(timeoutMs) + (msg.queueWaitMs ?? 0);
    if (isAbandoned(msg, Date.now(), waitMs)) {
        // A worker that falls behind would otherwise spend its time on these while every newer
        // request waits behind them and is abandoned in turn.
        logger.info(`Dropping execution ${msg.guid}: its requester stopped waiting for it`);
        return;
    }
    const startTime = Date.now();
    let executor: LocalExecutionEnvironment | undefined;
    try {
        const localExecutor = new LocalExecutionEnvironment(compilationEnvironment);
        executor = localExecutor;
        const result = await executePool.run(async () => {
            await localExecutor.downloadExecutablePackage(msg.hash);
            // Queueing and the download used some of the requester's wait, so the run gets only what is left,
            // less a second for the reply: a run that used its whole limit would finish after the requester gave up.
            const leftMs =
                msg.sentTimestampMs === undefined ? timeoutMs : msg.sentTimestampMs + waitMs - Date.now() - 1000;
            if (leftMs <= 0) return undefined;
            if (msg.wantsStatus) persistentSender.sendStatus(msg.guid, {state: 'running'});
            localExecutor.setTimeoutMs(Math.min(timeoutMs, leftMs));
            return await localExecutor.execute(msg.params);
        });
        if (result === undefined) {
            logger.info(`Dropping execution ${msg.guid}: its requester stopped waiting during the download`);
            return;
        }

        const endTime = Date.now();
        const duration = endTime - startTime;

        await sendResultViaWebsocket(persistentSender, compilationEnvironment, msg.guid, result, duration);
    } catch (e) {
        logger.error(`Execution ${msg.guid} failed`, e);
        // Nobody would read the error, and the worker takes no new work until its send is acknowledged.
        if (isAbandoned(msg, Date.now(), waitMs)) return;

        const endTime = Date.now();
        const duration = endTime - startTime;

        await sendResultViaWebsocket(
            persistentSender,
            compilationEnvironment,
            msg.guid,
            {
                code: -1,
                stderr: [
                    {
                        text: quoteRequestId(
                            e instanceof ExecutablePackageCacheMiss
                                ? 'The program to run was not found in storage'
                                : 'Internal error when remotely executing',
                        ),
                    },
                ],
                stdout: [],
                okToCache: false,
                timedOut: false,
                filenameTransform: f => f,
                execTime: 0,
            },
            duration,
        );
    } finally {
        await executor?.cleanup();
    }
}

// How long a worker thread backs off after an error, so a persistently failing queue is not hammered.
const WORKER_ERROR_BACKOFF_MS = 5000;

// Runs one pass of the worker loop and returns false if it threw, so the loop keeps going and can back off.
export async function tryOneExecution(
    queue: SqsWorkerMode,
    compilationEnvironment: CompilationEnvironment,
    persistentSender: PersistentEventsSender,
    executePool: SlotPool,
): Promise<boolean> {
    try {
        await doOneExecution(queue, compilationEnvironment, persistentSender, executePool);
        return true;
    } catch (error) {
        logger.error('Error in execution worker thread:', error);
        SentryCapture(error, 'execution worker thread error');
        return false;
    }
}

export async function runWorkerLoop(
    queue: SqsWorkerMode,
    startDelayMs: number,
    runOnePass: () => Promise<boolean>,
): Promise<void> {
    await sleep(startDelayMs);
    while (!queue.isDraining()) {
        const ok = await runOnePass();
        if (!ok && queue.isDraining()) break;
        await sleep(ok ? 100 : WORKER_ERROR_BACKOFF_MS);
    }
}

export function executionWorkerThreads(ceProps: PropertyGetter): number {
    const numThreads = ceProps<number>('execqueue.worker_threads', 2);
    if (!Number.isInteger(numThreads) || numThreads < 1)
        throw new Error(`execqueue.worker_threads must be a positive whole number, not ${numThreads}`);
    return numThreads;
}

export function startExecutionWorkerThread(
    ceProps: PropertyGetter,
    awsProps: PropertyGetter,
    compilationEnvironment: CompilationEnvironment,
    executePool: SlotPool,
): () => boolean {
    const queue = new SqsWorkerMode(ceProps, awsProps);

    // Create persistent WebSocket sender (execution workers don't require acknowledgments)
    const persistentSender = new PersistentEventsSender(compilationEnvironment.ceProps, false);

    // How many executions run at the same time.
    // Note: With WaitTimeSeconds=20, the receiveMessage call will wait up to 20 seconds
    // for a message to arrive. The 100ms sleep only applies between successful message
    // processing, providing immediate response when messages are available.
    const numThreads = executionWorkerThreads(ceProps);
    const threads = Array.from({length: numThreads}, (_, i) =>
        runWorkerLoop(queue, 1500 + i * 30, () =>
            tryOneExecution(queue, compilationEnvironment, persistentSender, executePool),
        ),
    );

    // Exiting with a receive still open can strand a message SQS has already handed to it, so let the open receives
    // and running executions finish first. Graceful bounds how long this may take.
    Graceful.on('exit', async () => {
        logger.info('Draining execution worker - finishing open receives and running executions');
        queue.startDraining();
        await Promise.allSettled(threads);
        logger.info('Execution worker drained - closing persistent WebSocket connection');
        await persistentSender.close();
    });

    return () => !persistentSender.hasFailedPermanently();
}
