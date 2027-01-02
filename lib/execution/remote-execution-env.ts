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

import {Gauge} from '@prometheus-io/client';

import {ExecutionParams, RequestStatus} from '../../types/compilation/compilation.interfaces.js';
import {BasicExecutionResult, ExecutableExecutionOptions} from '../../types/execution/execution.interfaces.js';
import {currentCancelSignal} from '../cancellation.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {currentRequestId, logger, quoteRequestId} from '../logger.js';
import * as utils from '../utils.js';
import {BaseExecutionTriple} from './base-execution-triple.js';
import {EventsWsWaiter, RemoteExecutionTimeoutError} from './events-websocket.js';
import {IExecutionEnvironment} from './execution-env.interfaces.js';
import {RemoteExecutionQuery} from './execution-query.js';
import {SentExecutionResult, SqsExecuteRequester} from './sqs-execution-queue.js';

/** What to tell the user when no result came back: no host picked the request up, or the run took too long. */
export const remoteExecutionTimeoutMessage =
    'No execution host returned a result in time. Please try again shortly; if it keeps happening, ' +
    'the program may be taking too long.';

/** What to tell the user when the queue for the benchmark hosts is too long to join. */
export const remoteExecutionBusyMessage = 'The benchmark hosts are busy. Please try again shortly.';

class RemoteExecutionBusyError extends Error {}

const remoteExecutionsWaiting = new Gauge({
    name: 'ce_remote_executions_waiting',
    help: 'Remote executions this node has started and is still waiting on a result for',
});

/** Calls `listener` with a remote execution's latest status at once, and again each time it changes. */
export type WatchStatus = (listener: (status: RequestStatus) => void) => void;

/** A remote execution under way. `result` never rejects; `cancel` settles it with an error result. */
export type RemoteExecution = {
    result: Promise<BasicExecutionResult>;
    cancel: () => void;
    watch: WatchStatus;
};

export class RemoteExecutionEnvironment implements IExecutionEnvironment {
    private readonly packageHash: string;
    private readonly triple: BaseExecutionTriple;
    private readonly execQueue: SqsExecuteRequester;
    private readonly guid: string;
    private readonly environment: CompilationEnvironment;
    private readonly timeoutMs: number;
    private readonly queueWaitMs: number;
    private readonly maxQueued: number;

    constructor(environment: CompilationEnvironment, triple: BaseExecutionTriple, executablePackageHash: string) {
        this.environment = environment;
        this.triple = triple;
        const ceProps = environment.ceProps;
        const binaryExecTimeoutMs = ceProps<number>('binaryExecTimeoutMs', 10000);
        const isBenchmark = triple.specialty === RemoteExecutionQuery.configuredBenchmarkSpecialty(ceProps);
        this.timeoutMs = isBenchmark
            ? ceProps<number>('benchmarkExecTimeoutMs', binaryExecTimeoutMs)
            : binaryExecTimeoutMs;
        this.queueWaitMs = isBenchmark ? ceProps<number>('benchmarkQueueWaitMs', 0) : 0;
        this.maxQueued = isBenchmark ? ceProps<number>('benchmarkMaxQueued', 0) : 0;
        this.guid = crypto.randomUUID();
        this.packageHash = executablePackageHash;
        this.execQueue = new SqsExecuteRequester(environment.ceProps, environment.awsProps);

        logger.info(
            `RemoteExecutionEnvironment with ${triple.toString()} and ${executablePackageHash} - guid ${this.guid}`,
        );
    }

    async downloadExecutablePackage(hash: string): Promise<void> {
        throw new Error('Method not implemented.');
    }

    async cleanup(): Promise<void> {}

    private async queueRemoteExecution(params: ExecutionParams) {
        await this.execQueue.push(this.triple, {
            guid: this.guid,
            requestId: currentRequestId(),
            hash: this.packageHash,
            params: params,
            timeoutMs: this.timeoutMs,
            queueWaitMs: this.queueWaitMs,
            wantsStatus: true,
        });
    }

    /**
     * Queue the execution and return at once, leaving the wait to the caller. It listens for the result before it
     * queues the job, so a fast worker's answer is not missed. Whoever started it need not stay: the socket is
     * closed and the wait counted out when the result settles, whether or not anyone is still awaiting it.
     */
    async start(params: ExecutionParams): Promise<RemoteExecution> {
        const startTime = process.hrtime.bigint();
        const waiter = new EventsWsWaiter(this.environment.ceProps, this.timeoutMs + this.queueWaitMs);
        let settle!: (result: BasicExecutionResult) => void;
        const result = new Promise<BasicExecutionResult>(resolve => {
            settle = resolve;
        });
        let settled = false;
        let status: RequestStatus | undefined;
        const listeners: ((status: RequestStatus) => void)[] = [];
        const report = (newStatus: RequestStatus) => {
            if (settled) return;
            status = newStatus;
            for (const listener of listeners) listener(newStatus);
        };
        waiter.onStatus = report;
        const watch: WatchStatus = listener => {
            if (settled) return;
            listeners.push(listener);
            if (status) listener(status);
        };
        const finish = (outcome: BasicExecutionResult) => {
            if (settled) return;
            settled = true;
            cancelSignal?.removeEventListener('abort', cancel);
            listeners.length = 0;
            remoteExecutionsWaiting.dec();
            waiter.close().catch(() => {});
            settle(outcome);
        };
        const fail = (e: unknown) => {
            if (settled) return;
            logger.warn(`Remote execution ${this.guid} failed: ${e instanceof Error ? e.message : String(e)}`);
            finish(this.failureResult(e));
        };
        // Closing the socket leaves the waiter's own promise pending for good, so cancelling settles ours.
        const cancel = () => fail(new Error('Remote execution cancelled'));
        const cancelSignal = currentCancelSignal();
        cancelSignal?.addEventListener('abort', cancel, {once: true});

        remoteExecutionsWaiting.inc();
        try {
            const queueDepth = this.execQueue.queued(this.triple);
            // Counting is only needed to turn runs away. Otherwise it is only for the status, and must not fail the run.
            queueDepth.catch(() => {});
            if (this.maxQueued > 0 && (await queueDepth) >= this.maxQueued) {
                throw new RemoteExecutionBusyError();
            }
            await waiter.subscribe(this.guid);

            cancelSignal?.throwIfAborted();
            await this.queueRemoteExecution(params);
            // A fast host may already have said it is running.
            queueDepth.then(
                depth => !status && report({state: 'waiting-for-host', queueDepth: depth}),
                error => {
                    logger.warn(`Failed to count the queue for remote execution ${this.guid}:`, error);
                    if (!status) report({state: 'waiting-for-host'});
                },
            );

            // Asked for after the push: the wait is timed from the moment it is asked for. The result itself was
            // being listened for since subscribe(), so a fast worker's answer is already there to be had.
            waiter
                .data()
                .then(async data => {
                    const stored = await this.fetchStoredResult(data);
                    // change time to include overhead like SQS, WS, network etc
                    const endTime = process.hrtime.bigint();
                    stored.processExecutionResultTime = utils.deltaTimeNanoToMili(startTime, endTime) - stored.execTime;
                    finish(stored);
                })
                .catch(fail);
        } catch (e) {
            fail(e);
        }
        return {result, cancel, watch};
    }

    async execute(params: ExecutionParams): Promise<BasicExecutionResult> {
        return await (await this.start(params)).result;
    }

    private failureResult(e: unknown): BasicExecutionResult {
        let message = quoteRequestId(
            e instanceof RemoteExecutionTimeoutError
                ? remoteExecutionTimeoutMessage
                : 'Internal error while trying to remotely execute',
        );
        if (e instanceof RemoteExecutionBusyError) message = remoteExecutionBusyMessage;
        return {
            code: -1,
            stdout: [],
            stderr: [{text: message}],
            timedOut: false,
            execTime: 0,
            okToCache: false,
            filenameTransform: f => f,
        };
    }

    /** A worker sends the key of a result too large for the websocket rather than the result itself. */
    private async fetchStoredResult(result: SentExecutionResult): Promise<BasicExecutionResult> {
        if (!result.s3Key) return result;
        const stored = await this.environment.tempCacheGet(result.s3Key);
        if (stored === undefined) throw new Error(`Remote execution result ${result.s3Key} could not be fetched`);
        return JSON.parse(stored) as BasicExecutionResult;
    }

    async execBinary(
        executable: string,
        executeParameters: ExecutableExecutionOptions,
        homeDir: string,
        extraConfiguration?: any,
    ): Promise<BasicExecutionResult> {
        throw new Error('Method not implemented.');
    }
}
