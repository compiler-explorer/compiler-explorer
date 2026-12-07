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

import {ExecutionParams} from '../../types/compilation/compilation.interfaces.js';
import {BasicExecutionResult, ExecutableExecutionOptions} from '../../types/execution/execution.interfaces.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {logger} from '../logger.js';
import {PropertyGetter} from '../properties.interfaces.js';
import * as utils from '../utils.js';
import {BaseExecutionTriple} from './base-execution-triple.js';
import {EventsWsWaiter, REMOTE_RESULT_SLACK_MS, RemoteExecutionTimeoutError} from './events-websocket.js';
import {IExecutionEnvironment} from './execution-env.interfaces.js';
import {RemoteExecutionQuery} from './execution-query.js';
import {SentExecutionResult, SqsExecuteRequester} from './sqs-execution-queue.js';

/** What to tell the user when no result came back: no host picked the request up, or the run took too long. */
export const remoteExecutionTimeoutMessage =
    'No execution host returned a result in time. Please try again shortly; if it keeps happening, ' +
    'the program may be taking too long.';

// The benchmark hosts run one benchmark at a time, so a benchmark can wait a few seconds for one to finish. One that
// waits longer is cut short by the host, which gives it only the time this wait leaves.
const BENCHMARK_RESULT_SLACK_MS = 5000;

export type RemoteExecutionLimits = {
    /** How long the run itself may take; the worker holds it to its own execqueue.max_exec_timeout_ms. */
    timeoutMs: number;
    /** How long the requester waits for the result, counted from when it queues the execution. */
    waitMs: number;
};

/** Benchmarks sent to the benchmark hosts get benchmarkExecTimeoutMs; everything else gets binaryExecTimeoutMs. */
export function remoteExecutionLimits(ceProps: PropertyGetter, triple: BaseExecutionTriple): RemoteExecutionLimits {
    const benchmarkSpecialty = RemoteExecutionQuery.configuredBenchmarkSpecialty(ceProps);
    if (benchmarkSpecialty !== undefined && triple.specialty === benchmarkSpecialty) {
        const timeoutMs = RemoteExecutionQuery.benchmarkExecTimeoutMs(ceProps);
        return {timeoutMs, waitMs: timeoutMs + BENCHMARK_RESULT_SLACK_MS};
    }
    const timeoutMs = ceProps<number>('binaryExecTimeoutMs', 10000);
    return {timeoutMs, waitMs: timeoutMs + REMOTE_RESULT_SLACK_MS};
}

export class RemoteExecutionEnvironment implements IExecutionEnvironment {
    private packageHash: string;
    private triple: BaseExecutionTriple;
    private execQueue: SqsExecuteRequester;
    private guid: string;
    private environment: CompilationEnvironment;
    private limits: RemoteExecutionLimits;

    constructor(environment: CompilationEnvironment, triple: BaseExecutionTriple, executablePackageHash: string) {
        this.environment = environment;
        this.triple = triple;
        this.limits = remoteExecutionLimits(environment.ceProps, triple);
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
            hash: this.packageHash,
            params: params,
            timeoutMs: this.limits.timeoutMs,
            waitMs: this.limits.waitMs,
        });
    }

    async execute(params: ExecutionParams): Promise<BasicExecutionResult> {
        const startTime = process.hrtime.bigint();
        const waiter = new EventsWsWaiter(this.environment.ceProps, this.limits.waitMs);
        try {
            await waiter.subscribe(this.guid);

            await this.queueRemoteExecution(params);

            const result = await this.fetchStoredResult(await waiter.data());

            await waiter.close();

            const endTime = process.hrtime.bigint();

            // change time to include overhead like SQS, WS, network etc
            result.processExecutionResultTime = utils.deltaTimeNanoToMili(startTime, endTime) - result.execTime;

            return result;
        } catch (e) {
            logger.warn(`Remote execution ${this.guid} failed: ${e instanceof Error ? e.message : String(e)}`);
            waiter.close();

            const message =
                e instanceof RemoteExecutionTimeoutError
                    ? remoteExecutionTimeoutMessage
                    : 'Internal error while trying to remotely execute';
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
