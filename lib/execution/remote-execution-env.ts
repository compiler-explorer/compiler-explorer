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
import * as utils from '../utils.js';
import {BaseExecutionTriple, ExecutionSpecialty} from './base-execution-triple.js';
import {EventsWsWaiter, RemoteExecutionTimeoutError} from './events-websocket.js';
import {IExecutionEnvironment} from './execution-env.interfaces.js';
import {SentExecutionResult, SqsExecuteRequester} from './sqs-execution-queue.js';

/**
 * What to tell the user when no result came back. The benchmark hosts start from zero on demand, so for those
 * the likeliest cause is that none is up yet, and trying again shortly will work.
 */
export function remoteExecutionTimeoutMessage(triple: BaseExecutionTriple): string {
    if (triple.specialty === ExecutionSpecialty.profile) {
        return (
            'No result came back from the benchmark hosts in time. They are started on demand, so one may still be ' +
            'starting: please try again in a minute or two. If it keeps happening, the benchmark may be too slow.'
        );
    }
    return 'The remote execution host did not return a result in time. Please try again shortly.';
}

export class RemoteExecutionEnvironment implements IExecutionEnvironment {
    private packageHash: string;
    private triple: BaseExecutionTriple;
    private execQueue: SqsExecuteRequester;
    private guid: string;
    private environment: CompilationEnvironment;

    constructor(environment: CompilationEnvironment, triple: BaseExecutionTriple, executablePackageHash: string) {
        this.environment = environment;
        this.triple = triple;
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
        });
    }

    async execute(params: ExecutionParams): Promise<BasicExecutionResult> {
        const startTime = process.hrtime.bigint();
        const waiter = new EventsWsWaiter(this.environment.ceProps);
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
                    ? remoteExecutionTimeoutMessage(this.triple)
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
