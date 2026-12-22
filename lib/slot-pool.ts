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

import {default as Queue} from 'p-queue';

import {SlotTimeAccounting} from './slot-time-accounting.js';

export type SlotPoolName = 'compile' | 'execute';

/**
 * A fixed number of slots that jobs run in, at most one job per slot, with the time each slot is busy accounted for
 * the slot metrics. `compile` is CompilationQueue's (maxConcurrentCompiles), which compilations, local executions,
 * formatting and the health check run in; `execute` is the SQS execution worker's (execqueue.worker_threads).
 */
export class SlotPool {
    readonly slotTime: SlotTimeAccounting;
    private readonly queue: Queue;

    constructor(
        readonly name: SlotPoolName,
        concurrency: number,
        timeout?: number,
        now?: () => number,
    ) {
        this.queue = new Queue({concurrency, timeout});
        this.slotTime = new SlotTimeAccounting(concurrency, now);
    }

    get pending() {
        return this.queue.pending;
    }

    get size() {
        return this.queue.size;
    }

    /**
     * Runs a job when a slot is free. The slot is busy from when the job starts until p-queue gives it back: when the
     * job settles, or when the timeout aborts it (it may run on, but no longer holds the slot). Released here rather
     * than from the promise add() returns, which settles only after p-queue has started the next job. The promise
     * returned is p-queue's own, so a caller that drops a rejection still gets an unhandled rejection.
     */
    run<Result>(job: () => PromiseLike<Result> | Result, priority = 0): Promise<Result> {
        return this.queue.add(
            ({signal}) => {
                const slotToken = this.slotTime.start();
                const releaseSlot = () => this.slotTime.finish(slotToken);
                signal?.addEventListener('abort', releaseSlot, {once: true});
                let result: PromiseLike<Result> | Result;
                try {
                    result = job();
                } catch (e) {
                    releaseSlot();
                    throw e;
                }
                Promise.resolve(result).then(releaseSlot, releaseSlot);
                return result;
            },
            {priority},
        ) as Promise<Result>;
    }
}
