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

import {performance} from 'node:perf_hooks';

import {CloudWatchClient, type Dimension, PutMetricDataCommand} from '@aws-sdk/client-cloudwatch';

import {awsCredentials} from '../aws.js';
import {logger} from '../logger.js';

export const BUSY_METRICS_NAMESPACE = 'CompilerExplorer';
export const BUSY_THREAD_SECONDS_METRIC = 'CompileWorkerBusyThreadSeconds';
export const AVAILABLE_THREAD_SECONDS_METRIC = 'CompileWorkerAvailableThreadSeconds';

export type IntervalTotals = {
    busySeconds: number;
    availableSeconds: number;
    elapsedMs: number;
};

/**
 * Accumulates how long each compilation worker thread spends busy, interval by interval, for a fleet-wide
 * `SUM(busy) / SUM(available)` utilisation figure.
 *
 * A thread counts as busy from the moment it picks up a message (queue.pop() handed it a request) until it has sent
 * the result, or the error result, including waiting for the router to acknowledge it when acknowledgements are on.
 * That is the whole time a request keeps the thread from taking another. A request dropped for waiting too long in
 * the queue is busy only for the moment it takes to drop. Waiting for a message, the poll interval between messages,
 * and waiting because the persistent sender isn't ready for new messages all count as idle: no request holds the
 * thread then, even though it isn't taking one.
 *
 * Time is measured, not sampled, and lands in the interval it happened in: when an interval is taken, a thread still
 * busy is credited with its time so far, and the rest goes to the next interval.
 */
export class BusyTimeAccounting {
    private readonly busySince: (number | undefined)[];
    private busyMs = 0;
    private intervalStartMs: number;

    constructor(
        readonly numThreads: number,
        private readonly now: () => number = () => performance.now(),
    ) {
        this.busySince = new Array(numThreads).fill(undefined);
        this.intervalStartMs = now();
    }

    markBusy(thread: number) {
        if (this.busySince[thread] === undefined) this.busySince[thread] = this.now();
    }

    markIdle(thread: number) {
        const since = this.busySince[thread];
        if (since === undefined) return;
        this.busyMs += Math.max(0, this.now() - since);
        this.busySince[thread] = undefined;
    }

    /** Closes the current interval and returns its totals; the next interval starts at the same instant. */
    takeInterval(): IntervalTotals {
        const now = this.now();
        for (let thread = 0; thread < this.busySince.length; thread++) {
            const since = this.busySince[thread];
            if (since === undefined) continue;
            this.busyMs += Math.max(0, now - since);
            this.busySince[thread] = now;
        }
        const elapsedMs = Math.max(0, now - this.intervalStartMs);
        const totals = {
            busySeconds: this.busyMs / 1000,
            availableSeconds: (this.numThreads * elapsedMs) / 1000,
            elapsedMs,
        };
        this.busyMs = 0;
        this.intervalStartMs = now;
        return totals;
    }
}

export type PutMetricData = (input: ConstructorParameters<typeof PutMetricDataCommand>[0]) => Promise<unknown>;

const WARN_EVERY_MS = 10 * 60 * 1000;

/**
 * Publishes a BusyTimeAccounting's totals to CloudWatch once per interval, as two Sums. It never publishes a ratio:
 * per-host ratios can't be combined into a fleet figure, whereas sums from any number of hosts can, with
 * `SUM(busy) / SUM(available)`. A failed publish loses that interval's figures and is logged (at most once every ten
 * minutes); it never reaches the compilation threads.
 */
export class BusyMetricsPublisher {
    private timer: NodeJS.Timeout | undefined;
    private lastWarnMs: number | undefined;
    private suppressedWarnings = 0;

    constructor(
        private readonly accounting: BusyTimeAccounting,
        private readonly putMetricData: PutMetricData,
        private readonly dimensions: Dimension[],
        private readonly intervalMs = 60_000,
        private readonly wallClock: () => number = Date.now,
    ) {}

    start() {
        if (this.timer) return;
        // Starts a fresh interval, so time before publishing began is never reported.
        this.accounting.takeInterval();
        this.timer = setInterval(() => void this.publish(), this.intervalMs);
        this.timer.unref();
    }

    /** Stops publishing. The interval in progress is discarded rather than published. */
    stop() {
        if (this.timer) clearInterval(this.timer);
        this.timer = undefined;
    }

    async publish() {
        try {
            const {busySeconds, availableSeconds, elapsedMs} = this.accounting.takeInterval();
            if (availableSeconds <= 0) return;
            // Both values share a timestamp, the middle of the interval they cover, so they always fall in the same
            // CloudWatch period as each other.
            const timestamp = new Date(this.wallClock() - elapsedMs / 2);
            const datum = (name: string, value: number) => ({
                MetricName: name,
                Dimensions: this.dimensions,
                Timestamp: timestamp,
                Value: value,
                Unit: 'Seconds' as const,
            });
            await this.putMetricData({
                Namespace: BUSY_METRICS_NAMESPACE,
                MetricData: [
                    datum(BUSY_THREAD_SECONDS_METRIC, busySeconds),
                    datum(AVAILABLE_THREAD_SECONDS_METRIC, availableSeconds),
                ],
            });
        } catch (e) {
            this.warn(e);
        }
    }

    private warn(e: unknown) {
        const now = this.wallClock();
        if (this.lastWarnMs !== undefined && now - this.lastWarnMs < WARN_EVERY_MS) {
            this.suppressedWarnings++;
            return;
        }
        const suppressed = this.suppressedWarnings ? ` (${this.suppressedWarnings} more failures not logged)` : '';
        logger.warn(
            `Failed to publish compilation worker busy metrics: ${e instanceof Error ? e.message : String(e)}${suppressed}`,
        );
        this.lastWarnMs = now;
        this.suppressedWarnings = 0;
    }
}

export function makeCloudWatchPutMetricData(region: string): PutMetricData {
    const client = new CloudWatchClient({
        region,
        credentials: awsCredentials(),
        requestHandler: {connectionTimeout: 5000, requestTimeout: 10_000},
    });
    return input => client.send(new PutMetricDataCommand(input));
}

/**
 * The dimensions the busy metrics are published under: the deployment environment (prod, staging, beta, as
 * sentryEnvironment names it in each environment's properties) and the blue-green colour, so each colour's fleet can be
 * read on its own.
 */
export function busyMetricsDimensions(environment: string, instanceColor: string | undefined): Dimension[] {
    return [
        {Name: 'Environment', Value: environment},
        {Name: 'Color', Value: instanceColor || 'none'},
    ];
}
