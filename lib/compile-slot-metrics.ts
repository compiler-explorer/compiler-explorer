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

import {CloudWatchClient, type Dimension, PutMetricDataCommand} from '@aws-sdk/client-cloudwatch';

import {awsCredentials} from './aws.js';
import {logger} from './logger.js';
import {Graceful} from './node-graceful.js';
import {PropertyGetter} from './properties.interfaces.js';
import {SlotTimeAccounting} from './slot-time-accounting.js';

export const SLOT_METRICS_NAMESPACE = 'CompilerExplorer';
export const SLOT_BUSY_SECONDS_METRIC = 'CompileSlotBusySeconds';
export const SLOT_AVAILABLE_SECONDS_METRIC = 'CompileSlotAvailableSeconds';

export type PutMetricData = (input: ConstructorParameters<typeof PutMetricDataCommand>[0]) => Promise<unknown>;

const WARN_EVERY_MS = 10 * 60 * 1000;

/**
 * Publishes a SlotTimeAccounting's totals to CloudWatch once per interval, as two Sums. It never publishes a ratio:
 * per-host ratios can't be combined into a fleet figure, whereas sums from any number of hosts can, with
 * `SUM(busy) / SUM(available)`. A failed publish loses that interval's figures and is logged (at most once every ten
 * minutes); it never affects the jobs in the queue.
 */
export class SlotMetricsPublisher {
    private timer: NodeJS.Timeout | undefined;
    private lastWarnMs: number | undefined;
    private suppressedWarnings = 0;

    constructor(
        private readonly accounting: SlotTimeAccounting,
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
                Namespace: SLOT_METRICS_NAMESPACE,
                MetricData: [
                    datum(SLOT_BUSY_SECONDS_METRIC, busySeconds),
                    datum(SLOT_AVAILABLE_SECONDS_METRIC, availableSeconds),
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
            `Failed to publish compile slot metrics: ${e instanceof Error ? e.message : String(e)}${suppressed}`,
        );
        this.lastWarnMs = now;
        this.suppressedWarnings = 0;
    }
}

export function makeCloudWatchPutMetricData(region: string): PutMetricData {
    const client = new CloudWatchClient({
        region,
        credentials: awsCredentials(),
        // One attempt: a metric a minute late is no use, and the next minute's publish is the retry.
        maxAttempts: 1,
        requestHandler: {connectionTimeout: 5000, requestTimeout: 10_000},
    });
    return input => client.send(new PutMetricDataCommand(input));
}

/**
 * The dimensions the slot metrics are published under: the deployment environment (prod, staging, beta, as
 * sentryEnvironment names it in each environment's properties) and the blue-green colour, so each colour's fleet can be
 * read on its own.
 */
export function slotMetricsDimensions(environment: string, instanceColor: string | undefined): Dimension[] {
    return [
        {Name: 'Environment', Value: environment},
        {Name: 'Color', Value: instanceColor || 'none'},
    ];
}

/**
 * Starts publishing the compilation queue's slot metrics if publishCompileSlotMetrics is on, and stops when the process
 * starts shutting down. Called once the server is about to take work, so neither startup nor a discovery-only run
 * (which exits before this) is ever reported. Nothing here may stop the server starting: any problem is logged and the
 * metrics are simply not published.
 */
export function startCompileSlotMetrics(
    ceProps: PropertyGetter,
    awsProps: PropertyGetter,
    slotTime: SlotTimeAccounting,
    appArgs: {instanceColor?: string; env: string[]},
    makePutMetricData: (region: string) => PutMetricData = makeCloudWatchPutMetricData,
): SlotMetricsPublisher | undefined {
    if (!ceProps<boolean>('publishCompileSlotMetrics', false)) return undefined;
    try {
        const region = awsProps<string>('region', '');
        if (!region) {
            logger.warn('publishCompileSlotMetrics is on but no AWS region is configured: not publishing them');
            return undefined;
        }
        const environment = ceProps<string>('sentryEnvironment', '') || appArgs.env.at(-1) || 'unknown';
        const publisher = new SlotMetricsPublisher(
            slotTime,
            makePutMetricData(region),
            slotMetricsDimensions(environment, appArgs.instanceColor),
        );
        logger.info(
            `Publishing compile slot metrics for ${slotTime.slots} slots (Environment=${environment}, ` +
                `Color=${appArgs.instanceColor || 'none'})`,
        );
        publisher.start();
        Graceful.on('exit', () => publisher.stop());
        return publisher;
    } catch (e) {
        logger.warn(`Not publishing compile slot metrics: ${e instanceof Error ? e.message : String(e)}`);
        return undefined;
    }
}
