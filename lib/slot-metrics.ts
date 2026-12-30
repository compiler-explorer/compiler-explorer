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
import type {SlotPool} from './slot-pool.js';

export const SLOT_METRICS_NAMESPACE = 'CompilerExplorer';
export const SLOT_BUSY_SECONDS_METRIC = 'SlotBusySeconds';
export const SLOT_AVAILABLE_SECONDS_METRIC = 'SlotAvailableSeconds';

export type MeasuredPool = Pick<SlotPool, 'name' | 'slotTime'>;

export type PutMetricData = (input: ConstructorParameters<typeof PutMetricDataCommand>[0]) => Promise<unknown>;

const WARN_EVERY_MS = 10 * 60 * 1000;

/**
 * Publishes each slot pool's totals to CloudWatch once per interval, as two Sums per pool, told apart by a Pool
 * dimension. It never publishes a ratio:
 * per-host ratios can't be combined into a fleet figure, whereas sums from any number of hosts can, with
 * `SUM(busy) / SUM(available)`. A failed publish loses that interval's figures and is logged (at most once every ten
 * minutes); it never affects the jobs in the queue.
 */
export class SlotMetricsPublisher {
    private timer: NodeJS.Timeout | undefined;
    private lastWarnMs: number | undefined;
    private suppressedWarnings = 0;

    constructor(
        private readonly pools: MeasuredPool[],
        private readonly putMetricData: PutMetricData,
        private readonly dimensions: Dimension[],
        private readonly intervalMs = 60_000,
        private readonly wallClock: () => number = Date.now,
    ) {}

    start() {
        if (this.timer) return;
        // Starts a fresh interval, so time before publishing began is never reported.
        for (const pool of this.pools) pool.slotTime.takeInterval();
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
            const wallNow = this.wallClock();
            const metricData = this.pools.flatMap(pool => {
                const {busySeconds, availableSeconds, elapsedMs} = pool.slotTime.takeInterval();
                // Nothing to report until some time has passed.
                if (availableSeconds <= 0) return [];
                // A pool's two values share a timestamp, the middle of the interval they cover, so they always fall
                // in the same CloudWatch period as each other.
                const timestamp = new Date(wallNow - elapsedMs / 2);
                const dimensions = [...this.dimensions, {Name: 'Pool', Value: pool.name}];
                const datum = (name: string, value: number) => ({
                    MetricName: name,
                    Dimensions: dimensions,
                    Timestamp: timestamp,
                    Value: value,
                    Unit: 'Seconds' as const,
                });
                return [
                    datum(SLOT_BUSY_SECONDS_METRIC, busySeconds),
                    datum(SLOT_AVAILABLE_SECONDS_METRIC, availableSeconds),
                ];
            });
            if (metricData.length === 0) return;
            await this.putMetricData({Namespace: SLOT_METRICS_NAMESPACE, MetricData: metricData});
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
        logger.warn(`Failed to publish slot metrics: ${e instanceof Error ? e.message : String(e)}${suppressed}`);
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
 * The dimensions every slot metric is published under: the deployment environment, from metricsEnvironment in that
 * environment's properties, and the blue-green colour, so each colour's fleet can be read on its own. The publisher adds
 * the Pool dimension per pool.
 */
export function slotMetricsDimensions(environment: string, instanceColor: string): Dimension[] {
    return [
        {Name: 'Environment', Value: environment},
        {Name: 'Color', Value: instanceColor},
    ];
}

/**
 * Starts publishing the slot metrics of the pools named in slotMetricsPools, and stops when the process starts
 * shutting down. With it empty, nothing is published. Called once the server is about to take work, so neither startup
 * nor a discovery-only run (which exits before this) is ever reported. Configuration it needs but doesn't have is a
 * startup error, and so is naming a pool this process doesn't run; only failures while publishing are caught.
 */
export function startSlotMetrics(
    ceProps: PropertyGetter,
    awsProps: PropertyGetter,
    runningPools: MeasuredPool[],
    appArgs: {instanceColor?: string},
    makePutMetricData: (region: string) => PutMetricData = makeCloudWatchPutMetricData,
): SlotMetricsPublisher | undefined {
    const poolNames = ceProps<string>('slotMetricsPools', '')
        .split(',')
        .map(name => name.trim())
        .filter(name => name !== '');
    if (poolNames.length === 0) return undefined;
    const pools = poolNames.map(name => {
        const pool = runningPools.find(running => running.name === name);
        if (!pool) {
            throw new Error(
                `Configuration error: slotMetricsPools names '${name}', but this process runs only ` +
                    `[${runningPools.map(running => running.name).join(', ')}]`,
            );
        }
        return pool;
    });
    const environment = ceProps<string>('metricsEnvironment', '');
    if (!environment) {
        throw new Error('Configuration error: metricsEnvironment is required when slotMetricsPools is set');
    }
    const region = awsProps<string>('region', '');
    if (!region) {
        throw new Error('Configuration error: the AWS region is required when slotMetricsPools is set');
    }
    const color = appArgs.instanceColor;
    if (!color) {
        throw new Error('Configuration error: --instance-color is required when slotMetricsPools is set');
    }
    const publisher = new SlotMetricsPublisher(
        pools,
        makePutMetricData(region),
        slotMetricsDimensions(environment, color),
    );
    logger.info(
        `Publishing slot metrics for ${pools.map(pool => `${pool.name} (${pool.slotTime.slots} slots)`).join(', ')} ` +
            `(Environment=${environment}, Color=${color})`,
    );
    publisher.start();
    Graceful.on('exit', () => publisher.stop());
    return publisher;
}
