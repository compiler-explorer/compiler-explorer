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

import {logger} from '../lib/logger.js';
import {Graceful} from '../lib/node-graceful.js';
import {
    SLOT_AVAILABLE_SECONDS_METRIC,
    SLOT_BUSY_SECONDS_METRIC,
    SLOT_METRICS_NAMESPACE,
    SlotMetricsPublisher,
    slotMetricsDimensions,
    startSlotMetrics,
} from '../lib/slot-metrics.js';
import {SlotTimeAccounting} from '../lib/slot-time-accounting.js';

function fakeClock(startMs = 1000) {
    let nowMs = startMs;
    return {
        now: () => nowMs,
        advance: (ms: number) => {
            nowMs += ms;
        },
    };
}

describe('Compile slot time accounting', () => {
    it('reports an idle interval as zero busy, with available from the real elapsed time', () => {
        const clock = fakeClock();
        const accounting = new SlotTimeAccounting(3, clock.now);
        clock.advance(61_500);
        expect(accounting.takeInterval()).toEqual({busySeconds: 0, availableSeconds: 3 * 61.5, elapsedMs: 61_500});
        clock.advance(59_000);
        expect(accounting.takeInterval()).toEqual({busySeconds: 0, availableSeconds: 3 * 59, elapsedMs: 59_000});
    });

    it('counts a job that finishes within the interval', () => {
        const clock = fakeClock();
        const accounting = new SlotTimeAccounting(2, clock.now);
        clock.advance(10_000);
        const job = accounting.start();
        clock.advance(14_000);
        accounting.finish(job);
        clock.advance(36_000);
        expect(accounting.takeInterval()).toEqual({busySeconds: 14, availableSeconds: 120, elapsedMs: 60_000});
    });

    it('splits a job spanning an interval boundary between the two intervals', () => {
        const clock = fakeClock();
        const accounting = new SlotTimeAccounting(1, clock.now);
        clock.advance(50_000);
        const job = accounting.start();
        clock.advance(10_000);
        expect(accounting.takeInterval().busySeconds).toBe(10);
        clock.advance(4_000);
        accounting.finish(job);
        clock.advance(56_000);
        expect(accounting.takeInterval().busySeconds).toBe(4);
    });

    it('credits a job covering whole intervals to each of them', () => {
        const clock = fakeClock();
        const accounting = new SlotTimeAccounting(1, clock.now);
        clock.advance(30_000);
        const job = accounting.start();
        clock.advance(30_000);
        expect(accounting.takeInterval()).toEqual({busySeconds: 30, availableSeconds: 60, elapsedMs: 60_000});
        clock.advance(60_000);
        expect(accounting.takeInterval()).toEqual({busySeconds: 60, availableSeconds: 60, elapsedMs: 60_000});
        clock.advance(5_000);
        accounting.finish(job);
        clock.advance(55_000);
        expect(accounting.takeInterval().busySeconds).toBe(5);
    });

    it('adds up several slots, including overlapping and back-to-back jobs', () => {
        const clock = fakeClock();
        const accounting = new SlotTimeAccounting(3, clock.now);
        const a = accounting.start();
        const b = accounting.start();
        clock.advance(2_000);
        accounting.finish(a);
        const c = accounting.start();
        clock.advance(3_000);
        accounting.finish(c);
        accounting.finish(b);
        accounting.start();
        clock.advance(55_000);
        // a: 2s, c: 3s, b: 5s, and the last job still running: 55s so far.
        expect(accounting.takeInterval()).toEqual({busySeconds: 65, availableSeconds: 180, elapsedMs: 60_000});
    });

    it('ignores finishing a job twice', () => {
        const clock = fakeClock();
        const accounting = new SlotTimeAccounting(1, clock.now);
        const job = accounting.start();
        clock.advance(10_000);
        accounting.finish(job);
        clock.advance(10_000);
        accounting.finish(job);
        clock.advance(40_000);
        expect(accounting.takeInterval().busySeconds).toBe(10);
    });
});

describe('Slot metrics publishing', () => {
    afterEach(() => {
        vi.restoreAllMocks();
        vi.useRealTimers();
    });

    function setup(putMetricData = vi.fn().mockResolvedValue({}), pools: 'compile' | 'both' = 'compile') {
        const clock = fakeClock();
        let wallMs = Date.UTC(2026, 11, 6, 12, 0, 0);
        const accounting = new SlotTimeAccounting(3, clock.now);
        const executeAccounting = new SlotTimeAccounting(2, clock.now);
        const publisher = new SlotMetricsPublisher(
            pools === 'both'
                ? [
                      {name: 'compile', slotTime: accounting},
                      {name: 'execute', slotTime: executeAccounting},
                  ]
                : [{name: 'compile', slotTime: accounting}],
            putMetricData,
            slotMetricsDimensions('prod', 'blue'),
            60_000,
            () => wallMs,
        );
        return {
            clock,
            accounting,
            executeAccounting,
            publisher,
            putMetricData,
            advance: (ms: number) => {
                clock.advance(ms);
                wallMs += ms;
            },
            wallMs: () => wallMs,
        };
    }

    it('publishes busy and available slot-seconds as two sums in one call', async () => {
        const {accounting, publisher, putMetricData, advance, wallMs} = setup();
        const job = accounting.start();
        advance(20_000);
        accounting.finish(job);
        advance(40_000);
        await publisher.publish();

        expect(putMetricData).toHaveBeenCalledTimes(1);
        const dimensions = [
            {Name: 'Environment', Value: 'prod'},
            {Name: 'Color', Value: 'blue'},
            {Name: 'Pool', Value: 'compile'},
        ];
        const timestamp = new Date(wallMs() - 30_000);
        expect(putMetricData.mock.calls[0][0]).toEqual({
            Namespace: SLOT_METRICS_NAMESPACE,
            MetricData: [
                {
                    MetricName: SLOT_BUSY_SECONDS_METRIC,
                    Dimensions: dimensions,
                    Timestamp: timestamp,
                    Value: 20,
                    Unit: 'Seconds',
                },
                {
                    MetricName: SLOT_AVAILABLE_SECONDS_METRIC,
                    Dimensions: dimensions,
                    Timestamp: timestamp,
                    Value: 180,
                    Unit: 'Seconds',
                },
            ],
        });
    });

    it('publishes every pool in the same call, told apart by the Pool dimension', async () => {
        const {executeAccounting, publisher, putMetricData, advance} = setup(undefined, 'both');
        const job = executeAccounting.start();
        advance(60_000);
        executeAccounting.finish(job);
        await publisher.publish();
        expect(putMetricData).toHaveBeenCalledTimes(1);
        const summary = putMetricData.mock.calls[0][0].MetricData.map(
            (d: {MetricName: string; Value: number; Dimensions: {Name: string; Value: string}[]}) =>
                `${d.Dimensions[2].Value} ${d.MetricName} ${d.Value}`,
        );
        expect(summary).toEqual([
            `compile ${SLOT_BUSY_SECONDS_METRIC} 0`,
            `compile ${SLOT_AVAILABLE_SECONDS_METRIC} 180`,
            `execute ${SLOT_BUSY_SECONDS_METRIC} 60`,
            `execute ${SLOT_AVAILABLE_SECONDS_METRIC} 120`,
        ]);
    });

    it('publishes idle intervals too, so the sums stay comparable', async () => {
        const {publisher, putMetricData, advance} = setup();
        advance(60_000);
        await publisher.publish();
        const values = putMetricData.mock.calls[0][0].MetricData.map((d: {Value: number}) => d.Value);
        expect(values).toEqual([0, 180]);
    });

    it('does not report time from before publishing started', async () => {
        vi.useFakeTimers();
        const {accounting, publisher, putMetricData, advance} = setup();
        accounting.start();
        advance(600_000);
        publisher.start();
        advance(60_000);
        await vi.advanceTimersByTimeAsync(60_000);
        publisher.stop();
        const values = putMetricData.mock.calls[0][0].MetricData.map((d: {Value: number}) => d.Value);
        expect(values).toEqual([60, 180]);
    });

    it('stops publishing when stopped, without sending the partial interval', async () => {
        vi.useFakeTimers();
        const {publisher, putMetricData, advance} = setup();
        publisher.start();
        advance(60_000);
        await vi.advanceTimersByTimeAsync(60_000);
        expect(putMetricData).toHaveBeenCalledTimes(1);
        advance(30_000);
        await vi.advanceTimersByTimeAsync(30_000);
        publisher.stop();
        advance(600_000);
        await vi.advanceTimersByTimeAsync(600_000);
        expect(putMetricData).toHaveBeenCalledTimes(1);
    });

    it('swallows failures, warning at most once every ten minutes', async () => {
        const warn = vi.spyOn(logger, 'warn').mockImplementation(() => logger);
        const {publisher, advance} = setup(vi.fn().mockRejectedValue(new Error('AccessDenied')));
        for (let minute = 0; minute < 15; minute++) {
            advance(60_000);
            await expect(publisher.publish()).resolves.toBeUndefined();
        }
        expect(warn).toHaveBeenCalledTimes(2);
        expect(warn.mock.calls[0][0]).toContain('AccessDenied');
        expect(warn.mock.calls[1][0]).toContain('9 more failures not logged');
    });
});

describe('Starting slot metrics', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    function props(values: Record<string, unknown>) {
        return (<T>(key: string, defaultValue?: T) => (key in values ? values[key] : defaultValue)) as any;
    }

    const enabled = {slotMetricsPools: 'compile', metricsEnvironment: 'staging'};
    const aws = {region: 'us-east-1'};
    const running = () => [
        {name: 'compile' as const, slotTime: new SlotTimeAccounting(3)},
        {name: 'execute' as const, slotTime: new SlotTimeAccounting(2)},
    ];

    function start(
        ceValues: Record<string, unknown>,
        awsValues: Record<string, unknown> = aws,
        appArgs: {instanceColor?: string} = {instanceColor: 'green'},
        runningPools = running(),
    ) {
        const graceful = vi.spyOn(Graceful, 'on').mockImplementation(() => ({}) as any);
        const putMetricData = vi.fn().mockResolvedValue({});
        const makePutMetricData = vi.fn().mockReturnValue(putMetricData);
        const publisher = startSlotMetrics(props(ceValues), props(awsValues), runningPools, appArgs, makePutMetricData);
        publisher?.stop();
        return {publisher, graceful, makePutMetricData, putMetricData};
    }

    it('does nothing when no pools are named', () => {
        for (const ceValues of [{}, {slotMetricsPools: ''}]) {
            const {publisher, makePutMetricData} = start(ceValues, {}, {});
            expect(publisher).toBeUndefined();
            expect(makePutMetricData).not.toHaveBeenCalled();
        }
    });

    it('publishes only the named pools, under metricsEnvironment and the instance colour', async () => {
        const {publisher, makePutMetricData, putMetricData} = start({...enabled, slotMetricsPools: ' execute '});
        expect(makePutMetricData).toHaveBeenCalledWith('us-east-1');
        // Some time must pass for there to be anything to publish.
        await new Promise(resolve => setTimeout(resolve, 5));
        await publisher?.publish();
        const data = putMetricData.mock.calls[0][0].MetricData;
        expect(data).toHaveLength(2);
        expect(data[0].Dimensions).toEqual([
            {Name: 'Environment', Value: 'staging'},
            {Name: 'Color', Value: 'green'},
            {Name: 'Pool', Value: 'execute'},
        ]);
    });

    it('fails startup when a named pool is not running here', () => {
        expect(() =>
            start({...enabled, slotMetricsPools: 'compile,execute'}, aws, undefined, running().slice(0, 1)),
        ).toThrow(/slotMetricsPools names 'execute', but this process runs only \[compile\]/);
        expect(() => start({...enabled, slotMetricsPools: 'compiel'})).toThrow(/slotMetricsPools names 'compiel'/);
    });

    it('fails startup without metricsEnvironment', () => {
        expect(() => start({slotMetricsPools: 'compile'})).toThrow(/metricsEnvironment is required/);
        expect(() => start({slotMetricsPools: 'compile', metricsEnvironment: ''})).toThrow(
            /metricsEnvironment is required/,
        );
    });

    it('fails startup without an AWS region', () => {
        expect(() => start(enabled, {})).toThrow(/AWS region is required/);
    });

    it('fails startup without an instance colour', () => {
        expect(() => start(enabled, aws, {})).toThrow(/--instance-color is required/);
    });

    it('stops publishing when the process starts shutting down', () => {
        const {publisher, graceful} = start(enabled);
        expect(publisher).toBeDefined();
        expect(graceful).toHaveBeenCalledWith('exit', expect.any(Function));
        const stop = vi.spyOn(publisher as SlotMetricsPublisher, 'stop');
        (graceful.mock.calls[0][1] as () => void)();
        expect(stop).toHaveBeenCalled();
    });
});
