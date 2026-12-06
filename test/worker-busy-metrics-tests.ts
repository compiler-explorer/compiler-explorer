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

import {
    AVAILABLE_THREAD_SECONDS_METRIC,
    BUSY_METRICS_NAMESPACE,
    BUSY_THREAD_SECONDS_METRIC,
    BusyMetricsPublisher,
    BusyTimeAccounting,
    busyMetricsDimensions,
} from '../lib/compilation/worker-busy-metrics.js';
import {logger} from '../lib/logger.js';

function fakeClock(startMs = 1000) {
    let nowMs = startMs;
    return {
        now: () => nowMs,
        advance: (ms: number) => {
            nowMs += ms;
        },
    };
}

describe('Worker busy time accounting', () => {
    it('reports an idle interval as zero busy, with available from the real elapsed time', () => {
        const clock = fakeClock();
        const accounting = new BusyTimeAccounting(3, clock.now);
        clock.advance(61_500);
        expect(accounting.takeInterval()).toEqual({busySeconds: 0, availableSeconds: 3 * 61.5, elapsedMs: 61_500});
        clock.advance(59_000);
        expect(accounting.takeInterval()).toEqual({busySeconds: 0, availableSeconds: 3 * 59, elapsedMs: 59_000});
    });

    it('counts a compilation that finishes within the interval', () => {
        const clock = fakeClock();
        const accounting = new BusyTimeAccounting(2, clock.now);
        clock.advance(10_000);
        accounting.markBusy(0);
        clock.advance(14_000);
        accounting.markIdle(0);
        clock.advance(36_000);
        expect(accounting.takeInterval()).toEqual({busySeconds: 14, availableSeconds: 120, elapsedMs: 60_000});
    });

    it('splits a compilation spanning an interval boundary between the two intervals', () => {
        const clock = fakeClock();
        const accounting = new BusyTimeAccounting(1, clock.now);
        clock.advance(50_000);
        accounting.markBusy(0);
        clock.advance(10_000);
        expect(accounting.takeInterval().busySeconds).toBe(10);
        clock.advance(4_000);
        accounting.markIdle(0);
        clock.advance(56_000);
        expect(accounting.takeInterval().busySeconds).toBe(4);
    });

    it('credits a compilation covering whole intervals to each of them', () => {
        const clock = fakeClock();
        const accounting = new BusyTimeAccounting(1, clock.now);
        clock.advance(30_000);
        accounting.markBusy(0);
        clock.advance(30_000);
        expect(accounting.takeInterval()).toEqual({busySeconds: 30, availableSeconds: 60, elapsedMs: 60_000});
        clock.advance(60_000);
        expect(accounting.takeInterval()).toEqual({busySeconds: 60, availableSeconds: 60, elapsedMs: 60_000});
        clock.advance(5_000);
        accounting.markIdle(0);
        clock.advance(55_000);
        expect(accounting.takeInterval().busySeconds).toBe(5);
    });

    it('adds up several threads, including overlapping and repeated compilations', () => {
        const clock = fakeClock();
        const accounting = new BusyTimeAccounting(3, clock.now);
        accounting.markBusy(0);
        accounting.markBusy(1);
        clock.advance(2_000);
        accounting.markIdle(0);
        accounting.markBusy(0);
        clock.advance(3_000);
        accounting.markIdle(0);
        accounting.markIdle(1);
        accounting.markBusy(2);
        clock.advance(55_000);
        // Thread 0: 2s + 3s; thread 1: 5s; thread 2: still busy, 55s so far.
        expect(accounting.takeInterval()).toEqual({busySeconds: 65, availableSeconds: 180, elapsedMs: 60_000});
    });

    it('never reports more busy time than is available, however the calls arrive', () => {
        const clock = fakeClock();
        const accounting = new BusyTimeAccounting(2, clock.now);
        accounting.markBusy(0);
        clock.advance(1_000);
        // A second markBusy on a busy thread must not restart or double its time.
        accounting.markBusy(0);
        accounting.markBusy(1);
        accounting.markBusy(1);
        clock.advance(59_000);
        // markIdle on an idle thread is a no-op: the worker loop calls it after every pass, busy or not.
        accounting.markIdle(0);
        accounting.markIdle(0);
        const totals = accounting.takeInterval();
        expect(totals).toEqual({busySeconds: 60 + 59, availableSeconds: 120, elapsedMs: 60_000});
        expect(totals.busySeconds).toBeLessThanOrEqual(totals.availableSeconds);
    });
});

describe('Worker busy metrics publishing', () => {
    afterEach(() => {
        vi.restoreAllMocks();
        vi.useRealTimers();
    });

    function setup(putMetricData = vi.fn().mockResolvedValue({})) {
        const clock = fakeClock();
        let wallMs = Date.UTC(2026, 11, 6, 12, 0, 0);
        const accounting = new BusyTimeAccounting(3, clock.now);
        const publisher = new BusyMetricsPublisher(
            accounting,
            putMetricData,
            busyMetricsDimensions('prod', 'blue'),
            60_000,
            () => wallMs,
        );
        return {
            clock,
            accounting,
            publisher,
            putMetricData,
            advance: (ms: number) => {
                clock.advance(ms);
                wallMs += ms;
            },
            wallMs: () => wallMs,
        };
    }

    it('publishes busy and available thread-seconds as two sums in one call', async () => {
        const {accounting, publisher, putMetricData, advance, wallMs} = setup();
        accounting.markBusy(1);
        advance(20_000);
        accounting.markIdle(1);
        advance(40_000);
        await publisher.publish();

        expect(putMetricData).toHaveBeenCalledTimes(1);
        const dimensions = [
            {Name: 'Environment', Value: 'prod'},
            {Name: 'Color', Value: 'blue'},
        ];
        const timestamp = new Date(wallMs() - 30_000);
        expect(putMetricData.mock.calls[0][0]).toEqual({
            Namespace: BUSY_METRICS_NAMESPACE,
            MetricData: [
                {
                    MetricName: BUSY_THREAD_SECONDS_METRIC,
                    Dimensions: dimensions,
                    Timestamp: timestamp,
                    Value: 20,
                    Unit: 'Seconds',
                },
                {
                    MetricName: AVAILABLE_THREAD_SECONDS_METRIC,
                    Dimensions: dimensions,
                    Timestamp: timestamp,
                    Value: 180,
                    Unit: 'Seconds',
                },
            ],
        });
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
        accounting.markBusy(0);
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

    it('names the colour none when the instance has none', () => {
        expect(busyMetricsDimensions('staging', undefined)).toEqual([
            {Name: 'Environment', Value: 'staging'},
            {Name: 'Color', Value: 'none'},
        ]);
    });
});
