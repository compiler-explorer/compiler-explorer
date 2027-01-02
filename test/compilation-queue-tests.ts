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

import PromClient from '@prometheus-io/client';
import {TimeoutError} from 'p-queue';
import {describe, expect, it, vi} from 'vitest';

import {withCancelSignal} from '../lib/cancellation.js';
import {CompilationQueue} from '../lib/compilation-queue.js';
import {SlotPool} from '../lib/slot-pool.js';

async function completedCount(): Promise<number> {
    const counter = PromClient.register.getSingleMetric('ce_compilation_queue_completed_total');
    const metric = await (counter as PromClient.Counter).get();
    return metric.values[0].value;
}

describe('CompilationQueue', () => {
    it('runs an enqueued job and returns its result', async () => {
        const queue = new CompilationQueue(1, 1000, 1000);
        await expect(queue.enqueue(async () => 42)).resolves.toEqual(42);
        expect(queue.status().busy).toBe(false);
    });

    it('does not deadlock when a job enqueues another job', async () => {
        const queue = new CompilationQueue(1, 1000, 1000);
        const result = await queue.enqueue(() => {
            return queue.enqueue(async () => 42);
        });
        expect(result).toEqual(42);
    });

    it('drops a job cancelled before it starts', async () => {
        const queue = new CompilationQueue(1, 1000, 1000);
        let release: () => void = () => {};
        const running = queue.enqueue(() => new Promise<void>(resolve => (release = resolve)));
        const controller = new AbortController();
        const job = vi.fn(async () => 42);
        const cancelled = withCancelSignal(controller.signal, () => queue.enqueue(job));
        controller.abort();
        release();
        await running;
        await expect(cancelled).rejects.toBe(controller.signal.reason);
        expect(job).not.toHaveBeenCalled();
        await expect(queue.enqueue(async () => 'still works')).resolves.toEqual('still works');
    });

    it('times out a job that never settles, freeing the queue', async () => {
        // A job whose promise never settles (e.g. a download severed mid-stream, see #8811)
        // must not occupy a queue slot forever: the queue timeout has to reject it so the
        // queue can go back to being non-busy (which gates temp dir cleanup).
        const queue = new CompilationQueue(1, 100, 1000);
        const wedged = queue.enqueue(() => new Promise(() => {}));
        await expect(wedged).rejects.toThrow(TimeoutError);

        await expect(queue.enqueue(async () => 'still works')).resolves.toEqual('still works');
        expect(queue.status().busy).toBe(false);
        // Generous test budget: the 100ms queue timeout can fire very late when vitest workers
        // saturate the machine (e.g. during pre-commit runs).
    }, 15_000);

    it('counts a job as completed when it settles, not when it starts', async () => {
        const queue = new CompilationQueue(1, 1000, 1000);
        const before = await completedCount();
        let release: () => void = () => {};
        const gate = new Promise<void>(resolve => {
            release = resolve;
        });
        let started: () => void = () => {};
        const startedGate = new Promise<void>(resolve => {
            started = resolve;
        });
        const jobPromise = queue.enqueue(() => {
            started();
            return gate;
        });
        await startedGate;
        expect(await completedCount()).toEqual(before);
        release();
        await jobPromise;
        expect(await completedCount()).toEqual(before + 1);
    });
});

describe('CompilationQueue slot time', () => {
    function fakeClock() {
        let nowMs = 0;
        return {
            now: () => nowMs,
            advance: (ms: number) => {
                nowMs += ms;
            },
        };
    }

    function gate() {
        let open: () => void = () => {};
        const promise = new Promise<void>(resolve => {
            open = resolve;
        });
        return {promise, open};
    }

    it('counts the time a job holds a slot, not the time it waits for one', async () => {
        const clock = fakeClock();
        const queue = new CompilationQueue(1, 10_000, 60_000, clock.now);
        const first = gate();
        const firstStarted = gate();
        const second = gate();
        const secondStarted = gate();
        const firstJob = queue.enqueue(() => {
            firstStarted.open();
            return first.promise;
        });
        const secondJob = queue.enqueue(() => {
            secondStarted.open();
            return second.promise;
        });
        await firstStarted.promise;
        clock.advance(14_000);
        first.open();
        await firstJob;
        await secondStarted.promise;
        clock.advance(3_000);
        second.open();
        await secondJob;
        clock.advance(43_000);
        expect(queue.pool.slotTime.takeInterval()).toEqual({busySeconds: 17, availableSeconds: 60, elapsedMs: 60_000});
    });

    it('counts a job that fails', async () => {
        const clock = fakeClock();
        const queue = new CompilationQueue(3, 10_000, 60_000, clock.now);
        const started = gate();
        const failing = gate();
        const job = queue.enqueue(async () => {
            started.open();
            await failing.promise;
            throw new Error('compiler crashed');
        });
        await started.promise;
        clock.advance(5_000);
        failing.open();
        await expect(job).rejects.toThrow('compiler crashed');
        clock.advance(55_000);
        expect(queue.pool.slotTime.takeInterval()).toEqual({busySeconds: 5, availableSeconds: 180, elapsedMs: 60_000});
    });

    it('does not count an enqueue made before the job first awaits, which takes the shortcut into its slot', async () => {
        const clock = fakeClock();
        const queue = new CompilationQueue(2, 10_000, 60_000, clock.now);
        await queue.enqueue(async () => {
            clock.advance(1_000);
            await queue.enqueue(async () => {
                clock.advance(2_000);
            });
            clock.advance(1_000);
        });
        clock.advance(56_000);
        expect(queue.pool.slotTime.takeInterval().busySeconds).toBe(4);
    });

    it('counts an enqueue made after the job has awaited as a slot of its own, as it takes one', async () => {
        // The shortcut only recognises the job's synchronous start, so a later enqueue really does queue for a
        // second slot, and is counted for as long as it holds it.
        const clock = fakeClock();
        const queue = new CompilationQueue(2, 10_000, 60_000, clock.now);
        await queue.enqueue(async () => {
            await Promise.resolve();
            clock.advance(1_000);
            await queue.enqueue(async () => {
                clock.advance(2_000);
            });
            clock.advance(1_000);
        });
        clock.advance(56_000);
        expect(queue.pool.slotTime.takeInterval().busySeconds).toBe(4 + 2);
    });

    it('never counts more busy time than there is when a job hands its slot straight to the next', async () => {
        const clock = fakeClock();
        const queue = new CompilationQueue(1, 10_000, 60_000, clock.now);
        const first = queue.enqueue(async () => {
            await Promise.resolve();
            clock.advance(10_000);
        });
        // The next job's synchronous start runs as soon as p-queue hands it the slot: none of it is the first job's.
        const second = queue.enqueue(() => {
            clock.advance(5_000);
            return Promise.resolve();
        });
        await Promise.all([first, second]);
        const totals = queue.pool.slotTime.takeInterval();
        expect(totals).toEqual({busySeconds: 15, availableSeconds: 15, elapsedMs: 15_000});
        expect(totals.busySeconds).toBeLessThanOrEqual(totals.availableSeconds);
    });

    it('stops counting a timed-out job when its slot goes, even if it settles later', async () => {
        const clock = fakeClock();
        const queue = new CompilationQueue(1, 100, 60_000, clock.now);
        const lateStarted = gate();
        const late = gate();
        const timedOut = queue.enqueue(() => {
            lateStarted.open();
            return late.promise;
        });
        const nextStarted = gate();
        const nextDone = gate();
        const next = queue.enqueue(() => {
            nextStarted.open();
            return nextDone.promise;
        });
        await lateStarted.promise;
        clock.advance(7_000);
        await expect(timedOut).rejects.toThrow(TimeoutError);
        await nextStarted.promise;
        clock.advance(3_000);
        late.open();
        await late.promise;
        clock.advance(2_000);
        nextDone.open();
        await next;
        const totals = queue.pool.slotTime.takeInterval();
        expect(totals).toEqual({busySeconds: 12, availableSeconds: 12, elapsedMs: 12_000});
    }, 15_000);

    it('adds nothing for a job abandoned as stale, which gives its slot straight back', async () => {
        const clock = fakeClock();
        const queue = new CompilationQueue(1, 10_000, 1, clock.now);
        const blocker = gate();
        const blockerStarted = gate();
        const blocking = queue.enqueue(() => {
            blockerStarted.open();
            return blocker.promise;
        });
        const stale = queue.enqueue(async () => 'never runs', {abandonIfStale: true});
        await blockerStarted.promise;
        // The stale check uses the wall clock: wait past the 1ms limit before letting the stale job reach a slot.
        await new Promise(resolve => setTimeout(resolve, 10));
        clock.advance(2_000);
        blocker.open();
        await blocking;
        await expect(stale).rejects.toThrow('in the queue too long');
        clock.advance(58_000);
        expect(queue.pool.slotTime.takeInterval().busySeconds).toBe(2);
    });

    it('stops counting a job when it times out, as its slot is given back then', async () => {
        const clock = fakeClock();
        const queue = new CompilationQueue(1, 100, 60_000, clock.now);
        const started = gate();
        const wedged = queue.enqueue(() => {
            started.open();
            return new Promise(() => {});
        });
        await started.promise;
        clock.advance(7_000);
        await expect(wedged).rejects.toThrow(TimeoutError);
        clock.advance(53_000);
        expect(queue.pool.slotTime.takeInterval().busySeconds).toBe(7);
    }, 15_000);
});

describe('SlotPool', () => {
    it('accounts for its own slots, and gives a slot back when the job throws before returning', async () => {
        let nowMs = 0;
        const pool = new SlotPool('execute', 2, undefined, () => nowMs);
        await expect(
            pool.run(() => {
                nowMs += 1_000;
                throw new Error('could not start');
            }),
        ).rejects.toThrow('could not start');
        await pool.run(async () => {
            nowMs += 4_000;
            return 'ran';
        });
        nowMs += 5_000;
        expect(pool.name).toBe('execute');
        expect(pool.slotTime.takeInterval()).toEqual({busySeconds: 5, availableSeconds: 20, elapsedMs: 10_000});
    });
});
