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

export type IntervalTotals = {
    busySeconds: number;
    availableSeconds: number;
    elapsedMs: number;
};

/**
 * Accumulates how long the compilation queue's slots (maxConcurrentCompiles of them) spend occupied, interval by
 * interval, for a fleet-wide `SUM(busy) / SUM(available)` utilisation figure. CompilationQueue calls start() when a job
 * takes a slot and finish() when the slot is given back.
 *
 * Busy means the slot can't take other work, whatever the job is waiting on, such as the S3 cache gets and puts made
 * inside it. A compilation waiting on a remote execution's result (the aarch64 hosts, or the profile hosts for
 * benchmarks) has given its slot back, so a slow remote fleet does not raise the figure. Nor does the tail of any
 * request after its execution has started: caching the result, storing an oversized one and removing temp directories.
 *
 * Time is measured, not sampled, and lands in the interval it happened in: when an interval is taken, a job still
 * running is credited with its time so far, and the rest goes to the next interval.
 */
export class SlotTimeAccounting {
    private readonly runningSince = new Map<number, number>();
    private nextToken = 0;
    private busyMs = 0;
    private intervalStartMs: number;

    constructor(
        readonly slots: number,
        private readonly now: () => number = () => performance.now(),
    ) {
        this.intervalStartMs = now();
    }

    /** Notes that a job has taken a slot, returning the token to finish() it with. */
    start(): number {
        const token = this.nextToken++;
        this.runningSince.set(token, this.now());
        return token;
    }

    finish(token: number) {
        const since = this.runningSince.get(token);
        if (since === undefined) return;
        this.busyMs += this.now() - since;
        this.runningSince.delete(token);
    }

    /** Closes the current interval and returns its totals; the next interval starts at the same instant. */
    takeInterval(): IntervalTotals {
        const now = this.now();
        for (const [token, since] of this.runningSince) {
            this.busyMs += now - since;
            this.runningSince.set(token, now);
        }
        const elapsedMs = now - this.intervalStartMs;
        const totals = {
            busySeconds: this.busyMs / 1000,
            availableSeconds: (this.slots * elapsedMs) / 1000,
            elapsedMs,
        };
        this.busyMs = 0;
        this.intervalStartMs = now;
        return totals;
    }
}
