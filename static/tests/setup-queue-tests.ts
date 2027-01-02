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

import {describe, expect, it, vi} from 'vitest';

import {SentryCapture} from '../sentry.js';
import {SetupQueue} from '../setup-queue.js';

vi.mock('../sentry.js', () => ({SentryCapture: vi.fn()}));

// A step that runs until the test finishes it.
function gate() {
    let finish = () => {};
    const done = new Promise<void>(resolve => {
        finish = resolve;
    });
    return {done, finish};
}

describe('SetupQueue', () => {
    it('runs each step only once the one before it has finished', async () => {
        const queue = new SetupQueue(() => {});
        const order: string[] = [];
        const first = gate();
        queue.run(async () => {
            order.push('first starts');
            await first.done;
            order.push('first ends');
        });
        const second = queue.run(async () => {
            order.push('second');
        });
        await Promise.resolve();
        expect(order).toEqual(['first starts']);
        first.finish();
        await second;
        expect(order).toEqual(['first starts', 'first ends', 'second']);
    });

    it('is busy, and goes idle once, until its last step has finished', async () => {
        const onIdle = vi.fn();
        const queue = new SetupQueue(onIdle);
        expect(queue.busy).toBe(false);
        const first = gate();
        queue.run(() => first.done);
        const second = queue.run(async () => {});
        expect(queue.busy).toBe(true);
        first.finish();
        await second;
        expect(queue.busy).toBe(false);
        expect(onIdle).toHaveBeenCalledTimes(1);
    });

    it('reports a failed step, and still runs the steps after it', async () => {
        const onIdle = vi.fn();
        const queue = new SetupQueue(onIdle);
        const error = new Error('no compilers');
        const failed = queue.run(async () => {
            throw error;
        });
        const next = vi.fn(async () => {});
        await expect(failed).resolves.toBeUndefined();
        await queue.run(next);
        expect(SentryCapture).toHaveBeenCalledWith(error, 'SetupQueue step');
        expect(next).toHaveBeenCalled();
        expect(onIdle).toHaveBeenCalledTimes(2);
    });

    it('reports an idle callback that throws, and still runs the next step', async () => {
        const error = new Error('compile failed');
        const queue = new SetupQueue(() => {
            throw error;
        });
        await expect(queue.run(async () => {})).resolves.toBeUndefined();
        const next = vi.fn(async () => {});
        await queue.run(next);
        expect(SentryCapture).toHaveBeenCalledWith(error, 'SetupQueue onIdle');
        expect(next).toHaveBeenCalled();
    });
});
