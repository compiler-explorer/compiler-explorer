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

import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';

import {afterEach, describe, expect, it, vi} from 'vitest';

import {watchOutputDir} from '../lib/output-dir-limit.js';
import {newTempDir} from './utils.js';

const counts = (names: string[]) => names.filter(name => name.endsWith('.mir'));

function fill(dir: string, count: number, size: number, suffix = '.mir') {
    for (let i = 0; i < count; i++) fs.writeFileSync(path.join(dir, `${i}${suffix}`), 'x'.repeat(size));
}

async function aborted(signal: AbortSignal) {
    await vi.waitFor(() => expect(signal.aborted).toBe(true), {timeout: 3000, interval: 10});
}

/** Wait for `count` more polls of the watched directory to start, so that all but the last have finished. */
async function polls(count: number) {
    const readdir = vi.spyOn(fsp, 'readdir');
    const before = readdir.mock.calls.length;
    await vi.waitFor(() => expect(readdir.mock.calls.length).toBeGreaterThanOrEqual(before + count), {
        timeout: 3000,
        interval: 5,
    });
}

/** List the directory in name order, so that every other one of 256 files is sampled. */
function listInOrder() {
    const readdir = fsp.readdir;
    vi.spyOn(fsp, 'readdir').mockImplementation((async (dir: string) => (await readdir(dir)).sort()) as any);
}

function fillSkewed(dir: string, sampled: number, rest: number) {
    for (let i = 0; i < 256; i++) {
        const size = i % 2 === 0 ? sampled : rest;
        fs.writeFileSync(path.join(dir, `${String(i).padStart(3, '0')}.mir`), 'x'.repeat(size));
    }
}

const watchers: ReturnType<typeof watchOutputDir>[] = [];

function watch(...args: Parameters<typeof watchOutputDir>) {
    const watcher = watchOutputDir(...args);
    watchers.push(watcher);
    return watcher;
}

describe('watchOutputDir', () => {
    afterEach(async () => {
        vi.useRealTimers();
        await Promise.all(watchers.splice(0).map(watcher => watcher.stop()));
        vi.restoreAllMocks();
    });

    it('aborts once there are too many entries', async () => {
        const dir = newTempDir();
        const watcher = watch(dir, {maxEntries: 5, maxBytes: 1000, counts, pollMs: 5});
        fill(dir, 6, 1, '.other');
        await aborted(watcher.signal);
        expect(await watcher.finish()).toBe(true);
    });

    it('aborts once the counted files hold too many bytes', async () => {
        const dir = newTempDir();
        const watcher = watch(dir, {maxEntries: 1000, maxBytes: 1000, counts, pollMs: 5});
        fill(dir, 300, 10);
        await aborted(watcher.signal);
        expect(await watcher.finish()).toBe(true);
    });

    it('ignores the size of files it does not count', async () => {
        const dir = newTempDir();
        fill(dir, 10, 1000, '.other');
        fill(dir, 300, 1);
        const watcher = watch(dir, {maxEntries: 1000, maxBytes: 1000, counts, pollMs: 5});
        await new Promise(resolve => setTimeout(resolve, 100));
        expect(await watcher.finish()).toBe(false);
    });

    it('reports entries written after the last poll', async () => {
        const dir = newTempDir();
        const watcher = watch(dir, {maxEntries: 5, maxBytes: 1000, counts, pollMs: 60_000});
        fill(dir, 6, 1);
        expect(await watcher.finish()).toBe(true);
        expect(watcher.signal.aborted).toBe(false);
    });

    it('leaves no timer behind once stopped', async () => {
        const dir = newTempDir();
        vi.useFakeTimers();
        const watcher = watch(dir, {maxEntries: 5, maxBytes: 1000, counts});
        expect(vi.getTimerCount()).toBe(1);
        await watcher.stop();
        expect(vi.getTimerCount()).toBe(0);
    });

    it('does not abort on a sample that overstates the size', async () => {
        const dir = newTempDir();
        fillSkewed(dir, 100, 0);
        listInOrder();
        const lstat = vi.spyOn(fsp, 'lstat');
        const watcher = watch(dir, {maxEntries: 1000, maxBytes: 20_000, counts, pollMs: 5});
        await polls(3);
        expect(lstat.mock.calls.length).toBeGreaterThan(256);
        expect(await watcher.finish()).toBe(false);
    });

    it.skipIf(process.platform === 'win32')('does not follow symlinks when measuring', async () => {
        const outside = path.join(newTempDir(), 'outside');
        fs.writeFileSync(outside, 'x'.repeat(1000));
        const dir = newTempDir();
        fs.symlinkSync(outside, path.join(dir, 'link.mir'));
        const watcher = watch(dir, {maxEntries: 10, maxBytes: 0, counts, pollMs: 5});
        await polls(3);
        expect(await watcher.finish()).toBe(false);
    });

    it('keeps watching after a failed poll', async () => {
        const dir = newTempDir();
        vi.spyOn(fsp, 'readdir').mockRejectedValueOnce(new Error('EACCES'));
        const watcher = watch(dir, {maxEntries: 5, maxBytes: 1000, counts, pollMs: 5});
        await polls(2);
        expect(watcher.signal.aborted).toBe(false);
        fill(dir, 6, 1);
        await aborted(watcher.signal);
        expect(await watcher.finish()).toBe(true);
    });

    it('waits for a poll in flight when stopped, and does not abort after that', async () => {
        const dir = newTempDir();
        fill(dir, 6, 1);
        let release = () => {};
        const held = new Promise<void>(resolve => {
            release = resolve;
        });
        const readdir = fsp.readdir;
        const spy = vi.spyOn(fsp, 'readdir').mockImplementationOnce((async (target: string) => {
            await held;
            return await readdir(target);
        }) as any);
        const watcher = watch(dir, {maxEntries: 5, maxBytes: 1000, counts, pollMs: 5});
        await vi.waitFor(() => expect(spy).toHaveBeenCalled(), {timeout: 3000, interval: 5});

        let stopped = false;
        const stopping = watcher.stop().then(() => {
            stopped = true;
        });
        await new Promise(resolve => setImmediate(resolve));
        expect(stopped).toBe(false);
        release();
        await stopping;
        expect(watcher.signal.aborted).toBe(false);
        expect(await watcher.finish()).toBe(true);
    });
});
