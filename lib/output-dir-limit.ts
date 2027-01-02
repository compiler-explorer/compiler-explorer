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

import fs from 'node:fs/promises';
import path from 'node:path';

export type OutputDirLimits = {
    /** Entries of any type the directory may hold. */
    maxEntries: number;
    /** Bytes the files picked out by `counts` may hold between them. */
    maxBytes: number;
    counts: (names: string[]) => string[];
    /** Another directory the same process writes to, whose entries count towards `maxEntries`. */
    alsoCounted?: string;
    pollMs?: number;
};

const sampleSize = 128;
const statBatch = 64;

async function sizeOf(file: string) {
    try {
        const stat = await fs.lstat(file);
        return stat.isFile() ? stat.size : 0;
    } catch {
        return 0;
    }
}

async function totalSize(dir: string, names: string[], stopAbove = Number.POSITIVE_INFINITY) {
    let total = 0;
    for (let i = 0; i < names.length && total <= stopAbove; i += statBatch) {
        const sizes = await Promise.all(names.slice(i, i + statBatch).map(name => sizeOf(path.join(dir, name))));
        for (const size of sizes) total += size;
    }
    return total;
}

/**
 * Watch the files a running process writes into `dir`, and abort `signal` once they pass `limits`. Only lists the
 * directory and lstats its entries, as the process may still be writing them. The bound is soft: files written
 * between polls can go past it.
 */
export function watchOutputDir(dir: string, limits: OutputDirLimits) {
    const controller = new AbortController();
    const pollMs = limits.pollMs ?? 100;
    let stopped = false;
    let timer: NodeJS.Timeout | undefined;
    let polling: Promise<void> = Promise.resolve();
    // Once a sample has overstated the size, wait for the estimate to grow before measuring every file again.
    let confirmAbove = limits.maxBytes;

    const tooManyEntries = async (names: string[]) => {
        if (names.length > limits.maxEntries) return true;
        if (!limits.alsoCounted) return false;
        const others = await fs.readdir(limits.alsoCounted).catch(() => []);
        return names.length + others.length > limits.maxEntries;
    };

    const exceeds = async () => {
        const names = await fs.readdir(dir);
        if (await tooManyEntries(names)) return true;
        const counted = limits.counts(names);
        if (counted.length === 0) return false;
        if (counted.length <= sampleSize) return (await totalSize(dir, counted, limits.maxBytes)) > limits.maxBytes;

        const step = counted.length / sampleSize;
        const sample = Array.from({length: sampleSize}, (_, i) => counted[Math.floor(i * step)]);
        const estimate = ((await totalSize(dir, sample)) / sampleSize) * counted.length;
        if (estimate <= confirmAbove) return false;
        if ((await totalSize(dir, counted, limits.maxBytes)) > limits.maxBytes) return true;
        confirmAbove = estimate * 1.25;
        return false;
    };

    const schedule = () => {
        timer = setTimeout(() => {
            polling = exceeds()
                .catch(() => false)
                .then(over => {
                    if (stopped) return;
                    if (over) controller.abort();
                    else schedule();
                });
        }, pollMs);
    };
    schedule();

    const stop = async () => {
        stopped = true;
        clearTimeout(timer);
        await polling;
    };

    return {
        signal: controller.signal,
        stop,
        /** Stop watching, and say whether the limits were passed, including by entries written after the last poll. */
        async finish(): Promise<boolean> {
            await stop();
            if (controller.signal.aborted) return true;
            try {
                return await tooManyEntries(await fs.readdir(dir));
            } catch {
                return false;
            }
        },
    };
}
