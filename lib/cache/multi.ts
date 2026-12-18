// Copyright (c) 2018, Compiler Explorer Authors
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

import {Buffer} from 'buffer';

import type {GetResult} from '../../types/cache.interfaces.js';
import {unwrap} from '../assert.js';
import {logger} from '../logger.js';
import {BaseCache} from './base.js';

// A write-through multiple cache.
// Writes get pushed to all caches, but reads are serviced from the first cache that returns
// a hit.
export class MultiCache extends BaseCache {
    private readonly upstream: BaseCache[];

    constructor(cacheName: string, ...upstream: any[]) {
        super(cacheName, 'Multi', 'multi');
        this.countersEnabled = false;
        this.upstream = upstream;
    }

    override get isShared(): boolean {
        return this.upstream.some(cache => cache.isShared);
    }

    override get sharedPrefix(): string | undefined {
        return this.upstream.find(cache => cache.isShared)?.sharedPrefix;
    }

    // Only the first shared cache, so that what is stored is always under sharedPrefix.
    override async putShared(
        key: string,
        value: Buffer,
        ttlDays: number,
        creator?: string,
    ): Promise<string | undefined> {
        return this.upstream.find(cache => cache.isShared)?.putShared(key, value, ttlDays, creator);
    }

    override statString(): string {
        return `${super.statString()}. ${this.upstream.map(c => `${c.details}: ${c.statString()}`).join('. ')}`;
    }

    private async propagateHitToMissedCaches(caches: BaseCache[], key: string, data: Uint8Array): Promise<void> {
        await Promise.all(caches.map(c => c.put(key, data)));
    }

    override async getInternal(key: string): Promise<GetResult> {
        const misses: BaseCache[] = [];

        for (const cache of this.upstream) {
            const result = await cache.get(key);

            if (result.hit) {
                await this.propagateHitToMissedCaches(misses, key, unwrap(result.data));
                return result;
            }

            // keep track of caches that missed so we can write to them if we do hit
            misses.push(cache);
        }

        // all caches missed
        return {hit: false};
    }

    // Stored means stored where another process can read it, if any tier is shared: that is the copy a remote
    // execution fetches, so a local tier failing must not hide it, nor a local tier succeeding stand in for it.
    async putInternal(object: string, value: Buffer, creator?: string): Promise<boolean> {
        const results = await Promise.allSettled(this.upstream.map(cache => cache.put(object, value, creator)));
        const counted = this.isShared ? this.upstream.map(cache => cache.isShared) : this.upstream.map(() => true);
        let stored = true;
        results.forEach((result, i) => {
            if (result.status === 'rejected') logger.error(`${this.cacheName}: put ${object} failed`, result.reason);
            if (counted[i] && !(result.status === 'fulfilled' && result.value)) stored = false;
        });
        return stored;
    }
}
