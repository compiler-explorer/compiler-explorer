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

export interface SizedLruCacheOptions<K, V> {
    readonly maxSize: number;
    readonly sizeCalculation: (value: V, key: K) => number;
}

interface CacheEntry<V> {
    readonly value: V;
    readonly size: number;
}

export class SizedLruCache<K, V> {
    private readonly entries = new Map<K, CacheEntry<V>>();
    private readonly maxSize: number;
    private readonly sizeCalculation: (value: V, key: K) => number;
    private totalSize = 0;

    constructor(options: SizedLruCacheOptions<K, V>) {
        if (!Number.isFinite(options.maxSize) || options.maxSize <= 0) {
            throw new RangeError(`maxSize must be a positive finite number, got ${options.maxSize}`);
        }
        this.maxSize = options.maxSize;
        this.sizeCalculation = options.sizeCalculation;
    }

    get size(): number {
        return this.entries.size;
    }

    get calculatedSize(): number {
        return this.totalSize;
    }

    has(key: K): boolean {
        return this.entries.has(key);
    }

    get(key: K): V | undefined {
        const entry = this.entries.get(key);
        if (entry === undefined) return undefined;
        this.entries.delete(key);
        this.entries.set(key, entry);
        return entry.value;
    }

    set(key: K, value: V): this {
        const computed = this.sizeCalculation(value, key);
        const entrySize = Number.isFinite(computed) && computed > 0 ? computed : 1;

        const existing = this.entries.get(key);
        if (existing !== undefined) {
            this.totalSize -= existing.size;
            this.entries.delete(key);
        }

        if (entrySize > this.maxSize) {
            return this;
        }

        while (this.totalSize + entrySize > this.maxSize) {
            const oldestKey = this.entries.keys().next().value;
            if (oldestKey === undefined) break;
            const oldest = this.entries.get(oldestKey);
            this.entries.delete(oldestKey);
            if (oldest !== undefined) {
                this.totalSize -= oldest.size;
            }
        }

        this.entries.set(key, {value, size: entrySize});
        this.totalSize += entrySize;
        return this;
    }

    delete(key: K): boolean {
        const existing = this.entries.get(key);
        if (existing === undefined) return false;
        this.totalSize -= existing.size;
        return this.entries.delete(key);
    }

    clear(): void {
        this.entries.clear();
        this.totalSize = 0;
    }
}
