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

/**
 * Strongly-typed handle for an asynchronously loaded chunk.
 * Concurrent calls share a single in-flight promise; transient load failures clear the
 * pending promise so subsequent attempts retry cleanly (e.g. after a brief CDN hiccup).
 */
export interface LazyLoader<T> {
    load(): Promise<T>;
    preload(): void;
    peek(): T | undefined;
    isLoaded(): boolean;
}

export function defineLazyLoader<T>(factory: () => Promise<T>): LazyLoader<T> {
    let loaded = false;
    let value: T | undefined;
    let inflight: Promise<T> | undefined;

    const load = (): Promise<T> => {
        if (loaded) return Promise.resolve(value as T);
        if (inflight) return inflight;
        inflight = factory().then(
            resolved => {
                value = resolved;
                loaded = true;
                return resolved;
            },
            err => {
                inflight = undefined;
                throw err;
            },
        );
        return inflight;
    };

    return {
        load,
        preload() {
            void load().catch(() => {});
        },
        peek() {
            return loaded ? value : undefined;
        },
        isLoaded() {
            return loaded;
        },
    };
}

/**
 * Strongly-typed map of lazy chunks keyed by a closed union of identifiers (e.g. pane names,
 * language mode IDs, optional theme paths, or generated document keys).
 */
export interface LazyRegistry<K extends string, T> {
    readonly keys: readonly K[];
    has(key: string): key is K;
    load(key: K): Promise<T>;
    preload(key: K): void;
    peek(key: K): T | undefined;
    isLoaded(key: K): boolean;
}

export function defineLazyRegistry<K extends string, T>(
    factories: Readonly<Record<K, () => Promise<T>>>,
): LazyRegistry<K, T> {
    const keys = Object.keys(factories) as K[];
    const loaders = new Map<K, LazyLoader<T>>(keys.map(key => [key, defineLazyLoader(factories[key])]));

    return {
        keys,
        has(key: string): key is K {
            return loaders.has(key as K);
        },
        load(key: K): Promise<T> {
            return loaders.get(key)!.load();
        },
        preload(key: K): void {
            loaders.get(key)?.preload();
        },
        peek(key: K): T | undefined {
            return loaders.get(key)?.peek();
        },
        isLoaded(key: K): boolean {
            return loaders.get(key)?.isLoaded() ?? false;
        },
    };
}
