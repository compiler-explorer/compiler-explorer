// Copyright (c) 2022, Compiler Explorer Authors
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

import type {Buffer} from 'buffer';

import type {GetResult} from '../../types/cache.interfaces.js';

export type CacheStats = {
    hits: number;
    puts: number;
    gets: number;
};

export interface Cache {
    readonly cacheName: string;
    readonly details: string;
    readonly type: string;
    gets: number;
    puts: number;
    hits: number;

    stats(): CacheStats;

    statString(): string;

    report(): void;

    get(key: string): Promise<GetResult>;

    /** Whether the value was stored: a cache may swallow a failed write rather than fail its caller. */
    put(key: string, value: any, creator?: string): Promise<boolean>;

    /** Whether another process can read what this holds. */
    readonly isShared: boolean;

    /** Where in its bucket a shared cache keeps what putShared returns a key for, such as "cache/". */
    readonly sharedPrefix: string | undefined;

    /**
     * Store a value somewhere another process can fetch it, returning the key it went under
     * relative to this cache's own path, or undefined if there is nowhere that could serve it.
     */
    putShared(key: string, value: Buffer, ttlDays: number, creator?: string): Promise<string | undefined>;
}
