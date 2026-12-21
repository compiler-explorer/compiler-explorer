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

import {describe, expect, it} from 'vitest';

import {SizedLruCache} from '../lru-cache.js';

describe('SizedLruCache', () => {
    it('evicts least-recently-used entries when maxSize is exceeded', () => {
        const cache = new SizedLruCache<string, string>({
            maxSize: 10,
            sizeCalculation: v => v.length,
        });

        cache.set('a', '1234');
        cache.set('b', '5678');
        expect(cache.calculatedSize).toBe(8);

        // Touch 'a' so 'b' becomes least-recently-used.
        expect(cache.get('a')).toBe('1234');
        cache.set('c', 'abcd');

        expect(cache.has('b')).toBe(false);
        expect(cache.get('a')).toBe('1234');
        expect(cache.get('c')).toBe('abcd');
        expect(cache.calculatedSize).toBe(8);
    });

    it('rejects entries larger than maxSize without corrupting existing items', () => {
        const cache = new SizedLruCache<string, string>({
            maxSize: 5,
            sizeCalculation: v => v.length,
        });

        cache.set('ok', 'abc');
        cache.set('too-big', '123456');

        expect(cache.has('too-big')).toBe(false);
        expect(cache.get('ok')).toBe('abc');
        expect(cache.calculatedSize).toBe(3);

        // Overwriting an existing key with an oversized entry removes the stale value.
        cache.set('ok', '123456');
        expect(cache.has('ok')).toBe(false);
        expect(cache.calculatedSize).toBe(0);
    });

    it('updates total size accurately on overwrite, delete, and clear', () => {
        const cache = new SizedLruCache<string, string>({
            maxSize: 10,
            sizeCalculation: v => v.length,
        });

        cache.set('k', '123');
        cache.set('k', '123456');
        expect(cache.size).toBe(1);
        expect(cache.calculatedSize).toBe(6);

        expect(cache.delete('k')).toBe(true);
        expect(cache.delete('k')).toBe(false);
        expect(cache.calculatedSize).toBe(0);

        cache.set('x', '12');
        cache.clear();
        expect(cache.size).toBe(0);
        expect(cache.calculatedSize).toBe(0);
    });
});
