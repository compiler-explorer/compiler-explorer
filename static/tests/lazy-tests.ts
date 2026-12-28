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

import {defineLazyLoader, defineLazyRegistry} from '../lazy.js';

describe('defineLazyLoader', () => {
    it('deduplicates concurrent loads and caches the resolved value', async () => {
        const factory = vi.fn(async () => ({ok: true}));
        const loader = defineLazyLoader(factory);

        expect(loader.isLoaded()).toBe(false);
        expect(loader.peek()).toBeUndefined();

        const [first, second] = await Promise.all([loader.load(), loader.load()]);
        expect(first).toBe(second);
        expect(factory).toHaveBeenCalledTimes(1);
        expect(loader.isLoaded()).toBe(true);
        expect(loader.peek()).toEqual({ok: true});

        const third = await loader.load();
        expect(third).toBe(first);
        expect(factory).toHaveBeenCalledTimes(1);
    });

    it('clears the in-flight promise on failure so subsequent calls retry', async () => {
        const factory = vi
            .fn<() => Promise<string>>()
            .mockRejectedValueOnce(new Error('network blip'))
            .mockResolvedValue('ok');
        const loader = defineLazyLoader(factory);

        await expect(loader.load()).rejects.toThrow('network blip');
        expect(loader.isLoaded()).toBe(false);
        expect(loader.peek()).toBeUndefined();

        await expect(loader.load()).resolves.toBe('ok');
        expect(factory).toHaveBeenCalledTimes(2);
        expect(loader.isLoaded()).toBe(true);
    });
});

describe('defineLazyRegistry', () => {
    it('loads only the requested key and validates membership', async () => {
        const loadAlpha = vi.fn(async () => 'alpha-mod');
        const loadBeta = vi.fn(async () => 'beta-mod');
        const registry = defineLazyRegistry({alpha: loadAlpha, beta: loadBeta});

        expect(registry.keys).toEqual(['alpha', 'beta']);
        expect(registry.has('alpha')).toBe(true);
        expect(registry.has('gamma')).toBe(false);

        expect(await registry.load('alpha')).toBe('alpha-mod');
        expect(loadAlpha).toHaveBeenCalledTimes(1);
        expect(loadBeta).not.toHaveBeenCalled();
        expect(registry.isLoaded('alpha')).toBe(true);
        expect(registry.isLoaded('beta')).toBe(false);
    });
});
