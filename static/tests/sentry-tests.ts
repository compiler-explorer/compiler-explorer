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

import type GoldenLayout from 'golden-layout';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

const eventProcessors: Array<(event: Record<string, any>) => Record<string, any>> = [];
vi.mock('@sentry/browser', () => ({
    addEventProcessor: (fn: (event: Record<string, any>) => Record<string, any>) => {
        eventProcessors.push(fn);
    },
    init: vi.fn(),
    captureException: vi.fn(),
    captureMessage: vi.fn(),
}));

import {options} from '../options.js';
import {sentryRuntimeLoader, setSentryLayout} from '../sentry.js';
import {attachSentryLayout} from '../sentry-runtime.js';
import type {SiteSettings} from '../settings.js';

function fakeLayout() {
    const listeners = new Map<string, Set<(...args: any[]) => void>>();
    return {
        eventHub: {
            on(event: string, fn: (...args: any[]) => void) {
                let set = listeners.get(event);
                if (!set) {
                    set = new Set();
                    listeners.set(event, set);
                }
                set.add(fn);
            },
            off(event: string, fn: (...args: any[]) => void) {
                listeners.get(event)?.delete(fn);
            },
            emit(event: string, ...args: unknown[]) {
                for (const fn of listeners.get(event) ?? []) fn(...args);
            },
        },
        listenerCount(event: string) {
            return listeners.get(event)?.size ?? 0;
        },
    };
}

describe('setSentryLayout', () => {
    const origStatusTracking = options.statusTrackingEnabled;
    const origDsn = options.sentryDsn;

    beforeEach(() => {
        options.statusTrackingEnabled = true;
        options.sentryDsn = 'https://examplePublicKey@o0.ingest.sentry.io/0';
    });

    afterEach(() => {
        options.statusTrackingEnabled = origStatusTracking;
        options.sentryDsn = origDsn;
        vi.restoreAllMocks();
    });

    it('forwards allowStoreCodeDebug from settingsChange emitted before sentry-runtime finishes loading', async () => {
        let resolveRuntime!: (mod: any) => void;
        const runtimePromise = new Promise<any>(resolve => {
            resolveRuntime = resolve;
        });
        vi.spyOn(sentryRuntimeLoader, 'load').mockReturnValue(runtimePromise);

        const layout = fakeLayout();
        setSentryLayout(layout as unknown as GoldenLayout, false);

        // main.ts emits initial settingsChange synchronously before the async Sentry chunk resolves.
        layout.eventHub.emit('settingsChange', {allowStoreCodeDebug: true} as SiteSettings);

        const attachSentryLayout = vi.fn();
        resolveRuntime({attachSentryLayout});
        await Promise.resolve();
        await Promise.resolve();

        expect(attachSentryLayout).toHaveBeenCalledWith(layout, true);
        expect(layout.listenerCount('settingsChange')).toBe(0);
    });

    it('preserves initialAllowSendCode when no settingsChange fires before runtime loads', async () => {
        const attachSentryLayout = vi.fn();
        vi.spyOn(sentryRuntimeLoader, 'load').mockResolvedValue({attachSentryLayout} as any);

        const layout = fakeLayout();
        setSentryLayout(layout as unknown as GoldenLayout, true);
        await Promise.resolve();
        await Promise.resolve();

        expect(attachSentryLayout).toHaveBeenCalledWith(layout, true);
        expect(layout.listenerCount('settingsChange')).toBe(0);
    });
});

describe('attachSentryLayout', () => {
    beforeEach(() => {
        eventProcessors.length = 0;
    });

    afterEach(() => vi.restoreAllMocks());

    it('attaches full_url to Sentry events immediately when initialAllowSendCode is true', () => {
        (window as any).httpRoot = '/';

        const layout = {
            ...fakeLayout(),
            toConfig: () => ({content: []}),
        };

        attachSentryLayout(layout as unknown as GoldenLayout, true);
        expect(eventProcessors).toHaveLength(1);

        const eventWithAllowed = eventProcessors[0]({});
        expect(eventWithAllowed.extra?.['full_url']).toMatch(/^http.*#/);

        layout.eventHub.emit('settingsChange', {allowStoreCodeDebug: false} as SiteSettings);
        const eventAfterOptOut = eventProcessors[0]({});
        expect(eventAfterOptOut.extra).toBeUndefined();
    });
});
