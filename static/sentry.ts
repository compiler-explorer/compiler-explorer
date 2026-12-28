// Copyright (c) 2023, Compiler Explorer Authors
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

import type {CaptureContext} from '@sentry/core';
import type GoldenLayout from 'golden-layout';

import {defineLazyLoader} from './lazy.js';
import {options} from './options.js';
import type {SiteSettings} from './settings.js';

export const sentryRuntimeLoader = defineLazyLoader(() => import('./sentry-runtime.js'));

const queuedCaptures: Array<{value: unknown; context?: string}> = [];
let earlyListenersInstalled = false;

function onEarlyError(event: ErrorEvent) {
    queuedCaptures.push({value: event.error ?? new Error(event.message), context: 'early window error'});
}

function onEarlyRejection(event: PromiseRejectionEvent) {
    queuedCaptures.push({value: event.reason, context: 'early unhandledrejection'});
}

function removeEarlyListeners() {
    if (!earlyListenersInstalled || typeof window === 'undefined') return;
    earlyListenersInstalled = false;
    window.removeEventListener('error', onEarlyError);
    window.removeEventListener('unhandledrejection', onEarlyRejection);
}

export function setSentryLayout(layout: GoldenLayout, initialAllowSendCode = false) {
    if (!options.statusTrackingEnabled || !options.sentryDsn) return;
    let allowSendCode = initialAllowSendCode;
    const onSettingsChange = (newSettings: SiteSettings) => {
        allowSendCode = newSettings.allowStoreCodeDebug;
    };
    layout.eventHub.on('settingsChange', onSettingsChange);
    void sentryRuntimeLoader
        .load()
        .then(runtime => {
            layout.eventHub.off('settingsChange', onSettingsChange);
            runtime.attachSentryLayout(layout, allowSendCode);
        })
        .catch(() => {
            layout.eventHub.off('settingsChange', onSettingsChange);
        });
}

export function SetupSentry() {
    if (!options.statusTrackingEnabled || !options.sentryDsn) return;
    if (!earlyListenersInstalled && typeof window !== 'undefined') {
        earlyListenersInstalled = true;
        window.addEventListener('error', onEarlyError);
        window.addEventListener('unhandledrejection', onEarlyRejection);
    }
    void sentryRuntimeLoader
        .load()
        .then(runtime => {
            runtime.initSentryRuntime();
            removeEarlyListeners();
            for (const item of queuedCaptures.splice(0)) {
                runtime.captureInSentry(item.value, item.context);
            }
        })
        .catch(() => {
            removeEarlyListeners();
        });
}

export function SentryCapture(value: unknown, context?: string) {
    if (!options.statusTrackingEnabled || !options.sentryDsn) return;
    const loaded = sentryRuntimeLoader.peek();
    if (loaded) {
        loaded.captureInSentry(value, context);
        return;
    }
    queuedCaptures.push({value, context});
    SetupSentry();
}

export function SentryCaptureMessage(message: string, context?: CaptureContext) {
    if (!options.statusTrackingEnabled || !options.sentryDsn) return;
    void sentryRuntimeLoader
        .load()
        .then(runtime => {
            runtime.initSentryRuntime();
            runtime.captureMessageInSentry(message, context);
        })
        .catch(() => {});
}
