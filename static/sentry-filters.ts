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

import * as Sentry from '@sentry/browser';

import {isRateLimited} from './services/fetch-json.js';

const WORKER_ERROR_VALUE = 'Event `Event` (type=error) captured as exception';
const UNHANDLED_REJECTION_MECHANISM = 'auto.browser.global_handlers.onunhandledrejection';
const TIMER_MECHANISM = 'auto.browser.browserapierrors.setTimeout';
// What Chrome, Safari and Firefox say when fetch() gets no response at all. Sentry's fetch instrumentation appends
// the host, e.g. "Failed to fetch (godbolt.org)".
const FETCH_NETWORK_ERROR =
    /^(Failed to fetch|Load failed|NetworkError when attempting to fetch resource\.)( \(.*\))?$/;

// A fetch with no response failed in the user's own network or browser (offline, a flaky connection, a blocking
// extension). There is nothing for us to act on, and each failing request otherwise opens its own Sentry issue.
export function isFetchNetworkError(value: unknown): boolean {
    return value instanceof Error && value.name === 'TypeError' && FETCH_NETWORK_ERROR.test(value.message);
}

export function isUnactionableFetchError(value: unknown): boolean {
    return isFetchNetworkError(value) || isRateLimited(value);
}

function isUrlFrame(frame: Sentry.StackFrame): boolean {
    return /^https?:\/\//.test(frame.filename ?? '');
}

function isScriptFileFrame(frame: Sentry.StackFrame): boolean {
    return isUrlFrame(frame) && /\.m?js(\?.*)?$/.test(frame.filename ?? '');
}

function isPageFrame(frame: Sentry.StackFrame): boolean {
    return isUrlFrame(frame) && !isScriptFileFrame(frame);
}

// Browser extensions and adware inject scripts whose frames are attributed to the page itself. None of our own inline
// scripts call fetch(), so a failed fetch made purely from page frames isn't ours. The innermost frame may be Sentry's
// fetch wrapper, which lives in one of our bundles; source maps aren't applied yet, so only its position identifies it.
export function isInjectedFetchError(event: Sentry.ErrorEvent): boolean {
    const exception = event.exception?.values?.[0];
    if (
        exception?.type !== 'TypeError' ||
        exception.mechanism?.type !== UNHANDLED_REJECTION_MECHANISM ||
        !FETCH_NETWORK_ERROR.test(exception.value ?? '')
    ) {
        return false;
    }
    const frames = exception.stacktrace?.frames ?? [];
    const innermost = frames.at(-1);
    const callers = innermost && isScriptFileFrame(innermost) ? frames.slice(0, -1) : frames;
    return callers.length > 0 && callers.every(isPageFrame);
}

// Scanner browsers (e.g. old Chromium on Windows from cloud data centres) fail to start our web workers. The
// resulting error carries no message or stack, so there is nothing to act on.
export function isWorkerErrorNoise(event: Sentry.ErrorEvent): boolean {
    const exception = event.exception?.values?.[0];
    return (
        exception?.value === WORKER_ERROR_VALUE &&
        exception.mechanism?.type?.startsWith('auto.browser.browserapierrors.') === true
    );
}

// Monaco reports an internal error by rethrowing it from a timer as `new Error(message + '\n\n' + stack)`. Chrome
// starts `stack` with the message, so the original frames are parsed along with the rethrow site. Firefox and Safari
// don't, leaving only the rethrow site, so every Monaco error from those browsers lands in one Sentry issue.
export function restoreRethrownFrames(event: Sentry.ErrorEvent): void {
    const exception = event.exception?.values?.[0];
    if (exception?.mechanism?.type !== TIMER_MECHANISM || !exception.value) return;
    const stackStart = exception.value.indexOf('\n\n');
    if (stackStart < 0) return;
    const original = Sentry.defaultStackParser(exception.value.slice(stackStart + 2));
    const throwSite = original[original.length - 1];
    if (!throwSite) return;
    const frames = exception.stacktrace?.frames ?? [];
    const alreadyParsed = frames.some(
        frame =>
            frame.filename === throwSite.filename &&
            frame.lineno === throwSite.lineno &&
            frame.colno === throwSite.colno,
    );
    if (alreadyParsed) return;
    exception.stacktrace = {...exception.stacktrace, frames: [...frames, ...original]};
}
