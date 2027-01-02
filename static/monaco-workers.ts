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

import {defineLazyLoader} from './lazy.js';

const sentrySdkLoader = defineLazyLoader(() => import('@sentry/browser'));

const READY = 'ce-monaco-worker-ready';
const RETRY_DELAYS_MS = [1000, 2000, 4000, 8000, 16000];

type Attempt = {worker: Worker} | {failure: string};

// Throws if the worker can't even be created, as Monaco's own worker creation does, which makes Monaco fall back to
// running the worker's code on the page.
function startWorker(url: string, label: string): Promise<Attempt> {
    const bootstrap = URL.createObjectURL(
        new Blob([`await import(${JSON.stringify(url)});postMessage(${JSON.stringify(READY)});`], {
            type: 'text/javascript',
        }),
    );
    let worker: Worker;
    try {
        worker = new Worker(bootstrap, {name: label, type: 'module'});
    } catch (e) {
        URL.revokeObjectURL(bootstrap);
        throw e;
    }
    return new Promise(resolve => {
        const settle = (attempt: Attempt) => {
            worker.removeEventListener('message', onMessage);
            worker.removeEventListener('error', onError);
            URL.revokeObjectURL(bootstrap);
            resolve(attempt);
        };
        const onMessage = (event: MessageEvent) => {
            if (event.data === READY) settle({worker});
        };
        const onError = (event: Event) => {
            // Uncancelled, the worker's error is reported again as an uncaught error on the page.
            event.preventDefault();
            worker.terminate();
            settle({failure: event instanceof ErrorEvent && event.message ? event.message : `${event.type} event`});
        };
        worker.addEventListener('message', onMessage);
        worker.addEventListener('error', onError);
    });
}

async function retryWorker(firstAttempt: Promise<Attempt>, url: string, label: string): Promise<Worker> {
    let attempt = await firstAttempt;
    for (const delay of RETRY_DELAYS_MS) {
        if ('worker' in attempt) return attempt.worker;
        await new Promise(resolve => setTimeout(resolve, delay));
        try {
            attempt = await startWorker(url, label);
        } catch (e) {
            // Monaco already has our promise by now, so throwing can no longer make it fall back.
            attempt = {failure: String(e)};
        }
    }
    if ('worker' in attempt) return attempt.worker;
    const Sentry = await sentrySdkLoader.load();
    Sentry.captureMessage(`Monaco ${label} worker failed to load`, {
        level: 'warning',
        fingerprint: ['monaco-worker-load-failure', label],
        extra: {reason: attempt.failure, attempts: RETRY_DELAYS_MS.length + 1},
    });
    // Rejecting would leave Monaco waiting just the same, and add an unhandled rejection.
    return new Promise(() => {});
}

// Monaco starts each worker as a module that imports the worker bundle, and doesn't notice when that import fails (a
// dropped connection, the page unloading): requests to the worker wait forever, so diffs never appear, and the failure
// reaches the page as an uncaught error and unhandled rejections (microsoft/monaco-editor#5640). Its fallback to
// running the worker's code on the page breaks when several requests are waiting, so instead we retry the load
// quietly, and report it only if it never succeeds.
export function loadMonacoWorkersWithRetry(environment = globalThis.MonacoEnvironment) {
    const getWorkerUrl = environment?.getWorkerUrl;
    if (!environment || !getWorkerUrl) return;
    environment.getWorker = (moduleId, label) => {
        const url = new URL(getWorkerUrl.call(environment, moduleId, label), document.baseURI).href;
        return retryWorker(startWorker(url, label), url, label);
    };
}
