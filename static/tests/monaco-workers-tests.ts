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
import type * as monaco from 'monaco-editor';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {loadMonacoWorkersWithRetry} from '../monaco-workers.js';

vi.mock('@sentry/browser', () => ({captureMessage: vi.fn()}));

class FakeWorker extends EventTarget {
    static started: FakeWorker[] = [];
    terminated = false;

    constructor(
        readonly url: string,
        readonly options: WorkerOptions,
    ) {
        super();
        FakeWorker.started.push(this);
    }

    terminate() {
        this.terminated = true;
    }

    becomeReady() {
        this.dispatchEvent(new MessageEvent('message', {data: 'ce-monaco-worker-ready'}));
    }

    failToLoad() {
        const error = new ErrorEvent('error', {message: 'uncaught exception: undefined', cancelable: true});
        this.dispatchEvent(error);
        return error;
    }
}

class UncreatableWorker {
    constructor() {
        throw new DOMException('blocked', 'SecurityError');
    }
}

describe('loadMonacoWorkersWithRetry', () => {
    let environment: monaco.Environment;
    let bootstraps: Blob[];

    function getWorker() {
        return environment.getWorker?.('workerMain.js', 'editorWorkerService') as Promise<Worker>;
    }

    beforeEach(() => {
        vi.useFakeTimers();
        FakeWorker.started = [];
        bootstraps = [];
        vi.stubGlobal('Worker', FakeWorker);
        vi.spyOn(URL, 'createObjectURL').mockImplementation(blob => {
            bootstraps.push(blob as Blob);
            return 'blob:bootstrap';
        });
        vi.spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
        environment = {getWorkerUrl: () => 'https://static.example/editor.worker.js'};
        loadMonacoWorkersWithRetry(environment);
    });

    afterEach(() => {
        vi.useRealTimers();
        vi.unstubAllGlobals();
        vi.restoreAllMocks();
        vi.mocked(Sentry.captureMessage).mockClear();
    });

    it('starts a module worker that imports the worker bundle and says when it is ready', async () => {
        void getWorker();
        expect(FakeWorker.started[0].options).toEqual({name: 'editorWorkerService', type: 'module'});
        await expect(bootstraps[0].text()).resolves.toBe(
            'await import("https://static.example/editor.worker.js");postMessage("ce-monaco-worker-ready");',
        );
    });

    it('hands Monaco the worker once it is ready, and leaves its later errors alone', async () => {
        const worker = getWorker();
        FakeWorker.started[0].becomeReady();
        await expect(worker).resolves.toBe(FakeWorker.started[0]);
        expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:bootstrap');
        expect(FakeWorker.started[0].failToLoad().defaultPrevented).toBe(false);
    });

    it('cancels a failed load and tries again', async () => {
        const worker = getWorker();
        const failure = FakeWorker.started[0].failToLoad();
        expect(failure.defaultPrevented).toBe(true);
        expect(FakeWorker.started[0].terminated).toBe(true);

        await vi.advanceTimersByTimeAsync(1000);
        FakeWorker.started[1].becomeReady();
        await expect(worker).resolves.toBe(FakeWorker.started[1]);
        expect(Sentry.captureMessage).not.toHaveBeenCalled();
    });

    it('reports a worker that never loads once, and leaves Monaco waiting rather than rejecting', async () => {
        let settled = false;
        getWorker().then(
            () => (settled = true),
            () => (settled = true),
        );
        for (let attempt = 0; attempt < 6; attempt++) {
            FakeWorker.started[attempt].failToLoad();
            await vi.advanceTimersByTimeAsync(60_000);
        }

        expect(FakeWorker.started).toHaveLength(6);
        expect(settled).toBe(false);
        expect(Sentry.captureMessage).toHaveBeenCalledExactlyOnceWith(
            'Monaco editorWorkerService worker failed to load',
            {
                level: 'warning',
                fingerprint: ['monaco-worker-load-failure', 'editorWorkerService'],
                extra: {reason: 'uncaught exception: undefined', attempts: 6},
            },
        );
    });

    it("throws when the worker can't be created, so that Monaco runs the worker's code on the page", () => {
        vi.stubGlobal('Worker', UncreatableWorker);
        expect(getWorker).toThrow('blocked');
        expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:bootstrap');
    });

    it("keeps retrying when the worker can't be created on a retry", async () => {
        const worker = getWorker();
        FakeWorker.started[0].failToLoad();
        vi.stubGlobal('Worker', UncreatableWorker);
        await vi.advanceTimersByTimeAsync(1000);

        vi.stubGlobal('Worker', FakeWorker);
        await vi.advanceTimersByTimeAsync(2000);
        FakeWorker.started[1].becomeReady();
        await expect(worker).resolves.toBe(FakeWorker.started[1]);
    });
});
