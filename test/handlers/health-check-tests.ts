// Copyright (c) 2017, Compiler Explorer Authors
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

import fs from 'node:fs/promises';
import path from 'node:path';

import express from 'express';
import request from 'supertest';
import {afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi} from 'vitest';

import {CompilationQueue} from '../../lib/compilation-queue.js';
import {HealthcheckController} from '../../lib/handlers/api/healthcheck-controller.js';
import {logger} from '../../lib/logger.js';
import {newTempDir} from '../utils.js';

// Generous for a queue that is moving; the stuck-queue tests use a short one of their own.
const queueTimeoutMs = 1000;

describe('Health checks', () => {
    let app: express.Express;
    let compilationQueue: CompilationQueue;

    beforeEach(() => {
        const compileHandlerMock = {
            hasLanguages: () => true,
        };
        compilationQueue = new CompilationQueue(1, 1000 * 1000, 1000 * 1000);
        app = express();
        const controller = new HealthcheckController(
            compilationQueue,
            null,
            compileHandlerMock,
            false,
            0,
            queueTimeoutMs,
        );
        app.use(controller.createRouter());
    });

    it('should respond with OK', async () => {
        await request(app).get('/healthcheck').expect(200, 'Everything is awesome');
    });

    it('should use compilation queue', async () => {
        let count = 0;
        // @ts-expect-error: bypass the private queue property
        compilationQueue.pool.queue.addEventListener('active', () => {
            count++;
        });
        await request(app).get('/healthcheck');
        expect(count).toEqual(1);
    });
});

describe('Health checks without lang/comp', () => {
    let app: express.Express;
    let compilationQueue: CompilationQueue;

    beforeEach(() => {
        const compileHandlerMock = {
            hasLanguages: () => false,
        };
        compilationQueue = new CompilationQueue(1, 1000 * 1000, 1000 * 1000);
        app = express();
        const controller = new HealthcheckController(
            compilationQueue,
            null,
            compileHandlerMock,
            false,
            0,
            queueTimeoutMs,
        );
        app.use(controller.createRouter());
    });

    it('should respond with error', async () => {
        await request(app).get('/healthcheck').expect(500);
    });
});

describe('Health checks without lang/comp but in execution worker mode', () => {
    let app: express.Express;
    let compilationQueue: CompilationQueue;

    beforeEach(() => {
        const compileHandlerMock = {
            hasLanguages: () => false,
        };
        compilationQueue = new CompilationQueue(1, 1000 * 1000, 1000 * 1000);
        app = express();
        const controller = new HealthcheckController(
            compilationQueue,
            null,
            compileHandlerMock,
            true,
            0,
            queueTimeoutMs,
        );
        app.use(controller.createRouter());
    });

    it('should respond with ok', async () => {
        await request(app).get('/healthcheck').expect(200);
    });
});

describe('Health checks on disk', () => {
    let healthyApp: express.Express;
    let unhealthyApp: express.Express;
    let dir: string;

    beforeAll(async () => {
        dir = newTempDir();
        await fs.writeFile(path.join(dir, '.health'), 'Everything is fine');

        const compileHandlerMock = {
            hasLanguages: () => true,
        };
        const compilationQueue = new CompilationQueue(1, 1000 * 1000, 1000 * 1000);

        healthyApp = express();
        const hc1 = new HealthcheckController(
            compilationQueue,
            path.join(dir, '.health'),
            compileHandlerMock,
            false,
            0,
            queueTimeoutMs,
        );
        healthyApp.use(hc1.createRouter());

        unhealthyApp = express();
        const hc2 = new HealthcheckController(
            compilationQueue,
            path.join(dir, '.nonexist'),
            compileHandlerMock,
            false,
            0,
            queueTimeoutMs,
        );
        unhealthyApp.use(hc2.createRouter());
    });

    afterAll(async () => {
        await fs.rm(dir, {recursive: true, force: true});
    });

    it('should respond with 500 when file not found', async () => {
        await request(unhealthyApp).get('/healthcheck').expect(500);
    });

    it('should respond with OK and file contents when found', async () => {
        await request(healthyApp)
            .get('/healthcheck')
            .expect(200, 'Everything is fine')
            .expect('content-type', /text\/html/);
    });
});

describe('Health checks for free temp space', () => {
    let app: express.Express;

    const oneMiB = 1024 * 1024;

    function makeApp(minFreeSpaceMiB: number): express.Express {
        const compileHandlerMock = {
            hasLanguages: () => true,
        };
        const compilationQueue = new CompilationQueue(1, 1000 * 1000, 1000 * 1000);
        const result = express();
        const controller = new HealthcheckController(
            compilationQueue,
            null,
            compileHandlerMock,
            false,
            minFreeSpaceMiB,
            queueTimeoutMs,
        );
        result.use(controller.createRouter());
        return result;
    }

    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('should respond with OK when there is enough free space', async () => {
        app = makeApp(100);
        vi.spyOn(fs, 'statfs').mockResolvedValue({bavail: 200, bsize: oneMiB} as any);
        await request(app).get('/healthcheck').expect(200, 'Everything is awesome');
    });

    it('should respond with 500 when free space is below the minimum', async () => {
        app = makeApp(100);
        vi.spyOn(fs, 'statfs').mockResolvedValue({bavail: 99, bsize: oneMiB} as any);
        await request(app).get('/healthcheck').expect(500);
    });

    it('should respond with OK when free space is exactly the minimum', async () => {
        app = makeApp(100);
        vi.spyOn(fs, 'statfs').mockResolvedValue({bavail: 100, bsize: oneMiB} as any);
        await request(app).get('/healthcheck').expect(200, 'Everything is awesome');
    });

    it('should respond with 500 when free space cannot be determined', async () => {
        app = makeApp(100);
        vi.spyOn(fs, 'statfs').mockRejectedValue(new Error('no statfs here'));
        await request(app).get('/healthcheck').expect(500);
    });

    it('should not check free space when disabled', async () => {
        app = makeApp(0);
        const statfsSpy = vi.spyOn(fs, 'statfs');
        await request(app).get('/healthcheck').expect(200, 'Everything is awesome');
        expect(statfsSpy).not.toHaveBeenCalled();
    });
});

describe('Health checks with a stuck compilation queue', () => {
    let app: express.Express;
    let compilationQueue: CompilationQueue;
    let releaseSlot: () => void;

    beforeEach(() => {
        const compileHandlerMock = {
            hasLanguages: () => true,
        };
        compilationQueue = new CompilationQueue(1, 1000 * 1000, 1000 * 1000);
        // Occupy the only slot until the test lets it go.
        void compilationQueue.enqueue(() => new Promise<void>(resolve => (releaseSlot = resolve)));
        app = express();
        const controller = new HealthcheckController(compilationQueue, null, compileHandlerMock, false, 0, 50);
        app.use(controller.createRouter());
    });

    afterEach(() => {
        releaseSlot();
    });

    it('should respond with error rather than wait for the queue', async () => {
        await request(app).get('/healthcheck').expect(500);
    });

    it('should recover once the queue moves again', async () => {
        await request(app).get('/healthcheck').expect(500);
        releaseSlot();
        await request(app).get('/healthcheck').expect(200, 'Everything is awesome');
    });
});

describe('Health checks with a failing compilation queue', () => {
    it('should respond with error when the queue rejects the probe', async () => {
        const compilationQueue = new CompilationQueue(1, 1000 * 1000, 1000 * 1000);
        vi.spyOn(compilationQueue, 'enqueue').mockImplementation(() => Promise.reject(new Error('queue is broken')));
        const app = express();
        const controller = new HealthcheckController(
            compilationQueue,
            null,
            {hasLanguages: () => true},
            false,
            0,
            queueTimeoutMs,
        );
        app.use(controller.createRouter());
        const errorSpy = vi.spyOn(logger, 'error');
        await request(app).get('/healthcheck').expect(500);
        // Reported as a queue failure, not left to escape as an unhandled error from the handler.
        expect(errorSpy).toHaveBeenCalledWith(expect.stringContaining('compilation queue did not run a job'));
        vi.restoreAllMocks();
    });
});
