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

import {Writable} from 'node:stream';

import {afterEach, describe, expect, it, vi} from 'vitest';
import winston from 'winston';

import {logger, withoutRequestId, withRequestId} from '../lib/logger.js';

const toPapertrail: string[] = [];
vi.mock('winston-papertrail', () => ({
    Papertrail: class {
        on() {}
        sendMessage(_host: string, _program: string, _level: string, message: string) {
            toPapertrail.push(message);
        }
    },
}));

/** Collects what the logger writes, formatted as it would be on the console. */
function captureLines(): string[] {
    const lines: string[] = [];
    const stream = new Writable({
        write(chunk, _encoding, callback) {
            lines.push(chunk.toString().trimEnd());
            // Slower than the logging, so that lines queue up inside winston.
            setImmediate(callback);
        },
        highWaterMark: 1,
    });
    capture = new winston.transports.Stream({stream});
    logger.add(capture);
    return lines;
}

let capture: winston.transport | undefined;

describe('Request ids in the log', () => {
    afterEach(() => {
        if (capture) logger.remove(capture);
        capture = undefined;
    });

    it('go in front of every line a request logs, and nowhere else', async () => {
        const lines = captureLines();
        logger.info('before');
        await withRequestId('one', async () => {
            logger.info('running', {command: 'gcc'});
            await new Promise(resolve => setTimeout(resolve, 1));
            logger.error('failed:\nbadly');
            withoutRequestId(() => logger.info('shared'));
        });
        logger.info('after');

        await vi.waitFor(() => expect(lines).toHaveLength(5));
        expect(lines).toEqual([
            'info: before',
            'info: [one] running {"command":"gcc"}',
            'error: [one] failed:\\nbadly',
            'info: shared',
            'info: after',
        ]);
    });

    it('leave a logged error as it was', async () => {
        const lines = captureLines();
        const error = new Error('broken');
        withRequestId('one', () => {
            logger.error(error);
            logger.error(error);
        });

        await vi.waitFor(() => expect(lines).toEqual(['error: [one] broken', 'error: [one] broken']));
        expect(error.message).toEqual('broken');
    });

    it('reach Papertrail even if what is logged has a message of its own', async () => {
        vi.resetModules();
        const fresh = await import('../lib/logger.js');
        fresh.initialiseLogging({
            debug: false,
            logHost: 'localhost',
            logPort: 1,
            suppressConsoleLog: true,
            paperTrailIdentifier: 'test',
        });

        fresh.withRequestId('one', () => fresh.logger.error('failed:', {message: 'broken', status: 500}));
        await vi.waitFor(() => expect(toPapertrail.join()).toContain('[one] broken'));
    });

    it('stay with their own requests when many overlap', async () => {
        const lines = captureLines();
        const ids = Array.from({length: 50}, (_, i) => `r${i}`);
        await Promise.all(
            ids.map(id =>
                withRequestId(id, async () => {
                    logger.info(id);
                    await new Promise(resolve => setImmediate(resolve));
                    logger.info(id);
                }),
            ),
        );

        await vi.waitFor(() => expect(lines).toHaveLength(100));
        expect(lines.filter(line => !/^info: \[(r\d+)\] \1$/.test(line))).toEqual([]);
    });
});
