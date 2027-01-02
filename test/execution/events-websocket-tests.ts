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

import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {EventsWsWaiter, PersistentEventsSender} from '../../lib/execution/events-websocket.js';
import {currentRequestId, withRequestId} from '../../lib/logger.js';
import {CompilationResult} from '../../types/compilation/compilation.interfaces.js';

vi.mock('ws', async () => {
    const {EventEmitter} = await import('node:events');

    class FakeWebSocket extends EventEmitter {
        static readonly OPEN = 1;
        static readonly CLOSED = 3;
        static instances: FakeWebSocket[] = [];

        readyState: number = FakeWebSocket.OPEN;
        sent: string[] = [];
        requestId: string | undefined;

        constructor(
            public url: string,
            public options?: {handshakeTimeout?: number},
        ) {
            super();
            FakeWebSocket.instances.push(this);
            this.requestId = currentRequestId();
        }

        send(data: string) {
            this.sent.push(data);
        }

        ping() {}

        terminate() {}

        close() {}
    }

    return {WebSocket: FakeWebSocket};
});

const {WebSocket: FakeWebSocket} = (await import('ws')) as any;

const props = (key: string, defaultValue?: any) =>
    key === 'execqueue.events_url' ? 'ws://events.example/api' : defaultValue;

const emptyResult = {code: 0, stdout: [], stderr: [], timedOut: false} as unknown as CompilationResult;

function latestSocket() {
    return FakeWebSocket.instances[FakeWebSocket.instances.length - 1];
}

describe('PersistentEventsSender permanent failure', () => {
    beforeEach(() => {
        FakeWebSocket.instances = [];
        vi.useFakeTimers();
    });

    afterEach(() => {
        vi.useRealTimers();
    });

    // Burn through every reconnect attempt without ever reaching a successful 'open', which is what
    // resets the attempt counter.
    function failPermanently() {
        for (let attempt = 0; attempt < 5; attempt++) {
            latestSocket().emit('close');
            vi.advanceTimersByTime(60000);
        }
        latestSocket().emit('close');
    }

    it('rejects in-flight acknowledgements so the sender does not stay busy forever', async () => {
        const sender = new PersistentEventsSender(props);
        latestSocket().emit('open');

        const sent = sender.send('some-guid', emptyResult);
        expect(sender.getPendingAckCount()).toEqual(1);

        failPermanently();

        await expect(sent).rejects.toThrow('WebSocket connection failed permanently');
        expect(sender.hasFailedPermanently()).toBe(true);
        expect(sender.getPendingAckCount()).toEqual(0);
    });

    it('reports itself unready once it has failed permanently', async () => {
        const sender = new PersistentEventsSender(props);
        latestSocket().emit('open');
        expect(sender.isReadyForNewMessages()).toBe(true);

        const sent = sender.send('some-guid', emptyResult);
        failPermanently();
        await expect(sent).rejects.toThrow();

        expect(sender.isReadyForNewMessages()).toBe(false);
    });

    it('does not tie the connection to the request during which it was made', () => {
        withRequestId('a-request', () => new PersistentEventsSender(props));
        expect(latestSocket().requestId).toBeUndefined();
    });

    it('passes a handshakeTimeout so an unanswered upgrade cannot hang forever', () => {
        new PersistentEventsSender(props);
        expect(latestSocket().options?.handshakeTimeout).toBe(10000);
    });

    it('rejects queued messages that never made it onto the wire', async () => {
        const sender = new PersistentEventsSender(props);

        // Never opened, so the message sits in the queue rather than in pendingAcks.
        const sent = sender.send('some-guid', emptyResult);
        failPermanently();

        await expect(sent).rejects.toThrow('WebSocket connection failed permanently');
    });

    it('counts an error followed by close as one failed connection', () => {
        const sender = new PersistentEventsSender(props);

        latestSocket().emit('error', new Error('Unexpected server response: 500'));
        latestSocket().emit('close');

        expect((sender as any).reconnectAttempts).toBe(1);
    });

    it('keeps retrying after the retry budget has been spent', () => {
        const random = vi.spyOn(Math, 'random').mockReturnValue(0);
        try {
            const sender = new PersistentEventsSender(props);
            failPermanently();
            expect(sender.hasFailedPermanently()).toBe(true);

            const socketsBeforeRetry = FakeWebSocket.instances.length;
            vi.advanceTimersByTime(60_000);

            expect(FakeWebSocket.instances.length).toBe(socketsBeforeRetry + 1);
        } finally {
            random.mockRestore();
        }
    });

    it('stops reporting permanent failure once a replacement connection answers a ping', () => {
        const random = vi.spyOn(Math, 'random').mockReturnValue(0);
        try {
            const sender = new PersistentEventsSender(props);
            failPermanently();
            expect(sender.hasFailedPermanently()).toBe(true);

            vi.advanceTimersByTime(60_000);
            latestSocket().emit('open');
            vi.advanceTimersByTime(30_000);
            expect(latestSocket().sent).toEqual(['ping']);
            expect(sender.hasFailedPermanently()).toBe(true);
            latestSocket().emit('message', 'pong');

            expect(sender.hasFailedPermanently()).toBe(false);
            expect(sender.isReadyForNewMessages()).toBe(true);
        } finally {
            random.mockRestore();
        }
    });

    it('keeps reporting permanent failure when a replacement closes straight away', () => {
        const random = vi.spyOn(Math, 'random').mockReturnValue(0);
        try {
            const sender = new PersistentEventsSender(props);
            failPermanently();

            vi.advanceTimersByTime(60_000);
            latestSocket().emit('open');
            latestSocket().emit('close');
            vi.advanceTimersByTime(30_000);

            expect(sender.hasFailedPermanently()).toBe(true);
        } finally {
            random.mockRestore();
        }
    });

    it('ignores a failed socket closing after its replacement has opened', () => {
        const sender = new PersistentEventsSender(props);
        const failedSocket = latestSocket();
        failedSocket.emit('error', new Error('read ECONNRESET'));
        vi.advanceTimersByTime(1000);
        expect(latestSocket()).not.toBe(failedSocket);
        latestSocket().emit('open');

        failedSocket.emit('close');

        expect(sender.isReadyForNewMessages()).toBe(true);
    });

    it('rejects a result in flight when a replacement connection is lost before proving itself', async () => {
        const sender = new PersistentEventsSender(props);
        failPermanently();
        vi.advanceTimersByTime(60_000);
        latestSocket().emit('open');
        const sent = sender.send('some-guid', emptyResult);

        latestSocket().emit('close');

        await expect(sent).rejects.toThrow('WebSocket connection failed permanently');
        expect(sender.getPendingAckCount()).toBe(0);
    });

    it('rejects a result sent after the retry budget has been spent', async () => {
        const sender = new PersistentEventsSender(props);
        failPermanently();

        await expect(sender.send('late', emptyResult)).rejects.toThrow('WebSocket connection failed permanently');
    });
});

describe('EventsWsWaiter subscribe', () => {
    beforeEach(() => {
        FakeWebSocket.instances = [];
        vi.useFakeTimers();
    });

    afterEach(() => {
        vi.useRealTimers();
    });

    it('asks for an acknowledgement once the socket opens', () => {
        const waiter = new EventsWsWaiter(props);
        waiter.subscribe('some-guid').catch(() => {});
        latestSocket().emit('open');
        expect(latestSocket().sent).toEqual(['subscribe-with-ack: some-guid']);
    });

    it('resolves only once the relay acknowledges, and leaves no timer behind', async () => {
        const waiter = new EventsWsWaiter(props);
        let resolved = false;
        const subscribed = waiter.subscribe('some-guid').then(() => {
            resolved = true;
        });
        latestSocket().emit('open');
        latestSocket().emit('message', Buffer.from('subscribed: other-guid'));
        await vi.advanceTimersByTimeAsync(0);
        expect(resolved).toBe(false);
        latestSocket().emit('message', Buffer.from('subscribed: some-guid'));
        await subscribed;
        expect(vi.getTimerCount()).toEqual(0);
    });

    it('rejects when the relay never acknowledges and stops polling', async () => {
        const waiter = new EventsWsWaiter(props);
        const subscribed = waiter.subscribe('some-guid');
        const assertion = expect(subscribed).rejects.toThrow('not acknowledged within 5000ms');
        latestSocket().emit('open');
        vi.advanceTimersByTime(5000);
        await assertion;
        expect(vi.getTimerCount()).toEqual(0);
    });

    it('does not subscribe if the socket only opens after the deadline', async () => {
        const waiter = new EventsWsWaiter(props);
        const subscribed = waiter.subscribe('some-guid');
        const assertion = expect(subscribed).rejects.toThrow('not acknowledged within 5000ms');
        vi.advanceTimersByTime(5000);
        await assertion;
        latestSocket().emit('open');
        expect(latestSocket().sent).toEqual([]);
    });

    it('does not take the acknowledgement for the result', async () => {
        const waiter = new EventsWsWaiter(props);
        const subscribed = waiter.subscribe('some-guid');
        latestSocket().emit('open');
        latestSocket().emit('message', Buffer.from('subscribed: some-guid'));
        await subscribed;
        const data = waiter.data();
        latestSocket().emit('message', Buffer.from(JSON.stringify({guid: 'some-guid', code: 0})));
        await expect(data).resolves.toEqual({code: 0});
        await waiter.close();
    });

    it('rejects if sending the subscription throws and stops polling', async () => {
        const waiter = new EventsWsWaiter(props);
        const subscribed = waiter.subscribe('some-guid');
        const assertion = expect(subscribed).rejects.toThrow('send failed');
        latestSocket().send = () => {
            throw new Error('send failed');
        };
        latestSocket().emit('open');
        await assertion;
        expect(vi.getTimerCount()).toEqual(0);
    });

    it('rejects on a socket error and stops polling for it', async () => {
        const waiter = new EventsWsWaiter(props);
        const subscribed = waiter.subscribe('some-guid');
        const assertion = expect(subscribed).rejects.toThrow('websocket error');
        latestSocket().emit('error', new Error('boom'));
        vi.advanceTimersByTime(500);
        await assertion;
        expect(vi.getTimerCount()).toEqual(0);
    });

    it('rejects if the socket closes before opening and stops polling', async () => {
        const waiter = new EventsWsWaiter(props);
        const subscribed = waiter.subscribe('some-guid');
        const assertion = expect(subscribed).rejects.toThrow('websocket closed');
        latestSocket().emit('close');
        await assertion;
        expect(vi.getTimerCount()).toEqual(0);
    });
});
