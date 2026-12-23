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

import {EventEmitter} from 'node:events';

import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {
    EventsWsWaiter,
    PersistentEventsSender,
    RemoteExecutionTimeoutError,
} from '../lib/execution/events-websocket.js';

// The heartbeat only touches the socket and two timers, so a stand-in socket suffices.
function makeSender() {
    const sent: string[] = [];
    const sender = Object.create(PersistentEventsSender.prototype) as any;
    sender.heartbeatIntervalMs = 30_000;
    sender.pongTimeoutMs = 10_000;
    sender.lastActivityTime = Date.now();
    sender.pendingAcks = new Map();
    sender.isConnected = true;
    sender.ws = {
        readyState: 1,
        send: (data: string) => sent.push(data),
        terminate: vi.fn(),
        ping: vi.fn(),
    };
    return {sender, sent};
}

function makeSenderWithPending(guid: string, retryCount = 0) {
    const sent: string[] = [];
    const rejected: Error[] = [];
    const sender = Object.create(PersistentEventsSender.prototype) as any;
    sender.maxRetries = 3;
    sender.ackTimeoutMs = 3000;
    sender.stableConnectionMs = 30_000;
    sender.lastOpenedAt = 0;
    sender.reconnectAttempts = 0;
    sender.reconnectDelay = 1000;
    sender.isConnected = true;
    sender.ws = {readyState: 1, send: (d: string) => sent.push(d), terminate: vi.fn()};
    sender.pendingAcks = new Map([
        [
            guid,
            {
                timeout: setTimeout(() => {}, 60_000),
                retryCount,
                resolve: vi.fn(),
                reject: (e: Error) => rejected.push(e),
                messageData: {guid},
            },
        ],
    ]);
    return {sender, sent, rejected};
}

describe('Retrying an acknowledgement across reconnections', () => {
    beforeEach(() => vi.useFakeTimers());
    afterEach(() => vi.useRealTimers());

    // Reconnections arriving faster than ackTimeoutMs replace the timer before it fires, so
    // without spending budget here the same result is resent forever and pendingAcks never
    // empties - which keeps the worker from ever pulling new work again.
    it('spends a retry per reconnection', () => {
        const {sender, sent} = makeSenderWithPending('guid');
        sender.retryPendingAcknowledgments();
        expect(sender.pendingAcks.get('guid').retryCount).toBe(1);
        sender.retryPendingAcknowledgments();
        expect(sender.pendingAcks.get('guid').retryCount).toBe(2);
        expect(sent).toHaveLength(2);
    });

    it('spends no retry while the socket is closing, as nothing is sent', () => {
        const {sender, sent} = makeSenderWithPending('guid');
        sender.retryPendingAcknowledgments();
        sender.ws.readyState = 2;
        vi.advanceTimersByTime(3000);
        expect(sent).toHaveLength(1);
        expect(sender.pendingAcks.get('guid').retryCount).toBe(1);
    });

    it('drops a result that cannot be resent, so the worker can take work again', () => {
        const {sender, rejected} = makeSenderWithPending('guid');
        const error = new Error('cannot send');
        sender.ws.send = () => {
            throw error;
        };
        sender.awaitAck('guid', sender.pendingAcks.get('guid'));
        vi.advanceTimersByTime(3000);
        expect(rejected).toEqual([error]);
        expect(sender.pendingAcks.size).toBe(0);

        vi.advanceTimersByTime(30_000);
        expect(rejected).toHaveLength(1);
    });

    it('gives up on a result whose requester has stopped waiting, rather than resending it', () => {
        const {sender, sent, rejected} = makeSenderWithPending('guid');
        sender.pendingAcks.get('guid').expiresAtMs = Date.now() - 1;
        sender.retryPendingAcknowledgments();
        expect(sent).toHaveLength(0);
        expect(sender.pendingAcks.size).toBe(0);
        expect(rejected).toHaveLength(1);
    });

    it('gives up once the budget is spent, so the worker can take work again', () => {
        const {sender, rejected} = makeSenderWithPending('guid', 3);
        sender.retryPendingAcknowledgments();
        expect(sender.pendingAcks.size).toBe(0);
        expect(rejected).toHaveLength(1);
    });
});

describe('An acknowledgement wait that runs out while the socket is closing', () => {
    beforeEach(() => vi.useFakeTimers());
    afterEach(() => vi.useRealTimers());

    function sendThenStartClosing(expiresAtMs?: number) {
        const {sender, sent} = makeSender();
        sender.requireAcknowledgments = true;
        sender.maxRetries = 3;
        sender.ackTimeoutMs = 3000;
        sender.maxReconnectAttempts = 5;
        sender.reconnectAttempts = 0;
        sender.reconnectDelay = 1000;
        sender.messageQueue = [];
        const resolved = vi.fn();
        const rejected = vi.fn();
        sender.send('guid', {code: 0}, expiresAtMs).then(resolved, rejected);
        sender.ws.readyState = 2;
        return {sender, sent, resolved, rejected};
    }

    it('leaves the result to be delivered after reconnecting', async () => {
        const {sender, sent, resolved, rejected} = sendThenStartClosing();
        await vi.advanceTimersByTimeAsync(3000);
        expect(rejected).not.toHaveBeenCalled();

        sender.ws.readyState = 1;
        sender.retryPendingAcknowledgments();
        expect(sent).toHaveLength(2);
        sender.handleAcknowledgment('guid');
        await vi.advanceTimersByTimeAsync(0);
        expect(resolved).toHaveBeenCalledOnce();
        expect(rejected).not.toHaveBeenCalled();
    });

    it('rejects if the deadline has passed by the time it reconnects', async () => {
        const {sender, sent, rejected} = sendThenStartClosing(Date.now() + 4000);
        await vi.advanceTimersByTimeAsync(5000);
        expect(rejected).not.toHaveBeenCalled();

        sender.ws.readyState = 1;
        sender.retryPendingAcknowledgments();
        await vi.advanceTimersByTimeAsync(0);
        expect(sent).toHaveLength(1);
        expect(rejected).toHaveBeenCalledOnce();
    });

    it('rejects if reconnecting fails for good', async () => {
        const {sender, rejected} = sendThenStartClosing();
        await vi.advanceTimersByTimeAsync(3000);
        sender.reconnectAttempts = sender.maxReconnectAttempts;
        sender.scheduleReconnect();
        await vi.advanceTimersByTimeAsync(0);
        expect(rejected).toHaveBeenCalledOnce();
        expect(sender.pendingAcks.size).toBe(0);
    });

    it('rejects if the sender is closed', async () => {
        const {sender, rejected} = sendThenStartClosing();
        await vi.advanceTimersByTimeAsync(3000);
        sender.ws.close = vi.fn();
        await sender.close();
        await vi.advanceTimersByTimeAsync(0);
        expect(rejected).toHaveBeenCalledOnce();
        expect(sender.pendingAcks.size).toBe(0);
    });
});

describe('Results queued while the socket was down', () => {
    beforeEach(() => vi.useFakeTimers());
    afterEach(() => vi.useRealTimers());

    it('wait for an acknowledgement like any other, unless their requester has stopped waiting', () => {
        const {sender, sent} = makeSender();
        sender.requireAcknowledgments = true;
        sender.ackTimeoutMs = 3000;
        const rejected: Error[] = [];
        const lateResolve = vi.fn();
        sender.messageQueue = [
            {
                guid: 'late',
                result: {code: 0},
                resolve: lateResolve,
                reject: (e: Error) => rejected.push(e),
                expiresAtMs: 1,
            },
            {guid: 'live', result: {code: 0}, resolve: vi.fn(), reject: vi.fn()},
        ];
        sender.processQueuedMessages();
        expect(sent.map(frame => JSON.parse(frame).guid)).toEqual(['live']);
        expect([...sender.pendingAcks.keys()]).toEqual(['live']);
        expect(rejected).toHaveLength(1);
        expect(lateResolve).not.toHaveBeenCalled();
    });
});

describe('Reconnection budget', () => {
    beforeEach(() => vi.useFakeTimers());
    afterEach(() => vi.useRealTimers());

    it('is not reset by a connection that closed straight away', () => {
        const {sender} = makeSenderWithPending('guid');
        const first = Date.now();
        sender.noteConnectionOpened(first);
        sender.reconnectAttempts = 2;

        // Opened again a second later: that connection proved nothing.
        sender.noteConnectionOpened(first + 1000);

        expect(sender.reconnectAttempts).toBe(2);
    });

    it('is reset by a connection that lasted', () => {
        const {sender} = makeSenderWithPending('guid');
        const first = Date.now();
        sender.noteConnectionOpened(first);
        sender.reconnectAttempts = 2;

        sender.noteConnectionOpened(first + 30_000);

        expect(sender.reconnectAttempts).toBe(0);
    });
});

describe('Keeping the events websocket honest', () => {
    beforeEach(() => vi.useFakeTimers());
    afterEach(() => vi.useRealTimers());

    // API Gateway answers protocol pings at its edge, so ws.ping() proves nothing about
    // the Lambda backend.
    it('sends an application-level ping, not a protocol frame', () => {
        const {sender, sent} = makeSender();
        sender.sendHeartbeat();
        expect(sent).toEqual(['ping']);
        expect(sender.ws.ping).not.toHaveBeenCalled();
    });

    it('terminates a socket that answers nothing, so the reconnect path runs', () => {
        const {sender} = makeSender();
        sender.sendHeartbeat();
        expect(sender.ws.terminate).not.toHaveBeenCalled();

        vi.advanceTimersByTime(10_000);

        expect(sender.ws.terminate).toHaveBeenCalled();
    });

    it('leaves a socket alone when a pong comes back', () => {
        const {sender} = makeSender();
        sender.sendHeartbeat();
        sender.recordActivity();

        vi.advanceTimersByTime(30_000);

        expect(sender.ws.terminate).not.toHaveBeenCalled();
    });

    // Waiting specifically for a pong would terminate a connection that is plainly working.
    it('counts a delivered result as proof of life', () => {
        const {sender} = makeSender();
        sender.sendHeartbeat();
        expect(sender.pongTimer).toBeDefined();

        sender.recordActivity();

        expect(sender.pongTimer).toBeUndefined();
    });

    it('does not stack a second pong timer while one is outstanding', () => {
        const {sender, sent} = makeSender();
        sender.sendHeartbeat();
        const first = sender.pongTimer;
        sender.sendHeartbeat();
        expect(sender.pongTimer).toBe(first);
        expect(sent).toEqual(['ping']);
    });
});

describe('Labelling a result with the right guid', () => {
    // A remote execution's result arrives carrying the guid it was relayed under, and is cached
    // that way. Spreading it over the outgoing frame's guid sent later compiles out under that
    // execution's guid, so no router recognised them and each waited out its full deadline.
    it('keeps the guid of the request being answered when the result carries one of its own', async () => {
        const {sender, sent} = makeSender();
        sender.requireAcknowledgments = false;
        sender.messageQueue = [];

        await sender.send('the-real-guid', {code: 0, guid: 'a-stale-execution-guid'} as any);

        expect(JSON.parse(sent[0]).guid).toEqual('the-real-guid');
    });

    it('does not return the transport guid as part of an execution result', () => {
        const waiter = Object.create(EventsWsWaiter.prototype) as any;
        const handlers: Record<string, (m: any) => void> = {};
        waiter.timeout = 10_000;
        waiter.ws = {on: (event: string, fn: (m: any) => void) => (handlers[event] = fn)};

        const result = waiter.data();
        handlers.message(Buffer.from(JSON.stringify({guid: 'an-execution-guid', code: 0})));

        return expect(result).resolves.toEqual({code: 0});
    });
});

describe('Waiting for a remote execution result', () => {
    beforeEach(() => {
        vi.useFakeTimers();
    });
    afterEach(() => {
        vi.useRealTimers();
    });

    it('rejects with a timeout error when nothing arrives in time', async () => {
        const waiter = Object.create(EventsWsWaiter.prototype) as any;
        waiter.timeout = 3_000;
        waiter.ws = {on: vi.fn()};

        const result = waiter.data();
        const assertion = expect(result).rejects.toBeInstanceOf(RemoteExecutionTimeoutError);
        await vi.advanceTimersByTimeAsync(5_000);

        await assertion;
    });
});

describe('A result that arrives before the caller asks for it', () => {
    function makeSubscribedWaiter() {
        const ws = Object.assign(new EventEmitter(), {send: vi.fn(), close: vi.fn()});
        const waiter = Object.create(EventsWsWaiter.prototype) as any;
        waiter.timeout = 10_000;
        waiter.subscribeTimeoutMs = 5000;
        waiter.connect = () => {};
        waiter.ws = ws;
        return {waiter, ws};
    }

    it('is still delivered, because listening starts at subscribe', async () => {
        const {waiter, ws} = makeSubscribedWaiter();
        const subscribed = waiter.subscribe('some-guid');
        ws.emit('open');
        ws.emit('message', Buffer.from('subscribed: some-guid'));
        await subscribed;

        // The worker answers while the job is still being queued, before data() is called.
        ws.emit('message', Buffer.from(JSON.stringify({guid: 'some-guid', code: 0})));

        await expect(waiter.data()).resolves.toEqual({code: 0});
        await waiter.close();
    });

    it('leaves no timer behind when closed without ever being awaited', async () => {
        vi.useFakeTimers();
        try {
            const {waiter, ws} = makeSubscribedWaiter();
            const subscribed = waiter.subscribe('some-guid');
            ws.emit('open');
            ws.emit('message', Buffer.from('subscribed: some-guid'));
            await subscribed;
            await waiter.close();
            expect(vi.getTimerCount()).toBe(0);
        } finally {
            vi.useRealTimers();
        }
    });

    it('still rejects data() when the socket drops before it is asked for', async () => {
        const {waiter, ws} = makeSubscribedWaiter();
        const subscribed = waiter.subscribe('some-guid');
        ws.emit('open');
        ws.emit('message', Buffer.from('subscribed: some-guid'));
        await subscribed;

        ws.emit('close');

        await expect(waiter.data()).rejects.toMatch(/Unable to complete remote execution/);
    });
});

describe('Status frames', () => {
    it('are sent labelled as statuses and leave nothing waiting for an acknowledgement', () => {
        const {sender, sent} = makeSender();

        sender.sendStatus('a-guid', {state: 'waiting-for-host', queueDepth: 2});

        expect(JSON.parse(sent[0])).toEqual({state: 'waiting-for-host', queueDepth: 2, guid: 'a-guid', type: 'status'});
        expect(sender.pendingAcks.size).toBe(0);
    });

    it('are dropped rather than queued while the socket is down', () => {
        const {sender, sent} = makeSender();
        sender.isConnected = false;
        sender.messageQueue = [];

        sender.sendStatus('a-guid', {state: 'running'});

        expect(sent).toEqual([]);
        expect(sender.messageQueue).toEqual([]);
    });

    function makeListeningWaiter() {
        const ws = Object.assign(new EventEmitter(), {send: vi.fn(), close: vi.fn()});
        const waiter = Object.create(EventsWsWaiter.prototype) as any;
        waiter.timeout = 10_000;
        waiter.ws = ws;
        const statuses: any[] = [];
        waiter.onStatus = (status: any) => statuses.push(status);
        return {waiter, ws, statuses};
    }

    it('reach a waiter as statuses, and the result after them still ends the wait', async () => {
        const {waiter, ws, statuses} = makeListeningWaiter();
        const result = waiter.data();

        ws.emit('message', Buffer.from(JSON.stringify({guid: 'g', type: 'status', state: 'running'})));
        ws.emit('message', Buffer.from(JSON.stringify({guid: 'g', code: 0})));

        await expect(result).resolves.toEqual({code: 0});
        expect(statuses).toEqual([{state: 'running'}]);
        await waiter.close();
    });

    it('are not taken for the result, nor is any other frame with a type', async () => {
        const {waiter, ws, statuses} = makeListeningWaiter();
        const result = waiter.data();
        let settled = false;
        result.then(() => (settled = true));

        ws.emit('message', Buffer.from(JSON.stringify({guid: 'g', type: 'something-new'})));
        ws.emit('message', Buffer.from(JSON.stringify({guid: 'g', type: 'status', state: 'running'})));
        await new Promise(resolve => setImmediate(resolve));

        expect(settled).toBe(false);
        expect(statuses).toEqual([{state: 'running'}]);
        await waiter.close();
    });

    it('that arrive after the result are not passed on', async () => {
        const {waiter, ws, statuses} = makeListeningWaiter();
        const result = waiter.data();

        ws.emit('message', Buffer.from(JSON.stringify({guid: 'g', code: 0})));
        ws.emit('message', Buffer.from(JSON.stringify({guid: 'g', type: 'status', state: 'running'})));

        await expect(result).resolves.toEqual({code: 0});
        expect(statuses).toEqual([]);
        await waiter.close();
    });
});
