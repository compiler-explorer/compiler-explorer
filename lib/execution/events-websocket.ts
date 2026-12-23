// Copyright (c) 2024, Compiler Explorer Authors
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

import {WebSocket} from 'ws';

import {
    CompilationResult,
    RequestStatus,
    TEMP_STORAGE_TTL_DAYS,
} from '../../types/compilation/compilation.interfaces.js';
import {BasicExecutionResult} from '../../types/execution/execution.interfaces.js';
import type {CompilationEnvironment} from '../compilation-env.js';
import {logger, withoutRequestId} from '../logger.js';
import {PropertyGetter} from '../properties.interfaces.js';

export class EventsWsBase {
    protected expectClose = false;
    protected events_url: string;
    protected ws: WebSocket | undefined = undefined;
    protected got_error = false;

    constructor(props: PropertyGetter) {
        this.events_url = props<string>('execqueue.events_url', '');
        if (this.events_url === '') throw new Error('execqueue.events_url property required');
    }

    protected connect() {
        if (!this.ws) {
            this.ws = new WebSocket(this.events_url);
            this.ws.on('error', (e: any) => {
                this.got_error = true;
                logger.error(`Error while trying to communicate with websocket at URL ${this.events_url}`);
                logger.error(e);
            });
        }
    }

    async close(): Promise<void> {
        this.expectClose = true;
        if (this.ws) {
            this.ws.close();
        }
    }
}

export class EventsWsSender extends EventsWsBase {
    async send(guid: string, result: CompilationResult): Promise<void> {
        this.connect();
        return new Promise(resolve => {
            this.ws!.on('open', async () => {
                this.ws!.send(
                    JSON.stringify({
                        ...result,
                        guid: guid,
                    }),
                );
                resolve();
            });
        });
    }
}

/** A status sent while a request is under way. Results never have a `type`; frames that are not results always do. */
export type StatusFrame = RequestStatus & {guid: string; type: 'status'};

function statusOf(frame: StatusFrame): RequestStatus {
    return {state: frame.state, ...(frame.queueDepth !== undefined && {queueDepth: frame.queueDepth})};
}

/**
 * The bytes a payload takes in an events websocket frame. API Gateway's limit (WEBSOCKET_SIZE_THRESHOLD) is in
 * bytes, and output that is not ASCII has more of those than characters.
 */
export function frameBytes(json: string): number {
    return Buffer.byteLength(json);
}

/**
 * Puts JSON in the temp cache where its reader can fetch it, and returns the key it went under, or undefined if
 * it could not be stored. The key is derived from keyFor, so callers naming it differently get a
 * different object.
 */
export async function storeInTempCache(
    compilationEnvironment: CompilationEnvironment,
    keyFor: string,
    json: string,
): Promise<string | undefined> {
    try {
        return await compilationEnvironment.tempCachePutWithTTL(keyFor, json, TEMP_STORAGE_TTL_DAYS, undefined);
    } catch (error) {
        const bytes = frameBytes(json);
        logger.error(`Failed to store ${keyFor} (${bytes} bytes) in the temp cache:`, error);
        return undefined;
    }
}

export class PersistentEventsSender extends EventsWsBase {
    private messageQueue: Array<{
        guid: string;
        result: CompilationResult;
        resolve: () => void;
        reject: (error: any) => void;
        expiresAtMs?: number;
    }> = [];
    private isConnected = false;
    private isConnecting = false;
    private reconnectAttempts = 0;
    private maxReconnectAttempts = 5;
    private reconnectDelay = 1000; // Start with 1 second
    private hasPermanentlyFailed = false;
    private heartbeatInterval: NodeJS.Timeout | undefined;
    private heartbeatIntervalMs = 30000; // 30 seconds
    private pongTimer: NodeJS.Timeout | undefined;
    /** A connection shorter than this did not really work, so it earns no backoff reset. */
    private stableConnectionMs = 30000;
    private lastOpenedAt = 0;
    private pongTimeoutMs = 10000;
    private lastActivityTime = 0;
    private pendingAcks = new Map<
        string,
        {
            timeout: NodeJS.Timeout;
            retryCount: number;
            resolve: () => void;
            reject: (error: any) => void;
            messageData: any;
            expiresAtMs?: number;
        }
    >();
    private maxRetries = 3;
    private ackTimeoutMs = 3000;
    private requireAcknowledgments = true;

    constructor(props: PropertyGetter, requireAcknowledgments = true) {
        super(props);
        this.requireAcknowledgments = requireAcknowledgments;
        this.connect();
    }

    isReadyForNewMessages(): boolean {
        if (!this.requireAcknowledgments) {
            return this.isConnected && this.ws?.readyState === WebSocket.OPEN;
        }
        return this.isConnected && this.ws?.readyState === WebSocket.OPEN && this.pendingAcks.size === 0;
    }

    getPendingAckCount(): number {
        return this.pendingAcks.size;
    }

    hasFailedPermanently(): boolean {
        return this.hasPermanentlyFailed;
    }

    protected override connect(): void {
        if (this.isConnecting || this.isConnected) {
            return;
        }

        this.isConnecting = true;
        this.ws = withoutRequestId(() => new WebSocket(this.events_url));

        this.ws.on('open', () => {
            this.isConnected = true;
            this.isConnecting = false;
            this.recordActivity();
            this.noteConnectionOpened(Date.now());
            logger.info(`Persistent WebSocket connection established to ${this.events_url}`);

            this.startHeartbeat();
            // Before the queued results: those join pendingAcks, and would otherwise be resent at once.
            this.retryPendingAcknowledgments();
            this.processQueuedMessages();
        });

        this.ws.on('error', (error: any) => {
            this.got_error = true;
            this.isConnected = false;
            this.isConnecting = false;
            logger.error(`Persistent WebSocket error for URL ${this.events_url}:`, error);
            this.scheduleReconnect();
        });

        this.ws.on('close', (code: number, reason: Buffer) => {
            this.isConnected = false;
            this.isConnecting = false;
            this.stopHeartbeat();

            if (!this.expectClose) {
                logger.warn(
                    `Persistent WebSocket closed unexpectedly for ${this.events_url}: ` +
                        `code ${code}${reason?.length ? `, reason "${reason.toString()}"` : ''}`,
                );
                this.pauseAckTimeouts();
                this.scheduleReconnect();
            }
        });

        this.ws.on('message', (data: any) => {
            const text = data.toString();
            this.recordActivity();
            if (text.trim() === 'pong') return;
            try {
                const message = JSON.parse(text);
                if (message.type === 'ack' && message.guid) {
                    this.handleAcknowledgment(message.guid);
                }
            } catch (error) {
                logger.warn('Failed to parse WebSocket message:', error);
            }
        });

        this.ws.on('pong', () => {});
    }

    /**
     * API Gateway answers protocol-level pings at its edge, so ws.ping() cannot tell whether
     * the Lambda backend is still receiving. The events server replies to a "ping" text frame
     * with "pong", which round-trips the backend.
     */
    private startHeartbeat(): void {
        this.stopHeartbeat();
        this.heartbeatInterval = setInterval(() => this.sendHeartbeat(), this.heartbeatIntervalMs);
    }

    private sendHeartbeat(): void {
        if (this.ws?.readyState !== WebSocket.OPEN) return;
        // A pong is still outstanding; that timer will terminate us. Don't stack another.
        if (this.pongTimer) return;

        try {
            this.ws.send('ping');
        } catch (error) {
            logger.warn('Failed to send heartbeat ping:', error);
        }

        this.pongTimer = setTimeout(() => {
            this.pongTimer = undefined;
            const staleFor = this.lastActivityTime ? Date.now() - this.lastActivityTime : -1;
            logger.warn(
                `Events websocket heartbeat timed out: nothing inbound within ${this.pongTimeoutMs}ms ` +
                    `(last activity ${staleFor}ms ago). Terminating what is left of the connection.`,
            );
            // terminate() rather than close(): a dead peer never answers the closing
            // handshake. The close handler drives the reconnect.
            this.ws?.terminate();
        }, this.pongTimeoutMs);
    }

    /** Anything inbound proves the peer is alive, pong or not. */
    /**
     * Reset the reconnection budget only for a connection that lasted. Resetting on every open
     * means a socket that closes immediately reports "attempt 1/5" forever, never reaches
     * maxReconnectAttempts, and so never fails its healthcheck.
     */
    private noteConnectionOpened(openedAt: number): void {
        if (this.lastOpenedAt === 0 || openedAt - this.lastOpenedAt >= this.stableConnectionMs) {
            this.reconnectAttempts = 0;
            this.reconnectDelay = 1000;
        }
        this.lastOpenedAt = openedAt;
    }

    /** Anything inbound proves the peer is alive, pong or not. */
    private recordActivity(): void {
        this.lastActivityTime = Date.now();
        this.clearPongTimer();
    }

    private clearPongTimer(): void {
        if (this.pongTimer) {
            clearTimeout(this.pongTimer);
            this.pongTimer = undefined;
        }
    }

    private stopHeartbeat(): void {
        this.clearPongTimer();
        if (this.heartbeatInterval) {
            clearInterval(this.heartbeatInterval);
            this.heartbeatInterval = undefined;
        }
    }

    private scheduleReconnect(): void {
        if (this.expectClose || this.reconnectAttempts >= this.maxReconnectAttempts) {
            logger.error(
                `Max websocket reconnection attempts (${this.maxReconnectAttempts}) reached for ${this.events_url}`,
            );
            this.hasPermanentlyFailed = true;
            const error = new Error('WebSocket connection failed permanently');
            this.rejectQueuedMessages(error);
            // Their timeouts were cleared when the socket closed and nothing will reschedule them, so without
            // this they stay in the map forever and isReadyForNewMessages() never returns true again.
            this.rejectPendingAcks(error);
            return;
        }

        const delay = this.reconnectDelay * 2 ** this.reconnectAttempts; // Exponential backoff
        this.reconnectAttempts++;

        logger.info(
            `Scheduling websocket reconnect attempt ${this.reconnectAttempts}/${this.maxReconnectAttempts} in ${delay}ms`,
        );

        setTimeout(() => {
            if (!this.expectClose) {
                this.connect();
            }
        }, delay);
    }

    private processQueuedMessages(): void {
        while (this.messageQueue.length > 0 && this.isConnected) {
            const message = this.messageQueue.shift();
            if (message && this.ws?.readyState === WebSocket.OPEN) {
                if (this.hasExpired(message.expiresAtMs)) {
                    logger.warn(`Not sending queued ${message.guid}: its deadline passed while disconnected`);
                    message.reject(new Error(`Gave up on ${message.guid}: the requester's deadline passed`));
                    continue;
                }
                // Acknowledged and retried like any other result: the router's subscription may not be back yet
                // after the same outage.
                this.send(message.guid, message.result, message.expiresAtMs).then(message.resolve, message.reject);
            }
        }
    }

    private rejectQueuedMessages(error: Error): void {
        while (this.messageQueue.length > 0) {
            const message = this.messageQueue.shift();
            if (message) {
                message.reject(error);
            }
        }
    }

    private rejectPendingAcks(error: Error): void {
        for (const [, pending] of this.pendingAcks.entries()) {
            clearTimeout(pending.timeout);
            pending.reject(error);
        }
        this.pendingAcks.clear();
    }

    private handleAcknowledgment(guid: string): void {
        const pending = this.pendingAcks.get(guid);
        if (pending) {
            clearTimeout(pending.timeout);
            this.pendingAcks.delete(guid);
            pending.resolve();
            logger.debug(`Received acknowledgment for ${guid}`);
        }
    }

    /**
     * Whether a result can still reach anyone.
     *
     * An unacknowledged result is usually worth resending - the subscriber may be a router
     * that is reconnecting, and its subscriptions come back with it. Once the requester's own
     * deadline has passed there is nobody left to reconnect for, so further retries cannot
     * succeed, and this worker pulls no new work until the result stops being outstanding.
     */
    private hasExpired(expiresAtMs: number | undefined): boolean {
        return expiresAtMs !== undefined && Date.now() >= expiresAtMs;
    }

    private setupAckTimeout(
        guid: string,
        messageData: any,
        resolve: () => void,
        reject: (error: any) => void,
        expiresAtMs?: number,
    ): void {
        const timeout = setTimeout(() => {
            const pending = this.pendingAcks.get(guid);
            if (pending) {
                pending.retryCount++;
                if (this.hasExpired(expiresAtMs)) {
                    logger.warn(`No acknowledgment for ${guid} and its deadline has passed, giving up`);
                    this.pendingAcks.delete(guid);
                    reject(new Error(`Gave up on ${guid}: the requester's deadline passed`));
                } else if (pending.retryCount < this.maxRetries) {
                    logger.warn(`No acknowledgment for ${guid}, retry ${pending.retryCount}/${this.maxRetries}`);
                    this.sendWithRetry(guid, messageData, pending.retryCount, resolve, reject, expiresAtMs);
                } else {
                    logger.error(`Max retries (${this.maxRetries}) reached for ${guid}, giving up`);
                    this.pendingAcks.delete(guid);
                    reject(new Error(`Failed to receive acknowledgment after ${this.maxRetries} retries`));
                }
            }
        }, this.ackTimeoutMs);

        this.pendingAcks.set(guid, {
            timeout,
            retryCount: 0,
            resolve,
            reject,
            messageData,
            expiresAtMs,
        });
    }

    private sendWithRetry(
        guid: string,
        messageData: any,
        retryCount: number,
        resolve: () => void,
        reject: (error: any) => void,
        expiresAtMs?: number,
    ): void {
        if (!this.isConnected || this.ws?.readyState !== WebSocket.OPEN) {
            // The result stays in pendingAcks: reconnecting sends it again, and failing to reconnect or closing rejects it
            return;
        }

        try {
            this.ws.send(JSON.stringify(messageData));

            const timeout = setTimeout(() => {
                const pending = this.pendingAcks.get(guid);
                if (pending) {
                    if (this.hasExpired(expiresAtMs)) {
                        logger.warn(`No acknowledgment for ${guid} and its deadline has passed, giving up`);
                        this.pendingAcks.delete(guid);
                        reject(new Error(`Gave up on ${guid}: the requester's deadline passed`));
                    } else if (retryCount < this.maxRetries) {
                        logger.warn(`No acknowledgment for ${guid}, retry ${retryCount + 1}/${this.maxRetries}`);
                        this.sendWithRetry(guid, messageData, retryCount + 1, resolve, reject, expiresAtMs);
                    } else {
                        logger.error(`Max retries (${this.maxRetries}) reached for ${guid}, giving up`);
                        this.pendingAcks.delete(guid);
                        reject(new Error(`Failed to receive acknowledgment after ${this.maxRetries} retries`));
                    }
                }
            }, this.ackTimeoutMs);

            this.pendingAcks.set(guid, {
                timeout,
                retryCount,
                resolve,
                reject,
                messageData,
                expiresAtMs,
            });
        } catch (error) {
            reject(error);
        }
    }

    private pauseAckTimeouts(): void {
        for (const [, pending] of this.pendingAcks.entries()) {
            clearTimeout(pending.timeout);
        }
    }

    private retryPendingAcknowledgments(): void {
        for (const [guid, pending] of this.pendingAcks.entries()) {
            // Each reconnection costs a retry. Without this the budget is never spent when
            // reconnections arrive faster than ackTimeoutMs: the timer below is replaced
            // before it can fire, so the same result is resent indefinitely and pendingAcks
            // never empties - which also keeps isReadyForNewMessages() false forever.
            pending.retryCount++;
            if (this.hasExpired(pending.expiresAtMs)) {
                logger.warn(`Not resending ${guid} after reconnection: its deadline has passed`);
                clearTimeout(pending.timeout);
                this.pendingAcks.delete(guid);
                pending.reject(new Error(`Gave up on ${guid}: the requester's deadline passed`));
                continue;
            }
            if (pending.retryCount > this.maxRetries) {
                logger.error(`Max retries (${this.maxRetries}) reached for ${guid} across reconnections, giving up`);
                clearTimeout(pending.timeout);
                this.pendingAcks.delete(guid);
                pending.reject(new Error(`Failed to receive acknowledgment after ${this.maxRetries} retries`));
                continue;
            }
            logger.info(
                `Retrying pending acknowledgment for ${guid} after reconnection, ` +
                    `retry ${pending.retryCount}/${this.maxRetries}`,
            );
            try {
                if (this.ws?.readyState === WebSocket.OPEN) {
                    this.ws.send(JSON.stringify(pending.messageData));

                    // Reset timeout for this message
                    const timeout = setTimeout(() => {
                        const stillPending = this.pendingAcks.get(guid);
                        if (stillPending) {
                            if (this.hasExpired(pending.expiresAtMs)) {
                                logger.warn(`No acknowledgment for ${guid} and its deadline has passed, giving up`);
                                this.pendingAcks.delete(guid);
                                pending.reject(new Error(`Gave up on ${guid}: the requester's deadline passed`));
                            } else if (stillPending.retryCount < this.maxRetries) {
                                logger.warn(
                                    `No acknowledgment for ${guid} after reconnection, retry ${stillPending.retryCount + 1}/${this.maxRetries}`,
                                );
                                this.sendWithRetry(
                                    guid,
                                    pending.messageData,
                                    stillPending.retryCount + 1,
                                    pending.resolve,
                                    pending.reject,
                                    pending.expiresAtMs,
                                );
                            } else {
                                logger.error(
                                    `Max retries (${this.maxRetries}) reached for ${guid} after reconnection, giving up`,
                                );
                                this.pendingAcks.delete(guid);
                                pending.reject(
                                    new Error(`Failed to receive acknowledgment after ${this.maxRetries} retries`),
                                );
                            }
                        }
                    }, this.ackTimeoutMs);

                    pending.timeout = timeout;
                }
            } catch (error) {
                logger.error(`Failed to retry pending acknowledgment for ${guid}:`, error);
                this.pendingAcks.delete(guid);
                pending.reject(error);
            }
        }
    }

    /**
     * @param expiresAtMs When the requester stops waiting, if known. Retries stop once it has
     *     passed, since a result can no longer reach anyone; the acknowledgement itself is still
     *     asked for as usual.
     */
    async send(guid: string, result: CompilationResult, expiresAtMs?: number): Promise<void> {
        return new Promise((resolve, reject) => {
            if (this.isConnected && this.ws?.readyState === WebSocket.OPEN) {
                // The guid goes last: a result can carry one of its own - a remote execution's
                // result arrives with the guid it was fetched under and is cached that way - and
                // spreading over it would label this frame with an unrelated request's guid,
                // leaving the router that is waiting for this one to time out.
                const messageData = {
                    ...result,
                    guid: guid,
                };
                if (this.requireAcknowledgments) {
                    this.setupAckTimeout(guid, messageData, resolve, reject, expiresAtMs);
                }

                try {
                    this.ws.send(JSON.stringify(messageData));

                    if (!this.requireAcknowledgments) {
                        resolve();
                    }
                } catch (error) {
                    if (this.requireAcknowledgments) {
                        // Don't immediately fail - let the acknowledgment timeout handle retries
                        // A failed send means we won't get an acknowledgment, so the timeout will trigger retries
                        logger.warn(
                            `Initial send failed for ${guid}, letting acknowledgment timeout handle retries:`,
                            error,
                        );
                    } else {
                        logger.warn(`Send failed for ${guid} (no acks required):`, error);
                        reject(error);
                    }
                }
            } else {
                // Queue the message for when connection is available
                this.messageQueue.push({guid, result, resolve, reject, expiresAtMs});

                // Ensure we're trying to connect
                if (!this.isConnecting && !this.isConnected) {
                    this.connect();
                }
            }
        });
    }

    /**
     * Tells whoever is waiting for `guid` how far it has got. Only for requesters that asked for it: one that didn't
     * would take the frame for the result. Unlike a result it is not acknowledged, retried or queued; a status that
     * can't be sent now is out of date by the time it could be.
     */
    sendStatus(guid: string, status: RequestStatus): void {
        if (!this.isConnected || this.ws?.readyState !== WebSocket.OPEN) return;
        const frame: StatusFrame = {...status, guid, type: 'status'};
        try {
            this.ws.send(JSON.stringify(frame));
        } catch (error) {
            logger.warn(`Failed to send a status for ${guid}:`, error);
        }
    }

    override async close(): Promise<void> {
        this.expectClose = true;
        this.stopHeartbeat();

        // Only clear pending acknowledgments if this is an intentional close
        this.rejectPendingAcks(new Error('WebSocket connection closing'));

        // Reject any queued messages
        this.rejectQueuedMessages(new Error('WebSocket connection closing'));

        if (this.ws) {
            this.ws.close();
            this.ws = undefined;
        }
    }
}

/**
 * How long a requester waits for a remote execution's result, from when it queues the execution: the run's own
 * limit, and some generous network latency between completion and receiving the result.
 */
export function remoteExecutionWaitMs(timeoutMs: number): number {
    return timeoutMs + 2500;
}

/** No worker returned a result in time: none picked the request up, or one did and then took too long. */
export class RemoteExecutionTimeoutError extends Error {
    constructor() {
        super('Remote execution timed out without returning a result');
        this.name = 'RemoteExecutionTimeoutError';
    }
}

export class EventsWsWaiter extends EventsWsBase {
    private timeout: number;
    private result: Promise<BasicExecutionResult> | undefined;
    private settled = false;
    private rejectOnTimeout: ((error: Error) => void) | undefined;
    private waitTimer: NodeJS.Timeout | undefined;
    private subscribeTimeoutMs: number;
    /** Called with each status the worker reports before its result. */
    onStatus: ((status: RequestStatus) => void) | undefined;

    constructor(props: PropertyGetter, timeoutMs: number = props<number>('binaryExecTimeoutMs', 10000)) {
        super(props);

        this.timeout = remoteExecutionWaitMs(timeoutMs);
        this.subscribeTimeoutMs = props<number>('execqueue.subscribe_timeout_ms', 5000);
    }

    /**
     * Subscribe to the guid's result, resolving once the events relay confirms it has stored the subscription. Only
     * then is it safe to queue the job: a result relayed before that finds nobody to deliver it to.
     */
    async subscribe(guid: string): Promise<void> {
        this.connect();
        // Listen before the job is queued, so a fast worker's result isn't missed.
        this.listen();
        return new Promise((resolve, reject) => {
            const acknowledgement = `subscribed: ${guid}`;
            const onMessage = (message: any) => {
                if (message.toString() === acknowledgement) {
                    stop();
                    resolve();
                }
            };
            // The socket's own error handler only records the failure, so poll for it. The poll and the deadline
            // must stop on every way out of this promise, or they tick (and reject an already-settled promise).
            const errorCheck = setInterval(() => {
                if (this.got_error) {
                    stop();
                    reject(new Error('Unable to subscribe: websocket error'));
                }
            }, 500);
            const deadline = setTimeout(() => {
                stop();
                reject(new Error(`Unable to subscribe: not acknowledged within ${this.subscribeTimeoutMs}ms`));
            }, this.subscribeTimeoutMs);
            const onOpen = () => {
                try {
                    this.ws!.send(`subscribe-with-ack: ${guid}`);
                } catch (e) {
                    stop();
                    reject(e);
                }
            };
            const stop = () => {
                clearInterval(errorCheck);
                clearTimeout(deadline);
                this.ws?.off('message', onMessage);
                // A socket that only opens after we have given up must not subscribe for a request that has failed.
                this.ws?.off('open', onOpen);
            };

            this.ws!.on('message', onMessage);

            this.ws!.on('close', () => {
                stop();
                reject(new Error('Unable to subscribe: websocket closed'));
            });

            this.ws!.on('open', onOpen);
        });
    }

    async data(): Promise<BasicExecutionResult> {
        const result = this.listen();
        // The wait is measured from when the caller starts waiting, which is after the job was queued.
        if (!this.settled && !this.waitTimer) {
            let runningTime = 0;
            this.waitTimer = setInterval(() => {
                runningTime = runningTime + 1000;
                if (runningTime > this.timeout) {
                    clearInterval(this.waitTimer);
                    this.rejectOnTimeout?.(new RemoteExecutionTimeoutError());
                }
            }, 1000);
        }
        return result;
    }

    override async close(): Promise<void> {
        clearInterval(this.waitTimer);
        await super.close();
    }

    private listen(): Promise<BasicExecutionResult> {
        if (this.result) return this.result;
        this.result = new Promise((resolve, reject) => {
            this.rejectOnTimeout = reject;

            this.ws!.on('message', async (message: any) => {
                // subscribe() handles the relay's acknowledgement; it is not the result.
                if (message.toString().startsWith('subscribed: ')) return;
                let data: any;
                try {
                    data = JSON.parse(message.toString());
                } catch (e) {
                    this.settled = true;
                    clearInterval(this.waitTimer);
                    reject(e);
                    return;
                }
                // Anything with a type is not the result, so it must not end the wait.
                if (data?.type !== undefined) {
                    if (data.type === 'status' && !this.settled) this.onStatus?.(statusOf(data as StatusFrame));
                    return;
                }
                this.settled = true;
                clearInterval(this.waitTimer);
                try {
                    // The frame carries the guid it was relayed under. Returned as part of the
                    // result it reaches the cache, and every later compile that reuses that entry
                    // sends its own result labelled with this execution's guid.
                    delete data.guid;
                    resolve(data);
                } catch (e) {
                    reject(e);
                }
            });

            this.ws!.on('close', () => {
                clearInterval(this.waitTimer);
                if (!this.expectClose) {
                    this.settled = true;
                    reject('Unable to complete remote execution due to unexpected situation');
                }
            });
        });
        // It can settle before anyone awaits it, for instance if queueing the job fails.
        this.result.catch(() => {});
        return this.result;
    }
}
