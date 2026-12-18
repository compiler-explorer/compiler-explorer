// Copyright (c) 2025, Compiler Explorer Authors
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

import type {Server} from 'node:http';
import process from 'node:process';

import PromClient from '@prometheus-io/client';
import express from 'express';
import systemdSocket from 'systemd-socket';

import type {AppArguments} from '../app.interfaces.js';
import {logger} from '../logger.js';
import {startupPhases} from '../startup-phases.js';

/**
 * Starts the web server listening for connections
 * @param webServer - Express web server
 * @param appArgs - Application arguments
 * @param keepAliveTimeoutMs - How long to keep an idle connection open
 */
export function startListening(webServer: express.Express, appArgs: AppArguments, keepAliveTimeoutMs: number): void {
    const ss: {fd: number} | null = systemdSocket();
    const server = ss ? setupSystemdSocketListening(webServer, ss) : setupStandardHttpListening(webServer, appArgs);
    server.keepAliveTimeout = keepAliveTimeoutMs;
    logger.info(`  HTTP keep-alive timeout: ${keepAliveTimeoutMs}ms`);

    startupPhases.mark('listen');
    setupStartupMetrics();
}

/**
 * Set up listening on systemd socket
 * @param webServer - Express web server
 * @param ss - Systemd socket
 */
function setupSystemdSocketListening(webServer: express.Express, ss: {fd: number}): Server {
    // ms (5 min default)
    const idleTimeout = process.env.IDLE_TIMEOUT;
    const timeout = (idleTimeout === undefined ? 300 : Number.parseInt(idleTimeout, 10)) * 1000;
    if (idleTimeout) {
        setupIdleTimeout(webServer, timeout);
        logger.info(`  IDLE_TIMEOUT: ${idleTimeout}`);
    }
    logger.info(`  Listening on systemd socket: ${JSON.stringify(ss)}`);
    return webServer.listen(ss);
}

/**
 * Set up idle timeout for systemd socket
 * @param webServer - Express web server
 * @param timeout - Timeout in milliseconds
 */
function setupIdleTimeout(webServer: express.Express, timeout: number): void {
    const exit = () => {
        logger.info('Inactivity timeout reached, exiting.');
        process.exit(0);
    };
    let idleTimer = setTimeout(exit, timeout);
    const reset = () => {
        clearTimeout(idleTimer);
        idleTimer = setTimeout(exit, timeout);
    };
    webServer.all('*', reset);
}

/**
 * Set up standard HTTP listening
 * @param webServer - Express web server
 * @param appArgs - Application arguments
 */
function setupStandardHttpListening(webServer: express.Express, appArgs: AppArguments): Server {
    logger.info(`  Listening on http://${appArgs.hostname || 'localhost'}:${appArgs.port}/`);
    if (appArgs.hostname) {
        return webServer.listen(appArgs.port, appArgs.hostname);
    }
    return webServer.listen(appArgs.port);
}

/**
 * Set up startup metrics
 */
function setupStartupMetrics(): void {
    const phases = startupPhases.finish();
    try {
        const startupGauge = new PromClient.Gauge({
            name: 'ce_startup_seconds',
            help: 'Time taken from process start to serving requests',
        });
        startupGauge.set(process.uptime());
        const phaseGauge = new PromClient.Gauge({
            name: 'ce_startup_phase_seconds',
            help: 'Time taken by each phase of startup',
            labelNames: ['phase'],
        });
        for (const [phase, ms] of phases) phaseGauge.set({phase}, ms / 1000);
    } catch (err: unknown) {
        const error = err as Error;
        logger.warn(`Error setting up startup metric: ${error.message}`);
    }
    const startupDurationMs = Math.floor(process.uptime() * 1000);
    logger.info(`  Startup duration: ${startupDurationMs}ms`);
    logger.info('=======================================');
}
