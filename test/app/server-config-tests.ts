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

import path from 'node:path';

import * as Sentry from '@sentry/node';
import type {NextFunction, Request, Response, Router} from 'express';
import express from 'express';
import type {Express} from 'express-serve-static-core';
import request from 'supertest';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import type {TrustProxySetting} from '../../lib/app/config.interfaces.js';
import {ServerOptions} from '../../lib/app/server.interfaces.js';
import {setupBaseServerConfig, setupBasicRoutes} from '../../lib/app/server-config.js';
import * as logger from '../../lib/logger.js';
import type {ClientOptionsSource} from '../../lib/options-handler.interfaces.js';
import {fakeProps} from '../../lib/properties.js';

vi.mock('@sentry/node', () => {
    return {
        withScope: vi.fn(callback => callback({setExtra: vi.fn()})),
        captureMessage: vi.fn(),
        setupExpressErrorHandler: vi.fn(),
    };
});

vi.mock('../../lib/logger.js', async () => {
    const actual = await vi.importActual('../../lib/logger.js');
    return {
        ...actual,
        logger: {
            info: vi.fn(),
            error: vi.fn(),
            warn: vi.fn(),
        },
        makeLogStream: vi.fn(() => ({write: vi.fn()})),
    };
});

vi.mock('../../lib/utils.js', async () => {
    const actual = await vi.importActual('../../lib/utils.js');
    return {
        ...actual,
        resolvePathFromAppRoot: vi.fn(),
        anonymizeIp: vi.fn(_ip => 'anonymized-ip'),
    };
});

// Mock morgan
vi.mock('morgan', () => {
    return {
        token: vi.fn(),
        __esModule: true,
        default: vi.fn(() => 'morgan-middleware'),
    };
});

describe('Server Config Module', () => {
    // Reset mocks between tests
    beforeEach(() => {
        vi.resetAllMocks();
    });

    afterEach(() => {
        vi.restoreAllMocks();
    });

    describe('setupBaseServerConfig', () => {
        let mockWebServer: Express;
        let mockRouter: Router;
        let mockRenderConfig: any;
        let mockOptions: ServerOptions;

        beforeEach(() => {
            mockWebServer = {
                set: vi.fn().mockReturnThis(),
                on: vi.fn().mockReturnThis(),
                use: vi.fn().mockReturnThis(),
            } as unknown as Express;

            mockRouter = {} as Router;

            mockRenderConfig = vi.fn().mockReturnValue({
                error: {
                    code: 500,
                    message: 'Test Error',
                },
            });

            mockOptions = {
                sentrySlowRequestMs: 1000,
                httpRoot: '',
                trustProxy: 2,
            } as ServerOptions;
        });

        it('should set up base server configuration', () => {
            setupBaseServerConfig(mockOptions, mockRenderConfig, mockWebServer, mockRouter);

            // Verify critical server configurations
            expect(mockWebServer.set).toHaveBeenCalledWith('trust proxy', 2);
            expect(mockWebServer.set).toHaveBeenCalledWith('view engine', 'pug');
            expect(mockWebServer.use).toHaveBeenCalled();
            expect(mockWebServer.use).toHaveBeenCalledWith(mockOptions.httpRoot, mockRouter);
            expect(Sentry.setupExpressErrorHandler).toHaveBeenCalledWith(mockWebServer);
        });

        it('should set up response time middleware', () => {
            // Just verify the server is configured properly without actually executing the callback
            setupBaseServerConfig(mockOptions, mockRenderConfig, mockWebServer, mockRouter);

            // Check that middleware was set up
            expect(mockWebServer.use).toHaveBeenCalled();

            // And that error handlers were set up
            expect(Sentry.setupExpressErrorHandler).toHaveBeenCalled();
        });

        it('should handle errors with appropriate status codes', () => {
            let errorHandler: any;
            vi.spyOn(mockWebServer, 'use').mockImplementation((handler: any) => {
                if (typeof handler === 'function' && handler.length === 4) {
                    errorHandler = handler;
                }
                return mockWebServer;
            });

            setupBaseServerConfig(mockOptions, mockRenderConfig, mockWebServer, mockRouter);

            const mockReq = {} as Request;
            const mockRes = {
                status: vi.fn().mockReturnThis(),
                set: vi.fn(),
                render: vi.fn(),
            } as unknown as Response;
            const mockNext = vi.fn() as NextFunction;

            // Test with status code from err.status
            const testError = {status: 404, message: 'Not Found'};
            errorHandler(testError, mockReq, mockRes, mockNext);

            expect(mockRes.status).toHaveBeenCalledWith(404);
            expect(mockRes.render).toHaveBeenCalledWith('error', expect.any(Object));
            expect(mockRes.set).not.toHaveBeenCalled();

            // Test with status code 500 (server error)
            const serverError = {message: 'Internal Error'};
            logger.withRequestId('an-id', () => errorHandler(serverError, mockReq, mockRes, mockNext));
            expect(mockRenderConfig).toHaveBeenLastCalledWith({
                error: {code: 500, message: 'Internal Error (request id an-id)'},
            });

            expect(mockRes.status).toHaveBeenCalledWith(500);
            expect(mockRes.set).toHaveBeenCalledWith('Cache-Control', 'no-store');
            expect(logger.logger.error).toHaveBeenCalled();
        });
    });

    describe('trust proxy', () => {
        const LOOPBACK = /^(::ffff:)?127\.0\.0\.1$|^::1$/;

        // Runs a real Express app through setupBaseServerConfig and reports what it resolved as the client.
        async function clientSeenWith(trustProxy: TrustProxySetting, forwardedFor?: string) {
            const app = express();
            const router = express.Router();
            router.get('/whoami', (req, res) => {
                res.json({ip: req.ip, ips: req.ips});
            });
            const options = {sentrySlowRequestMs: 0, httpRoot: '/', trustProxy} as ServerOptions;
            setupBaseServerConfig(options, vi.fn(), app, router);
            let req = request(app).get('/whoami');
            if (forwardedFor !== undefined) req = req.set('X-Forwarded-For', forwardedFor);
            const res = await req;
            expect(res.status).toBe(200);
            return res.body as {ip: string; ips: string[]};
        }

        it('ignores a client-supplied hop when the hop count matches the proxy chain', async () => {
            // A scanner sends "127.0.0.1"; CloudFront appends the viewer, the ALB appends the CloudFront edge.
            const seen = await clientSeenWith(2, '127.0.0.1, 203.0.113.9, 198.51.100.7');
            expect(seen.ip).toBe('203.0.113.9');
            expect(seen.ips).toEqual(['203.0.113.9', '198.51.100.7']);
        });

        it('resolves the viewer when nothing was spoofed', async () => {
            const seen = await clientSeenWith(2, '203.0.113.9, 198.51.100.7');
            expect(seen.ip).toBe('203.0.113.9');
        });

        it('falls back to the socket address when there are fewer hops than trusted', async () => {
            const seen = await clientSeenWith(2);
            expect(seen.ip).toMatch(LOOPBACK);
            expect(seen.ips).toEqual([]);
        });

        it('trusts a proxy on the same host by default', async () => {
            const seen = await clientSeenWith('loopback', '203.0.113.9');
            expect(seen.ip).toBe('203.0.113.9');
        });

        it('never consults X-Forwarded-For when disabled', async () => {
            const seen = await clientSeenWith(false, '203.0.113.9');
            expect(seen.ip).toMatch(LOOPBACK);
            expect(seen.ips).toEqual([]);
        });
    });

    describe('request ids', () => {
        async function idWith(requestIdHeader: string, sent: string) {
            const webServer = express();
            const router = express.Router();
            setupBaseServerConfig(
                {requestIdHeader, httpRoot: '/', trustProxy: false} as ServerOptions,
                vi.fn(),
                webServer,
                router,
            );
            router.get('/id', (req, res) => res.json({id: logger.currentRequestId()}));
            return (await request(webServer).get('/id').set('X-Request-Id', sent)).body.id;
        }

        it('come from the configured header', async () => {
            expect(await idWith('X-Request-Id', 'an-id_==')).toBe('an-id_==');
            expect(await idWith('X-Request-Id', 'not an id')).toBeUndefined();
        });

        it('are not used unless configured', async () => {
            expect(await idWith('', 'an-id')).toBeUndefined();
        });
    });

    describe('bits pages', () => {
        // Renders each view as its file name, so what is checked is which views the route serves.
        async function get(url: string) {
            const webServer = express();
            const router = express.Router();
            const options = {httpRoot: '/', trustProxy: false} as ServerOptions;
            setupBaseServerConfig(options, vi.fn(), webServer, router);
            setupBasicRoutes(
                router,
                vi.fn(),
                vi.fn(),
                fakeProps({}),
                fakeProps({}),
                options,
                {} as ClientOptionsSource,
            );
            webServer.engine('pug', (file, _options, callback) => callback(null, path.basename(file)));
            return await request(webServer).get(url);
        }

        it.each(['icons', 'sponsors'])('renders %s', async page => {
            const res = await get(`/bits/${page}.html`);
            expect(res.status).toBe(200);
            expect(res.text).toBe(`${page}.pug`);
        });

        it.each(['/bits/privacy.html', '/bits/sponsors-content.html', '/bits/icons.html/x'])(
            'answers 404 for %s, uncached',
            async url => {
                const res = await get(url);
                expect(res.status).toBe(404);
                expect(res.text).toBe('error.pug');
                expect(res.headers['cache-control']).toBeUndefined();
            },
        );
    });

    // Note: setupLoggingMiddleware is challenging to test due to issues with mocking morgan.token
    // and dependencies. The morgan token setup for GDPR IP anonymization requires complex mocking.
});
