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

import crypto from 'node:crypto';
import http from 'node:http';

import {runLocalCompile} from './compile.mjs';
import {toCompilerInfo} from './config.mjs';

const MAX_BODY_BYTES = 1024 * 1024;
const LOOPBACK_ORIGIN_RE = /^https?:\/\/(?:127\.0\.0\.1|localhost|\[::1\])(?::\d+)?$/i;

export function isOriginAllowed(origin, allowedOrigins) {
    if (!origin) return true;
    if (allowedOrigins.includes(origin)) return true;
    return LOOPBACK_ORIGIN_RE.test(origin);
}

function applyCorsHeaders(req, res, allowedOrigins) {
    const origin = req.headers.origin;
    res.setHeader('Vary', 'Origin, Access-Control-Request-Private-Network');
    if (origin && isOriginAllowed(origin, allowedOrigins)) {
        res.setHeader('Access-Control-Allow-Origin', origin);
        res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
        res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Accept, Prefer, X-CE-Local-Token');
        res.setHeader('Access-Control-Max-Age', '600');
        // Support both Chrome LNA (targetAddressSpace: 'loopback') and legacy PNA preflights.
        res.setHeader('Access-Control-Allow-Private-Network', 'true');
        return true;
    }
    return !origin;
}

function isTokenAuthorized(req, expectedToken) {
    if (!expectedToken) return true;
    const provided = req.headers['x-ce-local-token'];
    if (typeof provided !== 'string') return false;
    const a = Buffer.from(provided, 'utf8');
    const b = Buffer.from(expectedToken, 'utf8');
    if (a.length !== b.length) return false;
    return crypto.timingSafeEqual(a, b);
}

function sendJson(res, statusCode, payload) {
    const body = JSON.stringify(payload);
    res.writeHead(statusCode, {
        'Content-Type': 'application/json; charset=utf-8',
        'Content-Length': Buffer.byteLength(body),
        'Cache-Control': 'no-store',
    });
    res.end(body);
}

function escapeHtml(str) {
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');
}

function sendHtml(res, statusCode, html) {
    res.writeHead(statusCode, {
        'Content-Type': 'text/html; charset=utf-8',
        'Content-Length': Buffer.byteLength(html),
        'Cache-Control': 'no-store',
    });
    res.end(html);
}

function readJsonBody(req) {
    return new Promise((resolve, reject) => {
        const chunks = [];
        let total = 0;
        req.on('data', chunk => {
            total += chunk.length;
            if (total > MAX_BODY_BYTES) {
                reject(Object.assign(new Error('Request body too large'), {statusCode: 413}));
                req.destroy();
                return;
            }
            chunks.push(chunk);
        });
        req.on('end', () => {
            try {
                const raw = Buffer.concat(chunks).toString('utf8');
                resolve(raw ? JSON.parse(raw) : {});
            } catch {
                reject(Object.assign(new Error('Invalid JSON request body'), {statusCode: 400}));
            }
        });
        req.on('error', err => reject(err));
    });
}

/**
 * Create the local-compiler HTTP server.
 */
export function createLocalCompilerServer(config) {
    const compilersById = new Map(config.compilers.map(c => [c.id, c]));
    const compilerInfos = config.compilers.map(toCompilerInfo);

    const server = http.createServer(async (req, res) => {
        const originAllowed = applyCorsHeaders(req, res, config.allowedOrigins);
        if (!originAllowed) {
            sendJson(res, 403, {error: 'Origin not allowed by local compiler bridge'});
            return;
        }

        if (req.method === 'OPTIONS') {
            res.writeHead(204);
            res.end();
            return;
        }

        const url = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
        const pathname = url.pathname;

        if (req.method === 'GET' && pathname === '/') {
            const authorized = isTokenAuthorized(req, config.token);
            const publicCompilers = authorized
                ? compilerInfos.map(c => ({
                      id: c.id,
                      name: c.name,
                      lang: c.lang,
                      instructionSet: c.instructionSet,
                      version: c.version,
                  }))
                : [];
            const accept = String(req.headers.accept || '');
            if (accept.includes('text/html')) {
                const items = authorized
                    ? publicCompilers
                          .map(
                              c =>
                                  `<li><code>[${escapeHtml(c.lang)} / ${escapeHtml(c.instructionSet)}]</code> <strong>${escapeHtml(c.name)}</strong> — ${escapeHtml(c.version)}</li>`,
                          )
                          .join('')
                    : '<li><em>Pairing token required (<code>X-CE-Local-Token</code>) to list compilers.</em></li>';
                sendHtml(
                    res,
                    200,
                    `<!doctype html><meta charset="utf-8"><title>${escapeHtml(config.serverName)}</title>` +
                        `<body style="font-family:system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem">` +
                        `<h1>${escapeHtml(config.serverName)}</h1>` +
                        `<p>Status: <strong>running</strong>. Connect from Compiler Explorer via <strong>More &rarr; Local Compilers...</strong>.</p>` +
                        `<ul>${items}</ul>` +
                        `<p><a href="/api/local/info">/api/local/info</a> &middot; <a href="/api/compilers">/api/compilers</a></p>` +
                        `</body>`,
                );
                return;
            }
            sendJson(res, 200, {
                status: 'ok',
                name: config.serverName,
                version: '0.1.0',
                tokenRequired: Boolean(config.token),
                endpoints: ['/api/local/info', '/api/compilers', '/api/compilers/:lang', '/api/compiler/:id/compile'],
                compilers: publicCompilers,
            });
            return;
        }

        if (!isTokenAuthorized(req, config.token)) {
            sendJson(res, 401, {error: 'Missing or invalid X-CE-Local-Token'});
            return;
        }

        if (req.method === 'GET' && (pathname === '/api/local/info' || pathname === '/api/health')) {
            sendJson(res, 200, {
                name: config.serverName,
                version: '0.1.0',
                tokenRequired: Boolean(config.token),
                compilers: compilerInfos.map(c => ({
                    id: c.id,
                    name: c.name,
                    lang: c.lang,
                    instructionSet: c.instructionSet,
                    version: c.version,
                })),
            });
            return;
        }

        if (req.method === 'GET' && pathname === '/api/compilers') {
            sendJson(res, 200, compilerInfos);
            return;
        }

        const langMatch = pathname.match(/^\/api\/compilers\/([^/]+)$/);
        if (req.method === 'GET' && langMatch) {
            const lang = decodeURIComponent(langMatch[1]);
            sendJson(
                res,
                200,
                compilerInfos.filter(c => c.lang === lang),
            );
            return;
        }

        const compileMatch = pathname.match(/^\/api\/compiler\/([^/]+)\/compile$/);
        if (req.method === 'POST' && compileMatch) {
            const compilerId = decodeURIComponent(compileMatch[1]);
            const compiler = compilersById.get(compilerId);
            if (!compiler) {
                sendJson(res, 404, {error: `Unknown local compiler: ${compilerId}`});
                return;
            }
            try {
                const body = await readJsonBody(req);
                const result = await runLocalCompile(compiler, body, config.timeoutMs);
                sendJson(res, 200, result);
            } catch (err) {
                sendJson(res, err.statusCode || 500, {error: err.message || 'Local compilation failed'});
            }
            return;
        }

        sendJson(res, 404, {error: 'Not found'});
    });

    return server;
}
