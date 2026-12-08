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

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import zlib from 'node:zlib';

import express from 'express';
import request from 'supertest';
import {afterAll, beforeAll, describe, expect, it} from 'vitest';

import {GoldenLayoutRootStruct} from '../../lib/clientstate-normalizer.js';
import {isEmptyPerfAnnotation, layoutComponents, QuickBenchHandler} from '../../lib/handlers/quick-bench.js';
import {openQuickBenchStore, QuickBenchStore} from '../../lib/quick-bench/store.js';
import {makeFakeCompilerInfo} from '../utils.js';

const CODE = 'static void BM_x(benchmark::State& state) {\n  for (auto _ : state) {}\n}\nBENCHMARK(BM_x);\n';
const SHA1 = '0123456789abcdef0123456789abcdef01234567';
const MISSING_SHA1 = 'fedcba9876543210fedcba9876543210fedcba98';
const NO_PERF_SHA1 = '00000000000000000000000000000000000000aa';
const HUGE_SHA1 = '00000000000000000000000000000000000000bb';

// Quick Bench's id: the SHA-1's base64 with "/" as "-" and "+" as "_", unpadded.
function idOf(sha1: string) {
    return Buffer.from(sha1, 'hex').toString('base64').replace(/=$/, '').replaceAll('/', '-').replaceAll('+', '_');
}

const COMPILERS = [
    makeFakeCompilerInfo({id: 'g132', group: 'gcc86', semver: '13.2', lang: 'c++'}),
    makeFakeCompilerInfo({id: 'clang1701', group: 'clang', semver: '17.0.1', lang: 'c++'}),
];

const CORE = {
    id: idOf(SHA1),
    protocolVersion: 5,
    options: {protocolVersion: 5, compiler: 'gcc-13.2', optim: '2', cppVersion: 'c++17', lib: 'gnu', flags: []},
    code: CODE,
    result: {benchmarks: []},
    hasPerf: true,
    ranAt: '2023-01-02T03:04:05Z',
};

// What the cached middleware gives /z/ pages, with no properties loaded.
const PAGE_CACHE_CONTROL = 'public, max-age=31536000, must-revalidate';

function findComponent(layout: GoldenLayoutRootStruct, name: string): any {
    return [...layoutComponents(layout.content as any)].find(c => c.componentName === name);
}

describe('Quick Bench perf annotations', () => {
    it('counts one made only of separators as empty', () => {
        expect(isEmptyPerfAnnotation('-----------\n-----------\n')).toBe(true);
        expect(isEmptyPerfAnnotation('')).toBe(true);
        // What the archive actually holds when perf found nothing: a header per benchmark function.
        expect(isEmptyPerfAnnotation('----------- BM_Variant\n----------- BM_Primitive\n')).toBe(true);
        expect(isEmptyPerfAnnotation('----------- BM_x\n  12.50 │  mov eax, 1\n')).toBe(false);
    });
});

describe('Quick Bench routes', () => {
    let dir: string;
    let app: express.Express;
    let rendered: GoldenLayoutRootStruct | undefined;
    let renderedParams: Record<string, unknown> = {};
    let store: QuickBenchStore;
    let failing = false;

    beforeAll(() => {
        dir = fs.mkdtempSync(path.join(os.tmpdir(), 'qb-'));
        fs.writeFileSync(path.join(dir, `${SHA1}.json.gz`), zlib.gzipSync(JSON.stringify(CORE)));
        fs.writeFileSync(path.join(dir, `${SHA1}.perf.gz`), zlib.gzipSync('-----------\n  12.50 │  mov eax, 1\n'));
        fs.writeFileSync(path.join(dir, `${NO_PERF_SHA1}.json.gz`), zlib.gzipSync(JSON.stringify(CORE)));
        fs.writeFileSync(path.join(dir, `${NO_PERF_SHA1}.perf.gz`), zlib.gzipSync('-----------\n-----------\n'));
        // A few KB that unzip to 32 MB, past the handler's cap.
        const huge = zlib.gzipSync(Buffer.alloc(32 * 1024 * 1024, ' '));
        fs.writeFileSync(path.join(dir, `${HUGE_SHA1}.json.gz`), huge);
        fs.writeFileSync(path.join(dir, `${HUGE_SHA1}.perf.gz`), huge);
        const local = openQuickBenchStore(dir, 'us-east-1');
        store = {
            getCore: sha1 => (failing ? Promise.reject(new Error('S3 is down')) : local.getCore(sha1)),
            getPerf: sha1 => (failing ? Promise.reject(new Error('S3 is down')) : local.getPerf(sha1)),
        };
        app = express();
        const router = express.Router();
        new QuickBenchHandler(
            store,
            () => COMPILERS,
            (layout, req, res) => {
                rendered = layout;
                renderedParams = {...req.params};
                res.send('rendered');
            },
        ).setupRoutes(router);
        app.use(router);
        app.use((err: any, req: express.Request, res: express.Response, _next: express.NextFunction) => {
            res.status(err.statusCode).send(err.message);
        });
    });

    afterAll(() => fs.rmSync(dir, {recursive: true, force: true}));

    it('renders an archived link as a benchmark pane charting ratios over Noop', async () => {
        rendered = undefined;
        const response = await request(app).get(`/qb/${idOf(SHA1)}`);
        expect(response.status).toBe(200);
        // Cached like /z/ pages, whose HTML a day-long copy would keep from the previous deploy.
        expect(response.headers['cache-control']).toBe(PAGE_CACHE_CONTROL);
        const editor = findComponent(rendered!, 'codeEditor');
        // The stored code is already unwrapped, so it gains exactly one wrapper.
        expect(editor.componentState.source.match(/BENCHMARK_MAIN/g)).toHaveLength(1);
        expect(editor.componentState.source).toContain(CODE);
        const bench = findComponent(rendered!, 'benchmark');
        expect(bench.componentState.compiler).toEqual('g132');
        expect(bench.componentState.options).toEqual('-std=c++17 -O2');
        expect(bench.componentState.normalisation).toEqual('noop');
        expect(bench.componentState.execArgs).toBeUndefined();
        expect(bench.componentState.archived).toEqual(idOf(SHA1));
        expect(bench.componentState.archivedOptions).toEqual(bench.componentState.options);
        expect(findComponent(rendered!, 'executor')).toBeUndefined();
        // The renderer takes an "id" parameter to be a CE short link.
        expect(renderedParams.id).toBeUndefined();
    });

    it.each([
        ['missing', idOf(MISSING_SHA1)],
        ['malformed', 'not-a-quick-bench-id'],
    ])('gives a 404 for a %s id, cached like a missing /z/ link', async (_, id) => {
        const response = await request(app).get(`/qb/${id}`);
        expect(response.status).toBe(404);
        expect(response.headers['cache-control']).toBe(PAGE_CACHE_CONTROL);
        const api = await request(app).get(`/api/qb/${id}`);
        expect(api.status).toBe(404);
        expect(api.headers['cache-control']).toBe('public, max-age=86400');
    });

    it("doesn't pass an archive failure off as a missing link", async () => {
        failing = true;
        try {
            for (const url of [`/qb/${idOf(SHA1)}`, `/api/qb/${idOf(SHA1)}`, `/api/qb/${idOf(SHA1)}/perf`]) {
                const response = await request(app).get(url);
                expect(response.status).toBe(503);
                expect(response.headers['cache-control']).toBe('no-store');
            }
        } finally {
            failing = false;
        }
    });

    it('renders a posted #fragment without caching it', async () => {
        rendered = undefined;
        const state = Buffer.from(JSON.stringify({text: CODE, compiler: 'clang-17.0', optim: '3'})).toString('base64');
        const response = await request(app).post('/qb/').type('form').send({state});
        expect(response.status).toBe(200);
        expect(response.headers['cache-control']).toBe('no-store');
        const bench = findComponent(rendered!, 'benchmark');
        expect(bench.componentState.compiler).toEqual('clang1701');
        // A posted link has no archived results.
        expect(bench.componentState.archived).toBeUndefined();
    });

    it.each([
        ['no state', {}],
        ['a state with no code', {state: Buffer.from('{"text":""}').toString('base64')}],
    ])('rejects a post with %s', async (_, body) => {
        const response = await request(app).post('/qb/').type('form').send(body);
        expect(response.status).toBe(400);
    });

    it('serves the archived result, gzipped or not', async () => {
        const gzipped = await request(app)
            .get(`/api/qb/${idOf(SHA1)}`)
            .set('Accept-Encoding', 'gzip');
        expect(gzipped.status).toBe(200);
        expect(gzipped.headers['content-encoding']).toBe('gzip');
        expect(gzipped.body.ranAt).toEqual(CORE.ranAt);
        const plain = await request(app)
            .get(`/api/qb/${idOf(SHA1)}`)
            .set('Accept-Encoding', 'identity');
        expect(plain.headers['content-encoding']).toBeUndefined();
        expect(plain.body.ranAt).toEqual(CORE.ranAt);
        expect(plain.headers['cache-control']).toBe('public, max-age=86400');
    });

    it('serves an annotation, and treats one of only separators as none', async () => {
        const perf = await request(app).get(`/api/qb/${idOf(SHA1)}/perf`);
        expect(perf.status).toBe(200);
        expect(perf.text).toContain('mov eax, 1');
        expect((await request(app).get(`/api/qb/${idOf(NO_PERF_SHA1)}/perf`)).status).toBe(404);
        expect((await request(app).get(`/api/qb/${idOf(MISSING_SHA1)}/perf`)).status).toBe(404);
    });

    it('refuses an object that unzips to too much, without caching the failure', async () => {
        const link = await request(app).get(`/qb/${idOf(HUGE_SHA1)}`);
        expect(link.status).toBe(500);
        expect(link.headers['cache-control']).toBe('no-store');
        const core = await request(app)
            .get(`/api/qb/${idOf(HUGE_SHA1)}`)
            .set('Accept-Encoding', 'identity');
        expect(core.status).toBe(500);
        expect(core.headers['cache-control']).toBe('no-store');
        const perf = await request(app).get(`/api/qb/${idOf(HUGE_SHA1)}/perf`);
        expect(perf.status).toBe(500);
        expect(perf.headers['cache-control']).toBe('no-store');
    });
});

describe('Quick Bench store roots', () => {
    it('needs a prefix in an S3 root', () => {
        expect(() => openQuickBenchStore('s3://storage.godbolt.org/', 'us-east-1')).toThrow(/prefix/);
    });
});
