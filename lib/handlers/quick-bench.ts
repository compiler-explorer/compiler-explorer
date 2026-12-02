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

import {promisify} from 'node:util';
import zlib from 'node:zlib';

import express from 'express';
import {Counter} from 'prom-client';

import type {CompilerInfo} from '../../types/compiler.interfaces.js';
import {ClientState} from '../clientstate.js';
import {GoldenLayoutRootStruct, goldenLayoutFromClientState} from '../clientstate-normalizer.js';
import {logger} from '../logger.js';
import {candidatesFromCompilers, QuickBenchCandidates} from '../quick-bench/compilers.js';
import {convertImportedQuickBench, convertQuickBenchHash, quickBenchRanWith} from '../quick-bench/convert.js';
import {decodeQuickBenchId} from '../quick-bench/id.js';
import {QuickBenchStore} from '../quick-bench/store.js';
import {cached, cors, createFormDataHandler, csp} from './middleware.js';

// Serves migrated quick-bench.com links (docs/QuickBenchAdoption.md, section 4). The quick-bench.com redirector sends
// /q/<id> links to GET /qb/<id>, and posts the state of #<base64 JSON> links to /qb/ as a form, so code never ends
// up in a URL or a log. Either way the page is an ordinary CE layout; only the conversion knows about Quick Bench.

// BENCHMARK_COMPONENT_NAME in static/components.interfaces.ts, which the backend can't import.
const BENCHMARK_COMPONENT = 'benchmark';

// A day rather than forever: a takedown deletes the objects, and a long CDN or browser cache would outlive it.
const ARCHIVE_CACHE_CONTROL = 'public, max-age=86400';

const QuickBenchHitCounter = new Counter({
    name: 'ce_quick_bench_link_hits_total',
    help: 'Quick Bench links found in the archive',
});

const QuickBenchMissCounter = new Counter({
    name: 'ce_quick_bench_link_misses_total',
    help: 'Quick Bench links not in the archive',
});

const QuickBenchFragmentCounter = new Counter({
    name: 'ce_quick_bench_fragment_opens_total',
    help: 'Old quick-bench.com/#<state> links opened',
});

const QuickBenchBadFragmentCounter = new Counter({
    name: 'ce_quick_bench_fragment_failures_total',
    help: 'Old quick-bench.com/#<state> links holding no code to open',
});

export type RenderQuickBenchLayout = (
    config: GoldenLayoutRootStruct,
    req: express.Request,
    res: express.Response,
) => void;

type Component = {type: string; componentName?: string; componentState?: any; content?: Component[]};

export function* layoutComponents(items: Component[] | undefined): Generator<Component> {
    for (const item of items ?? []) {
        if (item.type === 'component') yield item;
        yield* layoutComponents(item.content);
    }
}

/**
 * Lays out converted Quick Bench state, with a benchmark pane charting each result as a ratio over Noop. With an
 * archive, the pane can also show that link's original Quick Bench results, and what they ran with.
 */
export function quickBenchLayout(state: ClientState, archive?: {id: string; ranWith: string}): GoldenLayoutRootStruct {
    const layout = goldenLayoutFromClientState(state);
    for (const component of layoutComponents(layout.content as Component[])) {
        if (component.componentName !== 'executor' && component.componentName !== BENCHMARK_COMPONENT) continue;
        component.componentName = BENCHMARK_COMPONENT;
        component.componentState.normalisation = 'noop';
        if (archive) {
            component.componentState.archived = archive.id;
            component.componentState.archivedOptions = archive.ranWith;
        }
        // Left out so the pane picks its own repetitions, which are visible and editable in its Arguments panel.
        delete component.componentState.execArgs;
    }
    return layout;
}

/**
 * True when a perf annotation holds nothing but Quick Bench's per-function headers ("----------- BM_name"), which it
 * wrote even when perf annotated nothing.
 */
export function isEmptyPerfAnnotation(text: string): boolean {
    return text.split('\n').every(line => /^\s*$|^-+( .*)?$/.test(line));
}

// Sentry's Express handler reports every 5xx passed to next(), cause included, so these routes don't report again.
function failure(statusCode: number, message: string, cause?: unknown) {
    return Object.assign(new Error(message, {cause}), {statusCode});
}

// The largest object in the archive, a perf annotation, unzips to 8.7 MB; most are a few KB. The cap only matters if
// one is ever damaged or isn't what the importer wrote.
const MAX_UNZIPPED_BYTES = 16 * 1024 * 1024;
const gunzipAsync = promisify(zlib.gunzip);

/** Unzips off the event loop, refusing anything that unzips to more than MAX_UNZIPPED_BYTES. */
function gunzip(data: Buffer): Promise<Buffer> {
    return gunzipAsync(data, {maxOutputLength: MAX_UNZIPPED_BYTES});
}

function noStore(res: express.Response) {
    res.set('Cache-Control', 'no-store');
}

export class QuickBenchHandler {
    private candidates?: {compilers: readonly CompilerInfo[]; candidates: QuickBenchCandidates};

    constructor(
        private readonly store: QuickBenchStore,
        private readonly getCompilers: () => readonly CompilerInfo[],
        private readonly render: RenderQuickBenchLayout,
    ) {}

    setupRoutes(router: express.Router) {
        // Not ":id": the page renderer takes req.params.id to be a CE short link, and would point no-JavaScript
        // visitors at /noscript/z/<id>.
        router
            // A page like /z/:id, cached the same way: its HTML names this deploy's scripts and templates, so it can't
            // keep the archive's day.
            .get('/qb/:qbid', cached, csp, this.linkHandler.bind(this))
            .post('/qb', createFormDataHandler(), this.fragmentHandler.bind(this))
            .get('/api/qb/:qbid', cors, this.coreHandler.bind(this))
            .get('/api/qb/:qbid/perf', cors, this.perfHandler.bind(this));
    }

    private getCandidates(): QuickBenchCandidates {
        // The compiler list is replaced wholesale on a rescan, so its identity says when to pick again.
        const compilers = this.getCompilers();
        if (this.candidates?.compilers !== compilers) {
            this.candidates = {compilers, candidates: candidatesFromCompilers(compilers)};
        }
        return this.candidates.candidates;
    }

    private async fetch(
        what: 'core' | 'perf',
        req: express.Request,
        res: express.Response,
        next: express.NextFunction,
        page?: {onMissing: () => void},
    ): Promise<{id: string; data: Buffer} | undefined> {
        const id = String(req.params.qbid);
        const sha1 = decodeQuickBenchId(id);
        let data: Buffer | undefined;
        if (sha1) {
            try {
                data = what === 'core' ? await this.store.getCore(sha1) : await this.store.getPerf(sha1);
            } catch (err) {
                // The server's error log prints an error's cause as {}, so the S3 error is logged here.
                logger.error(`Failed to read Quick Bench ${what} for ${id}`, err);
                noStore(res);
                next(failure(503, 'The Quick Bench archive is unavailable just now', err));
                return undefined;
            }
            if (!data) page?.onMissing();
        }
        if (!data) {
            // Cached like a hit, so the CDN absorbs repeated requests for missing or made-up ids. A page keeps the
            // caching its route gave it, like a missing /z/ link.
            if (!page) res.set('Cache-Control', ARCHIVE_CACHE_CONTROL);
            next({statusCode: 404, message: `Quick Bench link "${id}" isn't in the archive`});
            return undefined;
        }
        return {id, data};
    }

    async linkHandler(req: express.Request, res: express.Response, next: express.NextFunction) {
        const found = await this.fetch('core', req, res, next, {onMissing: () => QuickBenchMissCounter.inc()});
        if (!found) return;
        let layout: GoldenLayoutRootStruct;
        try {
            // The importer stores the code with Quick Bench's wrapper already stripped.
            const core = JSON.parse((await gunzip(found.data)).toString('utf8'));
            if (typeof core?.code !== 'string') throw new Error('no code');
            const {state, warnings} = convertImportedQuickBench(core.code, core.options, this.getCandidates());
            if (warnings.length > 0) logger.info(`Quick Bench ${found.id}: ${warnings.join('; ')}`);
            layout = quickBenchLayout(state, {id: found.id, ranWith: quickBenchRanWith(core.options)});
        } catch (err) {
            // Only the error's name, with no cause: a parse error's message can quote the benchmark's code.
            const name = (err as Error)?.name;
            noStore(res);
            return next(failure(500, `Quick Bench link "${found.id}" couldn't be converted (${name})`));
        }
        // The server's error handler marks a failed render no-store.
        this.render(layout, req, res);
        QuickBenchHitCounter.inc();
    }

    fragmentHandler(req: express.Request, res: express.Response, next: express.NextFunction) {
        // Any site can make a browser send this, so it stores nothing and sends nowhere: it only renders.
        noStore(res);
        const state = req.body?.state;
        const converted = typeof state === 'string' ? convertQuickBenchHash(state, this.getCandidates()) : undefined;
        if (!converted) {
            QuickBenchBadFragmentCounter.inc();
            return next({statusCode: 400, message: 'That Quick Bench link holds no code to open'});
        }
        this.render(quickBenchLayout(converted.state), req, res);
        QuickBenchFragmentCounter.inc();
    }

    // Headers go on only once the body is ready, so a failure can't leave a cacheable error page.
    private async send(
        req: express.Request,
        res: express.Response,
        next: express.NextFunction,
        found: {id: string; data: Buffer},
        contentType: string,
        plain?: Buffer,
    ) {
        const gzip = !!req.acceptsEncodings('gzip');
        let body = found.data;
        if (!gzip) {
            try {
                body = plain ?? (await gunzip(found.data));
            } catch (err) {
                noStore(res);
                return next(failure(500, `Quick Bench link "${found.id}" is damaged`, err));
            }
        }
        res.set('Cache-Control', ARCHIVE_CACHE_CONTROL);
        res.set('Content-Type', contentType);
        res.vary('Accept-Encoding');
        if (gzip) res.set('Content-Encoding', 'gzip');
        res.send(body);
    }

    async coreHandler(req: express.Request, res: express.Response, next: express.NextFunction) {
        const found = await this.fetch('core', req, res, next);
        if (found) await this.send(req, res, next, found, 'application/json; charset=utf-8');
    }

    async perfHandler(req: express.Request, res: express.Response, next: express.NextFunction) {
        const found = await this.fetch('perf', req, res, next);
        if (!found) return;
        let plain: Buffer;
        try {
            plain = await gunzip(found.data);
        } catch (err) {
            noStore(res);
            return next(failure(500, `Quick Bench link "${found.id}" has a damaged annotation`, err));
        }
        if (isEmptyPerfAnnotation(plain.toString('utf8'))) {
            res.set('Cache-Control', ARCHIVE_CACHE_CONTROL);
            return next({statusCode: 404, message: `Quick Bench link "${found.id}" has no annotation`});
        }
        await this.send(req, res, next, found, 'text/plain; charset=utf-8', plain);
    }
}
