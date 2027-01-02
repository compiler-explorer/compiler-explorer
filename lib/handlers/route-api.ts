// Copyright (c) 2023, Compiler Explorer Authors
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

import express from 'express';

import {isString} from '../../shared/common-utils.js';
import {deserialiseState} from '../../shared/url-serialization.js';
import {Language} from '../../types/languages.interfaces.js';
import {unwrap, unwrapString} from '../assert.js';
import {getConfig as getAwsConfig} from '../aws.js';
import {ClientState} from '../clientstate.js';
import {
    ClientStateNormalizer,
    configToClientState,
    configToGoldenLayout,
    extractJsonFromBufferAndInflateIfRequired,
    goldenLayoutFromClientState,
} from '../clientstate-normalizer.js';
import {logger} from '../logger.js';
import {setupMcpEndpoint} from '../mcp/index.js';
import {openQuickBenchStore} from '../quick-bench/store.js';
import {SentryCapture} from '../sentry.js';
import {getSiteTemplates} from '../site-templates.js';
import {ExpandedShortLink, ShortLinkNotFoundError} from '../storage/base.js';
import {StorageBase} from '../storage/index.js';
import * as utils from '../utils.js';
import {ApiHandler} from './api.js';
import {HandlerConfig, ShortLinkMetaData} from './handler.interfaces.js';
import {cached, csp} from './middleware.js';
import {QuickBenchHandler} from './quick-bench.js';

export class RouteAPI {
    renderGoldenLayout: any;
    storageHandler: StorageBase;
    apiHandler: ApiHandler | undefined;
    quickBenchHandler: QuickBenchHandler | undefined;

    constructor(
        private readonly router: express.Router,
        config: HandlerConfig,
    ) {
        this.renderGoldenLayout = config.renderGoldenLayout;

        this.storageHandler = config.storageHandler;

        // if for testing purposes
        if (config.compileHandler) {
            this.apiHandler = new ApiHandler(
                config.compileHandler,
                config.ceProps,
                config.storageHandler,
                config.clientOptionsHandler.options.urlShortenService,
                config.compilationEnvironment,
            );

            this.apiHandler.setReleaseInfo(config.defArgs.gitReleaseName, config.defArgs.releaseBuildNumber);
        } else {
            this.apiHandler = undefined;
        }

        // Off unless configured: it needs the imported Quick Bench archive, which a local install won't have.
        const quickBenchRoot = config.ceProps?.('quickBenchRoot', '');
        if (quickBenchRoot) {
            logger.info(`Serving Quick Bench links from ${quickBenchRoot}`);
            this.quickBenchHandler = new QuickBenchHandler(
                openQuickBenchStore(quickBenchRoot, getAwsConfig('region')),
                () => this.apiHandler?.compilers ?? [],
                (layout, req, res) =>
                    this.renderGoldenLayout(layout, this.getMetaDataFromLink(req, null, layout), req, res),
            );
        }
    }

    initializeRoutes() {
        // Ahead of the /api router, which would otherwise answer /api/qb/... itself.
        this.quickBenchHandler?.setupRoutes(this.router);
        if (this.apiHandler) {
            this.router.use('/api', this.apiHandler.handle);
            setupMcpEndpoint(this.router, this.apiHandler.compileHandler, this.apiHandler, this.storageHandler);
        }
        this.router
            .get('/z/:id', cached, csp, this.storedStateHandler.bind(this))
            .get('/z/:id/code/:session', cached, csp, this.storedCodeHandler.bind(this))
            .get('/resetlayout/:id', cached, csp, this.storedStateHandlerResetLayout.bind(this))
            .get('/template/:id', cached, csp, this.siteTemplateHandler.bind(this))
            .get(/^\/clientstate\/(?<clientstatebase64>.*)/, cached, csp, this.unstoredStateHandler.bind(this))
            .get('/fromsimplelayout', cached, csp, this.simpleLayoutHandler.bind(this));
    }

    storedCodeHandler(req: express.Request, res: express.Response, next: express.NextFunction) {
        const id = unwrapString(req.params.id);
        const sessionid = Number.parseInt(unwrapString(req.params.session), 10);
        this.storageHandler
            .expandId(id)
            .then(result => {
                const clientstate = configToClientState(JSON.parse(result.config));

                const session = clientstate.findSessionById(sessionid);
                if (!session) throw {msg: `Session ${sessionid} doesn't exist in this shortlink`};

                res.set('Content-Type', 'text/plain');
                res.send(session.source);
            })
            .catch(err => {
                logger.debug(`Exception thrown when expanding ${id}: `, err);
                logger.warn('Exception value:', err);
                if (!(err instanceof ShortLinkNotFoundError)) SentryCapture(err, 'storedCodeHandler');
                next({
                    statusCode: 404,
                    message: `ID "${id}/${sessionid}" could not be found`,
                });
            });
    }

    storedStateHandler(req: express.Request, res: express.Response, next: express.NextFunction) {
        const id = unwrapString(req.params.id);
        this.storageHandler
            .expandId(id)
            .then(result => {
                const config = configToGoldenLayout(JSON.parse(result.config));
                const metadata = this.getMetaDataFromLink(req, result, config);
                this.renderGoldenLayout(config, metadata, req, res);
                // And finally, increment the view count
                // If any errors pop up, they are just logged, but the response should still be valid
                // It's really  unlikely that it happens as a result of the id not being there though,
                // but can be triggered with a missing implementation for a derived storage (s3/local...)
                this.storageHandler.incrementViewCount(id).catch(err => {
                    logger.error(`Error incrementing view counts for ${id} - ${err}`);
                });
            })
            .catch(err => {
                logger.warn(`Could not expand ${id}: ${err}`);
                next({
                    statusCode: 404,
                    message: `ID "${id}" could not be found`,
                });
            });
    }

    async siteTemplateHandler(req: express.Request, res: express.Response, next: express.NextFunction) {
        const id = unwrapString(req.params.id);
        const {templates} = await getSiteTemplates();
        const template = templates.find(t => t.id === id);
        const config = template && deserialiseState(template.reference.trim());
        if (!template || !config) {
            next({statusCode: 404, message: `Template "${id}" could not be found`});
            return;
        }
        this.renderGoldenLayout(config, {ogTitle: `Compiler Explorer - ${template.name}`}, req, res);
    }

    unstoredStateHandler(req: express.Request, res: express.Response, next: express.NextFunction) {
        let clientstatebase64: string | undefined;
        try {
            clientstatebase64 = unwrapString(req.params.clientstatebase64);
            const buffer = Buffer.from(clientstatebase64, 'base64');
            const state = extractJsonFromBufferAndInflateIfRequired(buffer);
            const config = configToGoldenLayout(state);
            const metadata = this.getMetaDataFromLink(req, null, config);

            this.renderGoldenLayout(config, metadata, req, res);
        } catch (err) {
            logger.debug('Failed to parse client state from URL', {
                error: err instanceof Error ? err.message : String(err),
                clientstatebase64: clientstatebase64?.substring(0, 100),
            });
            next({
                statusCode: 400,
                message: 'Invalid client state data in URL',
            });
        }
    }

    simpleLayoutHandler(req: express.Request, res: express.Response, next: express.NextFunction) {
        const query: express.Request['query'] = {compiler_flags: '', ...req.query};
        const invalid = ['lang', 'code', 'compiler', 'compiler_flags'].filter(name => !isString(query[name]));
        if (invalid.length > 0) {
            next({
                statusCode: 400,
                message: `Missing or repeated query parameters: ${invalid.join(', ')}`,
            });
            return;
        }

        const state = new ClientState();
        const session = state.findOrCreateSession(1);
        session.language = unwrapString(query.lang);
        session.source = unwrapString(query.code);
        const compiler = session.findOrCreateCompiler(1);
        compiler.id = unwrapString(query.compiler);
        compiler.options = unwrapString(query.compiler_flags);

        this.renderClientState(state, null, req, res);
    }

    renderClientState(
        clientstate: ClientState,
        metadata: ShortLinkMetaData | null,
        req: express.Request,
        res: express.Response,
    ) {
        const config = goldenLayoutFromClientState(clientstate);

        this.renderGoldenLayout(config, metadata, req, res);
    }

    storedStateHandlerResetLayout(req: express.Request, res: express.Response, next: express.NextFunction) {
        const id = unwrapString(req.params.id);
        this.storageHandler
            .expandId(id)
            .then(result => {
                const config = configToClientState(JSON.parse(result.config));

                const metadata = this.getMetaDataFromLink(req, result, config);
                this.renderClientState(config, metadata, req, res);
            })
            .catch(err => {
                logger.warn(`Exception thrown when expanding ${id}`);
                logger.warn('Exception value:', err);
                if (!(err instanceof ShortLinkNotFoundError)) SentryCapture(err, 'storedStateHandlerResetLayout');
                next({
                    statusCode: 404,
                    message: `ID "${id}" could not be found`,
                });
            });
    }

    filterCode(req: express.Request, code: string, lang: Language) {
        let lines = code.split('\n');
        if (lang.previewFilter !== null) {
            lines = lines.filter(line => !lang.previewFilter?.test(line));
        }
        return lines.join('\n');
    }

    getMetaDataFromLink(req: express.Request, link: ExpandedShortLink | null, config: any) {
        const metadata: ShortLinkMetaData = {
            ogTitle: 'Compiler Explorer',
        };

        if (link) {
            if (link.specialMetadata) {
                metadata.ogDescription = link.specialMetadata.description.S;
                metadata.ogAuthor = link.specialMetadata.author.S;
                metadata.ogTitle = link.specialMetadata.title.S;
            }

            if (link.created) metadata.ogCreated = link.created;
        }

        if (!metadata.ogDescription) {
            let lang: Language | undefined;
            let source = '';

            const sources = utils.glGetMainContents(config.content);
            if (sources.editors.length === 1) {
                const editor = sources.editors[0];
                lang = unwrap(this.apiHandler).languages[editor.language];
                source = editor.source;
            } else {
                const normalizer = new ClientStateNormalizer();
                normalizer.fromGoldenLayout(config);
                const clientstate = normalizer.normalized;

                if (clientstate.trees && clientstate.trees.length === 1) {
                    const tree = clientstate.trees[0];
                    lang = unwrap(this.apiHandler).languages[tree.compilerLanguageId];

                    if (tree.isCMakeProject) {
                        const firstSource = tree.files.find(file => {
                            return file.filename?.startsWith('CMakeLists.txt');
                        });

                        if (firstSource) {
                            source = firstSource.content;
                        }
                    } else {
                        const firstSource = tree.files.find(file => {
                            return file.filename?.startsWith('example.');
                        });

                        if (firstSource) {
                            source = firstSource.content;
                        }
                    }
                }
            }

            if (lang) {
                metadata.ogDescription = this.filterCode(req, source, lang);
                metadata.ogTitle += ` - ${lang.name}`;
                if (sources && sources.compilers.length === 1) {
                    const compilerId = sources.compilers[0].compiler;
                    const compiler = unwrap(this.apiHandler).compilers.find(c => c.id === compilerId);
                    if (compiler) {
                        metadata.ogTitle += ` (${compiler.name})`;
                    }
                }
            } else {
                metadata.ogDescription = source;
            }
        } else if (metadata.ogAuthor && metadata.ogAuthor !== '.') {
            metadata.ogDescription += `\nAuthor(s): ${metadata.ogAuthor}`;
        }

        return metadata;
    }
}
