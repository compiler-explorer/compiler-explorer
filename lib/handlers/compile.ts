// Copyright (c) 2016, Compiler Explorer Authors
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

import fs from 'node:fs/promises';
import type {IncomingMessage} from 'node:http';
import path from 'node:path';
import process from 'node:process';

import {Counter, Gauge} from '@prometheus-io/client';
import * as Sentry from '@sentry/node';
import express from 'express';
import Server from 'http-proxy';
import _ from 'underscore';
import which from 'which';
import {z} from 'zod';

import {remove, splitArguments} from '../../shared/common-utils.js';
import {
    ActiveTool,
    BypassCache,
    CompilationRequestOptions,
    CompilationResult,
    CompilerBackendOptions,
    ExecutionParams,
    FiledataPair,
    LegacyCompatibleActiveTool,
    UnparsedExecutionParams,
    UpstreamRequest,
} from '../../types/compilation/compilation.interfaces.js';
import {CompilerOverrideOptions} from '../../types/compilation/compiler-overrides.interfaces.js';
import {CompilerInfo, canHandOn, PreliminaryCompilerInfo, Remote} from '../../types/compiler.interfaces.js';
import type {ICompilerArguments, PossibleArguments} from '../../types/compiler-arguments.interfaces.js';
import {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {LanguageKey} from '../../types/languages.interfaces.js';
import {libraryBuildTypes, SelectedLibraryVersion} from '../../types/libraries/libraries.interfaces.js';
import {ResultLine} from '../../types/resultline/resultline.interfaces.js';
import {AppArguments} from '../app.interfaces.js';
import {unwrapString} from '../assert.js';
import {BaseCompiler, extraUnitsCacheKey, OnWaiting, UpstreamCompile} from '../base-compiler.js';
import type {BuildSystemDriver} from '../build-systems/index.js';
import {cmakeBuildSystem, getBuildSystem} from '../build-systems/index.js';
import {
    parseExecutionParameters,
    parseTools,
    parseUserArguments,
    withDefaultFilters,
} from '../compilation/compilation-request-parser.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {getCompilerTypeByKey} from '../compilers/index.js';
import {logger, quoteRequestId} from '../logger.js';
import {ClientOptionsType} from '../options-handler.js';
import {PropertyGetter} from '../properties.interfaces.js';
import {SentryCapture} from '../sentry.js';
import {startupPhases} from '../startup-phases.js';
import {KnownBuildMethod} from '../stats.js';
import * as temp from '../temp.js';
import * as utils from '../utils.js';
import {AsyncJobs, RenderedResponse} from './async-jobs.js';
import {
    CompileRequestJsonBody,
    CompileRequestQueryArgs,
    CompileRequestTextBody,
    ICompileHandler,
} from './compile.interfaces.js';

let hasSetUpAutoClean = false;

function initialise(compilerEnv: CompilationEnvironment) {
    if (hasSetUpAutoClean) return;
    hasSetUpAutoClean = true;

    new Gauge({
        name: 'ce_compilation_temp_dirs_created',
        help: 'Total number of temporary directories created',
        async collect() {
            this.set(temp.getStats().numCreated);
        },
    });
    new Gauge({
        name: 'ce_compilation_temp_dirs_removed',
        help: 'Total number of temporary directories that had to be removed by the temp system',
        async collect() {
            this.set(temp.getStats().numRemoved);
        },
    });
    new Gauge({
        name: 'ce_compilation_temp_dirs_already_gone',
        help: 'Total number of temporary directories the temp system found already removed by their owner',
        async collect() {
            this.set(temp.getStats().numAlreadyGone);
        },
    });
    new Gauge({
        name: 'ce_compilation_temp_dirs_held',
        help: 'Number of temporary directories currently held by something using them',
        async collect() {
            this.set(temp.getStats().numHeld);
        },
    });
    const tempDirsBusy = new Counter({
        name: 'ce_compilation_temp_dirs_busy',
        help: 'Total number of times the temp dir system was busy',
    });

    const tempDirCleanupSecs = compilerEnv.ceProps('tempDirCleanupSecs', 30);
    logger.info(`Cleaning temp dirs every ${tempDirCleanupSecs} secs`);

    let cyclesBusy = 0;
    setInterval(async () => {
        const status = compilerEnv.compilationQueue!.status();
        if (status.busy) {
            cyclesBusy++;
            tempDirsBusy.inc();
            logger.warn(
                `temp cleanup skipped, pending: ${status.pending}, waiting: ${status.size}, cycles: ${cyclesBusy}`,
            );
            return;
        }

        cyclesBusy = 0;

        await temp.cleanup();
        logger.debug('Temp cleanup stats', temp.getStats());
    }, tempDirCleanupSecs * 1000);
}

/** A request being passed on to a remote, with what we need to adopt any job it hands out. */
type ProxiedRequest = express.Request & {ceJobBase?: string; ceRemoteTarget?: string; ceRemoteJobId?: string};

export type ParsedRequest = {
    source: string;
    options: string[];
    backendOptions: CompilerBackendOptions;
    filters: ParseFiltersAndOutputOptions;
    bypassCache: BypassCache;
    tools: ActiveTool[];
    executeParameters: ExecutionParams;
    libraries: SelectedLibraryVersion[];
};

// Nested option objects are passed through as given: the compilers that read them pick out the fields they know about.
const optionObject = z.record(z.string(), z.unknown());

// An override is either an env override, `{name: 'env', values: [{name, value}, ...]}`, or any other kind,
// `{name, value}`. Compilers use the strings in both without checking them, so check them here. The second shape rejects
// the name 'env': otherwise an env override with bad `values` would pass by also carrying a string `value`.
const overrideSchema = z.union([
    z.object({
        name: z.literal('env'),
        values: z.array(z.object({name: z.string(), value: z.string()})).nullish(),
    }),
    z.object({
        name: z.string().refine(name => name !== 'env'),
        value: z.string(),
    }),
]);

type CompilerOptionsShape = {[K in keyof CompilationRequestOptions['compilerOptions']]-?: z.ZodType};

/**
 * The `compilerOptions` a JSON compile request may carry. Keys not listed here are dropped, as nothing downstream reads
 * them; a listed key with a value of the wrong type fails the request. The `satisfies` makes this fail to compile unless
 * it names exactly the keys of `CompilationRequestOptions['compilerOptions']`, so the two cannot drift apart.
 */
const compilerOptionsSchema = z.object({
    executorRequest: z.boolean().nullish(),
    skipAsm: z.boolean().nullish(),
    skipPopArgs: z.boolean().nullish(),
    filterAnsi: z.boolean().nullish(),
    producePp: optionObject.nullish(),
    produceAst: z.boolean().nullish(),
    produceGccDump: optionObject.nullish(),
    produceStackUsageInfo: z.boolean().nullish(),
    produceOptInfo: z.boolean().nullish(),
    produceCfg: z.union([optionObject, z.literal(false)], {error: 'expected an object or false'}).nullish(),
    produceGnatDebugTree: z.boolean().nullish(),
    produceGnatDebug: z.boolean().nullish(),
    produceIr: optionObject.nullish(),
    produceClangir: optionObject.nullish(),
    produceOptPipeline: optionObject.nullish(),
    produceDevice: z.boolean().nullish(),
    produceRustMir: z.boolean().nullish(),
    produceRustMirOptPipeline: z.boolean().nullish(),
    produceRustMacroExp: z.boolean().nullish(),
    produceRustHir: z.boolean().nullish(),
    produceHaskellCore: z.boolean().nullish(),
    produceHaskellStg: z.boolean().nullish(),
    produceHaskellCmm: z.boolean().nullish(),
    produceMachIr: z.boolean().nullish(),
    produceLeanC: optionObject.nullish(),
    produceClojureMacroExp: z.boolean().nullish(),
    produceYul: optionObject.nullish(),
    produceHandoff: z.boolean().nullish(),
    extraUnits: z.array(z.string()).nullish(),
    upstream: z
        .object({
            compiler: z.string(),
            source: z.string(),
            options: optionObject,
            lang: z.string().nullish(),
            files: z.array(z.object({filename: z.string(), contents: z.string()})).nullish(),
            output: z.enum(['handoff', 'displayed']).nullish(),
        })
        .nullish(),
    cmakeArgs: z.string().nullish(),
    buildSystemArgs: z.string().nullish(),
    customOutputFilename: z.string().nullish(),
    overrides: z.array(overrideSchema).nullish(),
    darkBackgroundColours: z.boolean().nullish(),
} satisfies CompilerOptionsShape);

export function parseCompilerOptions(compilerOptions: unknown): CompilerBackendOptions {
    const input = compilerOptions ?? {};
    const result = compilerOptionsSchema.safeParse(input);
    if (!result.success) {
        const problems = result.error.issues.map(issue => {
            const where = issue.path.join('.');
            return where ? `${where}: ${issue.message}` : issue.message;
        });
        throw new Error(`Invalid compilerOptions: ${problems.join('; ')}`);
    }
    // Rebuild in the request's key order rather than the schema's: backendOptions is part of the compilation cache key,
    // so reordering it would turn every cached result into a miss.
    const known = compilerOptionsSchema.shape;
    return Object.fromEntries(Object.entries(input).filter(([key]) => Object.hasOwn(known, key)));
}

const MAX_UPSTREAMS = 8;

function failedResult(text: string): CompilationResult {
    return {code: -1, timedOut: false, stdout: [], stderr: [{text}]};
}

/**
 * A chained compile's asm, compiled with unmasked filenames, given the numbering the derived editor's panes expect: lines
 * from the upstream's source keep their line with the name masked, as an ordinary compile's would; lines from the hand-off
 * itself (code the upstream wrote with no source line) stay named, so no pane takes them for the upstream's lines.
 */
export function inUpstreamNumbering(asm: CompilationResult['asm'], upstreamFile: string): CompilationResult['asm'] {
    if (!Array.isArray(asm)) return asm;
    return asm.map(line => {
        const source = line.source;
        if (!source?.file) return line;
        // Not every asm parser marks the main source, so go by the name.
        if (path.basename(source.file) === upstreamFile)
            return {...line, source: {...source, file: null, mainsource: undefined}};
        return source.mainsource ? {...line, source: {...source, mainsource: false}} : line;
    });
}

export class CompileHandler implements ICompileHandler {
    private compilersById: Partial<Record<LanguageKey, Record<string, BaseCompiler>>> = {};
    private readonly compilerEnv: CompilationEnvironment;
    private readonly unstattableExeMtime = new Date();
    private readonly textBanner: string;
    private readonly proxy: Server;
    private readonly asyncRequests: boolean;
    private readonly asyncJobs: AsyncJobs;
    /** Jobs a remote answered asynchronously, by the id we gave them, so that their polls can be passed on. */
    private readonly remoteJobs = new Map<string, {target: string; path: string}>();
    private readonly awsProps: PropertyGetter;
    private readonly appArgs: AppArguments | undefined;
    private clientOptions: ClientOptionsType | null = null;
    private readonly compileCounter = new Counter({
        name: 'ce_compilations_total',
        help: 'Number of compilations',
        labelNames: ['language'],
    });
    private readonly executeCounter = new Counter({
        name: 'ce_executions_total',
        help: 'Number of executions',
        labelNames: ['language'],
    });
    // The CMake-only counters predate other build systems and are kept for existing dashboards; the project build
    // counters below cover every build system.
    private readonly cmakeCounter = new Counter({
        name: 'ce_cmake_compilations_total',
        help: 'Number of CMake compilations',
        labelNames: ['language'],
    });
    private readonly cmakeExecuteCounter = new Counter({
        name: 'ce_cmake_executions_total',
        help: 'Number of executions after CMake',
        labelNames: ['language'],
    });
    private readonly projectBuildCounter = new Counter({
        name: 'ce_project_build_compilations_total',
        help: 'Number of build system compilations',
        labelNames: ['language', 'build_system'],
    });
    private readonly projectBuildExecuteCounter = new Counter({
        name: 'ce_project_build_executions_total',
        help: 'Number of executions after a build system compilation',
        labelNames: ['language', 'build_system'],
    });

    constructor(compilationEnvironment: CompilationEnvironment, awsProps: PropertyGetter, appArgs?: AppArguments) {
        this.compilerEnv = compilationEnvironment;
        this.textBanner = this.compilerEnv.ceProps<string>('textBanner');
        this.proxy = Server.createProxyServer({});
        this.asyncRequests = this.compilerEnv.ceProps('asyncRequests', true);
        this.asyncJobs = new AsyncJobs(
            this.asyncRequests,
            this.compilerEnv.ceProps('asyncRequestMaxWaitMs', 25000),
            this.compilerEnv.ceProps('asyncJobRetentionMs', 60 * 1000),
        );
        this.awsProps = awsProps;
        this.appArgs = appArgs;
        initialise(this.compilerEnv);

        this.proxy.on('proxyRes', (proxyRes, req) => {
            const proxied = req as ProxiedRequest;
            if (proxied.ceRemoteTarget !== undefined) this.adoptRemoteJob(proxyRes, proxied, proxied.ceRemoteTarget);
        });
        // Mostly cribbed from
        // https://github.com/nodejitsu/node-http-proxy/blob/master/examples/middleware/bodyDecoder-middleware.js
        // We just keep the body as-is though: no encoding using queryString.stringify(), as we don't use a form
        // decoding middleware.
        this.proxy.on('proxyReq', (proxyReq, req) => {
            // TODO ideally I'd work out if this is "ok" - IncomingMessage doesn't have a body, but pragmatically the
            //  object we get here does (introduced by express.json).
            const body = (req as any).body;
            if (!body || Object.keys(body).length === 0) {
                return;
            }
            let contentType: string = proxyReq.getHeader('Content-Type') as string;
            let bodyData;

            if (contentType === 'application/json') {
                bodyData = JSON.stringify(body);
            } else if (contentType === 'application/x-www-form-urlencoded') {
                // Reshape the form body into what a json request looks like
                contentType = 'application/json';
                bodyData = JSON.stringify({
                    lang: body.lang,
                    compiler: body.compiler,
                    source: body.source,
                    options: {
                        userArguments: body.userArguments,
                        filters: Object.fromEntries(
                            [
                                'commentOnly',
                                'directives',
                                'libraryCode',
                                'labels',
                                'demangle',
                                'intel',
                                'execute',
                                'debugCalls',
                                'binary',
                                'binaryObject',
                                'trim',
                            ].map(key => [key, body[key] === 'true']),
                        ),
                    },
                });
            } else {
                SentryCapture(
                    new Error(`Unexpected Content-Type received by /compiler/:compiler/compile: ${contentType}`),
                    'lib/handlers/compile.ts proxyReq contentType',
                );
                proxyReq.write('Unexpected Content-Type');
            }

            try {
                if (bodyData) {
                    proxyReq.setHeader('Content-Length', Buffer.byteLength(bodyData));
                    proxyReq.setHeader('Content-Type', contentType);
                    proxyReq.write(bodyData);
                }
            } catch (e: any) {
                SentryCapture(e, 'lib/handlers/compile.ts proxyReq.write');
                let json = '<json stringify error>';
                try {
                    json = JSON.stringify(bodyData);
                } catch {}
                Sentry.captureMessage(`Unknown proxy bodyData: ${typeof bodyData} ${json}`);
                proxyReq.write('Proxy error');
            }
        });
    }

    hasLanguages(): boolean {
        try {
            return Object.keys(this.compilersById).length > 0;
        } catch {
            return false;
        }
    }

    async create(compiler: PreliminaryCompilerInfo): Promise<BaseCompiler | null> {
        const isPrediscovered = !!compiler.version;

        const type = compiler.compilerType || 'default';
        let compilerClass: ReturnType<typeof getCompilerTypeByKey>;
        try {
            compilerClass = getCompilerTypeByKey(type);
        } catch (e: any) {
            if (compiler.remote) {
                // A remote compiler is only forwarded to the instance that hosts it, so it doesn't need its own
                // class here. The remote may run a newer version that knows compiler types this one doesn't.
                logger.warn(`Compiler ID: ${compiler.id}: unknown remote compiler type '${type}', using 'default'`);
                compilerClass = getCompilerTypeByKey('default');
            } else {
                // An invalid local compiler configuration must still stop startup.
                logger.error(`Compiler ID: ${compiler.id}`);
                logger.error(e);
                logger.error(e.stack);
                process.exit(1);
            }
        }

        if (compiler.skipExeCheck) {
            const modificationTime = isPrediscovered ? compiler.mtime : this.unstattableExeMtime;
            const compilerObj = new compilerClass(compiler, this.compilerEnv);
            return compilerObj.initialise(modificationTime, this.clientOptions, isPrediscovered);
        }

        // attempt to resolve non absolute exe paths
        if (compiler.exe && !path.isAbsolute(compiler.exe)) {
            const exe = await which(compiler.exe).catch(() => null);
            if (!exe) {
                logger.warn(`Unable to resolve ${compiler.id} compiler binary '${compiler.exe}'`);
                return null;
            }
            logger.debug(`Resolved '${compiler.exe}' to path '${exe}'`);
            compiler.exe = exe;
        }

        if (compiler.exe && path.isAbsolute(compiler.exe)) {
            // Try stat'ing the compiler to cache its mtime and only re-run it if it
            // has changed since the last time.
            try {
                let modificationTime: Date;
                if (isPrediscovered) {
                    modificationTime = compiler.mtime;
                } else {
                    const res = await fs.stat(compiler.exe);
                    modificationTime = res.mtime;
                    const cached = this.findCompiler(compiler.lang, compiler.id);
                    if (cached && cached.getModificationTime() === res.mtime.getTime()) {
                        logger.debug(`${compiler.id} is unchanged`);
                        return cached;
                    }
                }
                const compilerObj = new compilerClass(compiler, this.compilerEnv);
                return compilerObj.initialise(modificationTime, this.clientOptions, isPrediscovered);
            } catch (err) {
                logger.warn(`Unable to stat ${compiler.id} compiler binary: `, err);
                return null;
            }
        } else {
            return new compilerClass(compiler, this.compilerEnv) as BaseCompiler;
        }
    }

    async setCompilers(
        compilers: PreliminaryCompilerInfo[],
        clientOptions: ClientOptionsType,
    ): Promise<CompilerInfo[]> {
        // Be careful not to update this.compilersById until we can replace it entirely.
        const compilersById: Partial<Record<LanguageKey, Record<string, BaseCompiler>>> = {};
        try {
            this.clientOptions = clientOptions;
            const totalCompilers = compilers.length;
            startupPhases.mark('discovery-load');
            logger.info('Creating compilers: ' + totalCompilers);
            let compilersCreated = 0;
            const createdCompilers = remove(await Promise.all(compilers.map(c => this.create(c))), null);
            startupPhases.mark('create-compilers');
            for (const compiler of createdCompilers) {
                const langId = compiler.getInfo().lang;
                if (!compilersById[langId]) compilersById[langId] = {};
                compilersById[langId][compiler.getInfo().id] = compiler;
                compilersCreated++;
            }

            const failedCount = totalCompilers - compilersCreated;
            if (failedCount > 0) {
                logger.error(`Failed to create ${failedCount} out of ${totalCompilers} compilers`);

                if (this.appArgs?.exitOnCompilerFailure) {
                    logger.error('Exiting due to compiler creation failures (exitOnCompilerFailure=true)');
                    process.exit(1);
                }
            }

            logger.info('Compilers created: ' + compilersCreated);
            if (this.awsProps) {
                logger.info('Fetching possible arguments from storage');
                await Promise.all(
                    createdCompilers.map(compiler => compiler.possibleArguments.loadFromStorage(this.awsProps)),
                );
            }
            startupPhases.mark('possible-arguments');
            this.compilersById = compilersById;
            return createdCompilers.map(compiler => compiler.getInfo());
        } catch (err) {
            logger.error('Exception while processing compilers:', err);
            return [];
        }
    }

    setPossibleToolchains(toolchains: CompilerOverrideOptions) {
        this.compilerEnv.setPossibleToolchains(toolchains);
    }

    compilerAliasMatch(compiler: BaseCompiler, compilerId: string): boolean {
        return compiler.compiler.alias?.includes(compilerId);
    }

    compilerIdOrAliasMatch(compiler: BaseCompiler, compilerId: string): boolean {
        return compiler.compiler.id === compilerId || this.compilerAliasMatch(compiler, compilerId);
    }

    findCompiler(langId: LanguageKey, compilerId: string): BaseCompiler | undefined {
        if (!compilerId) return;

        const langCompilers: Record<string, BaseCompiler> | undefined = this.compilersById[langId];
        if (langCompilers) {
            if (langCompilers[compilerId]) {
                return langCompilers[compilerId];
            }
            const compiler = _.find(langCompilers, (compiler: BaseCompiler) => {
                return this.compilerAliasMatch(compiler, compilerId);
            });

            if (compiler) return compiler;
        }

        // If the lang is bad, try to find it in every language
        let response: BaseCompiler | undefined;
        _.each(this.compilersById, (compilerInLang: Record<string, BaseCompiler>) => {
            if (!response) {
                response = _.find(compilerInLang, (compiler: BaseCompiler) => {
                    return this.compilerIdOrAliasMatch(compiler, compilerId);
                });
            }
        });

        return response;
    }

    compilerFor(req): BaseCompiler | undefined {
        if (req.is('json')) {
            const lang = req.lang || req.body.lang;
            const compiler = this.findCompiler(lang, req.params.compiler);
            if (!compiler) {
                const withoutBody = _.extend({}, req.body, {source: '<removed>'});
                logger.warn(`Unable to find compiler with lang ${lang} for JSON request`, withoutBody);
            }
            return compiler;
        }
        if (req.body?.compiler) {
            const compiler = this.findCompiler(req.body.lang, req.body.compiler);
            if (!compiler) {
                const withoutBody = _.extend({}, req.body, {source: '<removed>'});
                logger.warn(`Unable to find compiler with lang ${req.body.lang} for request`, withoutBody);
            }
            return compiler;
        }
        const compiler = this.findCompiler(req.lang, req.params.compiler);
        if (!compiler) {
            logger.warn(`Unable to find compiler with lang ${req.lang} for request params`, req.params);
        }
        return compiler;
    }

    static checkLibraryBuildTypes(libraries: any[]): string | undefined {
        for (const lib of libraries) {
            if (lib?.buildType !== undefined && !(libraryBuildTypes as readonly unknown[]).includes(lib.buildType)) {
                return `Unknown library buildType ${JSON.stringify(lib.buildType)} for ${lib.id}: use one of ${libraryBuildTypes.join(', ')}`;
            }
        }
        return undefined;
    }

    static checkRequestRequirements(body: any): CompileRequestJsonBody {
        if (body.options === undefined) throw new Error('Missing options property');
        if (body.source === undefined) throw new Error('Missing source property');
        return body;
    }

    static parseRequestReusable(
        isJson: boolean,
        query: any,
        body: any,
        compiler: BaseCompiler,
        buildSystem?: BuildSystemDriver,
    ): ParsedRequest {
        let source: string;
        let options: string;
        let backendOptions: CompilerBackendOptions = {};
        let filters: ParseFiltersAndOutputOptions;
        let bypassCache = BypassCache.None;
        let inputTools: LegacyCompatibleActiveTool[] = [];
        const execReqParams: UnparsedExecutionParams = {};
        let libraries: any[] = [];
        // IF YOU MODIFY ANYTHING HERE PLEASE UPDATE THE DOCUMENTATION!
        if (isJson) {
            // JSON-style request
            const jsonRequest = CompileHandler.checkRequestRequirements(body);
            const requestOptions = jsonRequest.options;
            source = jsonRequest.source;
            if (jsonRequest.bypassCache) bypassCache = jsonRequest.bypassCache;
            options = requestOptions.userArguments;
            const execParams = requestOptions.executeParameters || {};
            execReqParams.args = execParams.args;
            execReqParams.stdin = execParams.stdin;
            execReqParams.runtimeTools = execParams.runtimeTools;
            backendOptions = parseCompilerOptions(requestOptions.compilerOptions);
            const filenameError = utils.checkCustomOutputFilename(
                backendOptions.customOutputFilename,
                buildSystem?.getBuildPath('.'),
            );
            if (filenameError) throw new Error(filenameError);
            const strayUnit = backendOptions.extraUnits?.find(
                (unit: string) => !body.files?.some((file: FiledataPair) => file.filename === unit),
            );
            if (strayUnit !== undefined) throw new Error(`Extra unit ${strayUnit} is not one of the request's files`);
            if (buildSystem && (backendOptions.upstream || backendOptions.extraUnits))
                throw new Error("A project build can't take an upstream or extra units");
            filters = {...requestOptions.filters};
            inputTools = requestOptions.tools || [];
            libraries = requestOptions.libraries || [];
            const buildTypeError = CompileHandler.checkLibraryBuildTypes(libraries);
            if (buildTypeError) throw new Error(buildTypeError);
        } else if (body?.compiler) {
            const textRequest = body as CompileRequestTextBody;
            source = textRequest.source;
            if (textRequest.bypassCache) bypassCache = textRequest.bypassCache;
            options = textRequest.userArguments;
            execReqParams.args = textRequest.executeParametersArgs;
            execReqParams.stdin = textRequest.executeParametersStdin;

            filters = compiler.getDefaultFilters();
            _.each(filters, (value, item) => {
                filters[item] = textRequest[item as keyof CompileRequestTextBody] === 'true';
            });

            backendOptions.filterAnsi = textRequest.filterAnsi === 'true';
            backendOptions.skipAsm = textRequest.skipAsm === 'true';
        } else {
            // API-style
            source = body || '';
            options = query.options || '';
            // By default we get the default filters.
            filters = compiler.getDefaultFilters();
            // If specified exactly, we'll take that with ?filters=a,b,c
            if (query.filters) {
                filters = _.object(
                    query.filters.split(',').map(filter => [filter, true]),
                ) as any as ParseFiltersAndOutputOptions;
            }
            // Add a filter. ?addFilters=binary
            _.each((query.addFilters || '').split(','), filter => {
                if (filter) filters[filter] = true;
            });
            // Remove a filter. ?removeFilter=intel
            _.each((query.removeFilters || '').split(','), filter => {
                if (filter) delete filters[filter as keyof ParseFiltersAndOutputOptions];
            });
            // Ask for asm not to be returned
            backendOptions.skipAsm = query.skipAsm === 'true';
            backendOptions.skipPopArgs = query.skipPopArgs === 'true';
            backendOptions.filterAnsi = query.filterAnsi === 'true';
        }
        // Use shared parsing utilities for consistency with SQS workers
        const executeParameters = parseExecutionParameters(execReqParams);
        const tools = parseTools(inputTools);

        // Backwards compatibility: bypassCache used to be a boolean.
        // Convert a boolean input to an enum's underlying numeric value
        bypassCache = 1 * bypassCache;

        return {
            source,
            options: parseUserArguments(options), // Use shared utility for consistency
            backendOptions,
            filters,
            bypassCache,
            tools,
            executeParameters,
            libraries,
        };
    }

    /**
     * Compiles a parsed request, first resolving the `upstream` it names, if any: the main file of that compile's
     * hand-off is the source, and its other files follow the request's own. Or, for `output: 'displayed'`, the
     * upstream's asm as its request shows it. The upstream is compiled as its own request
     * asked, so it is usually a cache hit. The cache key holds the resolved text, not the upstream's request, so a newer
     * upstream compiler can't leave the result stale, and upstreams that hand on the same text share it.
     */
    static async compileParsed(
        env: CompilationEnvironment,
        compiler: BaseCompiler,
        request: ParsedRequest,
        files: FiledataPair[],
        onWaiting?: OnWaiting,
        bypassCache = request.bypassCache,
        depth = 0,
        asUpstream?: UpstreamCompile,
    ): Promise<CompilationResult> {
        const {upstream, ...backendOptions} = request.backendOptions;
        let source = request.source;
        let filters = request.filters;
        let upstreamFile: string | undefined;
        if (upstream) {
            const resolved = await CompileHandler.resolveUpstream(env, compiler, upstream, filters, bypassCache, depth);
            if ('code' in resolved) return resolved;
            source = resolved.main;
            files = [...files, ...resolved.others];
            if (resolved.extraUnits)
                backendOptions.extraUnits = [...(backendOptions.extraUnits ?? []), ...resolved.extraUnits];
            upstreamFile = resolved.upstreamFile;
            // Both the hand-off and the upstream's source look like the main source, so keep their names apart.
            if (upstreamFile) filters = {...filters, dontMaskFilenames: true};
        }
        const remote = compiler.getRemote();
        const result = remote
            ? await CompileHandler.compileOnRemote(
                  env,
                  `${remote.target}${remote.path}`,
                  compiler,
                  {...request, source, backendOptions, filters, bypassCache},
                  files,
                  onWaiting,
              )
            : await compiler.compile(
                  source,
                  request.options,
                  backendOptions,
                  filters,
                  bypassCache,
                  request.tools,
                  request.executeParameters,
                  request.libraries,
                  files,
                  onWaiting,
                  asUpstream,
              );
        if (!upstreamFile) return result;
        const renumber = (part: CompilationResult) => ({...part, asm: inUpstreamNumbering(part.asm, upstreamFile)});
        const renumbered = renumber(result);
        if (result.devices) renumbered.devices = _.mapObject(result.devices, renumber);
        return renumbered;
    }

    /**
     * Sends a parsed request to a remote compiler's server. Requests to the REST API are proxied as they are, except one
     * with an upstream: the remote's server hasn't the upstream's compiler, so we resolve it first. MCP requests all come
     * this way, as there is no REST request to proxy.
     */
    private static async compileOnRemote(
        env: CompilationEnvironment,
        url: string,
        compiler: BaseCompiler,
        request: ParsedRequest,
        files: FiledataPair[],
        onWaiting?: OnWaiting,
    ): Promise<CompilationResult> {
        const body = {
            source: request.source,
            lang: compiler.lang.id,
            bypassCache: request.bypassCache,
            files,
            options: {
                userArguments: request.options,
                compilerOptions: request.backendOptions,
                filters: request.filters,
                tools: request.tools,
                executeParameters: request.executeParameters,
                libraries: request.libraries,
            },
        };
        // From here this request needs no worker thread.
        onWaiting?.();
        const response = await fetch(url, {
            method: 'POST',
            headers: {'Content-Type': 'application/json', Accept: 'application/json'},
            body: JSON.stringify(body),
            signal: AbortSignal.timeout(env.ceProps('remoteCompileTimeoutMs', 120_000)),
        });
        if (!response.ok)
            throw new Error(
                `${compiler.getInfo().name}'s server answered ${response.status}: ${await response.text()}`,
            );
        return (await response.json()) as CompilationResult;
    }

    /** Compiles a parsed request on this server. */
    compileHere(compiler: BaseCompiler, request: ParsedRequest, files: FiledataPair[], onWaiting?: OnWaiting) {
        return CompileHandler.compileParsed(this.compilerEnv, compiler, request, files, onWaiting);
    }

    /** Builds a parsed request's project on this server, or on a remote compiler's own. */
    async buildHere(
        buildSystem: BuildSystemDriver,
        compiler: BaseCompiler,
        request: ParsedRequest,
        files: FiledataPair[],
        onWaiting?: OnWaiting,
    ): Promise<CompilationResult> {
        const remote = compiler.getRemote();
        if (!remote) return compiler.buildProject(buildSystem, files, request, request.bypassCache, onWaiting);
        const route = this.getRemoteBuildUrl(remote, buildSystem);
        if (!route) throw new Error(`Build system '${buildSystem.id}' is not available on this compiler`);
        return CompileHandler.compileOnRemote(
            this.compilerEnv,
            `${remote.target}${route}`,
            compiler,
            request,
            files,
            onWaiting,
        );
    }

    private static async resolveUpstream(
        env: CompilationEnvironment,
        downstream: BaseCompiler,
        upstream: UpstreamRequest,
        downstreamFilters: ParseFiltersAndOutputOptions,
        bypassCache: BypassCache,
        depth: number,
    ): Promise<
        {main: string; others: FiledataPair[]; extraUnits?: string[]; upstreamFile?: string} | CompilationResult
    > {
        // Each link is a compile: one request mustn't be able to ask for any number of them.
        if (depth >= MAX_UPSTREAMS)
            return failedResult(`<A chain can have at most ${MAX_UPSTREAMS} compilers above the last>`);
        const compiler = env.findCompiler(upstream.lang as LanguageKey, upstream.compiler);
        if (!compiler || compiler.getRemote())
            return failedResult(`<No compiler ${upstream.compiler} here to hand on>`);
        const name = compiler.getInfo().name;
        const displayed = upstream.output === 'displayed';
        if (!displayed && !canHandOn(compiler.getInfo())) return failedResult(`<${name} can't hand on its output>`);
        let parsed: ParsedRequest;
        try {
            parsed = CompileHandler.parseRequestReusable(true, {}, upstream, compiler);
        } catch (error) {
            return failedResult(`<Bad upstream request: ${error instanceof Error ? error.message : String(error)}>`);
        }
        // The request the upstream's pane sent, and any compiler's asm will do. But not demangled: demangled names aren't
        // labels an assembler or analyser can read. And in the syntax the downstream reads: Intel only when it has an
        // Intel option and its intel filter turns it on (as llvm-mca does), otherwise AT&T (OSACA can't read all of
        // clang's Intel). So it's often not a cache hit.
        if (displayed) {
            const {intel} = {...downstream.getDefaultFilters(), ...downstreamFilters};
            const readsIntel = !!downstream.getInfo().supportsIntel && !!intel;
            parsed.filters = {...parsed.filters, demangle: false, intel: readsIntel};
            // A hand-off editor on the same pane may have asked for one, which this has no use for.
            delete parsed.backendOptions.produceHandoff;
            const result = await CompileHandler.compileParsed(
                env,
                compiler,
                parsed,
                upstream.files ?? [],
                undefined,
                bypassCache,
                depth + 1,
                // As an upstream, which isn't run.
                {},
            );
            if (result.code !== 0) return {code: -1, timedOut: false, stdout: [], stderr: result.stderr ?? []};
            const asm = result.asm ?? [];
            return {main: typeof asm === 'string' ? asm : asm.map(line => line.text).join('\n'), others: []};
        }
        parsed.backendOptions.produceHandoff = true;
        const handOn = async (bypass: BypassCache) => {
            const made: UpstreamCompile = {};
            const result = await CompileHandler.compileParsed(
                env,
                compiler,
                parsed,
                upstream.files ?? [],
                undefined,
                bypass,
                depth + 1,
                made,
            );
            const handoff = result.handoff;
            // A compiler that can hand on gives one whenever it gets as far as compiling, so having none means
            // this link or one above it failed first: pass its errors on.
            if (!handoff) return {code: -1, timedOut: false, stdout: [], stderr: result.stderr ?? []};
            if ('error' in handoff) return failedResult(`<${name}: ${handoff.error}>`);
            if (handoff.lang !== downstream.lang.id)
                return failedResult(`<${name} hands on ${handoff.lang}, not ${downstream.lang.id}>`);
            if (!handoff.extraUnitsDigest) return {handoff, units: []};
            // Only a compile that made its hand-off has them: one found in the cache has them cached beside it.
            const units: FiledataPair[] | null =
                made.extraUnits ?? (await env.cacheGet(extraUnitsCacheKey(handoff.extraUnitsDigest)));
            return {handoff, units};
        };
        let handedOn = await handOn(bypassCache);
        // The units are cached apart from the result, so they can go first: compiling again makes them again.
        if ('units' in handedOn && !handedOn.units) handedOn = await handOn(BypassCache.Compilation);
        if (!('units' in handedOn)) return handedOn;
        const {handoff, units} = handedOn;
        if (!units) return failedResult(`<${name}'s extra units weren't kept>`);
        const main = handoff.files.find(file => file.filename === handoff.mainFile);
        const others = [...handoff.files.filter(file => file !== main), ...units];
        return {
            main: main?.contents ?? '',
            others,
            extraUnits: handoff.extraUnits,
            upstreamFile: handoff.lineSources?.file,
        };
    }

    private logCompileRequest(req: express.Request, compiler: BaseCompiler, buildSystem?: BuildSystemDriver) {
        if (!this.compilerEnv.logCompilationCacheAccesses) return;
        const body = typeof req.body === 'object' ? req.body : {};
        const {source, files} = body;
        const fileSummary = Array.isArray(files) ? files.map((f: FiledataPair) => f.filename) : [];
        logger.info(
            `Compile request ${compiler.getInfo().id} build=${buildSystem?.id ?? 'none'} type=${req.get('content-type')}` +
                ` query=${JSON.stringify(req.query)}` +
                ` sourceLength=${(source ?? (typeof req.body === 'string' ? req.body : '')).length}` +
                ` files=${JSON.stringify(fileSummary)} body=${JSON.stringify(CompileHandler.loggableBody(body, compiler))}`,
        );
    }

    // An allowlist: any field not named here may carry what the user wrote.
    private static loggableBody(body: any, compiler: BaseCompiler) {
        const {options} = body;
        if (typeof options !== 'object' || options === null) {
            // A form request names its arguments and each filter at the top level.
            return _.pick(body, 'compiler', 'userArguments', ...Object.keys(compiler.getDefaultFilters()));
        }
        const upstream = options.compilerOptions?.upstream;
        return {
            compiler: body.compiler,
            options: {
                userArguments: options.userArguments,
                filters: options.filters,
                libraries: options.libraries,
                tools: Array.isArray(options.tools)
                    ? options.tools.map((tool: LegacyCompatibleActiveTool) => _.pick(tool, 'id', 'args'))
                    : undefined,
                compilerOptions: upstream && {upstream: _.pick(upstream, 'compiler', 'lang')},
            },
        };
    }

    parseRequest(req: express.Request, compiler: BaseCompiler, buildSystem?: BuildSystemDriver): ParsedRequest {
        const isJson = !!req.is('json');
        const query = req.query as CompileRequestQueryArgs;
        const body = req.body;

        return CompileHandler.parseRequestReusable(isJson, query, body, compiler, buildSystem);
    }

    handlePopularArguments(req: express.Request, res: express.Response, next: express.NextFunction) {
        this.sendPossibleArguments(req, res, next, (args, usedOptions) => args.getPopularArguments(usedOptions));
    }

    handleOptimizationArguments(req: express.Request, res: express.Response, next: express.NextFunction) {
        this.sendPossibleArguments(req, res, next, (args, usedOptions) => args.getOptimizationArguments(usedOptions));
    }

    private sendPossibleArguments(
        req: express.Request,
        res: express.Response,
        next: express.NextFunction,
        getArguments: (args: ICompilerArguments, usedOptions: string[]) => PossibleArguments,
    ) {
        const compiler = this.compilerFor(req);
        if (!compiler) {
            res.sendStatus(404);
            return;
        }
        let usedOptions: string[];
        try {
            usedOptions = this.getUsedOptions(req);
        } catch (error) {
            this.handleApiError(error, res, next);
            return;
        }
        res.send(getArguments(compiler.possibleArguments, usedOptions));
    }

    getUsedOptions(req: express.Request): string[] {
        if (!req.body) return [];
        const data = typeof req.body === 'string' ? JSON.parse(req.body) : req.body;
        if (data.presplit) {
            const usedOptions = data.usedOptions ?? [];
            if (!Array.isArray(usedOptions) || !usedOptions.every(option => typeof option === 'string')) {
                throw new Error('usedOptions must be an array of strings when presplit is set');
            }
            return usedOptions;
        }
        const usedOptions = data.usedOptions ?? '';
        if (typeof usedOptions !== 'string') {
            throw new Error('usedOptions must be a string');
        }
        return splitArguments(usedOptions);
    }

    handleApiError(error: any, res: express.Response, next: express.NextFunction) {
        if (error.message) {
            res.status(400).send({
                error: true,
                message: error.message,
            });
            return;
        }
        next(error);
    }

    handleJob(req: express.Request, res: express.Response, next: express.NextFunction) {
        const jobId = req.params.jobId as string;
        const remote = this.remoteJobs.get(jobId);
        if (remote) {
            (req as ProxiedRequest).ceRemoteJobId = jobId;
            this.proxyToRemote(req, res, next, remote.target, remote.path);
        } else {
            this.asyncJobs.handleGet(req, res);
        }
    }

    private proxyToRemote(
        req: express.Request,
        res: express.Response,
        next: express.NextFunction,
        target: string,
        url: string,
    ) {
        // A remote may answer asynchronously only if we can answer the polls for it, by passing them on.
        if (!this.asyncRequests) delete req.headers.prefer;
        (req as ProxiedRequest).ceJobBase = req.baseUrl;
        (req as ProxiedRequest).ceRemoteTarget = target;
        req.url = url;
        // A poll should be answered at once; don't let a stalled remote hold it.
        const proxyTimeout = (req as ProxiedRequest).ceRemoteJobId === undefined ? undefined : 10_000;
        this.proxy.web(req, res, {target, changeOrigin: true, proxyTimeout}, (e: any) => {
            logger.error('Proxy error: ', e);
            next(e);
        });
    }

    /** Remembers where a job the remote handed out lives, and points the caller at us for it. */
    private adoptRemoteJob(proxyRes: IncomingMessage, req: ProxiedRequest, target: string) {
        const polledId = req.ceRemoteJobId;
        if (polledId !== undefined) {
            const status = proxyRes.statusCode ?? 0;
            if (status === 202) proxyRes.headers.location = `${req.ceJobBase}/job/${polledId}`;
            // Only the remote not knowing the job ends it. An answer is passed on again if its first copy was lost on
            // the way, and a gateway error just means poll again.
            else if (status === 404) this.remoteJobs.delete(polledId);
            return;
        }
        const location = proxyRes.headers.location;
        if (proxyRes.statusCode !== 202 || !location) return;
        const remote = new URL(location, new URL(req.url, target));
        // Keep the remote's id, so that it matches the one in the body we pass on. It is already public.
        const jobId = decodeURIComponent(path.posix.basename(remote.pathname));
        this.remoteJobs.set(jobId, {target: remote.origin, path: remote.pathname + remote.search});
        // The entry is tiny, and the remote keeps the job itself for much less time than this.
        setTimeout(() => this.remoteJobs.delete(jobId), 60 * 60 * 1000).unref();
        proxyRes.headers.location = `${req.ceJobBase}/job/${jobId}`;
    }

    /** The original CMake-only endpoint, kept because it is documented API. */
    handleCmake(req: express.Request, res: express.Response, next: express.NextFunction) {
        this.handleProjectBuildWith(cmakeBuildSystem, req, res, next);
    }

    handleBuildProject(req: express.Request, res: express.Response, next: express.NextFunction) {
        const buildSystem = getBuildSystem(unwrapString(req.params.buildSystem));
        if (!buildSystem) {
            res.status(404).send({error: true, message: `Unknown build system '${req.params.buildSystem}'`});
            return;
        }
        this.handleProjectBuildWith(buildSystem, req, res, next);
    }

    private getRemoteBuildUrl(remote: Remote, buildSystem: BuildSystemDriver): string | undefined {
        // Sub-servers that predate /build/:buildSystem only understand /cmake, and CMake is the only build system they
        // can have compilers for anyway, so keep proxying CMake to where it has always gone.
        if (buildSystem.id === 'cmake') return remote.cmakePath;
        return remote.buildPath ? `${remote.buildPath}/${buildSystem.id}` : undefined;
    }

    private handleProjectBuildWith(
        buildSystem: BuildSystemDriver,
        req: express.Request,
        res: express.Response,
        next: express.NextFunction,
    ) {
        const compiler = this.compilerFor(req);
        if (!compiler) {
            res.sendStatus(404);
            return;
        }

        const remote = compiler.getRemote();
        if (remote) {
            const remoteUrl = this.getRemoteBuildUrl(remote, buildSystem);
            if (!remoteUrl) {
                res.status(404).send({
                    error: true,
                    message: `Build system '${buildSystem.id}' is not available on this compiler`,
                });
                return;
            }
            this.proxyToRemote(req, res, next, remote.target, remoteUrl);
            return;
        }

        this.logCompileRequest(req, compiler, buildSystem);

        try {
            if (req.body?.files === undefined) throw new Error('Missing files property');

            if (buildSystem.id === 'cmake') this.cmakeCounter.inc({language: compiler.lang.id});
            this.projectBuildCounter.inc({language: compiler.lang.id, build_system: buildSystem.id});
            const parsedRequest = this.parseRequest(req, compiler, buildSystem);
            this.compilerEnv.statsNoter.noteCompilation(
                compiler.getInfo().id,
                withDefaultFilters(parsedRequest, compiler),
                req.body.files as FiledataPair[],
                buildSystem.id,
            );
            const work = compiler
                // Backwards compatibility: bypassCache used to be a boolean.
                // Convert a boolean input to an enum's underlying numeric value
                .buildProject(buildSystem, req.body.files, parsedRequest, req.body.bypassCache * 1)
                .then(result => {
                    if (result.didExecute || result.execResult?.didExecute) {
                        if (buildSystem.id === 'cmake') this.cmakeExecuteCounter.inc({language: compiler.lang.id});
                        this.projectBuildExecuteCounter.inc({
                            language: compiler.lang.id,
                            build_system: buildSystem.id,
                        });
                    }
                    delete result.s3Key; // Remove s3Key before sending to user
                    return jsonResponse(result);
                })
                .catch(apiErrorResponse);
            this.asyncJobs.respond(req, res, next, work);
        } catch (e) {
            this.handleApiError(e, res, next);
            return;
        }
    }

    handle(req: express.Request, res: express.Response, next: express.NextFunction) {
        const compiler = this.compilerFor(req);
        if (!compiler) {
            res.sendStatus(404);
            return;
        }

        const remote = compiler.getRemote();
        // We resolve an upstream for the remote, which can't, then send it the result.
        if (remote && !(req.is('json') && req.body?.options?.compilerOptions?.upstream)) {
            this.proxyToRemote(req, res, next, remote.target, remote.path);
            return;
        }

        this.logCompileRequest(req, compiler);

        let parsedRequest: ParsedRequest | undefined;
        try {
            parsedRequest = this.parseRequest(req, compiler);
        } catch (error) {
            this.handleApiError(error, res, next);
            return;
        }

        const {source, backendOptions} = parsedRequest;

        let files: FiledataPair[] = [];
        if (req.body?.files) files = req.body.files;

        if (source === undefined || Object.keys(req.body ?? {}).length === 0) {
            return this.handleApiError(new Error('No source found in request'), res, next);
        }

        // A remote compiler's server counts its own compiles.
        if (!remote) {
            this.compileCounter.inc({language: compiler.lang.id});
            this.compilerEnv.statsNoter.noteCompilation(
                compiler.getInfo().id,
                withDefaultFilters(parsedRequest, compiler),
                files as FiledataPair[],
                KnownBuildMethod.Compile,
            );
        }

        const work = CompileHandler.compileParsed(this.compilerEnv, compiler, parsedRequest, files)
            .then((result): RenderedResponse => {
                if (!remote && (result.didExecute || result.execResult?.didExecute))
                    this.executeCounter.inc({language: compiler.lang.id});
                if (req.accepts(['text', 'json']) === 'json') {
                    delete result.s3Key; // Remove s3Key before sending to user
                    return jsonResponse(result);
                }
                return {status: 200, type: 'text', body: this.textResponse(result, backendOptions.filterAnsi)};
            })
            .catch((error): RenderedResponse => {
                if (typeof error === 'string') {
                    logger.error('Error during compilation 1: ', {error});
                } else {
                    if (error.stack) {
                        logger.error('Error during compilation 2: ', error);
                        SentryCapture(error, 'compile failed');
                    } else if (error.code) {
                        logger.error('Error during compilation 3: ', error.code);
                        if (typeof error.stderr === 'string') {
                            error.stdout = utils.parseOutput(error.stdout);
                            error.stderr = utils.parseOutput(error.stderr);
                        }
                        return {status: 200, type: 'json', body: JSON.stringify(error)};
                    } else {
                        logger.error('Error during compilation 4: ', error);
                    }

                    error = `${quoteRequestId('Internal Compiler Explorer error')}: ${error.stack || error}`;
                }
                return {
                    status: 200,
                    type: 'json',
                    body: JSON.stringify({code: -1, stdout: [], stderr: [{text: error}]}),
                };
            });
        this.asyncJobs.respond(req, res, next, work);
    }

    private textResponse(result: CompilationResult, filterAnsi: boolean | undefined): string {
        let text = '';
        try {
            if (!_.isEmpty(this.textBanner)) text += '# ' + this.textBanner + '\n';
            text += textify(result.asm as ResultLine[], filterAnsi);
            if (result.code !== 0) text += '\n# Compiler exited with result code ' + result.code;
            if (!_.isEmpty(result.stdout)) text += '\nStandard out:\n' + textify(result.stdout, filterAnsi);
            if (!_.isEmpty(result.stderr)) text += '\nStandard error:\n' + textify(result.stderr, filterAnsi);

            if (result.execResult) {
                text += '\n\n# Execution result with exit code ' + result.execResult.code + '\n';
                if (!_.isEmpty(result.execResult.stdout))
                    text += '# Standard out:\n' + textify(result.execResult.stdout, filterAnsi);
                if (!_.isEmpty(result.execResult.stderr))
                    text += '\n# Standard error:\n' + textify(result.execResult.stderr, filterAnsi);
            }
        } catch (ex) {
            SentryCapture(ex, 'lib/handlers/compile.ts textResponse');
            text += `Error handling request: ${ex}`;
        }
        return text + '\n';
    }
}

function textify(array: ResultLine[] | null | undefined, filterAnsi: boolean | undefined) {
    const text = (array || []).map(line => line.text).join('\n');
    if (filterAnsi) {
        // https://stackoverflow.com/questions/14693701/how-can-i-remove-the-ansi-escape-sequences-from-a-string-in-python
        return text.replaceAll(/(\x9B|\x1B\[)[\d:;<=>?]*[ -/]*[@-~]/g, '');
    }
    return text;
}

function jsonResponse(body: unknown): RenderedResponse {
    return {status: 200, type: 'json', body: JSON.stringify(body)};
}

/** What {@link CompileHandler.handleApiError} sends, for errors found once the work is under way. */
function apiErrorResponse(error: any): RenderedResponse {
    if (!error.message) throw error;
    return {status: 400, type: 'json', body: JSON.stringify({error: true, message: error.message})};
}

export function SetTestMode() {
    hasSetUpAutoClean = true;
}
