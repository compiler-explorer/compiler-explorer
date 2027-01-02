// Copyright (c) 2022, Compiler Explorer Authors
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

import {EventEmitter} from 'golden-layout';
import $ from 'jquery';
import _ from 'underscore';

import type {BuildSystemId} from '../shared/build-systems.js';
import {ResultLine} from '../types/resultline/resultline.interfaces.js';
import {SizedLruCache} from './lru-cache.js';
import {options} from './options.js';

import jqXHR = JQuery.jqXHR;
import ErrorTextStatus = JQuery.Ajax.ErrorTextStatus;

import {CompilationResult, FiledataPair, RequestStatus} from '../types/compilation/compilation.interfaces.js';
import {CompilerInfo} from '../types/compiler.interfaces.js';
import {CompilationStatus, CompilationStatusCode} from './compiler-service.interfaces.js';
import {IncludeDownloads, SourceAndFiles} from './download-service.js';
import {SentryCapture} from './sentry.js';
import {compilersService} from './services/compilers.service.js';
import {languagesService} from './services/languages.service.js';
import {SiteSettings} from './settings.js';

const ASCII_COLORS_RE = new RegExp(/\x1B\[[\d;]*m(.\[K)?/g);

/**
 * How long a request waits for its result before the server answers with a job to poll instead. Short, because only
 * those answers say how the request is getting on.
 */
const ASYNC_WAIT_SECS = 2;

/** For a request whose caller wants to show how it is getting on while it waits. */
export type RequestProgress = {
    /** Called with each status the server reports while the request is under way. */
    onStatus: (status: RequestStatus) => void;
    /**
     * Called once the server has made the request a job, with a function that cancels it and says whether the server
     * did. A cancelled request's promise never settles.
     */
    onJob?: (cancel: () => Promise<boolean>) => void;
};

/** A request a pane is waiting for. It is cancelled when a newer one supersedes it, as soon as it is a job. */
export class PendingJob {
    private cancel?: () => Promise<boolean>;
    private superseded = false;

    /** `onCancelled` isn't called if the server can't cancel: the request then finishes as usual. */
    constructor(private readonly onCancelled: () => void) {}

    started(cancel: () => Promise<boolean>) {
        this.cancel = cancel;
        if (this.superseded) this.sendCancel(cancel);
    }

    supersede() {
        if (this.superseded) return;
        this.superseded = true;
        if (this.cancel) this.sendCancel(this.cancel);
    }

    private async sendCancel(cancel: () => Promise<boolean>) {
        if (await cancel()) this.onCancelled();
    }
}

/** The words a pane uses for the host it waits on and for the run itself, such as "a benchmark host" and "benchmark". */
export type StatusWording = {host: string; run: string};

export const executionStatusWording: StatusWording = {host: 'an execution host', run: 'program'};

/** A status as a few words for a pane's status line, or undefined for a state from a newer server that we don't know. */
export function describeRequestStatus(status: RequestStatus, wording: StatusWording): string | undefined {
    const queued = status.queueDepth ? `, ${status.queueDepth} queued` : '';
    switch (status.state) {
        case 'queued':
            return `Waiting for a compiler${queued}...`;
        case 'compiling':
            return 'Compiling...';
        case 'running':
            return `Running the ${wording.run}...`;
        case 'waiting-for-host':
            return `Waiting for ${wording.host}${queued}...`;
        default:
            return undefined;
    }
}

/** Failures of a job poll that say nothing about the job: no answer at all, or a gateway that couldn't reach a server. */
const POLL_RETRY_STATUSES = new Set([0, 502, 503, 504]);
const MAX_POLL_RETRIES = 5;

type HasCompilationStatus = Partial<Pick<CompilationResult, 'code' | 'stdout' | 'stderr' | 'inputFilename'>>;

export class CompilerService {
    private readonly base = window.httpRoot;
    // biome-ignore lint/style/useReadonlyClassProperties: reassigned by the settingsChange handler
    private allowStoreCodeDebug: boolean;
    private readonly cache: SizedLruCache<string, CompilationResult>;

    constructor(eventHub: EventEmitter) {
        this.allowStoreCodeDebug = true;
        this.cache = new SizedLruCache({
            maxSize: 200 * 1024,
            sizeCalculation: n => JSON.stringify(n).length,
        });

        eventHub.on(
            'settingsChange',
            (newSettings: SiteSettings) => (this.allowStoreCodeDebug = newSettings.allowStoreCodeDebug),
        );
    }

    private async getDefaultCompilerForLang(langId: string): Promise<string> {
        const languages = await languagesService.getLanguages();
        return languages[langId]?.defaultCompiler ?? '';
    }

    public async processFromLangAndCompiler(
        langId: string | null,
        compilerId: string,
    ): Promise<{langId: string | null; compiler: CompilerInfo | null} | null> {
        try {
            if (langId) {
                if (!compilerId) {
                    compilerId = await this.getDefaultCompilerForLang(langId);
                }

                const foundCompiler = await this.findCompiler(langId, compilerId);
                if (!foundCompiler) {
                    const compilers = Object.values((await this.getCompilersForLang(langId)) ?? {});
                    if (compilers.length > 0) {
                        return {
                            compiler: compilers[0],
                            langId: langId,
                        };
                    }
                    return {
                        compiler: null,
                        langId: langId,
                    };
                }
                return {
                    compiler: foundCompiler,
                    langId: langId,
                };
            }
            if (compilerId) {
                for (const lang of Object.values(languagesService.getLanguagesOrFail())) {
                    const compiler = await this.findCompiler(lang.id, compilerId);
                    if (compiler) {
                        return {
                            langId: lang.id,
                            compiler: compiler,
                        };
                    }
                }
                return null;
            }
            const languages = Object.values(languagesService.getLanguagesOrFail());
            if (languages.length > 0) {
                const firstLang = languages[0];
                return this.processFromLangAndCompiler(firstLang.id, compilerId);
            }
            return null;
        } catch (e) {
            SentryCapture(e, 'processFromLangAndCompiler');
        }
        return {
            langId: langId,
            compiler: null,
        };
    }

    public async getGroupsInUse(langId: string): Promise<{value: string; label: string}[]> {
        const compilers = (await this.getCompilersForLang(langId)) ?? {};
        return _.uniq(Object.values(compilers), false, compiler => compiler.group)
            .map(compiler => {
                return {value: compiler.group, label: compiler.groupName || compiler.group};
            })
            .sort((a, b) =>
                a.label.localeCompare(b.label, undefined /* Ignore language */, {
                    sensitivity: 'base',
                }),
            );
    }

    async getCompilersForLang(langId: string): Promise<Record<string, CompilerInfo>> {
        return compilersService.getCompilersForLang(langId);
    }

    private findCompilerInList(compilers: Record<string, CompilerInfo>, compilerId: string) {
        if (compilerId in compilers) {
            return compilers[compilerId];
        }
        for (const id in compilers) {
            if (compilers[id].alias.includes(compilerId)) {
                return compilers[id];
            }
        }
        return null;
    }

    async findCompiler(langId: string, compilerId: string): Promise<CompilerInfo | null> {
        if (!compilerId) return null;
        const compilers = await this.getCompilersForLang(langId);
        return this.findCompilerInList(compilers, compilerId);
    }

    private static handleRequestError(
        request: any,
        reject: (reason?: any) => void,
        xhr: jqXHR,
        textStatus: ErrorTextStatus,
        errorThrown: string,
    ) {
        let error = errorThrown;
        let isNetworkError = false;
        if (!error) {
            switch (textStatus) {
                case 'timeout':
                    error = 'Request timed out';
                    break;
                case 'abort':
                    error = 'Request was aborted';
                    break;
                case 'error':
                    if (xhr.status === 0) {
                        // HTTP status 0 means the request never reached the server (network failure)
                        isNetworkError = true;
                        error = navigator.onLine
                            ? 'Could not reach Compiler Explorer. Check your internet connection and try again.'
                            : 'Could not reach Compiler Explorer: your browser appears to be offline.';
                    } else {
                        switch (xhr.status) {
                            case 500:
                                error = 'Request failed: internal server error';
                                break;
                            case 504:
                                error = 'Request failed: gateway timeout';
                                break;
                            default:
                                error = 'Request failed: HTTP error code ' + xhr.status;
                                break;
                        }
                    }
                    break;
                default:
                    error = 'Error sending request';
                    break;
            }
        }
        // The router names the request in its errors, so that we can look into one that is reported to us.
        const requestId = xhr.responseJSON?.requestId;
        if (requestId) error += ` (request id ${requestId})`;
        const requestError = new Error(error);
        // Attach request context to the error for debugging
        (requestError as any).request = request;
        (requestError as any).isNetworkError = isNetworkError;
        reject(requestError);
    }

    private getBaseUrl() {
        return window.location.origin + this.base;
    }

    public async submit(request: Record<string, any>, progress?: RequestProgress) {
        request.allowStoreCodeDebug = this.allowStoreCodeDebug;
        const jsonRequest = JSON.stringify(request);
        if (options.doCache && !request.bypassCache) {
            const cachedResult = this.cache.get(jsonRequest);
            if (cachedResult) {
                return {
                    request: request,
                    result: cachedResult,
                    localCacheHit: true,
                };
            }
        }
        const compilerId = encodeURIComponent(request.compiler);
        return this.post(`${this.getBaseUrl()}api/compiler/${compilerId}/compile`, request, jsonRequest, progress);
    }

    public submitBuild(buildSystem: BuildSystemId, request: Record<string, any>, progress?: RequestProgress) {
        request.allowStoreCodeDebug = this.allowStoreCodeDebug;
        const jsonRequest = JSON.stringify(request);
        if (options.doCache && !request.bypassCache) {
            const cachedResult = this.cache.get(jsonRequest);
            if (cachedResult) {
                return Promise.resolve({
                    request: request,
                    result: cachedResult,
                    localCacheHit: true,
                });
            }
        }
        const compilerId = encodeURIComponent(request.compiler);
        return this.post(
            `${this.getBaseUrl()}api/compiler/${compilerId}/build/${buildSystem}`,
            request,
            jsonRequest,
            progress,
        );
    }

    /**
     * Posts a compile or build request. A server that takes longer than our wait answers 202 with the job's
     * `Location` instead, which we poll until it gives the result. Each 202 may say how the request is getting on.
     */
    private post(url: string, request: Record<string, any>, jsonRequest: string, progress?: RequestProgress) {
        return new Promise((resolve, reject) => {
            const fail = (jqXHR: jqXHR, textStatus: ErrorTextStatus, errorThrown: string) =>
                CompilerService.handleRequestError(request, reject, jqXHR, textStatus, errorThrown);
            let cancelling: Promise<boolean> | undefined;
            let cancelled = false;
            const cancel = (jobUrl: string) => {
                cancelling ??= new Promise<boolean>(answered => {
                    $.ajax({
                        type: 'DELETE',
                        url: jobUrl,
                        success: () => {
                            cancelled = true;
                            answered(true);
                        },
                        error: () => answered(false),
                    });
                });
                return cancelling;
            };
            const poll = (jobUrl: string, afterSecs: number, failures = 0) =>
                setTimeout(() => {
                    if (cancelled) return;
                    $.ajax({
                        type: 'GET',
                        url: jobUrl,
                        dataType: 'json',
                        success: (result, _textStatus, jqXHR) => done(result, jqXHR, jobUrl),
                        error: async (jqXHR, textStatus, errorThrown) => {
                            // A cancelled job is gone, and this poll may hear of it before the cancel does.
                            if (cancelling && (await cancelling)) return;
                            // The job goes on regardless, so a poll lost on the way is asked again rather than
                            // reported as the request failing.
                            if (POLL_RETRY_STATUSES.has(jqXHR.status) && failures < MAX_POLL_RETRIES) {
                                poll(jobUrl, Math.min(2 ** failures, 8), failures + 1);
                            } else {
                                fail(jqXHR, textStatus, errorThrown);
                            }
                        },
                    });
                }, afterSecs * 1000);
            const done = (result: any, jqXHR: jqXHR, jobUrl?: string) => {
                // From a poll that was already on its way when the job was cancelled.
                if (cancelled) return;
                if (jqXHR.status === 202) {
                    if (result?.status) progress?.onStatus(result.status);
                    const location = jobUrl ?? jqXHR.getResponseHeader('Location');
                    if (!location) {
                        reject(new Error('Request failed: the server accepted it without saying where to collect it'));
                        return;
                    }
                    const pollUrl = new URL(location, url).href;
                    if (!jobUrl) progress?.onJob?.(() => cancel(pollUrl));
                    poll(pollUrl, Number(jqXHR.getResponseHeader('Retry-After')) || 1);
                    return;
                }
                // Like the server's cache, not when the run or its build failed in a way that may not happen again.
                // An executor pane's answer is the run itself.
                const run = result?.execResult ?? result;
                const runOkToCache = run?.okToCache !== false && run?.buildResult?.okToCache !== false;
                if (result?.okToCache && runOkToCache && options.doCache) {
                    this.cache.set(jsonRequest, result);
                }
                resolve({
                    request: request,
                    result: result,
                    localCacheHit: false,
                });
            };
            $.ajax({
                type: 'POST',
                url,
                dataType: 'json',
                contentType: 'application/json',
                headers: {Prefer: `respond-async, wait=${ASYNC_WAIT_SECS}`},
                data: jsonRequest,
                success: (result, _textStatus, jqXHR) => done(result, jqXHR),
                error: fail,
            });
        });
    }

    public requestPopularArguments(compilerId: string, usedOptions: string) {
        return new Promise((resolve, reject) => {
            $.ajax({
                type: 'POST',
                url: `${this.getBaseUrl()}api/popularArguments/${compilerId}`,
                dataType: 'json',
                data: JSON.stringify({
                    usedOptions: usedOptions,
                    presplit: false,
                }),
                success: result => {
                    resolve({
                        request: compilerId,
                        result: result,
                        localCacheHit: false,
                    });
                },
                error: (jqXHR, textStatus, errorThrown) => {
                    CompilerService.handleRequestError(compilerId, reject, jqXHR, textStatus, errorThrown);
                },
            });
        });
    }

    public async expandToFiles(source: string): Promise<SourceAndFiles> {
        const includesOrEmbeds = new IncludeDownloads();

        const includeOrEmbedFind = /^\s*#\s*(include|embed)\s*["<](https?:\/\/[^">]+)[">]/;
        const lines = source.split('\n');
        for (const idx in lines) {
            const line = lines[idx];
            const match = line.match(includeOrEmbedFind);
            if (match) {
                const download = includesOrEmbeds.include(match[2]);
                lines[idx] = line.replace(includeOrEmbedFind, `#${match[1]} "${download.filename}"`);
            }
        }

        const files: FiledataPair[] = await includesOrEmbeds.allDownloadsAsFileDataPairs();

        return {
            source: lines.join('\n'),
            files: files,
        };
    }

    public static getSelectizerOrder() {
        return [{field: '$order'}, {field: '$score'}, {field: 'name'}];
    }

    public static doesCompilationResultHaveWarnings(result: HasCompilationStatus) {
        const stdout = result.stdout ?? [];
        const stderr = result.stderr ?? [];

        // TODO: Pass what compiler did this and check if it it's actually skippable
        // Right now we're ignoring outputs that match the input filename
        // Compiler & Executor are capable of giving us the info, but conformance view is not
        if (stdout.length === 1 && stderr.length === 0 && result.inputFilename) {
            // This code is a special case for MSVC which writes the filename to stdout
            // MSVC will use back-slashes, Wine will use forward slashes
            // We could also move this calculation to the server at some point
            const lastSlashPos = _.findLastIndex(result.inputFilename, ch => ch === '\\' || ch === '/');
            return result.inputFilename.substring(lastSlashPos + 1) !== stdout[0].text;
        }
        return stdout.length > 0 || stderr.length > 0;
    }

    public static calculateStatusIcon(result: HasCompilationStatus): CompilationStatus {
        let code = 1;
        if (result.code === undefined) {
            code = 5;
        } else if (result.code !== 0) {
            code = 3;
        } else if (CompilerService.doesCompilationResultHaveWarnings(result)) {
            code = 2;
        }
        return {code: code, compilerOut: result.code};
    }

    private static getAriaLabel(status: CompilationStatus) {
        const compilationResult = (() => {
            if (status.code === CompilationStatusCode.UNKNOWN) return 'Unknown';
            // Compiling...
            if (status.code === CompilationStatusCode.COMPILING) return 'Compiling';
            if (status.compilerOut === 0) {
                // StdErr.length > 0
                if (status.code === CompilationStatusCode.WITH_ERRORS) return 'Compilation succeeded with errors';
                // StdOut.length > 0
                if (status.code === CompilationStatusCode.WITH_WARNINGS) return 'Compilation succeeded with warnings';
                return 'Compilation succeeded';
            }
            // StdErr.length > 0
            if (status.code === CompilationStatusCode.WITH_ERRORS) return 'Compilation failed with errors';
            // StdOut.length > 0
            if (status.code === CompilationStatusCode.WITH_WARNINGS) return 'Compilation failed with warnings';
            return 'Compilation failed';
        })();
        const executionResult = (() => {
            switch (status.didExecute) {
                case undefined:
                    return '';
                case true:
                    return '; execution successful';
                case false:
                    return '; execution failed';
            }
        })();
        return `${compilationResult}${executionResult}`;
    }

    private static getColor(status: CompilationStatus) {
        // Compiling...
        if (status.code === CompilationStatusCode.COMPILING) return '#888888';
        if (status.didExecute !== undefined) {
            return status.didExecute ? '#12BB12' : '#FF1212';
        }
        if (status.compilerOut === 0) {
            // StdErr.length > 0
            if (status.code === CompilationStatusCode.WITH_ERRORS) return '#FF6645';
            // StdOut.length > 0
            if (status.code === CompilationStatusCode.WITH_WARNINGS) return '#FF6500';
            return '#12BB12';
        }
        // StdErr.length > 0
        if (status.code === CompilationStatusCode.WITH_ERRORS) return '#FF1212';
        // StdOut.length > 0
        if (status.code === CompilationStatusCode.WITH_WARNINGS) return '#BB8700';
        return '#FF6645';
    }

    public static handleCompilationStatus(statusIcon: JQuery | null, status: CompilationStatus) {
        if (statusIcon != null) {
            statusIcon
                .removeClass()
                .addClass('status-icon fas')
                .css('color', CompilerService.getColor(status))
                .toggle(status.code !== CompilationStatusCode.NONE)
                .attr('aria-label', CompilerService.getAriaLabel(status))
                .toggleClass('fa-spinner fa-spin', status.code === CompilationStatusCode.COMPILING);
            let error, unknown, okay;
            if (status.didExecute === undefined) {
                error = status.code === CompilationStatusCode.WITH_ERRORS;
                unknown = status.code === CompilationStatusCode.UNKNOWN;
                okay = status.code === CompilationStatusCode.OK || status.code === CompilationStatusCode.WITH_WARNINGS;
            } else {
                error = status.code !== CompilationStatusCode.COMPILING && !status.didExecute;
                unknown = false;
                okay = status.code !== CompilationStatusCode.COMPILING && status.didExecute;
            }
            statusIcon
                .toggleClass('fa-times-circle', error)
                .toggleClass('fa-circle-question', unknown)
                .toggleClass('fa-check-circle', okay);
        }
    }

    public static handleOutputButtonTitle(element: JQuery, result: CompilationResult) {
        const stdout = result.stdout ?? [];

        const stderr = result.stderr ?? [];

        function filterAsciiColors(line: ResultLine) {
            return line.text.replace(ASCII_COLORS_RE, '');
        }

        const output = stdout.map(filterAsciiColors).concat(stderr.map(filterAsciiColors)).join('\n');

        element.prop('title', output);
    }
}
