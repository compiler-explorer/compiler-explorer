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

import {afterEach, describe, expect, it, vi} from 'vitest';

import {cargoBuildSystem, cmakeBuildSystem} from '../lib/build-systems/index.js';
import {
    describeStepTimes,
    doOneCompilation,
    getRequestedBuildSystem,
    isJsonContentType,
    isTooLateToCompile,
    type RemoteCompilationRequest,
    resultDeadlineMs,
    sendCompilationResultViaWebsocket,
} from '../lib/compilation/sqs-compilation-queue.js';
import {CompileHandler} from '../lib/handlers/compile.js';
import {currentRequestId} from '../lib/logger.js';
import {WEBSOCKET_SIZE_THRESHOLD} from '../types/compilation/compilation.interfaces.js';

function makeMessage(fields: Partial<RemoteCompilationRequest>): RemoteCompilationRequest {
    return fields as RemoteCompilationRequest;
}

describe('Which build system a queued request asked for', () => {
    it('resolves one it knows, however the request spells it', () => {
        expect(getRequestedBuildSystem(makeMessage({buildSystem: 'cargo'}))).toBe(cargoBuildSystem);
        // The CMake-only boolean, still sent by producers deployed apart from this.
        expect(getRequestedBuildSystem(makeMessage({isCMake: true}))).toBe(cmakeBuildSystem);
    });

    it('is undefined only when nothing was asked for', () => {
        expect(getRequestedBuildSystem(makeMessage({}))).toBeUndefined();
        expect(getRequestedBuildSystem(makeMessage({isCMake: false}))).toBeUndefined();
    });

    it('refuses a build system it does not know rather than reading it as none', () => {
        // Undefined would send the project's manifest through a plain compilation, which answers with syntax errors
        // about the manifest and counts as an ordinary compile. A producer can be ahead of a worker across a deploy.
        expect(() => getRequestedBuildSystem(makeMessage({buildSystem: 'gradle'}))).toThrow(
            /Unknown build system 'gradle'/,
        );
        expect(() => getRequestedBuildSystem(makeMessage({buildSystem: 'toString'}))).toThrow(/Unknown build system/);
    });
});

describe('Whether a queued request waited too long to be worth compiling', () => {
    const sentAt = 1_700_000_000_000;
    const sync = makeMessage({guid: 'abc', sentTimestampMs: sentAt, resultWaitMs: 60_000});

    it("compiles one with any of its requester's time left", () => {
        expect(isTooLateToCompile(sync, sentAt + 59_999)).toBe(false);
    });

    it('drops one whose requester has stopped waiting', () => {
        expect(isTooLateToCompile(sync, sentAt + 60_000)).toBe(true);
    });

    it('lets an asynchronous request wait in the queue as long as its own wait allows', () => {
        const async = makeMessage({guid: 'abc', sentTimestampMs: sentAt, resultWaitMs: 360_000});
        expect(isTooLateToCompile(async, sentAt + 120_000)).toBe(false);
    });

    it('compiles one whose requester did not say how long it waits', () => {
        expect(isTooLateToCompile(makeMessage({guid: 'abc', sentTimestampMs: sentAt}), sentAt + 999_999)).toBe(false);
    });
});

describe("When a queued request's requester stops waiting", () => {
    it('is as long after queueing as the requester said it waits', () => {
        expect(resultDeadlineMs(makeMessage({sentTimestampMs: 1000, resultWaitMs: 60_000}))).toBe(61_000);
    });

    it('is unknown when the requester did not say', () => {
        expect(resultDeadlineMs(makeMessage({sentTimestampMs: 1000}))).toBeUndefined();
    });
});

describe('Logging what a compilation spent its time on', () => {
    it('names each step that ran, including the build and run for an execution', () => {
        const result = {
            buildEnvSetupTime: 30_000,
            execTime: 1200,
            execResult: {execTime: 900, buildResult: {buildEnvSetupTime: 5, execTime: 2000}},
        } as any;
        expect(describeStepTimes(result)).toBe(
            'libraries 30000ms, compile 1200ms, build libraries 5ms, build 2000ms, run 900ms',
        );
    });

    it('names the steps of a project build', () => {
        const result = {
            buildEnvSetupTime: 7,
            buildsteps: [
                {step: 'cmake', execTime: 300},
                {step: 'build', execTime: 900},
            ],
        };
        expect(describeStepTimes(result as any)).toBe('libraries 7ms, cmake 300ms, build 900ms');
    });

    it("leaves out times from the cache, which are not this request's", () => {
        const fromPackage = {execResult: {execTime: 9, buildResult: {execTime: 2000, packageDownloadAndUnzipTime: 40}}};
        expect(describeStepTimes(fromPackage as any)).toBe('cached build download 40ms, run 9ms');
        expect(describeStepTimes({retreivedFromCache: true, execTime: 1200} as any)).toBe('compile from cache');
        const freshRun = {retreivedFromCache: true, execTime: 1200, execResult: {execTime: 9}};
        expect(describeStepTimes(freshRun as any)).toBe('compile from cache, run 9ms');
        expect(describeStepTimes({execTime: 1200, execResult: {retreivedFromCache: true, execTime: 9}} as any)).toBe(
            'compile 1200ms, run from cache',
        );
    });
});

describe('Whether a queued request recorded a JSON content-type', () => {
    it('accepts the type however the caller spelled it', () => {
        expect(isJsonContentType('application/json')).toBe(true);
        // Producers record the caller's header verbatim, and plenty of HTTP clients append a charset.
        expect(isJsonContentType('application/json; charset=utf-8')).toBe(true);
        expect(isJsonContentType('application/json;charset=UTF-8')).toBe(true);
        expect(isJsonContentType('  APPLICATION/JSON  ')).toBe(true);
        expect(isJsonContentType(['application/json; charset=utf-8'])).toBe(true);
    });

    it('rejects anything else, including no header at all', () => {
        expect(isJsonContentType('text/plain')).toBe(false);
        expect(isJsonContentType('application/x-www-form-urlencoded')).toBe(false);
        expect(isJsonContentType('application/jsonish')).toBe(false);
        expect(isJsonContentType(undefined)).toBe(false);
        expect(isJsonContentType('')).toBe(false);
    });
});

describe('Parsing a queued request whose content-type carries a charset', () => {
    // Reading it as text loses everything the caller asked for except the source, and the compilation still succeeds:
    // the user gets the right code built with default flags and no libraries, and nothing logs a complaint.
    const compiler = {getDefaultFilters: () => ({intel: true, demangle: true})} as any;

    function parseAsWorkerDoes(contentType: string) {
        const msg = makeMessage({
            headers: {'content-type': contentType},
            queryStringParameters: {},
            source: 'int main(){}',
            options: {
                userArguments: '-O3 -march=native',
                filters: {intel: false, binary: true},
                libraries: [{id: 'fmt', version: '901'}],
            },
        });
        const isJson = isJsonContentType(msg.headers['content-type']);
        return CompileHandler.parseRequestReusable(
            isJson,
            msg.queryStringParameters,
            isJson ? msg : msg.source,
            compiler,
        );
    }

    it('keeps what the caller asked for, exactly as the bare type does', () => {
        const bare = parseAsWorkerDoes('application/json');
        const withCharset = parseAsWorkerDoes('application/json; charset=utf-8');

        expect(withCharset.options).toEqual(['-O3', '-march=native']);
        expect(withCharset.libraries).toEqual([{id: 'fmt', version: '901'}]);
        expect(withCharset.filters).toMatchObject({intel: false, binary: true});
        expect(withCharset).toEqual(bare);
    });
});

describe('Sending a result too large for the events websocket', () => {
    const oversized = {
        code: 0,
        okToCache: true,
        stdout: [{text: 'x'.repeat(WEBSOCKET_SIZE_THRESHOLD * 2)}],
    } as any;

    function makeSender() {
        const sent: any[] = [];
        return {
            sent,
            sender: {send: async (_guid: string, payload: any) => sent.push(payload)} as any,
        };
    }

    function makeEnv(storedKey: string | undefined) {
        const stored: {key: any; json: string}[] = [];
        return {
            stored,
            env: {
                tempCachePutWithTTL: async (key: any, json: string) => {
                    stored.push({key, json});
                    return storedKey;
                },
                sharedCachePrefix: () => 'wincache/',
            } as any,
        };
    }

    it('stores it and sends only the key', async () => {
        const {sent, sender} = makeSender();
        const {stored, env} = makeEnv('temp/abc123');

        await sendCompilationResultViaWebsocket(sender, env, 'a-guid', oversized, 5);

        expect(sent[0].s3Key).toEqual('temp/abc123');
        expect(sent[0].s3Prefix).toEqual('wincache/');
        expect(sent[0].stdout).toBeUndefined();
        expect(stored.map(entry => entry.key)).toContain('a-guid');
    });

    // Without the request that produced it there is no way back to the path that failed to store
    // the result in the first place.
    it('saves the request alongside it under its own key', async () => {
        const {sender} = makeSender();
        const {stored, env} = makeEnv('temp/abc123');
        const request = {guid: 'a-guid', source: 'int main() {}'};

        await sendCompilationResultViaWebsocket(sender, env, 'a-guid', oversized, 5, undefined, request);

        const saved = stored.find(entry => entry.key === 'a-guid_faultyrequest');
        expect(saved).toBeDefined();
        expect(JSON.parse(saved!.json)).toEqual(request);
    });

    it('reuses an s3Key the compiler already assigned', async () => {
        const {sent, sender} = makeSender();
        const {stored, env} = makeEnv('temp/unused');

        await sendCompilationResultViaWebsocket(sender, env, 'a-guid', {...oversized, s3Key: 'cache/known'}, 5);

        expect(sent[0].s3Key).toEqual('cache/known');
        expect(stored).toHaveLength(0);
    });

    // Sending it anyway closes the shared connection with a 1009, taking every other result this
    // worker has in flight with it.
    it('sends an error rather than the payload when it cannot be stored', async () => {
        const {sent, sender} = makeSender();
        const {env} = makeEnv(undefined);

        await sendCompilationResultViaWebsocket(sender, env, 'a-guid', oversized, 5);

        expect(sent[0].code).toEqual(-1);
        expect(JSON.stringify(sent[0]).length).toBeLessThan(WEBSOCKET_SIZE_THRESHOLD);
    });

    // The frame limit is in bytes: output under the limit in characters can be well over it in UTF-8.
    it('counts bytes, not characters', async () => {
        const {sent, sender} = makeSender();
        const {env} = makeEnv('temp/abc123');
        const wide = {code: 0, stdout: [{text: 'é'.repeat(WEBSOCKET_SIZE_THRESHOLD * 0.75)}]} as any;

        await sendCompilationResultViaWebsocket(sender, env, 'a-guid', wide, 5);

        expect(sent[0].s3Key).toEqual('temp/abc123');
    });

    // A worker takes no new work while a result waits for an acknowledgement nobody will send.
    it('is not sent once its requester has stopped waiting', async () => {
        const {sent, sender} = makeSender();
        const {env} = makeEnv('temp/unused');
        const result = {code: 0, stdout: []} as any;

        await sendCompilationResultViaWebsocket(sender, env, 'a-guid', result, 5, Date.now() - 1);
        expect(sent).toHaveLength(0);
        await sendCompilationResultViaWebsocket(sender, env, 'a-guid', result, 5, Date.now() + 60_000);
        expect(sent).toHaveLength(1);
    });

    it('leaves a result that fits alone', async () => {
        const {sent, sender} = makeSender();
        const {stored, env} = makeEnv('temp/unused');

        await sendCompilationResultViaWebsocket(sender, env, 'a-guid', {code: 0, stdout: []} as any, 5);

        expect(sent[0].stdout).toEqual([]);
        expect(sent[0].s3Key).toBeUndefined();
        expect(stored).toHaveLength(0);
    });
});

describe('A compilation worker given a request that waits on a remote execution', () => {
    afterEach(() => vi.restoreAllMocks());

    it('says so before the result is sent', async () => {
        vi.spyOn(CompileHandler, 'parseRequestReusable').mockReturnValue({
            filters: {},
            backendOptions: {},
            bypassCache: 0,
        } as any);
        const queue = {pop: async () => ({guid: 'one', headers: {}})} as any;
        let finishRun!: () => void;
        const compiler = {
            lang: {id: 'c++'},
            getInfo: () => ({id: 'gcc'}),
            getDefaultFilters: () => ({}),
            getRemote: () => null,
            compile: async (...args: any[]) => {
                args[9]();
                await new Promise<void>(resolve => {
                    finishRun = resolve;
                });
                return {code: 0};
            },
        };
        const env = {findCompiler: () => compiler, statsNoter: {noteCompilation: () => {}}} as any;
        const sent: string[] = [];
        const sender = {isReadyForNewMessages: () => true, send: async (guid: string) => sent.push(guid)} as any;
        const onWaiting = vi.fn();

        const done = doOneCompilation(queue, env, sender, onWaiting);
        await vi.waitFor(() => expect(onWaiting).toHaveBeenCalledOnce());
        expect(sent).toEqual([]);
        finishRun();
        await done;
        expect(sent).toEqual(['one']);
    });
});

describe('A compilation worker reporting its status', () => {
    afterEach(() => vi.restoreAllMocks());

    async function runWith(wantsStatus: boolean | undefined, compileMs = 0) {
        vi.spyOn(CompileHandler, 'parseRequestReusable').mockReturnValue({
            filters: {},
            backendOptions: {},
            bypassCache: 0,
        } as any);
        const queue = {pop: async () => ({guid: 'one', headers: {}, wantsStatus})} as any;
        const compiler = {
            lang: {id: 'c++'},
            getInfo: () => ({id: 'gcc'}),
            getDefaultFilters: () => ({}),
            getRemote: () => null,
            compile: async (...args: any[]) => {
                if (compileMs) await vi.advanceTimersByTimeAsync(compileMs);
                args[9]((listener: (status: any) => void) => {
                    listener({state: 'waiting-for-host', queueDepth: 3});
                    listener({state: 'running'});
                });
                return {code: 0};
            },
        };
        const env = {findCompiler: () => compiler, statsNoter: {noteCompilation: () => {}}} as any;
        const statuses: [string, any][] = [];
        const sender = {
            isReadyForNewMessages: () => true,
            send: async () => {},
            sendStatus: (guid: string, status: any) => statuses.push([guid, status]),
        } as any;
        await doOneCompilation(queue, env, sender, () => {});
        return statuses;
    }

    it('passes each status on to a requester that asked for them', async () => {
        expect(await runWith(true)).toEqual([
            ['one', {state: 'waiting-for-host', queueDepth: 3}],
            ['one', {state: 'running'}],
        ]);
    });

    it('says it is compiling only once a compile has taken a while', async () => {
        vi.useFakeTimers();
        try {
            expect(await runWith(true, 999)).toEqual([
                ['one', {state: 'waiting-for-host', queueDepth: 3}],
                ['one', {state: 'running'}],
            ]);
            expect(await runWith(true, 1000)).toEqual([
                ['one', {state: 'compiling'}],
                ['one', {state: 'waiting-for-host', queueDepth: 3}],
                ['one', {state: 'running'}],
            ]);
        } finally {
            vi.useRealTimers();
        }
    });

    it('sends none to a requester that did not ask, which would take one for the result', async () => {
        expect(await runWith(undefined)).toEqual([]);
    });
});

describe('A compilation worker logging a request', () => {
    afterEach(() => vi.restoreAllMocks());

    async function idWhileCompiling(ids: {guid: string; requestId?: string}) {
        vi.spyOn(CompileHandler, 'parseRequestReusable').mockReturnValue({filters: {}, backendOptions: {}} as any);
        let id: string | undefined;
        const compiler = {
            lang: {id: 'c++'},
            getInfo: () => ({id: 'gcc'}),
            getDefaultFilters: () => ({}),
            getRemote: () => null,
            compile: async () => {
                id = currentRequestId();
                return {code: 0};
            },
        };
        const env = {findCompiler: () => compiler, statsNoter: {noteCompilation: () => {}}} as any;
        const sender = {isReadyForNewMessages: () => true, send: async () => {}} as any;
        await doOneCompilation({pop: async () => ({headers: {}, ...ids})} as any, env, sender, () => {});
        return id;
    }

    it("marks its lines with the router's request id, or with the guid if it sent none", async () => {
        expect(await idWhileCompiling({guid: 'a-guid', requestId: 'an-id'})).toEqual('an-id');
        expect(await idWhileCompiling({guid: 'a-guid'})).toEqual('a-guid');
        expect(await idWhileCompiling({guid: 'a-guid', requestId: 'not an id'})).toEqual('a-guid');
    });

    it('quotes the id in an error of ours, but not for a request it could not use', async () => {
        const errorFor = async (env: any) => {
            const send = vi.fn();
            const sender = {isReadyForNewMessages: () => true, send} as any;
            const queue = {pop: async () => ({guid: 'g', requestId: 'an-id', headers: {}, compilerId: 'x', lang: 'y'})};
            await doOneCompilation(queue as any, env, sender, () => {});
            return send.mock.calls[0][1].stderr[0].text;
        };
        vi.spyOn(CompileHandler, 'parseRequestReusable').mockReturnValue({filters: {}, backendOptions: {}} as any);
        const failing = {
            findCompiler: () => ({
                lang: {id: 'c++'},
                getInfo: () => ({id: 'x'}),
                getDefaultFilters: () => ({}),
                getRemote: () => null,
            }),
            statsNoter: {
                noteCompilation: () => {
                    throw new Error('broken');
                },
            },
        };

        expect(await errorFor(failing)).toEqual('broken (request id an-id)');
        expect(await errorFor({findCompiler: () => undefined})).toEqual('Compiler with ID x not found for language y');
    });
});
