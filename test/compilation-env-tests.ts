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

import './utils.js';

import child_process from 'node:child_process';

import {PutObjectCommand, S3} from '@aws-sdk/client-s3';
import {mockClient} from 'aws-sdk-client-mock';
import {afterEach, beforeAll, beforeEach, describe, expect, it, vi} from 'vitest';

import {CompilationEnvironment, findMultiarch} from '../lib/compilation-env.js';
import {CompilationQueue} from '../lib/compilation-queue.js';
import {FormattingService} from '../lib/formatting-service.js';
import {CompilerProps, fakeProps} from '../lib/properties.js';

const props = {
    optionsAllowedRe: '.*',
    optionsForbiddenRe: '^(-W[alp],)?((-wrapper|-fplugin.*|-specs|-load|-plugin|(@.*)|-I|-i)(=.*)?|--)$',
    cacheConfig: 'InMemory(10)',
};

describe('Compilation environment', () => {
    let compilerProps: CompilerProps;
    let compilationQueue: CompilationQueue;

    beforeAll(() => {
        compilerProps = new CompilerProps({}, fakeProps(props));
        compilationQueue = new CompilationQueue(1, 1000, 1000);
    });

    it('Should cache by default', async () => {
        const ce = new CompilationEnvironment(compilerProps, fakeProps({}), compilationQueue, new FormattingService());
        await expect(ce.cacheGet('foo')).resolves.toBeNull();
        await ce.cachePut('foo', {res: 'bar'}, undefined);
        await expect(ce.cacheGet('foo')).resolves.toEqual({res: 'bar'});
        await expect(ce.cacheGet('baz')).resolves.toBeNull();
    });
    it('Should cache when asked', async () => {
        const ce = new CompilationEnvironment(
            compilerProps,
            fakeProps({}),
            compilationQueue,
            new FormattingService(),
            true,
        );
        await expect(ce.cacheGet('foo')).resolves.toBeNull();
        await ce.cachePut('foo', {res: 'bar'}, undefined);
        await expect(ce.cacheGet('foo')).resolves.toEqual({res: 'bar'});
    });
    it("Shouldn't cache when asked", async () => {
        const ce = new CompilationEnvironment(
            compilerProps,
            fakeProps({}),
            compilationQueue,
            new FormattingService(),
            false,
        );
        await expect(ce.cacheGet('foo')).resolves.toBeNull();
        await ce.cachePut('foo', {res: 'bar'}, undefined);
        await expect(ce.cacheGet('foo')).resolves.toBeNull();
    });
    it('Should filter bad options', () => {
        const ce = new CompilationEnvironment(compilerProps, fakeProps({}), compilationQueue, new FormattingService());
        expect(ce.findBadOptions(['-O3', '-flto'])).toEqual([]);
        expect(ce.findBadOptions(['-O3', '-plugin'])).toEqual(['-plugin']);
    });
});

describe('Temporary result storage', () => {
    const mockS3 = mockClient(S3);
    let compilationQueue: CompilationQueue;
    let writtenKeys: string[];

    beforeEach(() => {
        compilationQueue = new CompilationQueue(1, 1000, 1000);
        writtenKeys = [];
        mockS3.reset();
        mockS3.on(PutObjectCommand, {Bucket: 'test.bucket'}).callsFake(params => {
            writtenKeys.push(params.Key);
            return {};
        });
    });

    function envForCacheConfig(cacheConfig: string) {
        return new CompilationEnvironment(
            new CompilerProps({}, fakeProps({...props, cacheConfig})),
            fakeProps({}),
            compilationQueue,
            new FormattingService(),
        );
    }

    // The deployed configuration is layered, so the cache is a MultiCache and never an S3Cache.
    it('Reports the key it actually wrote to for a layered cache', async () => {
        const ce = envForCacheConfig('InMemory(25);S3(test.bucket,cache,uk-north-1)');
        const s3Key = await ce.tempCachePutWithTTL('some-key', '{"big": "result"}', 1, undefined);
        expect(writtenKeys).toEqual([`cache/${s3Key}`]);
    });

    it('Reports the temp path when the cache is a bare S3 cache', async () => {
        const ce = envForCacheConfig('S3(test.bucket,cache,uk-north-1)');
        const s3Key = await ce.tempCachePutWithTTL('some-key', '{"big": "result"}', 1, undefined);
        expect(s3Key).toMatch(/^temp\//);
        expect(writtenKeys).toEqual([`cache/${s3Key}`]);
    });
});

describe('Compilation environment multiarch', () => {
    const realPlatform = Object.getOwnPropertyDescriptor(process, 'platform')!;

    function setPlatform(platform: NodeJS.Platform) {
        Object.defineProperty(process, 'platform', {value: platform, configurable: true});
    }

    function mockGcc(error: Error | null, stdout: string) {
        return vi.spyOn(child_process, 'execFile').mockImplementation(((...args: any[]) => {
            args.at(-1)(error, stdout, '');
        }) as any);
    }

    function makeEnv(multiarch?: string | null) {
        return new CompilationEnvironment(
            new CompilerProps({}, fakeProps({})),
            fakeProps({}),
            new CompilationQueue(1, 1000, 1000),
            new FormattingService(),
            false,
            multiarch,
        );
    }

    afterEach(() => {
        Object.defineProperty(process, 'platform', realPlatform);
        vi.restoreAllMocks();
    });

    it('asks gcc for the multiarch tuple, with a timeout', async () => {
        setPlatform('linux');
        const execFile = mockGcc(null, 'x86_64-linux-gnu\n');
        await expect(findMultiarch()).resolves.toEqual('x86_64-linux-gnu');
        expect(execFile).toHaveBeenCalledWith(
            'gcc',
            ['-print-multiarch'],
            {timeout: 10_000, killSignal: 'SIGKILL'},
            expect.any(Function),
        );
    });

    it('carries on without multiarch when gcc fails or times out', async () => {
        setPlatform('linux');
        mockGcc(new Error('gcc: not found'), '');
        await expect(findMultiarch()).resolves.toBeNull();
    });

    it('does not start gcc on Windows, which has no multiarch to find', async () => {
        setPlatform('win32');
        const execFile = mockGcc(null, '');
        await expect(findMultiarch()).resolves.toBeNull();
        expect(execFile).not.toHaveBeenCalled();
    });

    it('does not start gcc when an environment is built', () => {
        const execFile = mockGcc(null, '');
        const execSync = vi.spyOn(child_process, 'execSync');
        makeEnv();
        expect(execFile).not.toHaveBeenCalled();
        expect(execSync).not.toHaveBeenCalled();
    });

    it('uses the tuple it is given for compilers that need it', () => {
        const ce = makeEnv('x86_64-linux-gnu');
        expect(ce.getEnv(true).LIBRARY_PATH).toEqual('/usr/lib/x86_64-linux-gnu');
        expect(ce.getEnv(false).LIBRARY_PATH).toBeUndefined();
    });
});
