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

import {CompilationEnvironment} from '../lib/compilation-env.js';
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

    function makeEnv() {
        return new CompilationEnvironment(
            new CompilerProps({}, fakeProps({})),
            fakeProps({}),
            new CompilationQueue(1, 1000, 1000),
            new FormattingService(),
        );
    }

    afterEach(() => {
        Object.defineProperty(process, 'platform', realPlatform);
        vi.restoreAllMocks();
    });

    it('asks gcc for the multiarch tuple and uses it for compilers that need it', () => {
        setPlatform('linux');
        const execSync = vi.spyOn(child_process, 'execSync').mockReturnValue(Buffer.from('x86_64-linux-gnu\n'));
        const ce = makeEnv();
        expect(execSync).toHaveBeenCalledWith('gcc -print-multiarch');
        expect(ce.multiarch).toEqual('x86_64-linux-gnu');
        expect(ce.getEnv(true).LIBRARY_PATH).toEqual('/usr/lib/x86_64-linux-gnu');
        expect(ce.getEnv(false).LIBRARY_PATH).toBeUndefined();
    });

    it('carries on without multiarch when gcc cannot be run', () => {
        setPlatform('linux');
        vi.spyOn(child_process, 'execSync').mockImplementation(() => {
            throw new Error('gcc: not found');
        });
        expect(makeEnv().multiarch).toBeNull();
    });

    it('does not start gcc on Windows, which has no multiarch to find', () => {
        setPlatform('win32');
        const execSync = vi.spyOn(child_process, 'execSync').mockReturnValue(Buffer.from(''));
        const ce = makeEnv();
        expect(execSync).not.toHaveBeenCalled();
        expect(ce.multiarch).toBeNull();
        expect(ce.getEnv(true).LIBRARY_PATH).toBeUndefined();
    });
});
