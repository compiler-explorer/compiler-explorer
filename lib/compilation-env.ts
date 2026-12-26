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

import child_process from 'node:child_process';
import fs from 'node:fs/promises';

import _ from 'underscore';

import type {CacheableValue} from '../types/cache.interfaces.js';
import {CompilerOverrideOptions} from '../types/compilation/compiler-overrides.interfaces.js';
import type {UnprocessedExecResult} from '../types/execution/execution.interfaces.js';
import {LanguageKey} from '../types/languages.interfaces.js';
import {unwrap} from './assert.js';
import {BaseCompiler} from './base-compiler.js';
import type {Cache} from './cache/base.interfaces.js';
import {BaseCache} from './cache/base.js';
import {createCacheFromConfig} from './cache/from-config.js';
import {S3Cache} from './cache/s3.js';
import {CompilationQueue, EnqueueOptions, Job} from './compilation-queue.js';
import {FormattingService} from './formatting-service.js';
import {logger} from './logger.js';
import type {PropertyGetter} from './properties.interfaces.js';
import {CompilerProps, PropFunc} from './properties.js';
import {createStatsNoter, IStatsNoter} from './stats.js';

type FindCompiler = (langId: LanguageKey, compilerId: string) => BaseCompiler | undefined;

const multiarchTimeoutMs = 10_000;

export async function findMultiarch(): Promise<string | null> {
    // Multiarch is a Debian notion and Windows gcc prints nothing for it, so don't pay for a process start to ask.
    if (process.platform === 'win32') return null;
    try {
        const output = await new Promise<string>((resolve, reject) => {
            child_process.execFile(
                'gcc',
                ['-print-multiarch'],
                {timeout: multiarchTimeoutMs, killSignal: 'SIGKILL'},
                (err, stdout) => (err ? reject(err) : resolve(stdout.toString())),
            );
        });
        const multi = output.trim();
        if (multi) {
            logger.info(`Multiarch: ${multi}`);
            return multi;
        }
        logger.info('No multiarch');
    } catch (err) {
        logger.warn(`Unable to get multiarch: ${err}`);
    }
    return null;
}

export class CompilationEnvironment {
    ceProps: PropertyGetter;
    awsProps: PropFunc;
    compilationQueue: CompilationQueue;
    compilerProps: PropFunc;
    okOptions: RegExp;
    badOptions: RegExp;
    cache: Cache;
    executableCache: Cache;
    compilerCache: Cache;
    reportCacheEvery: number;
    multiarch: string | null;
    baseEnv: Record<string, string>;
    possibleToolchains?: CompilerOverrideOptions;
    statsNoter: IStatsNoter;
    private readonly logCompilerCacheAccesses: boolean;
    readonly logCompilationCacheAccesses: boolean;
    private readonly loggedCompilerInfoHashes = new Set<string>();
    private readonly compilerExecsInFlight = new Map<string, Promise<UnprocessedExecResult>>();
    private findCompilerFunc?: FindCompiler;

    constructor(
        compilerProps: CompilerProps,
        awsProps: PropFunc,
        compilationQueue: CompilationQueue,
        public formattingService: FormattingService,
        doCache?: boolean,
        multiarch: string | null = null,
    ) {
        this.ceProps = compilerProps.ceProps;
        this.awsProps = awsProps;
        this.compilationQueue = compilationQueue;
        this.compilerProps = compilerProps.get.bind(compilerProps);
        // So people running local instances don't break suddenly when updating
        const deprecatedAllowed = this.ceProps('optionsWhitelistRe', '.*');
        const deprecatedForbidden = this.ceProps('optionsBlacklistRe', '(?!)');

        this.okOptions = new RegExp(this.ceProps('optionsAllowedRe', deprecatedAllowed));
        this.badOptions = new RegExp(this.ceProps('optionsForbiddenRe', deprecatedForbidden));
        this.cache = createCacheFromConfig(
            'default',
            doCache === undefined || doCache ? this.ceProps('cacheConfig', '') : '',
        );
        this.executableCache = createCacheFromConfig(
            'executable',
            doCache === undefined || doCache ? this.ceProps('executableCacheConfig', '') : '',
        );
        this.compilerCache = createCacheFromConfig(
            'compiler',
            doCache === undefined || doCache ? this.ceProps('compilerCacheConfig', '') : '',
        );
        this.reportCacheEvery = this.ceProps('cacheReportEvery', 100);
        this.multiarch = multiarch;
        this.baseEnv = {};
        const envs = this.ceProps('environmentPassThrough', 'LD_LIBRARY_PATH,PATH,HOME').split(',');
        _.each(envs, environmentVariable => {
            if (environmentVariable === '') return;
            this.baseEnv[environmentVariable] = process.env[environmentVariable] ?? '';
        });
        this.logCompilerCacheAccesses = this.ceProps('logCompilerCacheAccesses', false);
        this.logCompilationCacheAccesses = this.ceProps('logCompilationCacheAccesses', false);
        this.statsNoter = createStatsNoter(this.ceProps);
    }

    getEnv(needsMulti: boolean) {
        const env = {...this.baseEnv};
        if (needsMulti && this.multiarch) {
            env.LIBRARY_PATH = '/usr/lib/' + this.multiarch;
            env.C_INCLUDE_PATH = '/usr/include/' + this.multiarch;
            env.CPLUS_INCLUDE_PATH = '/usr/include/' + this.multiarch;
        }
        return env;
    }

    setPossibleToolchains(toolchains: CompilerOverrideOptions) {
        this.possibleToolchains = toolchains;
    }

    getPossibleToolchains(): CompilerOverrideOptions {
        return this.possibleToolchains || [];
    }

    // Each part of the key is hashed separately so that two keys which ought to match can be compared part by part in
    // the log, without dumping the full CompilerInfo or source every time.
    private describeCacheKey(object: CacheableValue): string {
        if (typeof object === 'string') return `string(${object.length})`;
        if (object === null || typeof object !== 'object') return JSON.stringify(object);
        const parts: Record<string, unknown> = {};
        for (const [name, value] of Object.entries(object as Record<string, unknown>)) {
            if (name === 'compiler' && value && typeof value === 'object') {
                const compilerHash = BaseCache.hash(value as any);
                parts.compiler = `${(value as any).id} ${compilerHash}`;
                if (!this.loggedCompilerInfoHashes.has(compilerHash)) {
                    this.loggedCompilerInfoHashes.add(compilerHash);
                    logger.info(`Compilation cache key compiler ${compilerHash} ${JSON.stringify(value)}`);
                }
            } else if (name === 'source' || name === 'files') {
                parts[name] = BaseCache.hash(JSON.stringify(value ?? null));
            } else {
                parts[name] = value;
            }
        }
        return JSON.stringify(parts);
    }

    async cacheGet(object: CacheableValue) {
        const hash = BaseCache.hash(object);
        const result = await this.cache.get(hash);
        if (this.cache.gets % this.reportCacheEvery === 0) {
            this.cache.report();
        }
        if (this.logCompilationCacheAccesses) {
            logger.info(
                `Compilation cache get ${hash} ${result.hit ? 'hit' : 'miss'} ${this.describeCacheKey(object)}`,
            );
        }
        if (!result.hit) return null;
        return JSON.parse(unwrap(result.data).toString());
    }

    async cachePut(object: CacheableValue, result: object, creator: string | undefined) {
        const key = BaseCache.hash(object);
        if (this.logCompilationCacheAccesses) {
            logger.info(`Compilation cache put ${key} ${this.describeCacheKey(object)}`);
        }
        await this.cache.put(key, JSON.stringify(result), creator);
    }

    async compilerCacheGet(object: CacheableValue) {
        const key = BaseCache.hash(object);
        const result = await this.compilerCache.get(key);
        if (this.logCompilerCacheAccesses) {
            logger.info(`hash ${key} (${object?.['compiler'] || '???'}) ${result.hit ? 'hit' : 'miss'}`);
            logger.debug(`Cache get ${JSON.stringify(object)}`);
        }
        if (!result.hit) return null;
        return JSON.parse(unwrap(result.data).toString());
    }

    async compilerCachePut(object: CacheableValue, result: object, creator: string | undefined) {
        const key = BaseCache.hash(object);
        if (this.logCompilerCacheAccesses) {
            logger.info(`Cache put ${JSON.stringify(object)} hash ${key}`);
        }
        await this.compilerCache.put(key, JSON.stringify(result), creator);
    }

    async cachePutWithTTL(object: CacheableValue, result: object, ttlDays: number, creator: string | undefined) {
        const key = BaseCache.hash(object);
        const jsonData = JSON.stringify(result);

        // Check if cache is S3Cache to use TTL functionality
        if (this.cache instanceof S3Cache) {
            return this.cache.putWithTTL(key, Buffer.from(jsonData), ttlDays, creator);
        } else {
            // Fallback to regular put for non-S3 caches
            await this.cache.put(key, jsonData, creator);
        }
    }

    hasSharedCache(): boolean {
        return this.cache.isShared;
    }

    // Where in its bucket the shared cache keeps what tempCachePutWithTTL returns a key for, such as "cache/".
    sharedCachePrefix(): string | undefined {
        return this.cache.sharedPrefix;
    }

    // Stores a value for another process to fetch and returns the key it went under, relative to
    // the cache's own path, or undefined when there is nowhere a reader could fetch it from.
    async tempCachePutWithTTL(
        object: CacheableValue,
        jsonString: string,
        ttlDays: number,
        creator: string | undefined,
    ): Promise<string | undefined> {
        return this.cache.putShared(BaseCache.hash(object), Buffer.from(jsonString), ttlDays, creator);
    }

    // Fetches what another process stored with tempCachePutWithTTL, by the key that returned.
    async tempCacheGet(key: string): Promise<string | undefined> {
        const result = await this.cache.get(key);
        return result.hit && result.data ? result.data.toString() : undefined;
    }

    getExecutableHash(object: CacheableValue): string {
        return BaseCache.hash(object) + '_exec';
    }

    async executableGet(key: string, destinationFolder: string): Promise<string | null> {
        const result = await this.executableCache.get(key);
        if (!result.hit) return null;
        const filepath = destinationFolder + '/' + key;
        await fs.writeFile(filepath, unwrap(result.data));
        return filepath;
    }

    async executablePut(key: string, filepath: string): Promise<boolean> {
        return await this.executableCache.put(key, await fs.readFile(filepath));
    }

    execCompilerOnce(hash: string, run: () => Promise<UnprocessedExecResult>): Promise<UnprocessedExecResult> {
        let inFlight = this.compilerExecsInFlight.get(hash);
        if (!inFlight) {
            inFlight = run().finally(() => this.compilerExecsInFlight.delete(hash));
            this.compilerExecsInFlight.set(hash, inFlight);
        }
        return inFlight;
    }

    enqueue<T>(job: Job<T>, options?: EnqueueOptions) {
        if (this.compilationQueue) return this.compilationQueue.enqueue(job, options);
    }

    findBadOptions(options: string[]) {
        return options.filter(option => !this.okOptions.test(option) || this.badOptions.test(option));
    }

    getCompilerPropsForLanguage(languageId: string): PropFunc {
        return _.partial(this.compilerProps as any, languageId);
    }

    setCompilerFinder(compilerFinder: FindCompiler) {
        this.findCompilerFunc = compilerFinder;
    }

    findCompiler(langId: LanguageKey, compilerId: string): BaseCompiler | undefined {
        if (!this.findCompilerFunc) throw new Error('Compiler finder not set');
        return this.findCompilerFunc(langId, compilerId);
    }
}
