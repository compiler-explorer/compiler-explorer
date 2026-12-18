// Copyright (c) 2018, Compiler Explorer Authors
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

import {Buffer} from 'buffer';

import type {GetResult} from '../../types/cache.interfaces.js';
import {logger} from '../logger.js';
import type {S3HandlerOptions} from '../s3-handler.interfaces.js';
import {S3Bucket} from '../s3-handler.js';
import {SentryCapture} from '../sentry.js';
import {BaseCache} from './base.js';

function messageFor(e: any) {
    return e.message || e.toString();
}

export class S3Cache extends BaseCache {
    private readonly s3: S3Bucket;
    readonly path: string;
    readonly region: string;
    private readonly onError: (error: any, msg: string) => void;

    constructor(
        cacheName: string,
        bucket: string,
        path: string,
        region: string,
        onError?: (error: any, msg: string) => void,
    ) {
        super(cacheName, `S3Cache(s3://${bucket}/${path} in ${region})`, 's3');
        this.path = path;
        this.region = region;
        this.s3 = new S3Bucket(bucket, region);
        this.onError =
            onError ||
            ((e, op) => {
                SentryCapture(e, 'S3Cache onError');
                logger.error(`Error while trying to ${op} S3 cache: ${messageFor(e)}`);
            });
    }

    override async getInternal(key: string): Promise<GetResult> {
        try {
            return await this.s3.get(key, this.path);
        } catch (e) {
            this.onError(e, 'read');
            return {hit: false};
        }
    }

    override async putInternal(key: string, value: Buffer, creator?: string): Promise<boolean> {
        const options: S3HandlerOptions = {
            metadata: creator ? {CreatedBy: creator} : {},
        };
        try {
            await this.s3.put(key, value, this.path, options);
            return true;
        } catch (e) {
            this.onError(e, 'write');
            return false;
        }
    }

    async putWithTTL(key: string, value: Buffer, ttlDays: number, creator?: string): Promise<void> {
        const expiresDate = new Date(Date.now() + ttlDays * 24 * 60 * 60 * 1000);
        const options: S3HandlerOptions = {
            metadata: creator ? {CreatedBy: creator} : {},
            expires: expiresDate,
        };
        try {
            await this.s3.put(key, value, this.path, options);
        } catch (e) {
            this.onError(e, 'write');
        }
    }

    override get isShared(): boolean {
        return true;
    }

    override get sharedPrefix(): string {
        return `${this.path}/`;
    }

    override async putShared(
        key: string,
        value: Buffer,
        ttlDays: number,
        creator?: string,
    ): Promise<string | undefined> {
        // A key for an object that was never written would send its reader looking for nothing.
        return (await this.putWithTTLAndPath(key, value, ttlDays, 'temp', creator)) ? `temp/${key}` : undefined;
    }

    async putWithTTLAndPath(
        key: string,
        value: Buffer,
        ttlDays: number,
        pathPrefix: string,
        creator?: string,
    ): Promise<boolean> {
        const expiresDate = new Date(Date.now() + ttlDays * 24 * 60 * 60 * 1000);
        const options: S3HandlerOptions = {
            metadata: creator ? {CreatedBy: creator} : {},
            expires: expiresDate,
        };
        try {
            const customPath = `${this.path}/${pathPrefix}`;
            await this.s3.put(key, value, customPath, options);
            return true;
        } catch (e) {
            this.onError(e, 'write');
            return false;
        }
    }
}
