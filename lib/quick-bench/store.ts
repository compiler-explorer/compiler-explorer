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

import fs from 'node:fs/promises';
import path from 'node:path';

import {S3Bucket} from '../s3-handler.js';

// Where the Quick Bench import lives: per id, a gzipped core JSON object and, when Quick Bench kept one, a gzipped
// perf annotation (see docs/QuickBenchAdoption.md, section 4). Reads return the stored gzipped bytes untouched, so
// they can go to the browser as they are; undefined means the object doesn't exist, and anything else throws.

export interface QuickBenchStore {
    getCore(sha1: string): Promise<Buffer | undefined>;
    getPerf(sha1: string): Promise<Buffer | undefined>;
}

class S3QuickBenchStore implements QuickBenchStore {
    private readonly bucket: S3Bucket;

    constructor(
        bucket: string,
        private readonly prefix: string,
        region: string,
    ) {
        this.bucket = new S3Bucket(bucket, region);
    }

    private async get(key: string) {
        // S3Bucket.get counts only NoSuchKey as a miss, so an S3 outage throws rather than looking like a 404.
        const result = await this.bucket.get(key, this.prefix);
        return result.hit ? result.data : undefined;
    }

    getCore(sha1: string) {
        return this.get(`${sha1}.json.gz`);
    }

    getPerf(sha1: string) {
        return this.get(`${sha1}.perf.gz`);
    }
}

// The same layout in a local directory, for development and tests.
class LocalQuickBenchStore implements QuickBenchStore {
    constructor(private readonly root: string) {}

    private async get(name: string) {
        try {
            return await fs.readFile(path.join(this.root, name));
        } catch (e: any) {
            if (e?.code === 'ENOENT') return undefined;
            throw e;
        }
    }

    getCore(sha1: string) {
        return this.get(`${sha1}.json.gz`);
    }

    getPerf(sha1: string) {
        return this.get(`${sha1}.perf.gz`);
    }
}

/** Opens the store at `root`: an s3://bucket/prefix/ URL, or a local directory. */
export function openQuickBenchStore(root: string, region: string): QuickBenchStore {
    const s3 = /^s3:\/\/([^/]+)\/(.+?)\/?$/.exec(root);
    if (s3) return new S3QuickBenchStore(s3[1], s3[2], region);
    if (root.startsWith('s3:')) throw new Error(`Quick Bench root ${root} needs a bucket and a prefix`);
    return new LocalQuickBenchStore(root);
}
