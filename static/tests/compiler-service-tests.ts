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

import {describe, expect, it} from 'vitest';

import {describeRequestStatus, executionStatusWording} from '../compiler-service.js';

describe('Describing how a request is getting on', () => {
    const benchmark = {host: 'a benchmark host', run: 'benchmark'};

    it('says how many runs were queued ahead of it', () => {
        expect(describeRequestStatus({state: 'waiting-for-host', queueDepth: 3}, benchmark)).toEqual(
            'Waiting for a benchmark host, 3 queued...',
        );
    });

    it('leaves out an empty or unknown queue', () => {
        expect(describeRequestStatus({state: 'waiting-for-host', queueDepth: 0}, benchmark)).toEqual(
            'Waiting for a benchmark host...',
        );
        expect(describeRequestStatus({state: 'waiting-for-host'}, executionStatusWording)).toEqual(
            'Waiting for an execution host...',
        );
    });

    it('says when the run has started', () => {
        expect(describeRequestStatus({state: 'running'}, benchmark)).toEqual('Running the benchmark...');
        expect(describeRequestStatus({state: 'running'}, executionStatusWording)).toEqual('Running the program...');
    });

    it('says nothing of a state it does not know', () => {
        expect(describeRequestStatus({state: 'something-new'} as any, benchmark)).toBeUndefined();
    });
});
