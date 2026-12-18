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

import {SentryCapture} from './sentry.js';

/**
 * A pane's setup steps (its first load, a change of language or of compiler) await their compilers and libraries, and
 * events arrive meanwhile. This runs them one at a time, in the order they were asked for, so each starts from where
 * the last left the pane, and says when none is left.
 */
export class SetupQueue {
    private last: Promise<void> = Promise.resolve();
    private pending = 0;

    constructor(private readonly onIdle: () => void) {}

    get busy(): boolean {
        return this.pending > 0;
    }

    /** Settles once the step has run (it never rejects: a failed step is reported, and the steps after it still run). */
    run(step: () => Promise<void>): Promise<void> {
        this.pending++;
        this.last = this.last
            .then(step)
            .catch(e => SentryCapture(e, 'SetupQueue step'))
            .finally(() => {
                try {
                    if (--this.pending === 0) this.onIdle();
                } catch (e) {
                    SentryCapture(e, 'SetupQueue onIdle');
                }
            });
        return this.last;
    }
}
