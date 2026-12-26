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
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

const PERFETTO = 'https://ui.perfetto.dev';
const PING_EVERY_MS = 200;
const GIVE_UP_AFTER_MS = 60_000;

/**
 * Opens a file in Perfetto, in a new tab. It is handed over within the browser, and is not uploaded. Returns whether the
 * tab could be opened.
 */
export function openInPerfetto(name: string, content: Uint8Array<ArrayBuffer>): boolean {
    const tab = window.open(PERFETTO);
    if (!tab) return false;
    // Messages to a page that is still loading are lost, so it is asked until it answers.
    const started = Date.now();
    const timer = setInterval(() => {
        if (tab.closed || Date.now() - started > GIVE_UP_AFTER_MS) stop();
        else tab.postMessage('PING', PERFETTO);
    }, PING_EVERY_MS);
    const onMessage = (event: MessageEvent) => {
        if (event.source !== tab || event.origin !== PERFETTO || event.data !== 'PONG') return;
        stop();
        tab.postMessage({perfetto: {buffer: content.slice().buffer, title: name, fileName: name}}, PERFETTO);
    };
    const stop = () => {
        clearInterval(timer);
        window.removeEventListener('message', onMessage);
    };
    window.addEventListener('message', onMessage);
    return true;
}
