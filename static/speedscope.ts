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

// The file is part of the address, and browsers don't open one of more than a megabyte or two.
const MAX_URL_LENGTH = 1_000_000;

/** The address that opens a file in our copy of Speedscope. The file never leaves the browser. */
export function speedscopeUrl(name: string, base64: string): string {
    const live_url = 'https://static.ce-cdn.net/speedscope/index.html';
    return `${live_url}?${Date.now()}#customFilename=${encodeURIComponent(name)}&b64data=${encodeURIComponent(base64)}`;
}

/**
 * The same for call stacks to write as JSON, or undefined if the address would be too long. It opens on the biggest calls
 * first, as when the calls were made isn't known.
 */
export function speedscopeJsonUrl(name: string, content: object): string | undefined {
    // Base64 is of bytes, so any other character is written as its escape.
    const json = JSON.stringify(content).replace(
        /[\u0080-\uffff]/g,
        char => `\\u${char.charCodeAt(0).toString(16).padStart(4, '0')}`,
    );
    const url = `${speedscopeUrl(name, btoa(json))}&view=left-heavy`;
    return url.length <= MAX_URL_LENGTH ? url : undefined;
}
