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

export type ClangdLibrary = {id: string; version: string};

/** The first message on the socket. Everything after `ready` is LSP, one JSON-RPC message per frame. */
export type ClangdStartMessage = {
    type: 'start';
    lang: string;
    compiler: string;
    options: string;
    libraries: ClangdLibrary[];
};

/**
 * Allowed at any time after `start`, and answered with `pong` straight away, even while clangd is busy. Browsers can't
 * send or see WebSocket pings. Must be exactly `{"type":"ping"}`. It does not keep an idle session going.
 */
export type ClangdPingMessage = {type: 'ping'};

export type ClangdServerMessage =
    | {type: 'ready'; unsupportedLibraries: string[]}
    | {type: 'unavailable'; reason: ClangdUnavailableReason}
    | {type: 'pong'};

export type ClangdUnavailableReason = 'busy' | 'unsupported-compiler' | 'failed';

/** The one document a session has. The path only exists as a name: nothing is written there. */
export const clangdDocumentUri = 'file:///app/example.cpp';

/** WebSocket close code for a session ended because nobody was using it, or because it got too old. */
export const clangdSessionExpired = 4000;
