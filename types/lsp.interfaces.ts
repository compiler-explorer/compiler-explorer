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

export type LspLibrary = {id: string; version: string};

/**
 * The first message on the socket. After `ready` the messages are LSP, one JSON-RPC message per frame, except for those
 * here that have a `type`.
 */
export type LspStartMessage = {
    type: 'start';
    lang: string;
    compiler: string;
    /** What the user typed, split as for a compilation. */
    options: string[];
    libraries: LspLibrary[];
};

/**
 * Allowed at any time after `start`, and answered with `pong` straight away, even while the language server is busy.
 * Browsers can't send or see WebSocket pings. Must be exactly `{"type":"ping"}`. It does not keep an idle session going.
 */
export type LspPingMessage = {type: 'ping'};

/** A file of a project, by its name in it, such as `src/shape.h`. Without a text it is removed. */
export type LspProjectFile = {path: string; text: string | null};

/**
 * Allowed after `ready`: files that the user doesn't work in, for others to include. A file that is open, by
 * `textDocument/didOpen`, can't be in here. After its `textDocument/didClose` it remains, with the text it had.
 */
export type LspFilesMessage = {type: 'files'; files: LspProjectFile[]};

export type LspServerMessage =
    | {type: 'ready'; unsupportedLibraries: string[]}
    /** Only sent if a `files` message was too much. These files are not there now, not even with an older text. */
    | {type: 'files-ignored'; paths: string[]}
    | {type: 'unavailable'; reason: LspUnavailableReason}
    | {type: 'pong'};

export type LspUnavailableReason = 'busy' | 'unsupported-compiler' | 'failed';

/** Followed by the name of a project's file, percent-encoded. These only exist as names: nothing is written there. */
export const lspRootUri = 'file:///app/';

/** The one document of an editor that isn't part of a project. */
export const lspDocumentUri = 'file:///app/example.cpp';

/** WebSocket close code for a session ended because nobody was using it, or because it got too old. */
export const lspSessionExpired = 4000;
