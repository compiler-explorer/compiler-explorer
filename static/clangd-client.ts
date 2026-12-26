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

import * as monaco from 'monaco-editor';

import {
    ClangdLibrary,
    ClangdPingMessage,
    ClangdServerMessage,
    ClangdStartMessage,
    ClangdUnavailableReason,
    clangdDocumentUri,
    clangdSessionExpired,
} from '../types/clangd.interfaces.js';

export type ClangdContext = {compiler: string; options: string; libraries: ClangdLibrary[]};

type LspPosition = {line: number; character: number};
type LspRange = {start: LspPosition; end: LspPosition};
type LspMarkup = string | {value: string};
type LspTextEdit = {range: LspRange; newText: string};
export type LspCompletionItem = {
    label: string;
    kind?: number;
    detail?: string;
    documentation?: LspMarkup;
    sortText?: string;
    filterText?: string;
    insertText?: string;
    insertTextFormat?: number;
    textEdit?: LspTextEdit;
    additionalTextEdits?: LspTextEdit[];
    deprecated?: boolean;
};

type LspCompletionList = {isIncomplete: boolean; items: LspCompletionItem[]};

const kinds = monaco.languages.CompletionItemKind;
// Indexed by LSP's CompletionItemKind, which starts at 1.
const completionKinds = [
    kinds.Text,
    kinds.Text,
    kinds.Method,
    kinds.Function,
    kinds.Constructor,
    kinds.Field,
    kinds.Variable,
    kinds.Class,
    kinds.Interface,
    kinds.Module,
    kinds.Property,
    kinds.Unit,
    kinds.Value,
    kinds.Enum,
    kinds.Keyword,
    kinds.Snippet,
    kinds.Color,
    kinds.File,
    kinds.Reference,
    kinds.Folder,
    kinds.EnumMember,
    kinds.Constant,
    kinds.Struct,
    kinds.Event,
    kinds.Operator,
    kinds.TypeParameter,
];

const restartDelayMs = 500;
const maxRetries = 5;
const firstRetryDelayMs = 1000;
const pauseAfterRetriesMs = 60_000;
// A session that lasted this long was a good one, so what ended it isn't likely to end the next one too.
const goodSessionMs = 60_000;
// While clangd reads and indexes new headers, it answers with nothing, or with what it knew from the previous ones.
const emptyCompletionRetryMs = 250;
const maxHeaderReadMs = 15_000;

// A machine that disappears doesn't close its sockets, and clangd can be silent for long while it reads headers. So after
// some silence the service itself is asked for a sign of life.
const openTimeoutMs = 10_000;
const silenceBeforePingMs = 5000;
const pongTimeoutMs = 5000;

type ConnectionEnd = ClangdUnavailableReason | 'lost' | 'expired' | 'closed-by-us';

function toLspPosition(position: monaco.IPosition): LspPosition {
    return {line: position.lineNumber - 1, character: position.column - 1};
}

function toMonacoRange(range: LspRange): monaco.IRange {
    return {
        startLineNumber: range.start.line + 1,
        startColumn: range.start.character + 1,
        endLineNumber: range.end.line + 1,
        endColumn: range.end.character + 1,
    };
}

/** Whether a trigger character ends something that can have members: the first colon of `::` doesn't, nor `a > b`. */
export function isCompletionTrigger(textBeforeCursor: string, triggerCharacter: string | undefined): boolean {
    if (triggerCharacter === ':') return textBeforeCursor.endsWith('::');
    if (triggerCharacter === '>') return textBeforeCursor.endsWith('->');
    return true;
}

export function toMonacoCompletion(
    item: LspCompletionItem,
    defaultRange: monaco.IRange,
    lineText: string,
): monaco.languages.CompletionItem {
    const documentation = typeof item.documentation === 'object' ? item.documentation.value : item.documentation;
    const label = item.label.trim();
    const range = item.textEdit ? toMonacoRange(item.textEdit.range) : defaultRange;
    // Monaco matches this with all the text in the range, which has the dot too when `p.` is to become `p->`.
    const extraText = lineText.substring(range.startColumn - 1, defaultRange.startColumn - 1);
    return {
        label,
        kind: completionKinds[item.kind ?? 1] ?? kinds.Text,
        detail: item.detail,
        documentation: documentation ? {value: documentation} : undefined,
        sortText: item.sortText,
        filterText: extraText + (item.filterText ?? label),
        insertText: item.textEdit?.newText ?? item.insertText ?? label,
        insertTextRules:
            item.insertTextFormat === 2
                ? monaco.languages.CompletionItemInsertTextRule.InsertAsSnippet
                : monaco.languages.CompletionItemInsertTextRule.None,
        range,
        additionalTextEdits: item.additionalTextEdits?.map(edit => ({
            range: toMonacoRange(edit.range),
            text: edit.newText,
        })),
        tags: item.deprecated ? [monaco.languages.CompletionItemTag.Deprecated] : undefined,
    };
}

/** One socket, and so one clangd. Never reconnects: whoever owns it makes another. */
class ClangdConnection {
    private readonly socket: WebSocket;
    private readonly pending = new Map<number, (result: any) => void>();
    private readonly modelListener: monaco.IDisposable;
    private lastId = 0;
    private resolveReady: (ready: boolean) => void;
    readonly ready = new Promise<boolean>(resolve => {
        this.resolveReady = resolve;
    });
    private isReady = false;
    private lifeTimer: ReturnType<typeof setTimeout> | undefined;
    closed = false;

    constructor(
        url: string,
        private readonly model: monaco.editor.ITextModel,
        context: ClangdContext,
        private readonly onUnsupportedLibraries: (libraries: string[]) => void,
        private readonly onEnd: (reason: ConnectionEnd) => void,
    ) {
        this.socket = new WebSocket(url);
        const start: ClangdStartMessage = {type: 'start', lang: 'c++', ...context};
        this.lifeTimer = setTimeout(() => this.end('lost'), openTimeoutMs);
        this.socket.onopen = () => {
            this.socket.send(JSON.stringify(start));
            this.stopLifeTimer();
            this.expectSignOfLife();
        };
        this.socket.onmessage = event => {
            this.stopLifeTimer();
            this.handleMessage(JSON.parse(event.data));
            if (!this.isReady || this.pending.size > 0) this.expectSignOfLife();
        };
        this.socket.onclose = event => this.end(event.code === clangdSessionExpired ? 'expired' : 'lost');
        this.modelListener = model.onDidChangeContent(event => {
            if (!this.isReady) return;
            this.notify('textDocument/didChange', {
                textDocument: {uri: clangdDocumentUri, version: event.versionId},
                contentChanges: event.changes.map(change => ({
                    range: {
                        start: toLspPosition(monaco.Range.getStartPosition(change.range)),
                        end: toLspPosition(monaco.Range.getEndPosition(change.range)),
                    },
                    text: change.text,
                })),
            });
            this.expectSignOfLife();
        });
    }

    private expectSignOfLife() {
        if (this.closed || this.lifeTimer !== undefined) return;
        this.lifeTimer = setTimeout(() => {
            const ping: ClangdPingMessage = {type: 'ping'};
            this.socket.send(JSON.stringify(ping));
            this.lifeTimer = setTimeout(() => this.end('lost'), pongTimeoutMs);
        }, silenceBeforePingMs);
    }

    private stopLifeTimer() {
        clearTimeout(this.lifeTimer);
        this.lifeTimer = undefined;
    }

    private handleMessage(message: ClangdServerMessage | {id: number; result?: any}) {
        if ('id' in message) {
            const resolve = this.pending.get(message.id);
            if (typeof resolve === 'function') resolve(message.result ?? null);
            this.pending.delete(message.id);
        } else if (message.type === 'ready') {
            this.notify('textDocument/didOpen', {
                textDocument: {
                    uri: clangdDocumentUri,
                    languageId: 'cpp',
                    version: this.model.getVersionId(),
                    text: this.model.getValue(),
                },
            });
            this.isReady = true;
            this.resolveReady(true);
            if (message.unsupportedLibraries.length > 0) this.onUnsupportedLibraries(message.unsupportedLibraries);
        } else if (message.type === 'unavailable') {
            this.end(message.reason);
        }
    }

    private notify(method: string, params: object) {
        if (this.socket.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify({method, params}));
    }

    async request(method: string, params: object, token: monaco.CancellationToken): Promise<any> {
        if (!(await this.ready) || this.closed || token.isCancellationRequested) return null;
        const id = ++this.lastId;
        return new Promise(resolve => {
            const cancellation = token.onCancellationRequested(() => {
                this.notify('$/cancelRequest', {id});
                this.pending.delete(id);
                cancellation.dispose();
                resolve(null);
            });
            this.pending.set(id, result => {
                cancellation.dispose();
                resolve(result);
            });
            this.socket.send(JSON.stringify({id, method, params: {textDocument: {uri: clangdDocumentUri}, ...params}}));
            this.expectSignOfLife();
        });
    }

    close() {
        this.end('closed-by-us');
    }

    private end(reason: ConnectionEnd) {
        if (this.closed) return;
        this.closed = true;
        this.stopLifeTimer();
        this.modelListener.dispose();
        this.resolveReady(false);
        for (const resolve of this.pending.values()) resolve(null);
        this.pending.clear();
        this.socket.close();
        this.onEnd(reason);
    }
}

/** Code completion and hover for one editor, from a clangd that is started when the user first works in the editor. */
export class ClangdClient {
    private static readonly clients = new Map<monaco.editor.ITextModel, ClangdClient>();
    private static providersRegistered = false;

    private readonly model: monaco.editor.ITextModel;
    private readonly listeners: monaco.IDisposable[];
    private connection: ClangdConnection | null = null;
    private context: ClangdContext | null = null;
    private contextKey = '';
    private unavailableUntil = 0;
    private restartTimer: ReturnType<typeof setTimeout> | undefined;
    private waitingToRetry = false;
    private retries = 0;
    private directives: string | null = null;
    private directivesChanged = 0;

    constructor(
        private readonly url: string,
        private readonly editor: monaco.editor.IStandaloneCodeEditor,
        private readonly notify: (message: string) => void,
    ) {
        this.model = editor.getModel()!;
        ClangdClient.clients.set(this.model, this);
        ClangdClient.registerProviders();
        this.listeners = [
            editor.onDidFocusEditorText(() => this.connect()),
            this.model.onDidChangeContent(() => {
                if (editor.hasTextFocus()) this.connect();
            }),
        ];
    }

    /** Null while there is no compiler that clangd could stand in for. */
    setContext(context: ClangdContext | null) {
        const key = JSON.stringify(context);
        if (key === this.contextKey) return;
        this.contextKey = key;
        this.context = context;
        this.unavailableUntil = 0;
        this.retries = 0;
        this.waitingToRetry = false;
        this.disconnect();
        clearTimeout(this.restartTimer);
        this.restartTimer = setTimeout(() => {
            if (this.editor.hasTextFocus()) this.connect();
        }, restartDelayMs);
    }

    private connect(): ClangdConnection | null {
        if (this.connection && !this.connection.closed) return this.connection;
        if (!this.context || Date.now() < this.unavailableUntil || this.waitingToRetry) return null;
        const started = Date.now();
        this.directives = null;
        this.connection = new ClangdConnection(
            this.url,
            this.model,
            this.context,
            libraries => this.notify(`Code completion doesn't know about these libraries yet: ${libraries.join(', ')}`),
            reason => {
                if (Date.now() - started > goodSessionMs) this.retries = 0;
                this.handleEnd(reason);
            },
        );
        return this.connection;
    }

    private async complete(
        position: monaco.Position,
        context: monaco.languages.CompletionContext,
        token: monaco.CancellationToken,
    ): Promise<LspCompletionList | null> {
        const params = {
            position: toLspPosition(position),
            // LSP counts these from 1, and Monaco from 0.
            context: {triggerKind: context.triggerKind + 1, triggerCharacter: context.triggerCharacter},
        };
        for (;;) {
            const result: LspCompletionList | null | undefined = await this.connect()?.request(
                'textDocument/completion',
                params,
                token,
            );
            if (!result) return null;
            const isProvisional = this.mayBeReadingHeaders();
            if (result.items.length > 0 || !isProvisional) {
                return {items: result.items, isIncomplete: result.isIncomplete || isProvisional};
            }
            await new Promise(resolve => setTimeout(resolve, emptyCompletionRetryMs));
            if (token.isCancellationRequested) return null;
        }
    }

    private mayBeReadingHeaders(): boolean {
        const directives = this.model
            .getLinesContent()
            .filter(line => /^\s*#/.test(line))
            .join('\n');
        if (directives !== this.directives) {
            this.directives = directives;
            this.directivesChanged = Date.now();
        }
        return Date.now() - this.directivesChanged < maxHeaderReadMs;
    }

    private handleEnd(reason: ConnectionEnd) {
        // An expired session is started again when the user next works in the editor.
        if (reason === 'closed-by-us' || reason === 'expired') return;
        if (reason === 'unsupported-compiler') {
            this.unavailableUntil = Number.POSITIVE_INFINITY;
            this.notify("Code completion isn't available for this compiler");
            return;
        }
        if (this.retries >= maxRetries) {
            // From here on, one attempt each time this has passed and the user works in the editor. Only said once.
            const isFirstTime = this.unavailableUntil === 0;
            this.unavailableUntil = Date.now() + pauseAfterRetriesMs;
            if (isFirstTime) {
                this.notify(
                    reason === 'busy' ? 'Code completion is busy at the moment' : 'Code completion stopped working',
                );
            }
            return;
        }
        // Another instance may have room. The randomness keeps everyone on a stopped instance from coming at once.
        const delay = firstRetryDelayMs * 2 ** this.retries++ * (0.5 + Math.random());
        this.waitingToRetry = true;
        clearTimeout(this.restartTimer);
        this.restartTimer = setTimeout(() => {
            this.waitingToRetry = false;
            if (this.editor.hasTextFocus()) this.connect();
        }, delay);
    }

    private disconnect() {
        this.connection?.close();
        this.connection = null;
    }

    dispose() {
        clearTimeout(this.restartTimer);
        this.disconnect();
        for (const listener of this.listeners) listener.dispose();
        ClangdClient.clients.delete(this.model);
    }

    private static registerProviders() {
        if (ClangdClient.providersRegistered) return;
        ClangdClient.providersRegistered = true;
        monaco.languages.registerCompletionItemProvider('cppp', {
            triggerCharacters: ['.', '>', ':'],
            provideCompletionItems: async (model, position, context, token) => {
                const lineText = model.getLineContent(position.lineNumber);
                const textBefore = lineText.substring(0, position.column - 1);
                if (!isCompletionTrigger(textBefore, context.triggerCharacter)) return undefined;
                const result = await ClangdClient.clients.get(model)?.complete(position, context, token);
                if (!result) return undefined;
                const word = model.getWordUntilPosition(position);
                const range = monaco.Range.fromPositions(position.with(undefined, word.startColumn), position);
                return {
                    suggestions: result.items.map(item => toMonacoCompletion(item, range, lineText)),
                    incomplete: result.isIncomplete,
                };
            },
        });
        monaco.languages.registerHoverProvider('cppp', {
            provideHover: async (model, position, token) => {
                // Moving the mouse over an editor isn't working in it, so this doesn't start a clangd.
                const result = await ClangdClient.clients
                    .get(model)
                    ?.connection?.request('textDocument/hover', {position: toLspPosition(position)}, token);
                if (!result) return undefined;
                return {
                    contents: [{value: result.contents.value}],
                    range: result.range && toMonacoRange(result.range),
                };
            },
        });
    }
}

export function getClangdUrl(configured: string): string {
    const url = new URL(configured, window.location.href);
    if (url.protocol === 'https:') url.protocol = 'wss:';
    else if (url.protocol === 'http:') url.protocol = 'ws:';
    return url.href;
}
