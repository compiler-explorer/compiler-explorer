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
import _ from 'underscore';

import {splitArguments} from '../shared/common-utils.js';
import {
    LspFilesMessage,
    LspLibrary,
    LspPingMessage,
    LspProjectFile,
    LspServerMessage,
    LspStartMessage,
    LspUnavailableReason,
    lspRootUri,
    lspSessionExpired,
} from '../types/lsp.interfaces.js';

type LspLanguage = {
    /** Monaco's names for the languages that this server answers for. */
    modes: string[];
    /** The languages, by our ids, of the files that are opened in the server when the user works in them. */
    fileLanguages: string[];
    /** LSP's name for the language. */
    lspLanguageId: string;
    /** What the file of an editor that isn't part of a project is called. */
    singleFile: string;
    triggerCharacters: string[];
    isCompletionTrigger: (textBeforeCursor: string, triggerCharacter: string | undefined) => boolean;
    /** Lines that make the server read other files, which can take it long. */
    includeLine: RegExp;
    /** Files that other files don't include, so the first to be left out of a project that is too large. */
    notIncluded: RegExp;
};

/** What differs by language, by our language id. The service has to know the language as well. */
const languages: Partial<Record<string, LspLanguage>> = {
    'c++': {
        // The headers of a C++ project can be open as C, because of their extension.
        modes: ['cppp', 'nc'],
        fileLanguages: ['c++', 'c'],
        lspLanguageId: 'cpp',
        singleFile: 'example.cpp',
        triggerCharacters: ['.', '>', ':'],
        isCompletionTrigger: isCppCompletionTrigger,
        includeLine: /^\s*#/,
        notIncluded: /\.(c|cc|cpp|cxx)$/i,
    },
};

/** Where to find the language server of a language, if it has one here. */
export function getLspUrl(languageId: string | undefined): string | undefined {
    if (languageId === undefined || !Object.hasOwn(languages, languageId)) return undefined;
    const configured = window.compilerExplorerOptions.lspUrls?.[languageId];
    if (!configured) return undefined;
    const url = new URL(configured, window.location.href);
    if (url.protocol === 'https:') url.protocol = 'wss:';
    else if (url.protocol === 'http:') url.protocol = 'ws:';
    return url.href;
}

/** Whether a file of a project in the one language can be opened in the server when it is in the other. */
export function isLspFileLanguage(projectLanguageId: string, languageId: string): boolean {
    return languages[projectLanguageId]?.fileLanguages.includes(languageId) ?? false;
}

export type LspContext = {compiler: string; options: string; libraries: LspLibrary[]};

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
// While clangd reads and indexes new headers, it answers with nothing, or with what it knew from the previous ones. Other
// servers do the same while they start.
const emptyCompletionRetryMs = 250;
const maxIncludeReadMs = 15_000;
// Each takes the server as long, and as much of its memory, as compiling it. Two make going back and forth quick.
const maxOpenDocuments = 2;
const syncDelayMs = 300;
// The service doesn't accept messages of more than 1 MiB, and a character can take three bytes.
const maxFileLength = 300_000;
// It also has limits for a project, open files included. Going over them can end the connection, and so would every
// attempt to get it back.
const maxProjectFiles = 100;
const maxProjectLength = 2_500_000;
const tooLargeMessage = 'This project is too large for code completion to know all its files';

// A machine that disappears doesn't close its sockets, and the server can be silent for long while it is busy. So after
// some silence the service itself is asked for a sign of life.
const openTimeoutMs = 10_000;
const silenceBeforePingMs = 5000;
const pongTimeoutMs = 5000;

type ConnectionEnd = LspUnavailableReason | 'lost' | 'expired' | 'closed-by-us';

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

function lspUri(path: string): string {
    return lspRootUri + path.split('/').map(encodeURIComponent).join('/');
}

/** Whether the service accepts it: it ends the connection over a name that it doesn't. */
export function isLspPath(path: string): boolean {
    if (path.length > 255 || /[\\\p{Cc}]/u.test(path)) return false;
    return path.split('/').every(part => part !== '' && part !== '.' && part !== '..');
}

function splitFiles(files: LspProjectFile[]): LspProjectFile[][] {
    const messages: LspProjectFile[][] = [];
    let length = Number.POSITIVE_INFINITY;
    for (const file of files) {
        const fileLength = file.path.length + (file.text?.length ?? 0);
        if (length + fileLength > maxFileLength) {
            messages.push([]);
            length = 0;
        }
        messages.at(-1)!.push(file);
        length += fileLength;
    }
    return messages;
}

/** The C++ standard a CMake project asks for, as an option. We can't run CMake to find out. */
export function getCMakeStandardOption(cmakeText: string): string | undefined {
    const uncommented = cmakeText.replace(/#.*/g, '');
    const year = /(?:CXX_STANDARD(?::\w+)?[\s=]+|cxx_std_)(\d\d)\b/.exec(uncommented)?.[1];
    return year && `-std=gnu++${year}`;
}

/** Whether a trigger character ends something that can have members: the first colon of `::` doesn't, nor `a > b`. */
export function isCppCompletionTrigger(textBeforeCursor: string, triggerCharacter: string | undefined): boolean {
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

/** One socket, and so one language server. Never reconnects: whoever owns it makes another. */
class LspConnection {
    private readonly socket: WebSocket;
    private readonly pending = new Map<number, (result: any) => void>();
    private lastId = 0;
    private resolveReady: (ready: boolean) => void;
    readonly ready = new Promise<boolean>(resolve => {
        this.resolveReady = resolve;
    });
    private lifeTimer: ReturnType<typeof setTimeout> | undefined;
    isReady = false;
    closed = false;

    constructor(
        url: string,
        lang: string,
        context: LspContext,
        private readonly onReady: (unsupportedLibraries: string[]) => void,
        private readonly onFilesIgnored: (paths: string[]) => void,
        private readonly onEnd: (reason: ConnectionEnd) => void,
    ) {
        this.socket = new WebSocket(url);
        const start: LspStartMessage = {type: 'start', lang, ...context, options: splitArguments(context.options)};
        this.lifeTimer = setTimeout(() => this.end('lost'), openTimeoutMs);
        this.socket.onopen = () => {
            this.send(start);
            this.stopLifeTimer();
            this.expectSignOfLife();
        };
        this.socket.onmessage = event => {
            this.stopLifeTimer();
            this.handleMessage(JSON.parse(event.data));
            if (!this.isReady || this.pending.size > 0) this.expectSignOfLife();
        };
        this.socket.onclose = event => this.end(event.code === lspSessionExpired ? 'expired' : 'lost');
    }

    /** To be called after sending something, as a service that is gone doesn't say so. */
    expectSignOfLife() {
        if (this.closed || this.lifeTimer !== undefined) return;
        this.lifeTimer = setTimeout(() => {
            const ping: LspPingMessage = {type: 'ping'};
            this.send(ping);
            this.lifeTimer = setTimeout(() => this.end('lost'), pongTimeoutMs);
        }, silenceBeforePingMs);
    }

    private stopLifeTimer() {
        clearTimeout(this.lifeTimer);
        this.lifeTimer = undefined;
    }

    private handleMessage(message: LspServerMessage | {id: number; result?: any}) {
        if ('id' in message) {
            const resolve = this.pending.get(message.id);
            if (typeof resolve === 'function') resolve(message.result ?? null);
            this.pending.delete(message.id);
        } else if (message.type === 'ready') {
            this.isReady = true;
            // Before anything that waits for it, as the server needs the documents before it is asked about them.
            this.onReady(message.unsupportedLibraries);
            this.resolveReady(true);
        } else if (message.type === 'files-ignored') {
            this.onFilesIgnored(message.paths);
        } else if (message.type === 'unavailable') {
            this.end(message.reason);
        }
    }

    send(message: object) {
        if (this.socket.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify(message));
    }

    notify(method: string, params: object) {
        this.send({method, params});
    }

    async request(method: string, params: object, token: monaco.CancellationToken): Promise<any> {
        if (this.closed || token.isCancellationRequested) return null;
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
            this.send({id, method, params});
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
        this.resolveReady(false);
        for (const resolve of this.pending.values()) resolve(null);
        this.pending.clear();
        this.socket.close();
        this.onEnd(reason);
    }
}

/** A file of a project that is not open in an editor. */
export type LspFile = {path: string; text: string};

type Document = {
    path: string;
    editor: monaco.editor.IStandaloneCodeEditor;
    model: monaco.editor.ITextModel;
    listeners: monaco.IDisposable[];
    /** Whether this is one of the documents that the server parses with all they include. */
    opened: boolean;
    lastUsed: number;
    includeLines: string | null;
    includesChanged: number;
};

/**
 * Code completion and hover for an editor, or for all the editors of a project, from one language server that is
 * started when the user first works in any of them. Of a project it opens only what the user works in, since every open document costs
 * it the time and memory of parsing all that it includes. The other files it only knows the text of, for the open ones to include.
 */
export class LspClient {
    private static readonly clients = new Map<monaco.editor.ITextModel, LspClient>();
    private static providersRegistered = false;

    private readonly language: LspLanguage;
    private readonly documents = new Map<monaco.editor.ITextModel, Document>();
    /** The files that aren't in an editor. */
    private files: LspFile[] = [];
    /** What the service has as text only, by path. */
    private readonly sentFiles = new Map<string, string>();
    private syncTimer: ReturnType<typeof setTimeout> | undefined;
    private useCount = 0;
    private connection: LspConnection | null = null;
    private context: LspContext | null = null;
    private contextKey = '';
    private unavailableUntil = 0;
    private restartTimer: ReturnType<typeof setTimeout> | undefined;
    private waitingToRetry = false;
    private retries = 0;
    private readonly notified = new Set<string>();

    constructor(
        private readonly url: string,
        readonly languageId: string,
        private readonly notify: (message: string) => void,
    ) {
        this.language = languages[languageId]!;
        LspClient.registerProviders();
        window.addEventListener('pagehide', this.handlePageHide);
        window.addEventListener('pageshow', this.handlePageShow);
    }

    // Browsers can keep a page that the user has left for the back button, and its connection with it.
    private readonly handlePageHide = () => this.disconnect();
    private readonly handlePageShow = () => this.connectIfFocused();

    addEditor(editor: monaco.editor.IStandaloneCodeEditor, path = this.language.singleFile) {
        const model = editor.getModel()!;
        LspClient.clients.set(model, this);
        const known = this.documents.get(model);
        if (known?.path === path) return;
        if (known) this.removeEditor(editor);
        LspClient.clients.set(model, this);
        const document: Document = {
            path,
            editor,
            model,
            listeners: [],
            opened: false,
            lastUsed: 0,
            includeLines: null,
            includesChanged: 0,
        };
        document.listeners.push(
            editor.onDidFocusEditorText(() => this.use(document)),
            model.onDidChangeContent(event => this.handleChange(document, event)),
        );
        this.documents.set(model, document);
        this.scheduleSync();
        if (editor.hasTextFocus()) this.use(document);
    }

    removeEditor(editor: monaco.editor.IStandaloneCodeEditor) {
        for (const document of this.documents.values()) {
            if (document.editor !== editor) continue;
            for (const listener of document.listeners) listener.dispose();
            this.closeDocument(document);
            this.documents.delete(document.model);
            if (LspClient.clients.get(document.model) === this) LspClient.clients.delete(document.model);
            this.scheduleSync();
        }
    }

    /** All the editors and other files of a project. Can be called whenever something may have changed. */
    setProject(editors: Map<monaco.editor.IStandaloneCodeEditor, string>, files: LspFile[]) {
        for (const {editor} of [...this.documents.values()]) {
            if (!editors.has(editor)) this.removeEditor(editor);
        }
        for (const [editor, path] of editors) this.addEditor(editor, path);
        this.files = files;
        this.scheduleSync();
    }

    private handleChange(document: Document, event: monaco.editor.IModelContentChangedEvent) {
        const wasOpened = document.opened;
        if (document.editor.hasTextFocus()) this.use(document);
        if (!document.opened) {
            this.scheduleSync();
            return;
        }
        // Opening it has sent the new text.
        if (!wasOpened) return;
        this.connection!.notify('textDocument/didChange', {
            textDocument: {uri: lspUri(document.path), version: event.versionId},
            contentChanges: event.changes.map(change => ({
                range: {
                    start: toLspPosition(monaco.Range.getStartPosition(change.range)),
                    end: toLspPosition(monaco.Range.getEndPosition(change.range)),
                },
                text: change.text,
            })),
        });
        this.connection!.expectSignOfLife();
        this.noteIncludeChange(document);
    }

    /** The other documents may include the one that changed. */
    private noteIncludeChange(changed?: Document) {
        for (const document of this.documents.values()) {
            if (document !== changed) document.includesChanged = Date.now();
        }
    }

    /** Connects if there is no connection yet, and has the server open the document if there is one. */
    private use(document: Document): LspConnection | null {
        document.lastUsed = ++this.useCount;
        const connection = this.connect();
        if (connection?.isReady) this.openDocument(document);
        return connection;
    }

    private openDocument(document: Document) {
        if (document.opened) return;
        const text = document.model.getValue();
        if (text.length > maxFileLength) {
            this.notifyOnce('This file is too large for code completion');
            return;
        }
        // What it includes has to be there first.
        this.sendFiles(document);
        for (const other of this.documents.values()) {
            if (other.path === document.path) this.closeDocument(other);
        }
        const opened = [...this.documents.values()].filter(other => other.opened);
        if (opened.length >= maxOpenDocuments) {
            this.closeDocument(opened.reduce((oldest, other) => (other.lastUsed < oldest.lastUsed ? other : oldest)));
        }
        this.connection!.notify('textDocument/didOpen', {
            textDocument: {
                uri: lspUri(document.path),
                languageId: this.language.lspLanguageId,
                version: document.model.getVersionId(),
                text,
            },
        });
        this.connection!.expectSignOfLife();
        document.opened = true;
        document.includeLines = null;
        this.sentFiles.delete(document.path);
    }

    /** The service keeps the text, for other files to include. */
    private closeDocument(document: Document) {
        if (!document.opened) return;
        document.opened = false;
        if (!this.connection || this.connection.closed) return;
        this.connection.notify('textDocument/didClose', {textDocument: {uri: lspUri(document.path)}});
        this.sentFiles.set(document.path, document.model.getValue());
    }

    private scheduleSync() {
        clearTimeout(this.syncTimer);
        this.syncTimer = setTimeout(() => this.sendFiles(), syncDelayMs);
    }

    /** The files that the server should have as text only, as far as there is room, with those that others need most first. */
    private getWantedFiles(aboutToOpen?: Document): Map<string, string> {
        const files = new Map(this.files.map(({path, text}) => [path, text]));
        for (const document of this.documents.values()) files.set(document.path, document.model.getValue());
        let count = 0;
        let length = 0;
        // The service doesn't accept these here. By path, as nothing keeps two files from having the same one.
        for (const document of this.documents.values()) {
            if (!document.opened && document !== aboutToOpen) continue;
            if (files.delete(document.path)) count++;
            length += document.model.getValueLength();
        }
        const wanted = new Map<string, string>();
        for (const [path, text] of _.sortBy([...files], ([path]) => (this.language.notIncluded.test(path) ? 1 : 0))) {
            if (text.length > maxFileLength || count >= maxProjectFiles || length + text.length > maxProjectLength) {
                this.notifyOnce(tooLargeMessage);
                continue;
            }
            wanted.set(path, text);
            count++;
            length += text.length;
        }
        return wanted;
    }

    /** Sends the text of the files that aren't open in the server, as far as it has changed. */
    private sendFiles(aboutToOpen?: Document) {
        if (!this.connection?.isReady || this.connection.closed) return;
        const wanted = this.getWantedFiles(aboutToOpen);
        // Removals first, to make room.
        const changes: LspProjectFile[] = [];
        for (const path of this.sentFiles.keys()) {
            if (!wanted.has(path) && path !== aboutToOpen?.path) changes.push({path, text: null});
        }
        for (const [path, text] of wanted) {
            if (this.sentFiles.get(path) !== text) changes.push({path, text});
        }
        if (changes.length === 0) return;
        for (const {path, text} of changes) {
            if (text === null) this.sentFiles.delete(path);
            else this.sentFiles.set(path, text);
        }
        for (const files of splitFiles(changes)) {
            const message: LspFilesMessage = {type: 'files', files};
            this.connection.send(message);
        }
        this.connection.expectSignOfLife();
        this.noteIncludeChange();
    }

    /** Null while there is no compiler that the server could stand in for. */
    setContext(context: LspContext | null) {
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
            this.connectIfFocused();
        }, restartDelayMs);
    }

    private connectIfFocused() {
        for (const document of this.documents.values()) {
            if (document.editor.hasTextFocus()) this.use(document);
        }
    }

    private connect(): LspConnection | null {
        if (this.connection && !this.connection.closed) return this.connection;
        if (!this.context || Date.now() < this.unavailableUntil || this.waitingToRetry) return null;
        const started = Date.now();
        this.connection = new LspConnection(
            this.url,
            this.languageId,
            this.context,
            unsupportedLibraries => this.handleReady(unsupportedLibraries),
            () => this.notifyOnce(tooLargeMessage),
            reason => {
                if (Date.now() - started > goodSessionMs) this.retries = 0;
                this.forgetWhatWasSent();
                this.handleEnd(reason);
            },
        );
        return this.connection;
    }

    private notifyOnce(message: string) {
        if (this.notified.has(message)) return;
        this.notified.add(message);
        this.notify(message);
    }

    private handleReady(unsupportedLibraries: string[]) {
        const latest = [...this.documents.values()].reduce<Document | undefined>(
            (best, document) => (document.lastUsed > (best?.lastUsed ?? 0) ? document : best),
            undefined,
        );
        if (latest) this.openDocument(latest);
        if (unsupportedLibraries.length > 0) {
            this.notify(`Code completion doesn't know about these libraries yet: ${unsupportedLibraries.join(', ')}`);
        }
    }

    private forgetWhatWasSent() {
        this.sentFiles.clear();
        for (const document of this.documents.values()) document.opened = false;
    }

    private async request(document: Document, method: string, params: object, token: monaco.CancellationToken) {
        const connection = this.connection;
        if (!(await connection?.ready) || token.isCancellationRequested || connection !== this.connection) return null;
        if (connection!.closed || !this.documents.has(document.model)) return null;
        this.openDocument(document);
        if (!document.opened) return null;
        return connection!.request(method, {textDocument: {uri: lspUri(document.path)}, ...params}, token);
    }

    private async hover(model: monaco.editor.ITextModel, position: monaco.Position, token: monaco.CancellationToken) {
        const document = this.documents.get(model);
        // Moving the mouse over an editor isn't working in it, so this doesn't start a server.
        if (!document || !this.connection) return null;
        return this.request(document, 'textDocument/hover', {position: toLspPosition(position)}, token);
    }

    private async complete(
        model: monaco.editor.ITextModel,
        position: monaco.Position,
        context: monaco.languages.CompletionContext,
        token: monaco.CancellationToken,
    ): Promise<LspCompletionList | null> {
        const document = this.documents.get(model);
        if (!document) return null;
        const params = {
            position: toLspPosition(position),
            // LSP counts these from 1, and Monaco from 0.
            context: {triggerKind: context.triggerKind + 1, triggerCharacter: context.triggerCharacter},
        };
        for (;;) {
            if (!this.use(document)) return null;
            const result: LspCompletionList | null = await this.request(
                document,
                'textDocument/completion',
                params,
                token,
            );
            if (!result) return null;
            const isProvisional = this.mayBeReadingIncludes(document);
            if (result.items.length > 0 || !isProvisional) {
                return {items: result.items, isIncomplete: result.isIncomplete || isProvisional};
            }
            await new Promise(resolve => setTimeout(resolve, emptyCompletionRetryMs));
            if (token.isCancellationRequested) return null;
        }
    }

    private mayBeReadingIncludes(document: Document): boolean {
        const includeLines = document.model
            .getLinesContent()
            .filter(line => this.language.includeLine.test(line))
            .join('\n');
        if (includeLines !== document.includeLines) {
            document.includeLines = includeLines;
            document.includesChanged = Date.now();
        }
        return Date.now() - document.includesChanged < maxIncludeReadMs;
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
            this.connectIfFocused();
        }, delay);
    }

    private disconnect() {
        this.connection?.close();
        this.connection = null;
    }

    dispose() {
        clearTimeout(this.restartTimer);
        this.disconnect();
        for (const {editor} of [...this.documents.values()]) this.removeEditor(editor);
        clearTimeout(this.syncTimer);
        window.removeEventListener('pagehide', this.handlePageHide);
        window.removeEventListener('pageshow', this.handlePageShow);
    }

    private static registerProviders() {
        if (LspClient.providersRegistered) return;
        LspClient.providersRegistered = true;
        for (const language of Object.values(languages)) LspClient.registerProvidersFor(language!);
    }

    private static registerProvidersFor(language: LspLanguage) {
        monaco.languages.registerCompletionItemProvider(language.modes, {
            triggerCharacters: language.triggerCharacters,
            provideCompletionItems: async (model, position, context, token) => {
                const lineText = model.getLineContent(position.lineNumber);
                const textBefore = lineText.substring(0, position.column - 1);
                if (!language.isCompletionTrigger(textBefore, context.triggerCharacter)) return undefined;
                const result = await LspClient.clients.get(model)?.complete(model, position, context, token);
                if (!result) return undefined;
                const word = model.getWordUntilPosition(position);
                const range = monaco.Range.fromPositions(position.with(undefined, word.startColumn), position);
                return {
                    suggestions: result.items.map(item => toMonacoCompletion(item, range, lineText)),
                    incomplete: result.isIncomplete,
                };
            },
        });
        monaco.languages.registerHoverProvider(language.modes, {
            provideHover: async (model, position, token) => {
                const result = await LspClient.clients.get(model)?.hover(model, position, token);
                if (!result) return undefined;
                return {
                    contents: [{value: result.contents.value}],
                    range: result.range && toMonacoRange(result.range),
                };
            },
        });
    }
}
