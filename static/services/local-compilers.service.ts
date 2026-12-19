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

import {CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import {CompilerInfo} from '../../types/compiler.interfaces.js';
import {localStorage} from '../local.js';

export const LOCAL_COMPILER_GROUP = '__local__';
export const LOCAL_COMPILER_ID_PREFIX = 'local:';
export const DEFAULT_LOCAL_PORT = 10240;

const STORAGE_KEY = 'localCompilerEndpoint';
const ALLOWED_LOOPBACK_HOSTS = new Set(['127.0.0.1', 'localhost', '[::1]', '::1']);

export type LoopbackPermissionState = 'granted' | 'prompt' | 'denied' | 'unsupported';

export type LocalEndpointConfig = {
    origin: string;
    nameOverride?: string;
    token?: string;
};

export type LocalBridgeInfo = {
    name: string;
    version: string;
    tokenRequired: boolean;
    compilers: {id: string; name: string; lang: string; version: string}[];
};

export type LocalConnectionSnapshot = {
    connected: boolean;
    origin: string;
    serverName: string | null;
    nameOverride: string;
    hasToken: boolean;
    compilers: CompilerInfo[];
    lastError: string | null;
};

type LocalCompilerRoute = {
    origin: string;
    remoteCompilerId: string;
    token?: string;
};

// Chrome Local Network Access (LNA) RequestInit extension.
// Standard Fetch ignores unknown dictionary members in browsers without LNA.
interface LoopbackRequestInit extends RequestInit {
    targetAddressSpace?: 'loopback' | 'local' | 'public';
}

/**
 * Validate and normalise a user-supplied loopback endpoint or bare port.
 * Only 127.0.0.1, localhost, and [::1] over http/https are accepted so the
 * browser can never be directed to probe LAN or public hosts.
 */
export function parseLoopbackOrigin(rawInput: string): string {
    const trimmed = rawInput.trim();
    if (!trimmed) {
        return `http://127.0.0.1:${DEFAULT_LOCAL_PORT}`;
    }

    if (/^\d{1,5}$/.test(trimmed)) {
        const port = Number.parseInt(trimmed, 10);
        if (port < 1 || port > 65535) {
            throw new Error(`Invalid port number: ${trimmed}`);
        }
        return `http://127.0.0.1:${port}`;
    }

    const withScheme = /^https?:\/\//i.test(trimmed) ? trimmed : `http://${trimmed}`;
    let parsed: URL;
    try {
        parsed = new URL(withScheme);
    } catch {
        throw new Error(`Invalid local endpoint URL: ${rawInput}`);
    }

    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
        throw new Error(`Only http:// or https:// loopback endpoints are supported (got ${parsed.protocol})`);
    }
    if (parsed.username || parsed.password) {
        throw new Error('Credentials in endpoint URL are not allowed; use the pairing token field instead');
    }
    const hostname = parsed.hostname.toLowerCase();
    if (!ALLOWED_LOOPBACK_HOSTS.has(hostname)) {
        throw new Error(`Only loopback addresses (127.0.0.1, localhost, [::1]) are allowed (got ${hostname})`);
    }
    if (parsed.port) {
        const port = Number.parseInt(parsed.port, 10);
        if (port < 1 || port > 65535) {
            throw new Error(`Invalid port number: ${parsed.port}`);
        }
    }

    return parsed.origin;
}

export function isLocalCompilerId(compilerId: string | null | undefined): boolean {
    return typeof compilerId === 'string' && compilerId.startsWith(LOCAL_COMPILER_ID_PREFIX);
}

export function makeLocalCompilerId(origin: string, remoteCompilerId: string): string {
    const url = new URL(origin);
    const portTag = url.port || (url.protocol === 'https:' ? '443' : '80');
    return `${LOCAL_COMPILER_ID_PREFIX}${portTag}:${remoteCompilerId}`;
}

export async function queryLoopbackPermission(): Promise<LoopbackPermissionState> {
    if (typeof navigator === 'undefined' || !navigator.permissions?.query) {
        return 'unsupported';
    }
    try {
        const status = await navigator.permissions.query({name: 'loopback-network' as PermissionName});
        if (status.state === 'granted' || status.state === 'prompt' || status.state === 'denied') {
            return status.state;
        }
        return 'unsupported';
    } catch {
        return 'unsupported';
    }
}

function buildLocalHeaders(token?: string, contentType?: string): Record<string, string> {
    const headers: Record<string, string> = {
        Accept: 'application/json',
    };
    if (contentType) {
        headers['Content-Type'] = contentType;
    }
    if (token) {
        headers['X-CE-Local-Token'] = token;
    }
    return headers;
}

async function fetchLoopbackJson<T>(url: string, init: LoopbackRequestInit): Promise<T> {
    const response = await fetch(url, {
        ...init,
        mode: 'cors',
        cache: 'no-store',
        targetAddressSpace: 'loopback',
    } as RequestInit);

    const text = await response.text();
    if (!response.ok) {
        let detail = `HTTP ${response.status}`;
        try {
            const parsed = JSON.parse(text);
            if (typeof parsed?.error === 'string') detail = parsed.error;
        } catch {
            if (text) detail = text.slice(0, 200);
        }
        throw new Error(`Local compiler error (${response.status}): ${detail}`);
    }

    try {
        return JSON.parse(text) as T;
    } catch (e) {
        throw new Error(`Invalid JSON from local compiler (${url}): ${e}`);
    }
}

export class LocalCompilersService {
    private config: LocalEndpointConfig | null = null;
    private serverName: string | null = null;
    private lastError: string | null = null;
    private connected = false;
    private readonly compilersByLang = new Map<string, Record<string, CompilerInfo>>();
    private readonly routes = new Map<string, LocalCompilerRoute>();
    private readonly listeners = new Set<() => void>();

    constructor() {
        this.config = this.loadStoredConfig();
    }

    public onChange(listener: () => void): () => void {
        this.listeners.add(listener);
        return () => this.listeners.delete(listener);
    }

    private emitChange() {
        for (const listener of this.listeners) {
            listener();
        }
    }

    public loadStoredConfig(): LocalEndpointConfig | null {
        try {
            const raw = localStorage.get(STORAGE_KEY, '');
            if (!raw) return null;
            const parsed = JSON.parse(raw);
            if (!parsed || typeof parsed.origin !== 'string') return null;
            const origin = parseLoopbackOrigin(parsed.origin);
            return {
                origin,
                nameOverride: typeof parsed.nameOverride === 'string' ? parsed.nameOverride : undefined,
                token: typeof parsed.token === 'string' ? parsed.token : undefined,
            };
        } catch {
            return null;
        }
    }

    private saveStoredConfig(config: LocalEndpointConfig | null) {
        if (!config) {
            localStorage.remove(STORAGE_KEY);
            return;
        }
        localStorage.set(STORAGE_KEY, JSON.stringify(config));
    }

    public getStoredConfig(): LocalEndpointConfig | null {
        return this.config ? {...this.config} : null;
    }

    public getSnapshot(): LocalConnectionSnapshot {
        const allCompilers: CompilerInfo[] = [];
        for (const byId of this.compilersByLang.values()) {
            allCompilers.push(...Object.values(byId));
        }
        return {
            connected: this.connected,
            origin: this.config?.origin ?? `http://127.0.0.1:${DEFAULT_LOCAL_PORT}`,
            serverName: this.serverName,
            nameOverride: this.config?.nameOverride ?? '',
            hasToken: Boolean(this.config?.token),
            compilers: allCompilers,
            lastError: this.lastError,
        };
    }

    public getCompilersForLang(langId: string): Record<string, CompilerInfo> {
        return {...(this.compilersByLang.get(langId) ?? {})};
    }

    public isLocalCompiler(compilerId: string | null | undefined): boolean {
        return isLocalCompilerId(compilerId);
    }

    public hasRoute(compilerId: string): boolean {
        return this.routes.has(compilerId);
    }

    /**
     * Reconnect silently on startup only when a stored config exists and loopback permission is already granted
     * (never pops a browser permission prompt on page load).
     */
    public async trySilentReconnect(): Promise<boolean> {
        if (!this.config) return false;
        const perm = await queryLoopbackPermission();
        const isLocalDevPage =
            typeof window !== 'undefined' && ALLOWED_LOOPBACK_HOSTS.has(window.location.hostname.toLowerCase());
        if (perm !== 'granted' && !isLocalDevPage) {
            return false;
        }
        try {
            await this.connect(this.config);
            return true;
        } catch {
            return false;
        }
    }

    public async connect(rawConfig: {
        origin: string;
        nameOverride?: string;
        token?: string;
    }): Promise<LocalConnectionSnapshot> {
        const origin = parseLoopbackOrigin(rawConfig.origin);
        const nameOverride = rawConfig.nameOverride?.trim() || undefined;
        const token = rawConfig.token?.trim() || undefined;
        const normalized: LocalEndpointConfig = {origin, nameOverride, token};

        try {
            const headers = buildLocalHeaders(token);
            const [info, rawCompilers] = await Promise.all([
                fetchLoopbackJson<LocalBridgeInfo>(`${origin}/api/local/info`, {method: 'GET', headers}),
                fetchLoopbackJson<CompilerInfo[]>(`${origin}/api/compilers`, {method: 'GET', headers}),
            ]);

            this.compilersByLang.clear();
            this.routes.clear();

            const useSingleOverride = Boolean(nameOverride && rawCompilers.length === 1);
            for (let i = 0; i < rawCompilers.length; i++) {
                const remote = rawCompilers[i];
                const localId = makeLocalCompilerId(origin, remote.id);
                const displayName = useSingleOverride
                    ? nameOverride!
                    : nameOverride
                      ? `${nameOverride} — ${remote.name}`
                      : remote.name;

                // Never place the pairing token onto CompilerInfo (keep it only in this.routes).
                // CE's frontend expects `tools` to be a string[] of tool IDs (even though the shared type is Record).
                const mapped: CompilerInfo = {
                    ...remote,
                    id: localId,
                    name: displayName,
                    group: LOCAL_COMPILER_GROUP,
                    groupName: 'Local',
                    alias: Array.isArray(remote.alias) ? remote.alias : [],
                    libsArr: Array.isArray(remote.libsArr) ? remote.libsArr : [],
                    tools: (Array.isArray(remote.tools) ? remote.tools : []) as unknown as CompilerInfo['tools'],
                    disabledFilters: Array.isArray(remote.disabledFilters)
                        ? remote.disabledFilters
                        : ['binary', 'binaryObject', 'execute'],
                    $order: -1000 + i,
                };

                const langMap = this.compilersByLang.get(mapped.lang) ?? {};
                langMap[localId] = mapped;
                this.compilersByLang.set(mapped.lang, langMap);

                this.routes.set(localId, {
                    origin,
                    remoteCompilerId: remote.id,
                    token,
                });
            }

            this.config = normalized;
            this.serverName = info.name || 'Local Compiler Bridge';
            this.connected = true;
            this.lastError = null;
            this.saveStoredConfig(normalized);
            this.emitChange();
            return this.getSnapshot();
        } catch (err) {
            this.connected = false;
            this.lastError = err instanceof Error ? err.message : String(err);
            this.emitChange();
            throw err;
        }
    }

    public disconnect(clearStored = true) {
        this.connected = false;
        this.serverName = null;
        this.lastError = null;
        this.compilersByLang.clear();
        this.routes.clear();
        if (clearStored) {
            this.config = null;
            this.saveStoredConfig(null);
        }
        this.emitChange();
    }

    public async compile(
        localCompilerId: string,
        request: Record<string, any>,
    ): Promise<{request: Record<string, any>; result: CompilationResult; localCacheHit: false}> {
        const route = this.routes.get(localCompilerId);
        if (!route) {
            const err = new Error(
                `Local compiler "${localCompilerId}" is not connected. Open More -> Local Compilers to reconnect.`,
            );
            (err as any).request = request;
            (err as any).isNetworkError = true;
            throw err;
        }

        const payload = {
            ...request,
            compiler: route.remoteCompilerId,
        };
        const url = `${route.origin}/api/compiler/${encodeURIComponent(route.remoteCompilerId)}/compile`;
        try {
            const result = await fetchLoopbackJson<CompilationResult>(url, {
                method: 'POST',
                headers: buildLocalHeaders(route.token, 'application/json'),
                body: JSON.stringify(payload),
            });
            return {
                request,
                result,
                localCacheHit: false,
            };
        } catch (err) {
            const wrapped = err instanceof Error ? err : new Error(String(err));
            (wrapped as any).request = request;
            (wrapped as any).isNetworkError = true;
            throw wrapped;
        }
    }
}

export const localCompilersService = new LocalCompilersService();
