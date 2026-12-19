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

import {afterEach, describe, expect, it, vi} from 'vitest';

import {CompilerInfo} from '../../../types/compiler.interfaces.js';
import {CompilerService} from '../../compiler-service.js';
import {
    LOCAL_COMPILER_GROUP,
    LocalCompilersService,
    localCompilersService,
    makeLocalCompilerId,
    parseLoopbackOrigin,
} from '../../services/local-compilers.service.js';
import {CompilerPicker} from '../../widgets/compiler-picker.js';

describe('LocalCompilersService', () => {
    const originalFetch = globalThis.fetch;

    afterEach(() => {
        globalThis.fetch = originalFetch;
        window.localStorage.clear();
        vi.restoreAllMocks();
    });

    it('accepts only loopback origins and bare port numbers', () => {
        expect(parseLoopbackOrigin('')).toBe('http://127.0.0.1:10240');
        expect(parseLoopbackOrigin('10241')).toBe('http://127.0.0.1:10241');
        expect(parseLoopbackOrigin('127.0.0.1:10240')).toBe('http://127.0.0.1:10240');
        expect(parseLoopbackOrigin('http://localhost:8080/api/ignored')).toBe('http://localhost:8080');
        expect(parseLoopbackOrigin('http://[::1]:10240')).toBe('http://[::1]:10240');

        expect(() => parseLoopbackOrigin('https://evil.example')).toThrow(/loopback/i);
        expect(() => parseLoopbackOrigin('http://192.168.1.5:10240')).toThrow(/loopback/i);
        expect(() => parseLoopbackOrigin('http://10.0.0.1:10240')).toThrow(/loopback/i);
        expect(() => parseLoopbackOrigin('http://user:pass@127.0.0.1:10240')).toThrow(/Credentials/i);
        expect(() => parseLoopbackOrigin('javascript:alert(1)')).toThrow();
        expect(() => parseLoopbackOrigin('99999')).toThrow(/Invalid port/i);
    });

    it('connects using LNA targetAddressSpace=loopback, namespaces IDs, applies name override, and keeps token off CompilerInfo', async () => {
        const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
            const url = String(input);
            expect((init as {targetAddressSpace?: string})?.targetAddressSpace).toBe('loopback');
            expect((init?.headers as Record<string, string>)['X-CE-Local-Token']).toBe('tok-xyz');

            if (url.endsWith('/api/local/info')) {
                return new Response(
                    JSON.stringify({name: 'My Bridge', version: '0.1.0', tokenRequired: true, compilers: []}),
                    {status: 200},
                );
            }
            if (url.endsWith('/api/compilers')) {
                return new Response(
                    JSON.stringify([
                        {
                            id: 'local_clangxx',
                            name: 'Local clang++',
                            lang: 'c++',
                            group: '__local__',
                            groupName: 'Local',
                            alias: [],
                        },
                    ]),
                    {status: 200},
                );
            }
            if (url.endsWith('/api/compiler/local_clangxx/compile')) {
                return new Response(
                    JSON.stringify({code: 0, asm: [{text: 'ret', source: null}], stdout: [], stderr: []}),
                    {status: 200},
                );
            }
            return new Response('Not found', {status: 404});
        });
        globalThis.fetch = fetchMock as typeof fetch;

        const svc = new LocalCompilersService();
        const snap = await svc.connect({
            origin: '10245',
            nameOverride: 'My LLVM Branch',
            token: 'tok-xyz',
        });

        expect(snap.connected).toBe(true);
        expect(snap.origin).toBe('http://127.0.0.1:10245');
        expect(snap.compilers).toHaveLength(1);

        const expectedId = makeLocalCompilerId('http://127.0.0.1:10245', 'local_clangxx');
        expect(expectedId).toBe('local:10245:local_clangxx');
        expect(snap.compilers[0].id).toBe(expectedId);
        expect(snap.compilers[0].name).toBe('My LLVM Branch');
        expect(snap.compilers[0].group).toBe(LOCAL_COMPILER_GROUP);
        expect(Array.isArray(snap.compilers[0].tools)).toBe(true);
        expect(JSON.stringify(snap.compilers[0])).not.toContain('tok-xyz');

        const compiled = await svc.compile(expectedId, {compiler: expectedId, source: 'int f(){return 1;}'});
        expect(compiled.result.code).toBe(0);
        expect(compiled.result.asm?.[0]).toEqual({text: 'ret', source: null});

        svc.disconnect();
        expect(svc.getCompilersForLang('c++')).toEqual({});
        await expect(svc.compile(expectedId, {compiler: expectedId, source: ''})).rejects.toThrow(/not connected/i);
    });

    it('pins the Local group at index 0 ahead of Favorites in CompilerPicker and routes submit() through LNA', async () => {
        const localCompiler = {
            id: 'local:10240:local_clangxx',
            name: 'My LLVM Patch',
            lang: 'c++',
            group: LOCAL_COMPILER_GROUP,
            groupName: 'Local',
            hidden: false,
            alias: [],
        } as unknown as CompilerInfo;
        const remoteCompiler = {
            id: 'clang_trunk',
            name: 'x86-64 clang (trunk)',
            lang: 'c++',
            group: 'clang',
            groupName: 'Clang',
            hidden: false,
            alias: [],
        } as unknown as CompilerInfo;

        const fakeCompilerService = {
            getCompilersForLang: vi.fn(async () => ({
                [localCompiler.id]: localCompiler,
                [remoteCompiler.id]: remoteCompiler,
            })),
            getGroupsInUse: vi.fn(async () => [{value: 'clang', label: 'Clang'}]),
        } as unknown as CompilerService;

        const fakePicker = {
            compilerService: fakeCompilerService,
            compilerIsVisible: () => true,
        };
        const groups = await CompilerPicker.prototype.getGroups.call(fakePicker, 'c++');
        expect(groups.map(g => g.value)).toEqual([LOCAL_COMPILER_GROUP, CompilerPicker.favoriteGroupName, 'clang']);
        expect(groups[0].label).toBe('Local');

        const compileSpy = vi.spyOn(localCompilersService, 'compile').mockResolvedValue({
            request: {compiler: localCompiler.id},
            result: {code: 0, asm: [], stdout: [], stderr: []} as any,
            localCacheHit: false,
        });
        const eventHub = {on: vi.fn()} as any;
        const cs = new CompilerService(eventHub);
        const res = (await cs.submit({compiler: localCompiler.id, source: 'int x = 1;'})) as {
            result: {code: number};
        };
        expect(compileSpy).toHaveBeenCalledTimes(1);
        expect(res.result.code).toBe(0);
    });
});
