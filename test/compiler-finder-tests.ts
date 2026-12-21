// Copyright (c) 2018, Compiler Explorer Authors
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

import './utils.js';

import http from 'node:http';
import type {AddressInfo} from 'node:net';

import {afterAll, beforeAll, describe, expect, it} from 'vitest';

import {CompilerFinder} from '../lib/compiler-finder.js';
import {ClientOptionsHandler} from '../lib/options-handler.js';
import * as properties from '../lib/properties.js';

const languages = {
    'a-lang': {
        id: 'a-lang',
    },
};

const libs = {
    'a-lang': {
        fmt: {
            versions: {
                trunk: {
                    version: '(trunk)',
                    libPath: '/fmt/trunk/lib',
                },
            },
        },
        catch2: {
            versions: {
                2101: {
                    version: '2.1.0.1',
                    libPath: '/catch2/2.1.0.1/lib/x86_64',
                },
                2102: {
                    version: '2.1.0.2',
                    libPath: '/catch2/2.1.0.2/lib/x86_64',
                },
            },
        },
    },
};

const props = {
    compilers: 'goodCompiler:&badCompiler',
};

const noOptionsAtAll = {
    compilers: 'goodCompiler',
};

const noBaseOptions = {
    compilers: 'goodCompiler',
    options: 'bar',
};

const onlyBaseOptions = {
    compilers: 'goodCompiler',
    baseOptions: 'foo',
};

const bothOptions = {
    compilers: 'goodCompiler',
    baseOptions: 'foo',
    options: 'bar',
};

const supportsLibrariesOptions = {
    compilers: 'goodCompiler',
    supportsLibraries: 'fmt:catch2.2101',
};

describe('Compiler-finder', () => {
    let compilerProps: properties.CompilerProps;

    let noOptionsAtAllProps: properties.CompilerProps;
    let noBaseOptionsProps: properties.CompilerProps;
    let onlyBaseOptionsProps: properties.CompilerProps;
    let bothOptionsProps: properties.CompilerProps;
    let libraryCompilerProps: properties.CompilerProps;

    let optionsHandler: ClientOptionsHandler;

    beforeAll(() => {
        compilerProps = new properties.CompilerProps(languages, properties.fakeProps(props));

        noOptionsAtAllProps = new properties.CompilerProps(languages, properties.fakeProps(noOptionsAtAll));
        noBaseOptionsProps = new properties.CompilerProps(languages, properties.fakeProps(noBaseOptions));
        onlyBaseOptionsProps = new properties.CompilerProps(languages, properties.fakeProps(onlyBaseOptions));
        bothOptionsProps = new properties.CompilerProps(languages, properties.fakeProps(bothOptions));

        libraryCompilerProps = new properties.CompilerProps(languages, properties.fakeProps(supportsLibrariesOptions));

        optionsHandler = {
            get: () => {
                return {
                    libs: libs,
                    tools: {},
                };
            },
        } as unknown as ClientOptionsHandler;
    });

    it('should not hang for undefined groups (Bug #860)', async () => {
        const finder = new CompilerFinder({} as any, compilerProps, {} as any, optionsHandler);
        await expect(finder.getCompilers()).resolves.toHaveLength(1);
    });

    it('should behave properly if no options are provided at all', async () => {
        const finder = new CompilerFinder({} as any, noOptionsAtAllProps, {} as any, optionsHandler);
        const compilers = await finder.getCompilers();
        expect(compilers[0].options).toEqual('');
    });

    it('should behave properly if no base options are provided', async () => {
        const finder = new CompilerFinder({} as any, noBaseOptionsProps, {} as any, optionsHandler);
        const compilers = await finder.getCompilers();
        expect(compilers[0].options).toEqual('bar');
    });

    it('should behave properly if only base options are provided', async () => {
        const finder = new CompilerFinder({} as any, onlyBaseOptionsProps, {} as any, optionsHandler);
        const compilers = await finder.getCompilers();
        expect(compilers[0].options).toEqual('foo');
    });

    it('should behave properly if both options are provided', async () => {
        const finder = new CompilerFinder({} as any, bothOptionsProps, {} as any, optionsHandler);
        const compilers = await finder.getCompilers();
        expect(compilers[0].options).toEqual('foo bar');
    });

    it('should be able to filter libraries', async () => {
        const finder = new CompilerFinder({} as any, libraryCompilerProps, {} as any, optionsHandler);
        const compilers = await finder.getCompilers();
        const libsArr = compilers[0].libsArr;
        expect(libsArr).toEqual(['fmt', 'catch2.2101']);
    });

    it('leaves the ClangIR view off unless a compiler opts in', async () => {
        const finder = new CompilerFinder({} as any, noOptionsAtAllProps, {} as any, optionsHandler);
        const compilers = await finder.getCompilers();
        expect(compilers[0].supportsClangirView).toBe(false);
    });

    it('reads supportsClangirView from the properties', async () => {
        const clangirProps = new properties.CompilerProps(
            languages,
            properties.fakeProps({compilers: 'goodCompiler', 'compiler.goodCompiler.supportsClangirView': true}),
        );
        const finder = new CompilerFinder({} as any, clangirProps, {} as any, optionsHandler);
        const compilers = await finder.getCompilers();
        expect(compilers[0].supportsClangirView).toBe(true);
    });
});

describe('Compiler-finder remote compilers', () => {
    let server: http.Server;
    let port: number;

    beforeAll(async () => {
        server = http.createServer((req, res) => {
            res.writeHead(200, {'Content-Type': 'application/json'});
            res.end(JSON.stringify([{id: 'remote1', lang: 'a-lang', name: 'Remote 1', semver: '1.0', isSemVer: true}]));
        });
        await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
        port = (server.address() as AddressInfo).port;
    });

    afterAll(() => {
        server.close();
    });

    const fetchWith = async (ceProps: Record<string, string>) => {
        const compilerProps = new properties.CompilerProps(languages, properties.fakeProps(ceProps));
        const finder = new CompilerFinder({} as any, compilerProps, {} as any, {} as any);
        const compilers = await finder.fetchRemote('127.0.0.1', port, 'gpu', compilerProps.ceProps, 'a-lang');
        expect(compilers).toHaveLength(1);
        return compilers![0].remote!;
    };

    it('points browsers at the remote host when it is not same-origin', async () => {
        const remote = await fetchWith({});
        expect(remote.target).toEqual(`http://127.0.0.1:${port}`);
        expect(remote.basePath).toEqual('/gpu');
        expect(remote.browserUrl).toEqual(`http://127.0.0.1:${port}/gpu`);
    });

    it('points browsers at the remote path on this origin when the host is same-origin', async () => {
        const remote = await fetchWith({sameOriginRemoteHosts: 'example.com:127.0.0.1'});
        // The server itself still talks to the remote host directly.
        expect(remote.target).toEqual(`http://127.0.0.1:${port}`);
        expect(remote.path).toEqual('/gpu/api/compiler/remote1/compile');
        expect(remote.browserUrl).toEqual('/gpu');
    });

    it('sends remote compilers to the overriding path', async () => {
        const remote = await fetchWith({
            sameOriginRemoteHosts: '127.0.0.1',
            'remotePathOverride.gpu': 'gpustaging',
        });
        expect(remote).toEqual(CompilerFinder.getRemoteInfo('http', '127.0.0.1', port, 'gpustaging', 'remote1', true));
        expect(remote.path).toEqual('/gpustaging/api/compiler/remote1/compile');
        expect(remote.browserUrl).toEqual('/gpustaging');
    });

    it('sends prediscovered remote compilers to the overriding path', async () => {
        const compilerProps = new properties.CompilerProps(
            languages,
            properties.fakeProps({'remotePathOverride.winprod': 'winstaging'}),
        );
        const finder = new CompilerFinder(
            {setCompilers: async (compilers: any) => compilers} as any,
            compilerProps,
            {} as any,
            {get: () => ({})} as any,
        );
        const winprod = CompilerFinder.getRemoteInfo('https', 'alb.godbolt.org', 443, 'winprod', 'vcpp', true);
        const gpu = CompilerFinder.getRemoteInfo('https', 'alb.godbolt.org', 443, 'gpu', 'nvcc', false);
        const {buildPath, ...oldWinprod} = CompilerFinder.getRemoteInfo(
            'https',
            'alb.godbolt.org',
            443,
            'winprod',
            'oldvcpp',
            true,
        );
        const compilers = [
            {id: 'vcpp', lang: 'a-lang', semver: '19.0', remote: winprod},
            {id: 'nvcc', lang: 'a-lang', semver: '13.0', remote: gpu},
            {id: 'oldvcpp', lang: 'a-lang', semver: '19.0', remote: oldWinprod},
        ] as any[];
        await finder.loadPrediscovered(compilers);
        expect(compilers[0].remote).toEqual(
            CompilerFinder.getRemoteInfo('https', 'alb.godbolt.org', 443, 'winstaging', 'vcpp', true),
        );
        expect(compilers[0].remote.target).toEqual('https://alb.godbolt.org:443');
        expect(compilers[1].remote).toEqual(gpu);
        expect(compilers[2].remote.path).toEqual('/winstaging/api/compiler/oldvcpp/compile');
        expect(compilers[2].remote.buildPath).toBeUndefined();
    });

    it('matches same-origin hosts exactly and case-insensitively', () => {
        const compilerProps = new properties.CompilerProps(
            languages,
            properties.fakeProps({sameOriginRemoteHosts: 'ALB.godbolt.org'}),
        );
        const finder = new CompilerFinder({} as any, compilerProps, {} as any, {} as any);
        expect(finder.isSameOriginRemoteHost('alb.godbolt.org')).toBe(true);
        expect(finder.isSameOriginRemoteHost('godbolt.org')).toBe(false);
        expect(finder.isSameOriginRemoteHost('alb.godbolt.org.evil.com')).toBe(false);
    });
});
