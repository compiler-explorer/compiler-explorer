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

    it('inherits problemMatcher across default, group, nested group, and compiler levels', async () => {
        const customJson = JSON.stringify({
            owner: 'override',
            pattern: {regexp: '^ERR:(\\d+):(.+)$', line: 1, message: 2},
        });
        const matcherProps = new properties.CompilerProps(
            languages,
            properties.fakeProps({
                compilers: 'defaultC:&grpA',
                problemMatcher: '$gcc',
                'group.grpA.compilers': 'groupC:&grpB',
                'group.grpA.problemMatcher': 'msvc',
                'group.grpB.compilers': 'nestedC:overrideC',
                'group.grpB.problemMatcher': '$rustc',
                'compiler.overrideC.problemMatcher': customJson,
            }),
        );
        const finder = new CompilerFinder({} as any, matcherProps, {} as any, optionsHandler);
        const compilers = await finder.getCompilers();
        const byId = Object.fromEntries(compilers.map(c => [c.id, c]));

        expect(byId.defaultC.problemMatcher).toEqual([{kind: 'named', name: '$gcc'}]);
        expect(byId.groupC.problemMatcher).toEqual([{kind: 'named', name: '$msCompile'}]);
        expect(byId.nestedC.problemMatcher).toEqual([{kind: 'named', name: '$rustc'}]);
        expect(byId.overrideC.problemMatcher).toEqual([
            {
                kind: 'custom',
                matcher: {
                    owner: 'override',
                    pattern: {regexp: '^ERR:(\\d+):(.+)$', line: 1, message: 2},
                },
            },
        ]);
    });

    it('fails compiler discovery loudly on invalid problemMatcher property', async () => {
        const badProps = new properties.CompilerProps(
            languages,
            properties.fakeProps({
                compilers: 'badCompiler',
                'compiler.badCompiler.problemMatcher': 'nonexistent-matcher',
            }),
        );
        const finder = new CompilerFinder({} as any, badProps, {} as any, optionsHandler);
        await expect(finder.getCompilers()).rejects.toThrow(/Unknown problemMatcher "nonexistent-matcher"/);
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
