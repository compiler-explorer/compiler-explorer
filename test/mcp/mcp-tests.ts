// Copyright (C) 2026 Hudson River Trading LLC <opensource@hudson-trading.com>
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

import express, {type Router} from 'express';
import request from 'supertest';
import {beforeEach, describe, expect, it, vi} from 'vitest';

import type {ApiHandler} from '../../lib/handlers/api.js';
import type {CompileHandler} from '../../lib/handlers/compile.js';
import {setupMcpEndpoint} from '../../lib/mcp/index.js';
import {registerAsmDocsTool} from '../../lib/mcp/tools/asm-docs.js';
import {registerBuildProjectTool} from '../../lib/mcp/tools/build-project.js';
import {filesSchema, registerCompileTool} from '../../lib/mcp/tools/compile.js';
import {registerCompilersTool} from '../../lib/mcp/tools/compilers.js';
import {registerLanguagesTool} from '../../lib/mcp/tools/languages.js';
import {registerLibrariesTool} from '../../lib/mcp/tools/libraries.js';
import {registerShortlinkTools} from '../../lib/mcp/tools/shortlinks.js';
import {registerToolsTool} from '../../lib/mcp/tools/tools.js';
import type {StorageBase, StoredObject} from '../../lib/storage/base.js';
import type {ParsedAsmResultLine} from '../../types/asmresult/asmresult.interfaces.js';
import type {CompilerInfo} from '../../types/compiler.interfaces.js';

function makeFakeApiHandler(): ApiHandler {
    return {
        release: {gitReleaseName: 'test', releaseBuildNumber: '1'},
    } as unknown as ApiHandler;
}

function makeFakeCompileHandler(): CompileHandler {
    return {} as unknown as CompileHandler;
}

function makeApp(storageHandler: StorageBase): express.Express {
    const app = express();
    const router: Router = express.Router();
    // Mirror the global JSON body parser that setupBasicRoutes installs in production.
    router.use(express.json());
    setupMcpEndpoint(router, makeFakeCompileHandler(), makeFakeApiHandler(), storageHandler);
    app.use(router);
    return app;
}

describe('MCP endpoint', () => {
    const storageHandler = {
        httpRootDir: '/',
        findUniqueSubhash: vi.fn(),
        storeItem: vi.fn(),
        expandId: vi.fn(),
    } as unknown as StorageBase;

    let app: express.Express;

    beforeEach(() => {
        vi.clearAllMocks();
        app = makeApp(storageHandler);
    });

    it('returns 405 for GET', async () => {
        await request(app).get('/mcp').expect(405).expect('Allow', 'POST, OPTIONS');
    });

    it('returns 405 for DELETE', async () => {
        await request(app).delete('/mcp').expect(405).expect('Allow', 'POST, OPTIONS');
    });

    it('OPTIONS preflight advertises Allow-Methods (browser clients need this for cross-origin POST)', async () => {
        const res = await request(app).options('/mcp');
        expect(res.status).toBe(200);
        // Without these, a browser making a cross-origin POST with Content-Type:
        // application/json fails preflight before the request is even sent.
        expect(res.headers['access-control-allow-methods']).toMatch(/POST/);
        expect(res.headers['access-control-allow-origin']).toBe('*');
        expect(res.headers['access-control-allow-headers']).toMatch(/Content-Type/);
    });

    it('returns a JSON-RPC error for malformed POST bodies', async () => {
        const res = await request(app)
            .post('/mcp')
            .set('Accept', 'application/json, text/event-stream')
            .set('Content-Type', 'application/json')
            .send({not: 'a real jsonrpc request'});
        // We don't pin the exact status code (the SDK chooses it) — just that the
        // route is wired up and the SDK produced a structured error rather than
        // crashing the process.
        expect(res.status).toBeGreaterThanOrEqual(400);
    });

    it('accepts the initialize handshake', async () => {
        const res = await postJsonRpc(app, {
            jsonrpc: '2.0',
            id: 1,
            method: 'initialize',
            params: {
                protocolVersion: '2024-11-05',
                capabilities: {},
                clientInfo: {name: 'test', version: '0.0.0'},
            },
        });
        expect(res.status).toBe(200);
        const body = parseMcpResponse(res);
        expect(body.result.serverInfo.name).toBe('compiler-explorer');
    });

    it('lists every registered tool when asked for tools/list', async () => {
        // Initialize first; the SDK requires it even in stateless mode.
        await postJsonRpc(app, {
            jsonrpc: '2.0',
            id: 1,
            method: 'initialize',
            params: {
                protocolVersion: '2024-11-05',
                capabilities: {},
                clientInfo: {name: 'test', version: '0.0.0'},
            },
        });
        const res = await postJsonRpc(app, {jsonrpc: '2.0', id: 2, method: 'tools/list'});
        expect(res.status).toBe(200);
        const body = parseMcpResponse(res);
        const toolNames = body.result.tools.map((t: {name: string}) => t.name).sort();
        expect(toolNames).toEqual([
            'build_project',
            'compile',
            'generate_short_url',
            'get_shortlink_info',
            'list_compilers',
            'list_languages',
            'list_libraries',
            'list_tools',
            'lookup_asm_instruction',
        ]);
    });

    it('gives every tool explicit readOnly, destructive and openWorld hints', async () => {
        await postJsonRpc(app, {
            jsonrpc: '2.0',
            id: 1,
            method: 'initialize',
            params: {
                protocolVersion: '2024-11-05',
                capabilities: {},
                clientInfo: {name: 'test', version: '0.0.0'},
            },
        });
        const res = await postJsonRpc(app, {jsonrpc: '2.0', id: 2, method: 'tools/list'});
        const body = parseMcpResponse(res);
        for (const tool of body.result.tools) {
            expect(typeof tool.annotations.readOnlyHint, tool.name).toBe('boolean');
            expect(tool.annotations.destructiveHint, tool.name).toBe(false);
            expect(tool.annotations.openWorldHint, tool.name).toBe(false);
        }
    });

    it('advertises the binary filters on compile, so the SDK does not strip them from calls', async () => {
        await postJsonRpc(app, {
            jsonrpc: '2.0',
            id: 1,
            method: 'initialize',
            params: {
                protocolVersion: '2024-11-05',
                capabilities: {},
                clientInfo: {name: 'test', version: '0.0.0'},
            },
        });
        const res = await postJsonRpc(app, {jsonrpc: '2.0', id: 2, method: 'tools/list'});
        const body = parseMcpResponse(res);
        const compile = body.result.tools.find((t: {name: string}) => t.name === 'compile');
        const filterProps = compile.inputSchema.properties.filters.properties;
        expect(filterProps.binary.type).toBe('boolean');
        expect(filterProps.binaryObject.type).toBe('boolean');
    });
});

function postJsonRpc(app: express.Express, payload: object) {
    return request(app)
        .post('/mcp')
        .set('Accept', 'application/json, text/event-stream')
        .set('Content-Type', 'application/json')
        .send(payload);
}

// The streamable-HTTP transport returns either a plain JSON body or an
// `event: message\ndata: {...}` SSE frame depending on the negotiated content
// type. Normalise both shapes for assertions.
function parseMcpResponse(res: {headers: Record<string, string>; body: any; text: string}): any {
    const contentType = res.headers['content-type'] || '';
    if (contentType.includes('application/json')) return res.body;
    const dataLine = res.text.split('\n').find(l => l.startsWith('data:'));
    if (!dataLine) throw new Error(`No data: line in SSE response: ${res.text}`);
    return JSON.parse(dataLine.slice('data:'.length).trim());
}

describe('MCP shortlink tool', () => {
    let toolHandlers: Record<string, (args: any) => Promise<any>>;
    let storageHandler: StorageBase;
    let fakeServer: any;

    beforeEach(() => {
        toolHandlers = {};
        fakeServer = {
            tool: (name: string, ..._rest: unknown[]) => {
                toolHandlers[name] = _rest[_rest.length - 1] as (args: any) => Promise<any>;
            },
        };
        storageHandler = {
            httpRootDir: '/',
            findUniqueSubhash: vi.fn().mockResolvedValue({
                prefix: 'pre',
                uniqueSubHash: 'abc123',
                alreadyPresent: false,
            }),
            storeItem: vi.fn().mockImplementation(async (item: StoredObject) => item),
            expandId: vi.fn().mockResolvedValue({config: '{"sessions":[]}'}),
        } as unknown as StorageBase;
    });

    const fakeApiHandler = {
        getLibrariesAsArray: () => [],
    } as unknown as ApiHandler;

    it('passes the real express request through to storeItem', async () => {
        const req = {
            ip: '203.0.113.7',
            get: vi.fn().mockReturnValue(undefined),
        } as unknown as express.Request;
        registerShortlinkTools(fakeServer, storageHandler, fakeApiHandler, 'https://example.org', req);

        const result = await toolHandlers.generate_short_url({
            source: 'int main(){}',
            language: 'c++',
            compiler: 'g142',
        });

        expect(storageHandler.storeItem).toHaveBeenCalledTimes(1);
        const passedReq = (storageHandler.storeItem as any).mock.calls[0][1];
        expect(passedReq).toBe(req);
        // StorageS3 needs both of these to work — protect against a future regression
        // where someone passes a plain {} again.
        expect(typeof passedReq.get).toBe('function');
        expect(passedReq.ip).toBe('203.0.113.7');
        expect(JSON.parse(result.content[0].text)).toEqual({url: 'https://example.org/z/abc123'});
    });

    it('skips storeItem when the hash is already present', async () => {
        (storageHandler.findUniqueSubhash as any).mockResolvedValue({
            prefix: 'pre',
            uniqueSubHash: 'cached',
            alreadyPresent: true,
        });
        const req = {ip: '127.0.0.1', get: vi.fn()} as unknown as express.Request;
        registerShortlinkTools(fakeServer, storageHandler, fakeApiHandler, 'https://example.org', req);

        const result = await toolHandlers.generate_short_url({
            source: 'int main(){}',
            language: 'c++',
            compiler: 'g142',
        });

        expect(storageHandler.storeItem).not.toHaveBeenCalled();
        expect(JSON.parse(result.content[0].text)).toEqual({url: 'https://example.org/z/cached'});
    });

    it('returns libraries however the link saved them', async () => {
        const libs = [
            {name: 'fmt', ver: '1111'},
            {id: 'boost', ver: '188'},
            {id: 'range-v3', version: 'trunk'},
        ];
        const config = {sessions: [{language: 'c++', source: '', compilers: [{id: 'g161', libs}]}]};
        (storageHandler.expandId as any).mockResolvedValue({config: JSON.stringify(config)});
        registerShortlinkTools(fakeServer, storageHandler, fakeApiHandler, 'https://example.org', {} as any);
        const info = await toolHandlers.get_shortlink_info({id: 'abc123'});
        expect(JSON.parse(info.content[0].text).sessions[0].compilers[0].libraries).toEqual([
            {id: 'fmt', version: '1111'},
            {id: 'boost', version: '188'},
            {id: 'range-v3', version: 'trunk'},
        ]);
    });

    it('saves and returns tools and the binary filter, and refuses them for a benchmark', async () => {
        const req = {ip: '127.0.0.1', get: vi.fn()} as unknown as express.Request;
        const api = {...fakeApiHandler, languages: {'c++': {supportsBenchmark: true}}} as unknown as ApiHandler;
        registerShortlinkTools(fakeServer, storageHandler, api, 'https://example.org', req);
        const wanted = {filters: {binary: true}, tools: [{id: 'readelf', args: '-h'}]};
        const args = {source: 'int main(){}', language: 'c++', compiler: 'g161', ...wanted};
        await toolHandlers.generate_short_url(args);
        const {config} = (storageHandler.storeItem as any).mock.calls[0][0];
        expect(JSON.parse(config).sessions[0].compilers[0]).toMatchObject(wanted);

        (storageHandler.expandId as any).mockResolvedValue({config});
        const info = await toolHandlers.get_shortlink_info({id: 'abc123'});
        expect(JSON.parse(info.content[0].text).sessions[0].compilers[0]).toMatchObject(wanted);

        expect((await toolHandlers.generate_short_url({...args, benchmark: true})).isError).toBe(true);
    });

    it('normalises library version to id when generating a short url', async () => {
        const req = {ip: '127.0.0.1', get: vi.fn()} as unknown as express.Request;
        const apiWithLibs = {
            getLibrariesAsArray: () => [{id: 'boost', versions: [{id: '188', version: '1.88.0'}]}],
        } as unknown as ApiHandler;
        registerShortlinkTools(fakeServer, storageHandler, apiWithLibs, 'https://example.org', req);

        // Pass the human form — should be normalised to the id before being saved.
        await toolHandlers.generate_short_url({
            source: 'int main(){}',
            language: 'c++',
            compiler: 'g161',
            libraries: [{id: 'boost', version: '1.88.0'}],
        });

        const stored = (storageHandler.storeItem as any).mock.calls[0][0];
        const config = JSON.parse(stored.config);
        expect(config.sessions[0].compilers[0].libs).toEqual([{id: 'boost', ver: '188'}]);
    });

    it('opens a benchmark pane with Google Benchmark linked when asked, and reads it back', async () => {
        const req = {ip: '127.0.0.1', get: vi.fn()} as unknown as express.Request;
        const api = {
            languages: {'c++': {supportsBenchmark: true}},
            getLibrariesAsArray: () => [],
        } as unknown as ApiHandler;
        registerShortlinkTools(fakeServer, storageHandler, api, 'https://example.org', req);

        await toolHandlers.generate_short_url({
            source: 'BENCHMARK_MAIN();',
            language: 'c++',
            compiler: 'g161',
            options: '-O2',
            benchmark: true,
        });

        const config = JSON.parse((storageHandler.storeItem as any).mock.calls[0][0].config);
        expect(config.sessions[0].compilers).toBeUndefined();
        expect(config.sessions[0].executors).toEqual([
            {
                compiler: {id: 'g161', options: '-O2', libs: [{id: 'benchmark', ver: '162'}]},
                compilerVisible: true,
                compilerOutputVisible: true,
                arguments: '--benchmark_repetitions=5 --benchmark_min_time=0.1 --benchmark_report_aggregates_only=true',
                benchmark: {},
            },
        ]);

        (storageHandler.expandId as any).mockResolvedValue({config: JSON.stringify(config)});
        const info = await toolHandlers.get_shortlink_info({id: 'abc123'});
        expect(JSON.parse(info.content[0].text).sessions[0].benchmarks).toEqual([
            {
                compiler: 'g161',
                options: '-O2',
                libraries: [{id: 'benchmark', version: '162'}],
                executeArgs:
                    '--benchmark_repetitions=5 --benchmark_min_time=0.1 --benchmark_report_aggregates_only=true',
            },
        ]);
    });

    it('reads a benchmark pane saved without arguments as having the defaults', async () => {
        const req = {ip: '127.0.0.1', get: vi.fn()} as unknown as express.Request;
        (storageHandler.expandId as any).mockResolvedValue({
            config: JSON.stringify({
                sessions: [{language: 'c++', source: 'x', executors: [{compiler: {id: 'g161'}, benchmark: {}}]}],
            }),
        });
        registerShortlinkTools(fakeServer, storageHandler, fakeApiHandler, 'https://example.org', req);

        const info = await toolHandlers.get_shortlink_info({id: 'abc123'});
        expect(JSON.parse(info.content[0].text).sessions[0].benchmarks[0].executeArgs).toBe(
            '--benchmark_repetitions=5 --benchmark_min_time=0.1 --benchmark_report_aggregates_only=true',
        );
    });

    it('returns the expanded config for get_shortlink_info in compile-ready shape', async () => {
        const req = {ip: '127.0.0.1', get: vi.fn()} as unknown as express.Request;
        // Saved config uses the legacy shape: compilers[].id / .libs[].ver
        const handler = {
            ...storageHandler,
            expandId: vi.fn().mockResolvedValue({
                config: JSON.stringify({
                    sessions: [
                        {
                            language: 'c++',
                            source: 'int main(){}',
                            compilers: [
                                {
                                    id: 'g161',
                                    options: '-O2',
                                    libs: [{id: 'boost', ver: '188'}],
                                    downstream: [{language: 'c++', compilers: [{id: 'clang', options: '-O1'}]}],
                                },
                            ],
                        },
                    ],
                }),
            }),
        } as unknown as StorageBase;
        registerShortlinkTools(fakeServer, handler, fakeApiHandler, 'https://example.org', req);

        const result = await toolHandlers.get_shortlink_info({id: 'https://example.org/z/abc123'});
        const parsed = JSON.parse(result.content[0].text);
        // Renamed for compile-tool symmetry: id → compiler, libs[].ver → libraries[].version.
        expect(parsed.sessions[0].compilers[0]).toEqual({
            compiler: 'g161',
            options: '-O2',
            libraries: [{id: 'boost', version: '188'}],
            downstream: [{compiler: 'clang', options: '-O1', libraries: []}],
        });
    });

    describe('projects', () => {
        const api = {
            languages: {
                'c++': {id: 'c++', extensions: ['.cpp', '.h', '.cc']},
                c: {id: 'c', extensions: ['.c', '.h']},
                pascal: {id: 'pascal', extensions: ['.pas', '.dpr']},
            },
            getLibrariesAsArray: () => [],
        } as unknown as ApiHandler;
        const cmakeProject = {
            language: 'c++',
            buildSystem: 'cmake',
            files: [
                {filename: 'CMakeLists.txt', contents: 'project(p)'},
                {filename: 'src/util.h', contents: 'int util();'},
                {filename: 'src/main.cpp', contents: 'int main() {}'},
            ],
            buildSystemArgs: '-DA=1',
            outputFilename: 'prog',
        };

        beforeEach(() => registerShortlinkTools(fakeServer, storageHandler, api, 'https://example.org', {} as any));

        async function save(args: object) {
            const result = await toolHandlers.generate_short_url({compiler: 'g161', options: '-O2', ...args});
            expect(result.isError).toBeUndefined();
            return JSON.parse((storageHandler.storeItem as any).mock.lastCall[0].config);
        }

        async function read(config: object) {
            (storageHandler.expandId as any).mockResolvedValue({config: JSON.stringify(config)});
            return JSON.parse((await toolHandlers.get_shortlink_info({id: 'abc123'})).content[0].text);
        }

        const compilers = [{compiler: 'g161', options: '-O2', libraries: []}];

        it('saves a project as a tree with its source open, and reads it back as build_project takes it', async () => {
            const config = await save(cmakeProject);
            expect(config.trees[0]).toMatchObject({
                buildSystem: 'cmake',
                isCMakeProject: true,
                compilerLanguageId: 'c++',
                cmakeArgs: '-DA=1',
                customOutputFilename: 'prog',
                compilers: [{id: 'g161', options: '-O2'}],
            });
            expect(
                config.trees[0].files.map((f: any) => [f.filename, f.langId, f.isMainSource, f.isOpen, f.editorId]),
            ).toEqual([
                ['CMakeLists.txt', 'cmake', true, false, -1],
                ['src/util.h', 'c++', false, false, -1],
                ['src/main.cpp', 'c++', false, true, 1],
            ]);
            expect(await read(config)).toEqual({sessions: [], projects: [{...cmakeProject, compilers}]});
        });

        it('saves a source with other files as a tree without a build system, and reads it back for compile', async () => {
            const files = [{filename: 'a.h', contents: 'a'}];
            const config = await save({language: 'c++', source: 'main', files});
            expect(config.trees[0]).toMatchObject({
                buildSystem: 'none',
                files: [{filename: 'example.cpp', content: 'main', isMainSource: true, isOpen: true}, {}],
            });
            expect(await read(config)).toEqual({sessions: [{language: 'c++', source: 'main', files, compilers}]});
        });

        it('opens the source, not another file with the same extension', async () => {
            const files = [{filename: 'u.pas', contents: 'unit u;'}];
            const config = await save({language: 'pascal', source: 'program p;', files});
            expect(config.sessions).toMatchObject([{source: 'program p;', filename: 'example.dpr'}]);
        });

        it('leaves out an empty tree pane', async () => {
            const sessions = [{id: 1, language: 'c++', source: 'x', compilers: []}];
            const trees = [{id: 1, compilerLanguageId: 'c++', files: []}];
            expect((await read({sessions, trees})).sessions).toEqual([{language: 'c++', source: 'x', compilers: []}]);
        });

        it('saves a project to open in a benchmark pane', async () => {
            (api as any).languages['c++'].supportsBenchmark = true;
            const config = await save({...cmakeProject, benchmark: true});
            expect(config.trees[0].compilers).toBeUndefined();
            expect(config.trees[0].executors[0].benchmark).toEqual({});
        });

        it("reads a saved layout's project, taking open files from their editors", async () => {
            const pane = (componentName: string, componentState: object) => ({
                type: 'component',
                componentName,
                componentState,
            });
            const file = {isIncluded: true, isOpen: false, isMainSource: false, editorId: -1, langId: 'c++'};
            const parsed = await read({
                content: [
                    {
                        type: 'row',
                        content: [
                            pane('tree', {
                                id: 1,
                                cmakeArgs: '',
                                customOutputFilename: '',
                                isCMakeProject: true,
                                compilerLanguageId: 'c++',
                                files: [
                                    {...file, fileId: 1, filename: 'CMakeLists.txt', content: 'project(p)'},
                                    {...file, fileId: 2, filename: 'm.cpp', content: 'old', isOpen: true, editorId: 1},
                                    {...file, fileId: 3, filename: 'x.cpp', content: 'x', isIncluded: false},
                                ],
                            }),
                            pane('codeEditor', {id: 1, lang: 'c++', source: 'new'}),
                            pane('executor', {
                                tree: 1,
                                compiler: 'g161',
                                options: '-O1',
                                libs: [],
                                execArgs: 'a',
                                execStdin: 'in',
                            }),
                        ],
                    },
                ],
            });
            expect(parsed).toEqual({
                sessions: [],
                projects: [
                    {
                        language: 'c++',
                        buildSystem: 'cmake',
                        files: [
                            {filename: 'CMakeLists.txt', contents: 'project(p)'},
                            {filename: 'm.cpp', contents: 'new'},
                        ],
                        compilers: [],
                        executors: [{compiler: 'g161', options: '-O1', libraries: [], executeArgs: 'a', stdin: 'in'}],
                    },
                ],
            });
        });

        it("opens a source file whichever of the language's extensions it has, rather than a header", async () => {
            const [manifest, header] = cmakeProject.files;
            const source = {filename: 'main.cc', contents: 'int main() {}'};
            const config = await save({...cmakeProject, files: [manifest, header, source]});
            expect(config.sessions[0].filename).toBe('main.cc');
        });

        it.each([
            ['a source beside a build system', {...cmakeProject, source: 'x'}, 'leave out source'],
            ['a project with no manifest', {...cmakeProject, files: []}, 'needs a CMakeLists.txt'],
            ['neither a source nor a project', {language: 'c++'}, 'Give either source'],
            ['an output file with no build system', {language: 'c++', source: 'x', outputFilename: 'a'}, 'need a'],
            [
                'the source in files too',
                {language: 'c++', source: '', files: [{filename: 'example.cpp', contents: ''}]},
                'example.cpp is the source itself',
            ],
        ])('refuses %s', async (_what, args, message) => {
            const result = await toolHandlers.generate_short_url({compiler: 'g161', ...args});
            expect(result.isError).toBe(true);
            expect(result.content[0].text).toContain(message);
            expect(storageHandler.storeItem).not.toHaveBeenCalled();
        });
    });
});

function makeFakeServer(): {fakeServer: any; toolHandlers: Record<string, (args: any, extra?: any) => Promise<any>>} {
    const toolHandlers: Record<string, (args: any, extra?: any) => Promise<any>> = {};
    const fakeServer = {
        // The MCP SDK's server.tool overload accepts either (name, description, schema, handler)
        // or (name, description, handler). Last argument is always the handler.
        tool: (name: string, ..._rest: unknown[]) => {
            const handler = _rest[_rest.length - 1] as (args: any, extra: any) => Promise<any>;
            toolHandlers[name] = (args, extra = {}) => handler(args, extra);
        },
    };
    return {fakeServer, toolHandlers};
}

function makeCompiler(id: string, lang = 'c++', extra: Partial<CompilerInfo> = {}): CompilerInfo {
    return {
        id,
        name: id.toUpperCase(),
        lang,
        compilerType: '',
        semver: '',
        instructionSet: 'amd64',
        releaseTrack: 'stable',
        ...extra,
    } as unknown as CompilerInfo;
}

describe('MCP list_compilers tool', () => {
    it('returns full per-entry detail when under the cap', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {compilers: [makeCompiler('g142'), makeCompiler('clang20')]} as unknown as ApiHandler;
        registerCompilersTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_compilers({});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.total).toBe(2);
        expect(parsed.leanMode).toBeUndefined();
        expect(parsed.compilers[0]).toEqual({
            id: 'g142',
            name: 'G142',
            lang: 'c++',
            compilerType: '',
            semver: '',
            instructionSet: 'amd64',
            releaseTrack: 'stable',
            supportsExecute: false,
            supportsBinary: false,
            supportsBinaryObject: false,
        });
    });

    it('filters by language before applying match', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            compilers: [makeCompiler('g142', 'c++'), makeCompiler('rustc', 'rust'), makeCompiler('clang20', 'c++')],
        } as unknown as ApiHandler;
        registerCompilersTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_compilers({language: 'c++', match: 'CLANG'});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.compilers).toEqual([
            {
                id: 'clang20',
                name: 'CLANG20',
                lang: 'c++',
                compilerType: '',
                semver: '',
                instructionSet: 'amd64',
                releaseTrack: 'stable',
                supportsExecute: false,
                supportsBinary: false,
                supportsBinaryObject: false,
            },
        ]);
    });

    it('degrades to lean mode when the filtered set exceeds the cap', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            compilers: Array.from({length: 80}, (_, i) => makeCompiler(`g${i}`)),
        } as unknown as ApiHandler;
        registerCompilersTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_compilers({});
        const parsed = JSON.parse(result.content[0].text);
        // Lean mode returns ALL matches with id+name only.
        expect(parsed.compilers).toHaveLength(80);
        expect(parsed.total).toBe(80);
        expect(parsed.leanMode).toBe(true);
        expect(parsed.compilers[0]).toEqual({id: 'g0', name: 'G0'});
        expect(parsed.compilers[0].compilerType).toBeUndefined();
        expect(parsed.hint).toMatch(/Refine your filter/);
        expect(parsed.hint).toMatch(/exact id/);
    });

    it('keeps full shape when maxResults is raised above the filtered count', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            compilers: Array.from({length: 80}, (_, i) => makeCompiler(`g${i}`)),
        } as unknown as ApiHandler;
        registerCompilersTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_compilers({maxResults: 200});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.compilers).toHaveLength(80);
        expect(parsed.leanMode).toBeUndefined();
        expect(parsed.compilers[0].instructionSet).toBe('amd64');
    });

    it('returns the catalog index when lean: true is set explicitly', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            compilers: [makeCompiler('g142'), makeCompiler('clang20')],
        } as unknown as ApiHandler;
        registerCompilersTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_compilers({lean: true});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.compilers).toEqual([
            {id: 'g142', name: 'G142'},
            {id: 'clang20', name: 'CLANG20'},
        ]);
        expect(parsed.leanMode).toBe(true);
        expect(parsed.hint).toBeUndefined();
    });

    it('filters by instructionSet before applying match', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            compilers: [
                makeCompiler('g142_amd64', 'c++', {instructionSet: 'amd64'}),
                makeCompiler('g142_arm', 'c++', {instructionSet: 'aarch64'}),
                makeCompiler('rustc', 'rust', {instructionSet: 'amd64'}),
            ],
        } as unknown as ApiHandler;
        registerCompilersTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_compilers({language: 'c++', instructionSet: 'amd64'});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.compilers.map((c: any) => c.id)).toEqual(['g142_amd64']);
    });

    it('instructionSet + latestPerMajor cleanly answers "newest x86-64 GCC"', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            compilers: [
                // amd64 entries — should appear
                makeCompiler('g142', 'c++', {
                    isSemVer: true,
                    semver: '14.2',
                    instructionSet: 'amd64',
                    releaseTrack: 'stable',
                }),
                makeCompiler('g161', 'c++', {
                    isSemVer: true,
                    semver: '16.1',
                    instructionSet: 'amd64',
                    releaseTrack: 'stable',
                }),
                // arm64 entries — should be filtered out
                makeCompiler('garm161', 'c++', {
                    isSemVer: true,
                    semver: '16.1',
                    instructionSet: 'aarch64',
                    releaseTrack: 'stable',
                }),
            ],
        } as unknown as ApiHandler;
        registerCompilersTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_compilers({
            language: 'c++',
            instructionSet: 'amd64',
            latestPerMajor: true,
        });
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.compilers.map((c: any) => c.id).sort()).toEqual(['g142', 'g161']);
    });

    it('latestPerMajor: distinct groups with the same arch+major do NOT compete (e.g. x86-64 gcc vs a mis-tagged HPPA gcc)', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            compilers: [
                makeCompiler('g161', 'c++', {
                    isSemVer: true,
                    semver: '16.1',
                    instructionSet: 'amd64',
                    releaseTrack: 'stable',
                    group: 'gcc86',
                }),
                // Same lang+arch+major as g161 but different group ⇒ both should survive.
                // (Guards against future re-introduction of mis-tagged cross-compilers
                // hijacking the canonical-arch family's slot.)
                makeCompiler('hppag1610', 'c++', {
                    isSemVer: true,
                    semver: '16.1.0',
                    instructionSet: 'amd64',
                    releaseTrack: 'stable',
                    group: 'gcchppa',
                }),
            ],
        } as unknown as ApiHandler;
        registerCompilersTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_compilers({latestPerMajor: true});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.compilers.map((c: any) => c.id).sort()).toEqual(['g161', 'hppag1610']);
    });

    it('latestPerMajor: stable compilers grouped by (instructionSet, major), newest per major wins', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            compilers: [
                makeCompiler('g141', 'c++', {
                    isSemVer: true,
                    semver: '14.1',
                    instructionSet: 'amd64',
                    releaseTrack: 'stable',
                }),
                makeCompiler('g142', 'c++', {
                    isSemVer: true,
                    semver: '14.2',
                    instructionSet: 'amd64',
                    releaseTrack: 'stable',
                }),
                makeCompiler('g152', 'c++', {
                    isSemVer: true,
                    semver: '15.2',
                    instructionSet: 'amd64',
                    releaseTrack: 'stable',
                }),
                makeCompiler('g161', 'c++', {
                    isSemVer: true,
                    semver: '16.1',
                    instructionSet: 'amd64',
                    releaseTrack: 'stable',
                }),
                makeCompiler('garm142', 'c++', {
                    isSemVer: true,
                    semver: '14.2',
                    instructionSet: 'aarch64',
                    releaseTrack: 'stable',
                }),
            ],
        } as unknown as ApiHandler;
        registerCompilersTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_compilers({latestPerMajor: true});
        const parsed = JSON.parse(result.content[0].text);
        const ids = parsed.compilers.map((c: any) => c.id).sort();
        // amd64: 14.2 (beats 14.1), 15.2, 16.1; aarch64: 14.2 (only entry).
        expect(ids).toEqual(['g142', 'g152', 'g161', 'garm142'].sort());
    });

    it('latestPerMajor: every nightly track is kept (no collapsing)', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            compilers: [
                makeCompiler('gsnapshot', 'c++', {
                    isSemVer: true,
                    semver: '(trunk)',
                    instructionSet: 'amd64',
                    releaseTrack: 'nightly',
                }),
                makeCompiler('nightly', 'rust', {
                    isSemVer: true,
                    semver: 'nightly',
                    instructionSet: 'amd64',
                    releaseTrack: 'nightly',
                }),
                makeCompiler('rustccggcc-master', 'rust', {
                    isSemVer: false,
                    semver: '',
                    instructionSet: 'amd64',
                    releaseTrack: 'nightly',
                }),
            ],
        } as unknown as ApiHandler;
        registerCompilersTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_compilers({latestPerMajor: true});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.compilers.map((c: any) => c.id).sort()).toEqual(
            ['gsnapshot', 'nightly', 'rustccggcc-master'].sort(),
        );
    });

    it('latestPerMajor: prerelease tracks (rust beta, dxc preview) are first-class', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            compilers: [
                makeCompiler('r1950', 'rust', {
                    isSemVer: true,
                    semver: '1.95.0',
                    instructionSet: 'amd64',
                    releaseTrack: 'stable',
                }),
                makeCompiler('beta', 'rust', {
                    isSemVer: true,
                    semver: 'beta',
                    instructionSet: 'amd64',
                    releaseTrack: 'prerelease',
                }),
                makeCompiler('dxc_preview', 'hlsl', {
                    isSemVer: true,
                    semver: '1.8.2306-preview',
                    instructionSet: 'amd64',
                    releaseTrack: 'prerelease',
                }),
            ],
        } as unknown as ApiHandler;
        registerCompilersTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_compilers({latestPerMajor: true});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.compilers.map((c: any) => c.id).sort()).toEqual(['beta', 'dxc_preview', 'r1950'].sort());
    });

    it('latestPerMajor: experimental compilers skipped by default with a hint', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            compilers: [
                makeCompiler('g142', 'c++', {
                    isSemVer: true,
                    semver: '14.2',
                    instructionSet: 'amd64',
                    releaseTrack: 'stable',
                }),
                makeCompiler('gcontracts-trunk', 'c++', {
                    isSemVer: true,
                    semver: '(contracts)',
                    instructionSet: 'amd64',
                    releaseTrack: 'experimental',
                }),
                makeCompiler('gmodules-trunk', 'c++', {
                    isSemVer: true,
                    semver: '(modules)',
                    instructionSet: 'amd64',
                    releaseTrack: 'experimental',
                }),
            ],
        } as unknown as ApiHandler;
        registerCompilersTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_compilers({latestPerMajor: true});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.compilers.map((c: any) => c.id)).toEqual(['g142']);
        expect(parsed.droppedExperimental).toBe(2);
        expect(parsed.latestHint).toMatch(/experimental/);
        expect(parsed.latestHint).toMatch(/includeExperimental/);
    });

    it('list_compilers full shape exposes supportsExecute / supportsBinary / supportsBinaryObject', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            compilers: [
                makeCompiler('g142', 'c++', {supportsExecute: true, supportsBinary: true, supportsBinaryObject: true}),
            ],
        } as unknown as ApiHandler;
        registerCompilersTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_compilers({});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.compilers[0].supportsExecute).toBe(true);
        expect(parsed.compilers[0].supportsBinary).toBe(true);
        expect(parsed.compilers[0].supportsBinaryObject).toBe(true);
    });

    it('latestPerMajor: includeExperimental: true brings the experimental forks back', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            compilers: [
                makeCompiler('g142', 'c++', {
                    isSemVer: true,
                    semver: '14.2',
                    instructionSet: 'amd64',
                    releaseTrack: 'stable',
                }),
                makeCompiler('gcontracts-trunk', 'c++', {
                    isSemVer: true,
                    semver: '(contracts)',
                    instructionSet: 'amd64',
                    releaseTrack: 'experimental',
                }),
            ],
        } as unknown as ApiHandler;
        registerCompilersTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_compilers({latestPerMajor: true, includeExperimental: true});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.compilers.map((c: any) => c.id).sort()).toEqual(['g142', 'gcontracts-trunk'].sort());
        expect(parsed.droppedExperimental).toBeUndefined();
        expect(parsed.latestHint).toBeUndefined();
    });
});

describe('MCP list_libraries tool', () => {
    function makeApiHandlerWithLibs(libs: {id: string; name: string}[]): ApiHandler {
        return {getLibrariesAsArray: () => libs} as unknown as ApiHandler;
    }

    it('filters libraries by match substring', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = makeApiHandlerWithLibs([
            {id: 'fmt', name: '{fmt}'},
            {id: 'boost', name: 'Boost'},
            {id: 'eigen', name: 'Eigen'},
        ]);
        registerLibrariesTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_libraries({language: 'c++', match: 'BOOST'});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.libraries.map((l: any) => l.id)).toEqual(['boost']);
        expect(parsed.total).toBe(1);
    });

    it('degrades to lean mode above the cap', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const libs = Array.from({length: 50}, (_, i) => ({id: `lib${i}`, name: `Library ${i}`, versions: ['1.0']}));
        const apiHandler = makeApiHandlerWithLibs(libs as any);
        registerLibrariesTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_libraries({language: 'c++'});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.libraries).toHaveLength(50);
        expect(parsed.total).toBe(50);
        expect(parsed.leanMode).toBe(true);
        expect(parsed.libraries[0]).toEqual({id: 'lib0', name: 'Library 0'});
        expect(parsed.libraries[0].versions).toBeUndefined();
        expect(parsed.hint).toMatch(/exact id/);
    });

    it('returns the catalog index when lean: true is set explicitly', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const libs = Array.from({length: 5}, (_, i) => ({id: `lib${i}`, name: `Library ${i}`, versions: ['1.0']}));
        const apiHandler = makeApiHandlerWithLibs(libs as any);
        registerLibrariesTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_libraries({language: 'c++', lean: true});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.libraries).toHaveLength(5);
        expect(parsed.leanMode).toBe(true);
        expect(parsed.libraries[0]).toEqual({id: 'lib0', name: 'Library 0'});
        expect(parsed.libraries[0].versions).toBeUndefined();
        expect(parsed.hint).toBeUndefined();
    });

    it('match also searches version strings (so "boost 1.88" finds the right library)', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            getLibrariesAsArray: () => [
                {
                    id: 'boost',
                    name: 'Boost',
                    versions: [
                        {id: '187', version: '1.87.0'},
                        {id: '188', version: '1.88.0'},
                    ],
                },
                {id: 'fmt', name: '{fmt}', versions: [{id: '1100', version: '11.0.0'}]},
                {id: 'eigen', name: 'Eigen', versions: [{id: '340', version: '3.4.0'}]},
            ],
        } as unknown as ApiHandler;
        registerLibrariesTool(fakeServer, apiHandler);

        // The "natural" LLM query: combine the library family name with the desired
        // version. Pre-fix this returned [] because match only saw {id, name}.
        const result = await toolHandlers.list_libraries({language: 'c++', match: 'boost 1.88'});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.libraries.map((l: any) => l.id)).toEqual(['boost']);
        // The full library is returned (with all its versions) so the caller can
        // see the matching version's id to pass into compile.
        expect(parsed.libraries[0].versions).toHaveLength(2);
    });

    it('match against a version id ("188") also works', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            getLibrariesAsArray: () => [
                {id: 'boost', name: 'Boost', versions: [{id: '188', version: '1.88.0'}]},
                {id: 'fmt', name: '{fmt}', versions: [{id: '1100', version: '11.0.0'}]},
            ],
        } as unknown as ApiHandler;
        registerLibrariesTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_libraries({language: 'c++', match: '188'});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.libraries.map((l: any) => l.id)).toEqual(['boost']);
    });

    it('returns a structured isError response when getLibrariesAsArray throws', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            getLibrariesAsArray: () => {
                throw new Error('options not loaded yet');
            },
        } as unknown as ApiHandler;
        registerLibrariesTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_libraries({language: 'c++'});
        expect(result.isError).toBe(true);
        expect(result.content[0].text).toMatch(/not available/i);
    });
});

describe('MCP compile tool', () => {
    type ExecResult = {code: number; stdout: string[]; stderr: string[]; didExecute: boolean};

    type BuildResultShape = {code: number; stdout: string[]; stderr: string[]};

    // Most compile tests don't exercise the apiHandler paths (default-compiler resolution
    // or library-version normalisation), so a stub that returns no languages / no
    // libraries is enough. Tests that DO exercise those paths build their own.
    const fakeApiForCompile = {
        getDefaultCompilerFor: () => undefined,
        getLibrariesAsArray: () => [],
    } as unknown as ApiHandler;

    function makeCompileHandler(
        asm: (string | ParsedAsmResultLine)[],
        stdout: string[] = [],
        stderr: string[] = [],
        execResult?: ExecResult,
        topLevelCode = 0,
        buildResult?: BuildResultShape,
    ): CompileHandler {
        const fakeBaseCompiler = {
            getDefaultFilters: () => ({}),
            getRemote: () => false,
            // Stands in for a compiler that supports both binary modes: nothing gets dropped.
            fixFiltersForCompiler: () => {},
            compile: vi.fn().mockResolvedValue({
                code: topLevelCode,
                asm: asm.map(line => (typeof line === 'string' ? {text: line} : line)),
                stdout: stdout.map(text => ({text})),
                stderr: stderr.map(text => ({text})),
                execResult: execResult && {
                    code: execResult.code,
                    stdout: execResult.stdout.map(text => ({text})),
                    stderr: execResult.stderr.map(text => ({text})),
                    didExecute: execResult.didExecute,
                },
                buildResult: buildResult && {
                    code: buildResult.code,
                    stdout: buildResult.stdout.map(text => ({text})),
                    stderr: buildResult.stderr.map(text => ({text})),
                },
            }),
        };
        return {
            findCompiler: () => fakeBaseCompiler,
            compileHere: (compiler: typeof fakeBaseCompiler, r: any, files: unknown, onWaiting?: unknown) =>
                compiler.compile(
                    r.source,
                    r.options,
                    r.backendOptions,
                    r.filters,
                    r.bypassCache,
                    r.tools,
                    r.executeParameters,
                    r.libraries,
                    files,
                    onWaiting,
                ),
        } as unknown as CompileHandler;
    }

    it('reports progress while a long compile waits, to a client that asked for it', async () => {
        vi.useFakeTimers();
        try {
            const {fakeServer, toolHandlers} = makeFakeServer();
            const compileHandler = makeCompileHandler([]);
            const compiler = compileHandler.findCompiler('c++', 'g142') as any;
            let finish!: () => void;
            compiler.compile.mockImplementation(async (...args: any[]) => {
                const onWaiting = args[9];
                onWaiting(listener => listener({state: 'waiting-for-host', queueDepth: 2}));
                await new Promise<void>(resolve => {
                    finish = resolve;
                });
                return {code: 0, asm: [], stdout: [], stderr: []};
            });
            registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);
            const sendNotification = vi.fn().mockResolvedValue(undefined);

            const call = toolHandlers.compile(
                {source: 'x', language: 'c++', compiler: 'g142'},
                {_meta: {progressToken: 't'}, sendNotification},
            );
            await vi.advanceTimersByTimeAsync(25_000);
            finish();
            await call;
            await vi.advanceTimersByTimeAsync(25_000);

            expect(sendNotification.mock.calls.map(([n]) => n)).toEqual([
                {
                    method: 'notifications/progress',
                    params: {progressToken: 't', progress: 10, message: 'Waiting for a host to run on, 2 queued'},
                },
                {
                    method: 'notifications/progress',
                    params: {progressToken: 't', progress: 20, message: 'Waiting for a host to run on, 2 queued'},
                },
            ]);
        } finally {
            vi.useRealTimers();
        }
    });

    it('returns full output below caps without truncation markers', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const compileHandler = makeCompileHandler(['mov rax, 1', 'ret'], ['hi'], []);
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        const result = await toolHandlers.compile({source: 'x', language: 'c++', compiler: 'g142'});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.asm).toBe('mov rax, 1\nret');
        expect(parsed.asmTruncated).toBeUndefined();
        expect(parsed.asmTotalLines).toBeUndefined();
        expect(parsed.hint).toBeUndefined();
    });

    it('truncates assembly above maxAsmLines and reports total', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const lines = Array.from({length: 1200}, (_, i) => `line${i}`);
        const compileHandler = makeCompileHandler(lines);
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        const result = await toolHandlers.compile({source: 'x', language: 'c++', compiler: 'g142'});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.asm.split('\n')).toHaveLength(500);
        expect(parsed.asmTruncated).toBe(true);
        expect(parsed.asmTotalLines).toBe(1200);
        expect(parsed.hint).toMatch(/maxAsmLines/);
    });

    it('honours an explicit maxAsmLines override', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const lines = Array.from({length: 1200}, (_, i) => `line${i}`);
        const compileHandler = makeCompileHandler(lines);
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        const result = await toolHandlers.compile({
            source: 'x',
            language: 'c++',
            compiler: 'g142',
            maxAsmLines: 2000,
        });
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.asm.split('\n')).toHaveLength(1200);
        expect(parsed.asmTruncated).toBeUndefined();
    });

    it('surfaces buildResult.stdout/stderr so execute-mode build failures are not silent', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        // Mirror the shape base-compiler returns when execute=true and the build fails:
        // top-level stderr is the generic "Build failed" wrapper, and the actual diagnostic
        // is on buildResult.
        const compileHandler = makeCompileHandler([], [], ['Build failed'], undefined, -1, {
            code: 1,
            stdout: [],
            stderr: ["error: 'foo' was not declared in this scope"],
        });
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        const result = await toolHandlers.compile({
            source: 'x',
            language: 'c++',
            compiler: 'g142',
            execute: true,
        });
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.code).toBe(-1);
        expect(parsed.stderr).toBe('Build failed');
        expect(parsed.buildResult.code).toBe(1);
        expect(parsed.buildResult.stderr).toMatch(/not declared in this scope/);
    });

    it('truncates buildResult streams and sets the hint', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const longStderr = Array.from({length: 250}, (_, i) => `err${i}`);
        const compileHandler = makeCompileHandler([], [], ['Build failed'], undefined, -1, {
            code: 1,
            stdout: [],
            stderr: longStderr,
        });
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        const result = await toolHandlers.compile({
            source: 'x',
            language: 'c++',
            compiler: 'g142',
            execute: true,
        });
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.buildResult.stderrTruncated).toBe(true);
        expect(parsed.buildResult.stderrTotalLines).toBe(250);
        expect(parsed.hint).toMatch(/maxStderrLines/);
    });

    it('sets the hint when only execResult output is truncated', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const execStdout = Array.from({length: 250}, (_, i) => `out${i}`);
        const compileHandler = makeCompileHandler([], [], [], {
            code: 0,
            stdout: execStdout,
            stderr: [],
            didExecute: true,
        });
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        const result = await toolHandlers.compile({source: 'x', language: 'c++', compiler: 'g142', execute: true});
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.execResult.stdoutTruncated).toBe(true);
        expect(parsed.execResult.stdoutTotalLines).toBe(250);
        expect(parsed.hint).toMatch(/maxStdoutLines/);
    });

    it('resolves the language default compiler when none is given', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const compileHandler = makeCompileHandler(['ret']);
        const findCompilerSpy = vi.spyOn(compileHandler, 'findCompiler');
        const apiHandler = {
            getDefaultCompilerFor: () => 'g161',
            getLibrariesAsArray: () => [],
        } as unknown as ApiHandler;
        registerCompileTool(fakeServer, compileHandler, apiHandler);

        const result = await toolHandlers.compile({source: 'x', language: 'c++'});
        expect(result.isError).toBeUndefined();
        expect(findCompilerSpy).toHaveBeenCalledWith('c++', 'g161');
    });

    it('errors clearly when no compiler is given and no default exists', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const compileHandler = makeCompileHandler(['ret']);
        const apiHandler = {
            getDefaultCompilerFor: () => undefined,
            getLibrariesAsArray: () => [],
        } as unknown as ApiHandler;
        registerCompileTool(fakeServer, compileHandler, apiHandler);

        const result = await toolHandlers.compile({source: 'x', language: 'wat'});
        expect(result.isError).toBe(true);
        expect(result.content[0].text).toMatch(/No compiler specified.*language "wat"/);
    });

    it('normalises a human library version (1.88.0) to its id (188) and reaches baseCompiler.compile', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const compileHandler = makeCompileHandler(['ret']);
        // findCompiler returns the same fakeBaseCompiler each call; spy on its compile().
        const baseCompiler = compileHandler.findCompiler('c++' as any, 'g161');
        const compileSpy = vi.spyOn(baseCompiler!, 'compile');
        const apiHandler = {
            getDefaultCompilerFor: () => 'g161',
            getLibrariesAsArray: () => [{id: 'boost', versions: [{id: '188', version: '1.88.0'}]}],
        } as unknown as ApiHandler;
        registerCompileTool(fakeServer, compileHandler, apiHandler);

        const result = await toolHandlers.compile({
            source: 'x',
            language: 'c++',
            libraries: [{id: 'boost', version: '1.88.0'}],
        });
        expect(result.isError).toBeUndefined();
        // The 8th positional arg of baseCompiler.compile(...) is parsed libraries;
        // human "1.88.0" should have been normalised to id "188" before reaching it.
        const passedLibraries = compileSpy.mock.calls[0][7];
        expect(passedLibraries).toEqual([{id: 'boost', version: '188'}]);
    });

    it("compiles a downstream on the first compiler's hand-off, with its libraries and options", async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const compileHandler = makeCompileHandler(['ret']);
        const findCompilerSpy = vi.spyOn(compileHandler, 'findCompiler');
        const baseCompiler = compileHandler.findCompiler('cpp2_cppfront' as any, 'cppfront_trunk');
        const compileSpy = vi.spyOn(baseCompiler!, 'compile');
        Object.assign(baseCompiler!, {
            lang: {id: 'c++'},
            getInfo: () => ({
                handoffLanguage: 'c++',
                handoffLibraries: [{id: 'cpp2util', version: 'trunk'}],
                handoffOptions: '-std=c++20',
            }),
            getHandoffLanguage: () => 'c++',
        });
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        const result = await toolHandlers.compile({
            source: 'main: () = {}',
            language: 'cpp2_cppfront',
            compiler: 'cppfront_trunk',
            files: [{filename: 'a.h', contents: 'a'}],
            downstream: {compiler: 'g161'},
        });
        expect(result.isError).toBeUndefined();
        expect(findCompilerSpy).toHaveBeenLastCalledWith('c++', 'g161');
        const [source, options, backendOptions, , , , , libraries] = compileSpy.mock.calls[0];
        expect([source, options, libraries]).toEqual(['', ['-std=c++20'], [{id: 'cpp2util', version: 'trunk'}]]);
        expect(compileSpy.mock.calls[0][8]).toEqual([]);
        expect(backendOptions.upstream).toMatchObject({
            compiler: 'cppfront_trunk',
            lang: 'cpp2_cppfront',
            source: 'main: () = {}',
            files: [{filename: 'a.h', contents: 'a'}],
        });
    });

    it('refuses two files with the same name', () => {
        const [a, b] = ['a.h', 'b.h'].map(filename => ({filename, contents: ''}));
        expect(filesSchema.safeParse([a, b]).success).toBe(true);
        expect(filesSchema.safeParse([a, b, a]).success).toBe(false);
    });

    it('puts the other files beside the source', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const compileHandler = makeCompileHandler(['ret']);
        const compileSpy = vi.spyOn(compileHandler.findCompiler('c++' as any, 'g161')!, 'compile');
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        const files = [{filename: 'a.h', contents: 'a'}];
        await toolHandlers.compile({source: 'x', language: 'c++', compiler: 'g161', files});
        expect(compileSpy.mock.calls[0][8]).toEqual(files);
    });

    it("refuses a downstream for a compiler that doesn't hand on its output", async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const compileHandler = makeCompileHandler(['ret']);
        Object.assign(compileHandler.findCompiler('c++' as any, 'g161')!, {getInfo: () => ({})});
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        const result = await toolHandlers.compile({source: 'x', language: 'c++', compiler: 'g161', downstream: {}});
        expect(result.isError).toBe(true);
        expect(result.content[0].text).toMatch(/handoffLanguage/);
    });

    describe('benchmark mode', () => {
        const benchmarkApi = {
            languages: {'c++': {supportsBenchmark: true}, c: {}},
            getDefaultCompilerFor: () => 'g161',
            getLibrariesAsArray: () => [
                {
                    id: 'benchmark',
                    versions: [
                        {id: '162', version: '1.6.2'},
                        {id: '191', version: '1.9.1'},
                    ],
                },
            ],
        } as unknown as ApiHandler;

        // What Google Benchmark writes with repetitions and aggregates only, plus the CPU model the server adds.
        const benchmarkJson = {
            context: {ce_cpu_model: 'Test CPU', num_cpus: 4, library_build_type: 'release'},
            benchmarks: [
                {
                    name: 'Noop_median',
                    run_name: 'Noop',
                    run_type: 'aggregate',
                    aggregate_name: 'median',
                    cpu_time: 0.5,
                    real_time: 0.5,
                    time_unit: 'ns',
                },
                {
                    name: 'BM_fast_median',
                    run_name: 'BM_fast',
                    run_type: 'aggregate',
                    aggregate_name: 'median',
                    cpu_time: 0.6,
                    real_time: 0.6,
                    time_unit: 'ns',
                },
                {
                    name: 'BM_sort_median',
                    run_name: 'BM_sort',
                    run_type: 'aggregate',
                    aggregate_name: 'median',
                    cpu_time: 1.23456,
                    real_time: 1.3,
                    time_unit: 'us',
                    items_per_second: 1000,
                },
                {
                    name: 'BM_sort_stddev',
                    run_name: 'BM_sort',
                    run_type: 'aggregate',
                    aggregate_name: 'stddev',
                    cpu_time: 0.01,
                    real_time: 0.02,
                    time_unit: 'us',
                },
            ],
        };

        function benchmarkResult(json: unknown, extra: Record<string, unknown> = {}) {
            return {
                code: 0,
                didExecute: true,
                asm: [],
                stdout: [],
                stderr: [],
                artifacts: [
                    {
                        type: 'googlebenchmarkjson',
                        name: 'benchmark.json',
                        title: 'Google Benchmark results',
                        content: Buffer.from(JSON.stringify(json)).toString('base64'),
                    },
                ],
                ...extra,
            };
        }

        it('asks for what the benchmark pane asks for', async () => {
            const {fakeServer, toolHandlers} = makeFakeServer();
            const compileHandler = makeCompileHandler([]);
            const compileSpy = vi.spyOn(compileHandler.findCompiler('c++' as any, 'g161')!, 'compile');
            registerCompileTool(fakeServer, compileHandler, benchmarkApi);

            const result = await toolHandlers.compile({source: 'x', language: 'c++', options: '-O2', benchmark: true});
            expect(result.isError).toBeUndefined();
            const [, , backendOptions, , , , executeParameters, libraries] = compileSpy.mock.calls[0];
            expect(backendOptions).toMatchObject({executorRequest: true});
            expect(executeParameters.runtimeTools).toEqual([{name: 'googlebenchmark', options: []}]);
            expect(executeParameters.args).toEqual([
                '--benchmark_repetitions=5',
                '--benchmark_min_time=0.1',
                '--benchmark_report_aggregates_only=true',
            ]);
            expect(libraries).toEqual([{id: 'benchmark', version: '162', buildType: 'Release'}]);
        });

        it('keeps the caller arguments and library version, but links Release as the pane does', async () => {
            const {fakeServer, toolHandlers} = makeFakeServer();
            const compileHandler = makeCompileHandler([]);
            const compileSpy = vi.spyOn(compileHandler.findCompiler('c++' as any, 'g161')!, 'compile');
            registerCompileTool(fakeServer, compileHandler, benchmarkApi);

            await toolHandlers.compile({
                source: 'x',
                language: 'c++',
                benchmark: true,
                executeArgs: '--benchmark_filter=BM_sort',
                libraries: [{id: 'benchmark', version: '1.9.1', buildType: 'Debug'}],
            });
            const [, , , , , , executeParameters, libraries] = compileSpy.mock.calls[0];
            expect(executeParameters.args).toEqual(['--benchmark_filter=BM_sort']);
            expect(libraries).toEqual([{id: 'benchmark', version: '191', buildType: 'Release'}]);
        });

        it('passes executeArgs to a plain execute, splitting them as the executor pane does', async () => {
            const {fakeServer, toolHandlers} = makeFakeServer();
            const compileHandler = makeCompileHandler([]);
            const compileSpy = vi.spyOn(compileHandler.findCompiler('c++' as any, 'g161')!, 'compile');
            registerCompileTool(fakeServer, compileHandler, benchmarkApi);

            await toolHandlers.compile({source: 'x', language: 'c++', execute: true, executeArgs: '"a b" c'});
            const [, , backendOptions, , , , executeParameters, libraries] = compileSpy.mock.calls[0];
            expect(backendOptions).toMatchObject({executorRequest: true});
            expect(executeParameters.args).toEqual(['a b', 'c']);
            expect(executeParameters.runtimeTools).toEqual([]);
            expect(libraries).toEqual([]);
        });

        it('refuses a language without Google Benchmark, and executeArgs with nothing to run', async () => {
            const {fakeServer, toolHandlers} = makeFakeServer();
            const compileHandler = makeCompileHandler([]);
            const compileSpy = vi.spyOn(compileHandler.findCompiler('c' as any, 'g161')!, 'compile');
            registerCompileTool(fakeServer, compileHandler, benchmarkApi);

            const inC = await toolHandlers.compile({source: 'x', language: 'c', benchmark: true});
            expect(inC.isError).toBe(true);
            expect(inC.content[0].text).toMatch(/Language "c" has no benchmark mode/);
            const argsOnly = await toolHandlers.compile({source: 'x', language: 'c++', executeArgs: '-v'});
            expect(argsOnly.isError).toBe(true);
            expect(compileSpy).not.toHaveBeenCalled();
        });

        it('returns the decoded results and the pane warnings', async () => {
            const {fakeServer, toolHandlers} = makeFakeServer();
            const compileHandler = makeCompileHandler([]);
            vi.spyOn(compileHandler.findCompiler('c++' as any, 'g161')!, 'compile').mockResolvedValue(
                benchmarkResult(benchmarkJson) as any,
            );
            registerCompileTool(fakeServer, compileHandler, benchmarkApi);

            const result = await toolHandlers.compile({source: 'x', language: 'c++', benchmark: true});
            const parsed = JSON.parse(result.content[0].text);
            expect(parsed.benchmark).toEqual({
                cpuModel: 'Test CPU',
                numCpus: 4,
                libraryBuildType: 'release',
                results: [
                    {name: 'Noop', cpuTimeNs: 0.5, realTimeNs: 0.5},
                    {name: 'BM_fast', cpuTimeNs: 0.6, realTimeNs: 0.6},
                    {
                        name: 'BM_sort',
                        cpuTimeNs: 1235,
                        realTimeNs: 1300,
                        cpuStddevNs: 10,
                        realStddevNs: 20,
                        counters: {items_per_second: 1000},
                    },
                ],
            });
            expect(parsed.warnings).toHaveLength(2);
            expect(parsed.warnings[0]).toMatch(/no optimisation flag/);
            expect(parsed.warnings[1]).toMatch(/optimised away: BM_fast\./);
        });

        it('says when a run timed out before any benchmark finished', async () => {
            const {fakeServer, toolHandlers} = makeFakeServer();
            const compileHandler = makeCompileHandler([]);
            vi.spyOn(compileHandler.findCompiler('c++' as any, 'g161')!, 'compile').mockResolvedValue({
                code: -1,
                didExecute: true,
                timedOut: true,
                asm: [],
                stdout: [],
                stderr: [],
            } as any);
            registerCompileTool(fakeServer, compileHandler, benchmarkApi);

            const result = await toolHandlers.compile({source: 'x', language: 'c++', options: '-O3', benchmark: true});
            const parsed = JSON.parse(result.content[0].text);
            expect(parsed.benchmark).toBeUndefined();
            expect(parsed.warnings).toEqual([expect.stringMatching(/ran out of time before any benchmark finished/)]);
        });
    });

    it('passes the binary filters through to the compiler', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const compileHandler = makeCompileHandler(['ret']);
        const baseCompiler = compileHandler.findCompiler('c++' as any, 'g161');
        const compileSpy = vi.spyOn(baseCompiler!, 'compile');
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        const result = await toolHandlers.compile({
            source: 'x',
            language: 'c++',
            compiler: 'g161',
            filters: {binary: true, binaryObject: true},
        });
        expect(result.isError).toBeUndefined();
        // The 4th positional arg of baseCompiler.compile(...) is the parsed filters.
        expect(compileSpy.mock.calls[0][3]).toMatchObject({binary: true, binaryObject: true});
    });

    it('renders addresses and opcode bytes for disassembled lines, leaving relocations alone', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const compileHandler = makeCompileHandler([
            {text: 'square(int):'},
            {text: ' imul   edi,edi', address: 0x401106, opcodes: ['0f', 'af', 'ff']},
            {text: ' call   foo', address: 0x401109, opcodes: ['e8', '00', '00', '00', '00']},
            {text: '   R_X86_64_PLT32 foo-0x4', address: 0x40110a},
            {text: ' ret', address: 0x40110e, opcodes: ['c3']},
        ]);
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        const result = await toolHandlers.compile({
            source: 'x',
            language: 'c++',
            compiler: 'g161',
            filters: {binary: true},
        });
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed.asm).toBe(
            [
                'square(int):',
                '401106: 0f af ff  imul   edi,edi',
                '401109: e8 00 00 00 00  call   foo',
                '   R_X86_64_PLT32 foo-0x4',
                '40110e: c3  ret',
            ].join('\n'),
        );
    });

    it('leaves addressed lines alone when no binary filter is in effect', async () => {
        // Vyper's ordinary output carries a pc and the mnemonic as "opcodes" on every line.
        const {fakeServer, toolHandlers} = makeFakeServer();
        const compileHandler = makeCompileHandler([{text: 'PUSH1 0x80', address: 0, opcodes: ['PUSH1']}]);
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        const result = await toolHandlers.compile({source: 'x', language: 'vyper', compiler: 'vyper'});
        expect(JSON.parse(result.content[0].text).asm).toBe('PUSH1 0x80');
    });

    it('formats disassembly when the compiler forces binary mode on unasked', async () => {
        // TinyGo always produces a binary.
        const {fakeServer, toolHandlers} = makeFakeServer();
        const compileHandler = makeCompileHandler([{text: ' ret', address: 0x10, opcodes: ['c3']}]);
        const baseCompiler = compileHandler.findCompiler('go' as any, 'tinygo');
        vi.spyOn(baseCompiler!, 'fixFiltersForCompiler').mockImplementation(filters => {
            filters.binary = true;
        });
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        const result = await toolHandlers.compile({source: 'x', language: 'go', compiler: 'tinygo'});
        expect(JSON.parse(result.content[0].text).asm).toBe('10: c3  ret');
    });

    it.each([
        ['binary', 'supportsBinary'],
        ['binaryObject', 'supportsBinaryObject'],
    ])('errors rather than silently ignoring filters.%s when the compiler drops it', async (filter, flag) => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const compileHandler = makeCompileHandler(['ret']);
        const baseCompiler = compileHandler.findCompiler('c++' as any, 'g161');
        const compileSpy = vi.spyOn(baseCompiler!, 'compile');
        vi.spyOn(baseCompiler!, 'fixFiltersForCompiler').mockImplementation(filters => {
            delete filters.binary;
            delete filters.binaryObject;
        });
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        const result = await toolHandlers.compile({
            source: 'x',
            language: 'c++',
            compiler: 'g161',
            filters: {[filter]: true},
        });
        expect(result.isError).toBe(true);
        expect(result.content[0].text).toContain(`cannot produce filters.${filter} output`);
        expect(result.content[0].text).toContain(flag);
        expect(compileSpy).not.toHaveBeenCalled();
    });

    it('errors on filters.binary for a compiler class that forces it off despite its config', async () => {
        // llvm-mos sets supportsBinary=true (so it can execute) but its class always turns binary off.
        const {fakeServer, toolHandlers} = makeFakeServer();
        const compileHandler = makeCompileHandler(['rts']);
        const baseCompiler = compileHandler.findCompiler('c' as any, 'mos-c64-trunk');
        vi.spyOn(baseCompiler!, 'fixFiltersForCompiler').mockImplementation(filters => {
            filters.binary = false;
        });
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        const result = await toolHandlers.compile({
            source: 'x',
            language: 'c',
            compiler: 'mos-c64-trunk',
            filters: {binary: true},
        });
        expect(result.isError).toBe(true);
    });

    it('probes the filters with the arguments and compiler options the compile will get', async () => {
        // a compiler class may pick its output from the arguments, as Mach does from -t
        const {fakeServer, toolHandlers} = makeFakeServer();
        const compileHandler = makeCompileHandler(['ret']);
        const baseCompiler = compileHandler.findCompiler('c++' as any, 'g161');
        const fixFilters = vi.spyOn(baseCompiler!, 'fixFiltersForCompiler');
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        await toolHandlers.compile({source: 'x', language: 'c++', compiler: 'g161', options: '-O2 -t "a b"'});
        expect(fixFilters.mock.calls[0].slice(1)).toEqual([['-O2', '-t', 'a b'], [], {executorRequest: false}]);
    });

    it('blames the options, not the compiler, when they turn a binary filter off', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const compileHandler = makeCompileHandler(['ret']);
        const baseCompiler = compileHandler.findCompiler('c++' as any, 'g161');
        const compileSpy = vi.spyOn(baseCompiler!, 'compile');
        // as BaseCompiler does for C and C++
        vi.spyOn(baseCompiler!, 'fixFiltersForCompiler').mockImplementation((filters, options) => {
            if (options.includes('-E')) filters.binary = false;
        });
        registerCompileTool(fakeServer, compileHandler, fakeApiForCompile);

        const result = await toolHandlers.compile({
            source: 'x',
            language: 'c++',
            compiler: 'g161',
            options: '-E',
            filters: {binary: true},
        });
        expect(result.isError).toBe(true);
        expect(result.content[0].text).toContain('The options turn filters.binary off for compiler "g161"');
        expect(compileSpy).not.toHaveBeenCalled();
    });

    it('errors clearly on an unknown library version (neither id nor human form)', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const compileHandler = makeCompileHandler(['ret']);
        const apiHandler = {
            getDefaultCompilerFor: () => 'g161',
            getLibrariesAsArray: () => [
                {
                    id: 'boost',
                    versions: [
                        {id: '188', version: '1.88.0'},
                        {id: '189', version: '1.89.0'},
                    ],
                },
            ],
        } as unknown as ApiHandler;
        registerCompileTool(fakeServer, compileHandler, apiHandler);

        const result = await toolHandlers.compile({
            source: 'x',
            language: 'c++',
            libraries: [{id: 'boost', version: 'banana'}],
        });
        expect(result.isError).toBe(true);
        expect(result.content[0].text).toMatch(/Version "banana" not found/);
        expect(result.content[0].text).toMatch(/188 \(1\.88\.0\)/);
    });
});

describe('MCP build_project tool', () => {
    const line = (text: string) => ({text});
    const api = {getDefaultCompilerFor: () => 'g161', getLibrariesAsArray: () => []} as unknown as ApiHandler;
    const project = {
        buildSystem: 'cmake',
        language: 'c++',
        files: [
            {filename: 'main.cpp', contents: 'int main() {}'},
            {filename: 'CMakeLists.txt', contents: 'project(p)'},
        ],
    };

    async function build(args: object, result: object = {code: 0, stdout: [], stderr: []}) {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const buildHere = vi.fn().mockResolvedValue(result);
        const compileHandler = {findCompiler: () => ({}), buildHere} as unknown as CompileHandler;
        registerBuildProjectTool(fakeServer, compileHandler, api);
        const response = await toolHandlers.build_project({...project, ...args});
        return {buildHere, response, output: response.isError ? undefined : JSON.parse(response.content[0].text)};
    }

    it('builds the manifest with the other files, and returns each step and the disassembly', async () => {
        const {buildHere, output} = await build(
            {options: '-O2', buildSystemArgs: '-DA=1', outputFilename: 'prog', maxStdoutLines: 1},
            {
                code: 0,
                stdout: [],
                stderr: [],
                buildsteps: [
                    {step: 'cmake', code: 0, stdout: [line('one'), line('two')], stderr: []},
                    {step: 'build', code: 0, stdout: [], stderr: [line('warning')]},
                ],
                result: {code: 0, asm: [{text: '        ret', address: 16, opcodes: ['c3']}]},
            },
        );
        const [buildSystem, , request, files] = buildHere.mock.calls[0];
        expect(buildSystem.id).toBe('cmake');
        expect(request).toMatchObject({
            source: 'project(p)',
            options: ['-O2'],
            backendOptions: {buildSystemArgs: '-DA=1', customOutputFilename: 'prog', skipAsm: false},
            filters: {execute: false},
        });
        expect(files).toEqual([project.files[0]]);
        expect(output).toMatchObject({
            code: 0,
            steps: [
                {step: 'cmake', code: 0, stdout: 'one', stdoutTruncated: true, stdoutTotalLines: 2},
                {step: 'build', code: 0, stderr: 'warning'},
            ],
            asm: '10: c3  ret',
            hint: expect.stringContaining('maxStdoutLines'),
        });
    });

    it('returns the exit code of a failed step', async () => {
        const {output} = await build(
            {},
            {
                code: 0,
                stdout: [],
                stderr: [],
                buildsteps: [{step: 'cmake', code: 1, stdout: [], stderr: [line('bad')]}],
                result: {code: 1, asm: '<CMake configure step failed>'},
            },
        );
        expect(output).toMatchObject({code: 1, asm: '<CMake configure step failed>', steps: [{stderr: 'bad'}]});
    });

    it('runs what was built when asked', async () => {
        const {buildHere, output} = await build(
            {execute: true, stdin: 'in', executeArgs: 'a b'},
            {
                code: 0,
                stdout: [],
                stderr: [],
                didExecute: true,
                execResult: {code: 3, stdout: [line('out')], stderr: []},
            },
        );
        expect(buildHere.mock.calls[0][2]).toMatchObject({
            backendOptions: {skipAsm: true},
            filters: {execute: true},
            executeParameters: {args: ['a', 'b'], stdin: 'in'},
        });
        expect(output.execResult).toEqual({code: 3, stdout: 'out', stderr: '', didExecute: true});
    });

    it.each([
        ['no manifest', {files: [project.files[0]]}, 'CMakeLists.txt'],
        ['a language the build system has no use for', {buildSystem: 'cargo'}, 'It builds rust'],
        ['arguments for a program that is not run', {executeArgs: 'x'}, 'executeArgs needs execute'],
        ['an output file outside the project', {outputFilename: '../../x'}, 'Invalid filename'],
    ])('refuses %s', async (_what, args, message) => {
        const {buildHere, response} = await build(args);
        expect(response.isError).toBe(true);
        expect(response.content[0].text).toContain(message);
        expect(buildHere).not.toHaveBeenCalled();
    });
});

describe('MCP compiler tools', () => {
    const api = {
        getDefaultCompilerFor: () => 'g161',
        getLibrariesAsArray: () => [],
        getToolsAsArray: () => [
            {id: 'tidy', name: 'clang-tidy', type: 'independent', allowStdin: false, stdinHint: 'disabled'},
            {id: 'query', name: 'clang-query', type: 'independent', allowStdin: true, stdinHint: 'Query commands'},
            {id: 'readelf', name: 'readelf', type: 'postcompilation', allowStdin: false, stdinHint: 'disabled'},
            {id: 'excluded', name: 'excluded', type: 'postcompilation', allowStdin: true},
        ],
    } as unknown as ApiHandler;

    async function call(
        name: string,
        args: object,
        result: object = {},
        tools: object = {tidy: {}, query: {}, readelf: {}},
    ) {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const run = vi.fn().mockResolvedValue({code: 0, stdout: [], stderr: [], asm: [], ...result});
        const compiler = {
            getInfo: () => ({id: 'g161', lang: 'c++', tools}),
            getDefaultFilters: () => ({}),
            fixFiltersForCompiler: () => {},
        };
        const compileHandler = {
            findCompiler: () => compiler,
            compileHere: run,
            buildHere: run,
        } as unknown as CompileHandler;
        registerToolsTool(fakeServer, compileHandler, api);
        registerCompileTool(fakeServer, compileHandler, api);
        registerBuildProjectTool(fakeServer, compileHandler, api);
        const response = await toolHandlers[name]({language: 'c++', ...args}, {});
        const {text} = response.content[0];
        return {
            run,
            error: response.isError ? text : undefined,
            output: response.isError ? undefined : JSON.parse(text),
        };
    }

    it("lists a compiler's own tools", async () => {
        const {output} = await call('list_tools', {});
        expect(output).toEqual({
            compiler: 'g161',
            tools: [
                {id: 'tidy', name: 'clang-tidy', takesStdin: false, compileOnly: true},
                {
                    id: 'query',
                    name: 'clang-query',
                    takesStdin: true,
                    stdinHint: 'Query commands',
                    compileOnly: true,
                },
                {id: 'readelf', name: 'readelf', takesStdin: false},
            ],
        });
    });

    it('lists the tools of a compiler on another server, which are only ids', async () => {
        const {output} = await call('list_tools', {}, {}, ['readelf', 'elsewhere']);
        expect(output.tools).toEqual([{id: 'readelf', name: 'readelf', takesStdin: false}, {id: 'elsewhere'}]);
    });

    it('runs tools with a compile, and returns their capped output and suggested source', async () => {
        const {run, output} = await call(
            'compile',
            {source: 'int *f(){return 0;}', tools: [{id: 'tidy', args: '--fix "--checks=a b"'}], maxStdoutLines: 1},
            {
                tools: [
                    {
                        id: 'tidy',
                        code: 1,
                        stdout: [{text: 'one'}, {text: 'two'}],
                        stderr: [],
                        sourcechanged: true,
                        newsource: 'int *f(){return nullptr;}',
                    },
                ],
            },
        );
        expect(run.mock.calls[0][1].tools).toEqual([{id: 'tidy', args: ['--fix', '--checks=a b'], stdin: ''}]);
        expect(output.tools).toEqual([
            {
                id: 'tidy',
                code: 1,
                stdout: 'one',
                stderr: '',
                stdoutTruncated: true,
                stdoutTotalLines: 2,
                newSource: 'int *f(){return nullptr;}',
            },
        ]);
        expect(output.hint).toBeDefined();
    });

    it('runs tools on what a project built', async () => {
        const project = {buildSystem: 'cmake', files: [{filename: 'CMakeLists.txt', contents: ''}]};
        const {run, output} = await call(
            'build_project',
            {...project, tools: [{id: 'readelf', args: '-h'}]},
            {result: {code: 0, asm: [], tools: [{id: 'readelf', code: 0, stdout: [{text: 'ELF'}], stderr: []}]}},
        );
        expect(run.mock.calls[0][2].tools).toEqual([{id: 'readelf', args: ['-h'], stdin: ''}]);
        expect(output.tools).toEqual([{id: 'readelf', code: 0, stdout: 'ELF', stderr: ''}]);

        const {error} = await call('build_project', {...project, tools: [{id: 'tidy'}]});
        expect(error).toContain('single source file');
    });

    it.each([
        ['a tool the compiler lacks', {tools: [{id: 'excluded'}]}, 'no tool "excluded"'],
        ['stdin a tool does not read', {tools: [{id: 'readelf', stdin: 'x'}]}, "doesn't read standard input"],
        ['tools with execute', {tools: [{id: 'tidy'}], execute: true}, "don't run with execute"],
    ])('refuses %s', async (_name, args, message) => {
        const {run, error} = await call('compile', {source: '', ...args});
        expect(error).toContain(message);
        expect(run).not.toHaveBeenCalled();
    });
});

describe('MCP list_languages tool', () => {
    it('includes a compilerCount per language', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        const apiHandler = {
            getAvailableLanguages: () => [
                {id: 'c++', name: 'C++', extensions: ['.cpp'], defaultCompiler: 'g161'},
                {id: 'rust', name: 'Rust', extensions: ['.rs'], defaultCompiler: 'r1950'},
                {id: 'cobol', name: 'COBOL', extensions: ['.cob'], defaultCompiler: ''},
            ],
            compilers: [
                makeCompiler('g161', 'c++'),
                makeCompiler('g152', 'c++'),
                makeCompiler('r1950', 'rust'),
                // No COBOL compilers — should report 0 not undefined.
            ],
        } as unknown as ApiHandler;
        registerLanguagesTool(fakeServer, apiHandler);

        const result = await toolHandlers.list_languages({});
        const parsed = JSON.parse(result.content[0].text);
        const byId = Object.fromEntries(parsed.map((l: any) => [l.id, l.compilerCount]));
        expect(byId).toEqual({'c++': 2, rust: 1, cobol: 0});
    });
});

describe('MCP lookup_asm_instruction tool', () => {
    it('returns documentation for a known opcode on a known instruction set', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        registerAsmDocsTool(fakeServer);

        // MOV on amd64 is in the Intel docs that ship with CE.
        const result = await toolHandlers.lookup_asm_instruction({instruction_set: 'amd64', opcode: 'MOV'});
        expect(result.isError).toBeUndefined();
        const parsed = JSON.parse(result.content[0].text);
        expect(parsed).toHaveProperty('html');
        expect(parsed).toHaveProperty('tooltip');
    });

    it('lowercase opcode is upper-cased before lookup', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        registerAsmDocsTool(fakeServer);

        const result = await toolHandlers.lookup_asm_instruction({instruction_set: 'amd64', opcode: 'mov'});
        expect(result.isError).toBeUndefined();
    });

    it('returns isError for an unknown opcode on a valid instruction set', async () => {
        const {fakeServer, toolHandlers} = makeFakeServer();
        registerAsmDocsTool(fakeServer);

        const result = await toolHandlers.lookup_asm_instruction({
            instruction_set: 'amd64',
            opcode: 'NOTAREALOPCODE',
        });
        expect(result.isError).toBe(true);
        expect(result.content[0].text).toMatch(/No documentation found/);
    });
});
