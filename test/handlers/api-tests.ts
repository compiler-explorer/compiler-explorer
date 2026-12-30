// Copyright (c) 2017, Compiler Explorer Authors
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

import express from 'express';
import request from 'supertest';
import {beforeAll, describe, expect, it} from 'vitest';

import {CompilationEnvironment} from '../../lib/compilation-env.js';
import {ApiHandler} from '../../lib/handlers/api.js';
import {CompileHandler} from '../../lib/handlers/compile.js';
import {ClientOptionsHandler} from '../../lib/options-handler.js';
import {CompilerProps, fakeProps} from '../../lib/properties.js';
import {StorageNull} from '../../lib/storage/index.js';
import {CompilerInfo} from '../../types/compiler.interfaces.js';
import {Language, LanguageKey} from '../../types/languages.interfaces.js';
import {ToolInfo} from '../../types/tool.interfaces.js';
import {makeFakeCompilerInfo, makeFakeLanguage} from '../utils.js';

const languages: Partial<Record<LanguageKey, Language>> = {
    'c++': makeFakeLanguage({
        id: 'c++',
        name: 'C++',
        monaco: 'cppp',
        extensions: ['.cpp', '.cxx', '.h', '.hpp', '.hxx', '.c'],
    }),
    haskell: makeFakeLanguage({
        id: 'haskell',
        name: 'Haskell',
        monaco: 'haskell',
        extensions: ['.hs', '.haskell'],
    }),
    pascal: makeFakeLanguage({
        id: 'pascal',
        name: 'Pascal',
        monaco: 'pascal',
        extensions: ['.pas'],
    }),
};
const compilers: CompilerInfo[] = [
    makeFakeCompilerInfo({
        id: 'gcc900',
        name: 'GCC 9.0.0',
        lang: 'c++',
    }),
    makeFakeCompilerInfo({
        id: 'fpc302',
        name: 'FPC 3.0.2',
        lang: 'pascal',
    }),
    makeFakeCompilerInfo({
        id: 'clangtrunk',
        name: 'Clang trunk',
        lang: 'c++',
    }),
];
// /api/compilers leaves envVars out unless asked for it.
const compilersWithDefaultFields = compilers.map(({envVars: _envVars, ...rest}) => rest);

describe('API handling', () => {
    let app: express.Express;

    beforeAll(() => {
        app = express();
        const apiHandler = new ApiHandler(
            {
                handle: res => res.send('compile'),
                handleCmake: res => res.send('cmake'),
                handleBuildProject: res => res.send('build'),
                handleJob: res => res.send('job'),
                handlePopularArguments: res => res.send('ok'),
                handleOptimizationArguments: res => res.send('ok'),
            } as unknown as CompileHandler, // TODO(mrg) ideally fake this out or make it a higher-level interface
            fakeProps({
                formatters: 'formatt:badformatt',
                'formatter.formatt.exe': process.platform === 'win32' ? 'cmd' : 'echo',
                'formatter.formatt.type': 'clangformat',
                'formatter.formatt.version': 'Release',
                'formatter.formatt.name': 'FormatT',
            }),
            new StorageNull('/', new CompilerProps(languages, fakeProps({}))),
            'default',
            {ceProps: (key, def) => def} as CompilationEnvironment,
        );
        app.use(express.json());
        app.use('/api', apiHandler.handle);
        apiHandler.setCompilers(compilers);
        apiHandler.setLanguages(languages);
        apiHandler.setOptions({
            options: {
                defaultCompiler: {'c++': 'gcc900', pascal: ''},
                defaultLibs: {},
                compileOptions: {'c++': '-O2', pascal: '-O3'},
            },
        } as unknown as ClientOptionsHandler);
    });

    it('should respond to plain text compiler requests', async () => {
        const res = await request(app).get('/api/compilers').expect(200).expect('Content-Type', /text/);
        expect(res.text).toContain('Compiler Name');
        expect(res.text).toContain('gcc900');
        expect(res.text).toContain('GCC 9.0.0');
    });
    it('should respond to JSON compiler requests', async () => {
        await request(app)
            .get('/api/compilers')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(200, compilersWithDefaultFields);
    });
    it('should respond to JSON compiler requests with all fields', async () => {
        await request(app)
            .get('/api/compilers?fields=all')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(compilers);
    });
    it('should respond to JSON compiler requests with limited fields', async () => {
        await request(app)
            .get('/api/compilers?fields=id,name')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(
                200,
                compilers.map(c => {
                    return {id: c.id, name: c.name};
                }),
            );
    });
    it('should accept fields given as repeated query parameters', async () => {
        await request(app)
            .get('/api/compilers?fields=id&fields=name')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(
                200,
                compilers.map(c => ({id: c.id, name: c.name})),
            );
    });
    it('should fall back to the default fields when fields is empty', async () => {
        await request(app)
            .get('/api/compilers?fields=')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(200, compilersWithDefaultFields);
    });
    it('should respond to JSON compilers requests with c++ filter', async () => {
        await request(app)
            .get('/api/compilers/c++')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(200, [compilersWithDefaultFields[0], compilersWithDefaultFields[2]]);
    });
    it('should respond to JSON compilers requests with pascal filter', async () => {
        await request(app)
            .get('/api/compilers/pascal')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(200, [compilersWithDefaultFields[1]]);
    });
    it('should respond to plain text language requests', async () => {
        const res = await request(app).get('/api/languages').expect(200).expect('Content-Type', /text/);
        expect(res.text).toContain('Name');
        expect(res.text).toContain('c++');
        expect(res.text).toContain('c++');
        // We should not list languages for which there are no compilers
        expect(res.text).not.toContain('haskell');
    });
    it('should respond to JSON languages requests', async () => {
        await request(app)
            .get('/api/languages')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(200, [
                {...languages['c++'], defaultCompiler: 'gcc900'},
                {...languages.pascal, defaultCompiler: ''},
            ]);
    });
    it('should include language default options in filtered JSON requests', async () => {
        await request(app)
            .get('/api/languages?fields=id,defaultOptions')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(200, [
                {id: 'c++', defaultOptions: '-O2'},
                {id: 'pascal', defaultOptions: '-O3'},
            ]);
    });
    it('should respond with JSON when fields are requested even if Accept does not ask for it', async () => {
        await request(app)
            .get('/api/languages?fields=id')
            .set('Accept', '*/*')
            .expect('Content-Type', /json/)
            .expect(200, [{id: 'c++'}, {id: 'pascal'}]);
    });
    it('should mark list responses as varying on Accept', async () => {
        const res = await request(app).get('/api/languages').set('Accept', 'application/json').expect(200);
        expect(res.headers.vary).toMatch(/\bAccept\b/);
    });
});

describe('API tools endpoint', () => {
    let app: express.Express;

    beforeAll(() => {
        app = express();
        const apiHandler = new ApiHandler(
            {
                handle: res => res.send('compile'),
                handleCmake: res => res.send('cmake'),
                handleBuildProject: res => res.send('build'),
                handleJob: res => res.send('job'),
                handlePopularArguments: res => res.send('ok'),
                handleOptimizationArguments: res => res.send('ok'),
            } as unknown as CompileHandler,
            fakeProps({}),
            new StorageNull('/', new CompilerProps(languages, fakeProps({}))),
            'default',
            {ceProps: (key, def) => def} as CompilationEnvironment,
        );
        app.use(express.json());
        app.use('/api', apiHandler.handle);
        apiHandler.setCompilers(compilers);
        apiHandler.setLanguages(languages);

        // Create mock tool that mimics BaseTool structure
        // BaseTool stores tool info in `tool` property, with `id` and `type` exposed at class level
        const mockToolInfo: ToolInfo = {
            id: 'clangtidy',
            name: 'Clang-Tidy',
            type: 'postcompilation',
            exe: '/usr/bin/clang-tidy',
            exclude: [],
            options: [],
            languageId: 'c++',
            stdinHint: 'enabled',
            compilerLanguage: 'c++',
        };
        const mockTool = {
            tool: mockToolInfo,
            id: mockToolInfo.id,
            type: mockToolInfo.type || 'independent',
        };

        // Set up options with mock tools
        apiHandler.setOptions({
            options: {
                tools: {
                    'c++': {
                        clangtidy: mockTool,
                    },
                },
            },
        } as unknown as ClientOptionsHandler);
    });

    it('should include name field in tools response (GH #8399)', async () => {
        const res = await request(app)
            .get('/api/tools/c++')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(200);

        expect(res.body).toHaveLength(1);
        expect(res.body[0]).toEqual({
            id: 'clangtidy',
            name: 'Clang-Tidy',
            type: 'postcompilation',
            languageId: 'c++',
            allowStdin: true,
            stdinHint: 'enabled',
        });
    });

    it('should return empty array for language with no tools', async () => {
        const res = await request(app)
            .get('/api/tools/pascal')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(200);

        expect(res.body).toEqual([]);
    });
});

describe('API compilers tools slimming', () => {
    let app: express.Express;

    beforeAll(() => {
        app = express();
        const apiHandler = new ApiHandler(
            {
                handle: res => res.send('compile'),
                handleCmake: res => res.send('cmake'),
                handleBuildProject: res => res.send('build'),
                handleJob: res => res.send('job'),
                handlePopularArguments: res => res.send('ok'),
                handleOptimizationArguments: res => res.send('ok'),
            } as unknown as CompileHandler,
            fakeProps({}),
            new StorageNull('/', new CompilerProps(languages, fakeProps({}))),
            'default',
            {ceProps: (key, def) => def} as CompilationEnvironment,
        );
        app.use(express.json());
        app.use('/api', apiHandler.handle);

        const mockToolInfo: ToolInfo = {
            id: 'clangtidy',
            name: 'Clang-Tidy',
            type: 'postcompilation',
            exe: '/secret/path/to/clang-tidy',
            exclude: [],
            options: [],
            languageId: 'c++',
            stdinHint: 'enabled',
            compilerLanguage: 'c++',
        };
        const mockTool = {tool: mockToolInfo, id: mockToolInfo.id, type: 'postcompilation'};

        apiHandler.setCompilers([
            makeFakeCompilerInfo({
                id: 'gcc900',
                name: 'GCC 9.0.0',
                lang: 'c++',
                tools: {clangtidy: mockTool},
            }),
            makeFakeCompilerInfo({
                id: 'msvc',
                name: 'MSVC',
                lang: 'c++',
                tools: ['MicrosoftAnalysisTool', 'llvm-pdbutil'] as unknown as CompilerInfo['tools'],
            }),
        ]);
        apiHandler.setLanguages(languages);
    });

    it('should expose only tool IDs and not nested tool fields like exe', async () => {
        const res = await request(app)
            .get('/api/compilers?fields=id,tools')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(200);

        expect(res.body).toEqual([
            {id: 'gcc900', tools: ['clangtidy']},
            {id: 'msvc', tools: ['MicrosoftAnalysisTool', 'llvm-pdbutil']},
        ]);
        expect(JSON.stringify(res.body)).not.toContain('/secret/path/to/clang-tidy');
    });
});

describe('API libraries field filtering', () => {
    let app: express.Express;

    beforeAll(() => {
        app = express();
        const apiHandler = new ApiHandler(
            {
                handle: res => res.send('compile'),
                handleCmake: res => res.send('cmake'),
                handleBuildProject: res => res.send('build'),
                handleJob: res => res.send('job'),
                handlePopularArguments: res => res.send('ok'),
                handleOptimizationArguments: res => res.send('ok'),
            } as unknown as CompileHandler,
            fakeProps({}),
            new StorageNull('/', new CompilerProps(languages, fakeProps({}))),
            'default',
            {ceProps: (key, def) => def} as CompilationEnvironment,
        );
        app.use(express.json());
        app.use('/api', apiHandler.handle);
        apiHandler.setLanguages(languages);

        apiHandler.setOptions({
            options: {
                libs: {
                    'c++': {
                        boost: {
                            name: 'Boost',
                            description: 'Free peer-reviewed portable C++ source libraries.',
                            url: 'https://www.boost.org/',
                            versions: {
                                '178': {
                                    version: '1.78.0',
                                    alias: ['1_78'],
                                    lookupname: 'boost',
                                    lookupversion: '1.78',
                                    hidden: false,
                                    $order: 0,
                                    staticliblink: ['boost_secret_link'],
                                    liblink: [],
                                    libpath: ['/secret/lib/path'],
                                    path: ['/secret/include/path'],
                                    options: [],
                                    dependencies: [],
                                },
                            },
                        },
                    },
                },
            },
        } as unknown as ClientOptionsHandler);
    });

    it('returns the full shape when fields is omitted (backwards compatible)', async () => {
        const res = await request(app)
            .get('/api/libraries/c++')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(200);

        expect(res.body).toHaveLength(1);
        expect(res.body[0].id).toBe('boost');
        expect(res.body[0].versions[0]).toMatchObject({
            id: '178',
            version: '1.78.0',
            staticliblink: ['boost_secret_link'],
            libpath: ['/secret/lib/path'],
        });
    });

    it('treats an empty fields param like an omitted one', async () => {
        const omitted = await request(app).get('/api/libraries/c++').set('Accept', 'application/json').expect(200);
        const empty = await request(app)
            .get('/api/libraries/c++?fields=')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(200);

        expect(empty.body).toEqual(omitted.body);
    });

    it('filters top-level fields when fields is provided', async () => {
        const res = await request(app)
            .get('/api/libraries/c++?fields=id,name')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(200);

        expect(res.body).toEqual([{id: 'boost', name: 'Boost'}]);
    });

    it('filters on fields given as repeated query parameters', async () => {
        const res = await request(app)
            .get('/api/libraries/c++?fields=id&fields=name')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(200);

        expect(res.body).toEqual([{id: 'boost', name: 'Boost'}]);
    });

    it('filters version fields via dotted paths and omits leaky fields', async () => {
        const res = await request(app)
            .get('/api/libraries/c++?fields=id,versions.id,versions.version,versions.alias')
            .set('Accept', 'application/json')
            .expect('Content-Type', /json/)
            .expect(200);

        expect(res.body).toEqual([
            {
                id: 'boost',
                versions: [{id: '178', version: '1.78.0', alias: ['1_78']}],
            },
        ]);
        const body = JSON.stringify(res.body);
        expect(body).not.toContain('boost_secret_link');
        expect(body).not.toContain('/secret/lib/path');
        expect(body).not.toContain('/secret/include/path');
    });
});

describe('Local execution endpoint', () => {
    let app: express.Express;

    beforeAll(() => {
        const handler = () => {};
        const apiHandler = new ApiHandler(
            {
                handle: handler,
                handleCmake: handler,
                handleBuildProject: handler,
                handleJob: handler,
                handlePopularArguments: handler,
                handleOptimizationArguments: handler,
            } as unknown as CompileHandler,
            fakeProps({}),
            new StorageNull('/', new CompilerProps(languages, fakeProps({}))),
            'default',
            {ceProps: fakeProps({localexecutionEndpoint: true})} as unknown as CompilationEnvironment,
        );
        app = express();
        app.use(express.json());
        app.use('/api', apiHandler.handle);
    });

    it('answers 404 without ExecutionParams', async () => {
        await request(app).post('/api/localexecution/somehash').send({}).expect(404);
    });

    it('answers 404 to a body not sent as JSON', async () => {
        await request(app)
            .post('/api/localexecution/somehash')
            .type('text/plain')
            .send(JSON.stringify({ExecutionParams: {}}))
            .expect(404);
    });
});
