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

import {once} from 'node:events';
import fs from 'node:fs/promises';
import http from 'node:http';
import type {AddressInfo} from 'node:net';
import path from 'node:path';
import {json} from 'node:stream/consumers';

import express, {Express} from 'express';
import request from 'supertest';
import {afterEach, beforeAll, beforeEach, describe, expect, it, vi} from 'vitest';

import {unwrap} from '../../lib/assert.js';
import {type BaseCompiler, extraUnitsCacheKey} from '../../lib/base-compiler.js';
import {getBuildSystem} from '../../lib/build-systems/index.js';
import {FakeCompiler} from '../../lib/compilers/fake-for-test.js';
import {CompileHandler, SetTestMode} from '../../lib/handlers/compile.js';
import {logger} from '../../lib/logger.js';
import {fakeProps} from '../../lib/properties.js';
import {
    ActiveTool,
    BypassCache,
    FiledataPair,
    LegacyCompatibleActiveTool,
} from '../../types/compilation/compilation.interfaces.js';
import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import {makeCompilationEnvironment} from '../utils.js';

SetTestMode();

const languages = {
    a: {id: 'a', name: 'A lang'},
    b: {id: 'b', name: 'B lang'},
    d: {id: 'd', name: 'D lang'},
};

describe('Compiler tests', () => {
    let app: Express;
    let compileHandler;

    beforeAll(() => {
        const compilationEnvironment = makeCompilationEnvironment({languages});
        compileHandler = new CompileHandler(compilationEnvironment, fakeProps({}));

        const textParser = express.text({type: () => true});
        const formParser = express.urlencoded({extended: false});

        app = express();
        app.use(express.json());

        app.post('/noscript/compile', formParser, compileHandler.handle.bind(compileHandler));
        app.post('/:compiler/compile', textParser, compileHandler.handle.bind(compileHandler));
        app.post('/:compiler/cmake', compileHandler.handleCmake.bind(compileHandler));
        app.post('/:compiler/build/:buildSystem', compileHandler.handleBuildProject.bind(compileHandler));
        app.post('/:compiler/popularArguments', compileHandler.handlePopularArguments.bind(compileHandler));
        app.post('/:compiler/optimizationArguments', compileHandler.handleOptimizationArguments.bind(compileHandler));
    });

    it('throws for unknown compilers', async () => {
        await request(app).post('/NOT_A_COMPILER/compile').expect(404);
    });

    it('creates remote compilers with an unknown local class', async () => {
        const exit = vi.spyOn(process, 'exit').mockImplementation(() => {
            throw new Error('Unexpected process exit');
        });
        try {
            const compilers = await compileHandler.setCompilers(
                [
                    {
                        id: 'remote-newer-type',
                        lang: 'c++',
                        compilerType: 'not-registered',
                        exe: '/dev/null',
                        version: 'remote 1.0',
                        remote: {
                            target: 'http://remote.invalid',
                            path: '/api/compiler/remote-newer-type/compile',
                            cmakePath: '/api/compiler/remote-newer-type/cmake',
                        },
                    },
                ],
                null,
            );
            expect(exit).not.toHaveBeenCalled();
            expect(compilers.map(compiler => [compiler.id, compiler.compilerType])).toEqual([
                ['remote-newer-type', 'not-registered'],
            ]);
        } finally {
            exit.mockRestore();
        }
    });

    it('still exits for local compilers with an unknown class', async () => {
        const exit = vi.spyOn(process, 'exit').mockImplementation(() => {
            throw new Error('process.exit');
        });
        try {
            await compileHandler.setCompilers(
                [{id: 'local-unknown', lang: 'a', compilerType: 'not-registered', exe: 'missing'}],
                null,
            );
            expect(exit).toHaveBeenCalledWith(1);
        } finally {
            exit.mockRestore();
        }
    });

    describe('Noscript API', () => {
        it('supports compile', async () => {
            await compileHandler.setCompilers(
                [
                    {
                        compilerType: 'fake-for-test',
                        fakeResult: {
                            code: 0,
                            stdout: [{text: 'Something from stdout'}],
                            stderr: [{text: 'Something from stderr'}],
                            asm: [{text: 'ASMASMASM'}],
                        },
                    },
                ],
                null,
            );
            const res = await request(app)
                .post('/noscript/compile')
                .set('Content-Type', 'application/x-www-form-urlencoded')
                .send('compiler=fake-for-test&source=I am a program')
                .expect(200)
                .expect('Content-Type', /text/);
            expect(res.text).toContain('Something from stdout');
            expect(res.text).toContain('Something from stderr');
            expect(res.text).toContain('ASMASMASM');
        });
    });

    describe('Curl API', () => {
        it('supports compile', async () => {
            await compileHandler.setCompilers(
                [
                    {
                        compilerType: 'fake-for-test',
                        fakeResult: {
                            code: 0,
                            stdout: [{text: 'Something from stdout'}],
                            stderr: [{text: 'Something from stderr'}],
                            asm: [{text: 'ASMASMASM'}],
                        },
                    },
                ],
                null,
            );
            const res = await request(app)
                .post('/fake-for-test/compile')
                .set('Content-Type', 'application/x-www-form-urlencoded')
                .send('I am a program /* &compiler=NOT_A_COMPILER&source=etc */')
                .expect(200)
                .expect('Content-Type', /text/);
            expect(res.text).toContain('Something from stdout');
            expect(res.text).toContain('Something from stderr');
            expect(res.text).toContain('ASMASMASM');
        });

        it('supports alias compile', async () => {
            await compileHandler.setCompilers(
                [
                    {
                        id: 'newcompilerid',
                        alias: ['oldid1', 'oldid2'],
                        compilerType: 'fake-for-test',
                        fakeResult: {
                            code: 0,
                            stdout: [{text: 'Something from stdout'}],
                            stderr: [{text: 'Something from stderr'}],
                            asm: [{text: 'ASMASMASM'}],
                        },
                    },
                ],
                null,
            );
            const res = await request(app)
                .post('/oldid1/compile')
                .set('Content-Type', 'application/x-www-form-urlencoded')
                .send('I am a program /* &compiler=NOT_A_COMPILER&source=etc */')
                .expect(200)
                .expect('Content-Type', /text/);
            expect(res.text).toContain('Something from stdout');
            expect(res.text).toContain('Something from stderr');
            expect(res.text).toContain('ASMASMASM');
        });
    });

    async function setFakeResult(fakeResult?: any) {
        await compileHandler.setCompilers(
            [
                {
                    compilerType: 'fake-for-test',
                    fakeResult: fakeResult || {},
                },
            ],
            null,
        );
    }

    describe('JSON API', () => {
        it('handles text output', async () => {
            await compileHandler.setCompilers(
                [
                    {
                        compilerType: 'fake-for-test',
                        fakeResult: {
                            code: 0,
                            stdout: [{text: 'Something from stdout'}],
                            stderr: [{text: 'Something from stderr'}],
                            asm: [{text: 'ASMASMASM'}],
                        },
                    },
                ],
                null,
            );
            const res = await request(app)
                .post('/fake-for-test/compile')
                .send({
                    options: {},
                    source: 'I am a program',
                })
                .expect(200)
                .expect('Content-Type', /text/);
            expect(res.text).toContain('Something from stdout');
            expect(res.text).toContain('Something from stderr');
            expect(res.text).toContain('ASMASMASM');
        });

        function makeFakeJson(source: string, options?: any) {
            return request(app)
                .post('/fake-for-test/compile')
                .set('Accept', 'application/json')
                .send({
                    options: options || {},
                    source: source || '',
                });
        }

        function makeFakeWithExtraFilesJson(source: string, options?: any, files?: any) {
            return request(app)
                .post('/fake-for-test/compile')
                .set('Accept', 'application/json')
                .send({
                    options: options || {},
                    source: source || '',
                    files: files || [],
                });
        }

        function makeFakeCmakeJson(source: string, options?: any, files?: any) {
            return request(app)
                .post('/fake-for-test/cmake')
                .set('Accept', 'application/json')
                .send({
                    options: options || {},
                    source: source || '',
                    files: files || [],
                });
        }

        it('rejects an output filename that escapes the compilation directory as a bad request', async () => {
            for (const customOutputFilename of ['../../escape', '../out.s', '../ce-compilation-dir/x']) {
                await makeFakeJson('I am a program', {compilerOptions: {customOutputFilename}})
                    .expect('Content-Type', /json/)
                    .expect(400, {error: true, message: 'Invalid filename'});
            }
            const res = await makeFakeJson('I am a program', {compilerOptions: {customOutputFilename: 5}})
                .expect('Content-Type', /json/)
                .expect(400);
            expect(res.body.message).toContain('customOutputFilename');
        });

        it("rejects extra units that aren't among the request's files as a bad request", async () => {
            await makeFakeWithExtraFilesJson('int main;', {compilerOptions: {extraUnits: ['../x.c']}}, [
                {filename: 'x.c', contents: ''},
            ])
                .expect('Content-Type', /json/)
                .expect(400, {error: true, message: "Extra unit ../x.c is not one of the request's files"});
        });

        it('passes known compilerOptions through unchanged and in request order', async () => {
            await setFakeResult();
            const compilerOptions = {
                skipAsm: false,
                producePp: null,
                produceGccDump: {opened: false, pass: {name: 'x', filename_suffix: null}},
                produceCfg: false,
                produceIr: {filterDebugInfo: true, demangle: true},
                executorRequest: false,
                overrides: [
                    {name: 'stdver', value: 'c++20'},
                    {name: 'env', values: [{name: 'FOO', value: '1'}]},
                ],
                cmakeArgs: '-DFOO=1',
            };
            const res = await makeFakeJson('I am a program', {compilerOptions}).expect(200);
            expect(res.body.input.backendOptions).toEqual(compilerOptions);
            expect(Object.keys(res.body.input.backendOptions)).toEqual(Object.keys(compilerOptions));
        });

        it('drops compilerOptions it does not know about', async () => {
            await setFakeResult();
            const res = await makeFakeJson('I am a program', {
                compilerOptions: {skipAsm: true, notARealOption: {lots: 'of stuff'}},
            }).expect(200);
            expect(res.body.input.backendOptions).toEqual({skipAsm: true});
        });

        it('rejects compilerOptions of the wrong type as a bad request', async () => {
            const bad = [
                {skipAsm: 'false'},
                {produceGccDump: true},
                {produceCfg: true},
                {overrides: 'stdver'},
                {cmakeArgs: ['-DFOO=1']},
                {overrides: [{name: 'env', values: [{name: 5, value: 'x'}]}]},
                {overrides: [{name: 'env', values: 'FOO=1'}]},
                {overrides: [{name: 'stdver', value: 20}]},
                {overrides: [{name: 'arch', value: null}]},
                {overrides: [{name: 'arch'}]},
            ];
            for (const compilerOptions of bad) {
                const res = await makeFakeJson('I am a program', {compilerOptions})
                    .expect('Content-Type', /json/)
                    .expect(400);
                expect(res.body.message).toContain('Invalid compilerOptions');
                expect(res.body.message).toContain(Object.keys(compilerOptions)[0]);
            }
            const cfg = await makeFakeJson('I am a program', {compilerOptions: {produceCfg: true}}).expect(400);
            expect(cfg.body.message).toEqual('Invalid compilerOptions: produceCfg: expected an object or false');
            for (const compilerOptions of ['skipAsm', false, 0, '']) {
                const res = await makeFakeJson('I am a program', {compilerOptions}).expect(400);
                expect(res.body.message).toContain('Invalid compilerOptions');
            }
        });

        it('treats null compilerOptions as none', async () => {
            await setFakeResult();
            const res = await makeFakeJson('I am a program', {compilerOptions: null}).expect(200);
            expect(res.body.input.backendOptions).toEqual({});
        });

        it('rejects an unknown library build type as a bad request', async () => {
            await makeFakeJson('I am a program', {libraries: [{id: 'fmt', version: '100', buildType: 'Fast'}]})
                .expect('Content-Type', /json/)
                .expect(400, {
                    error: true,
                    message: 'Unknown library buildType "Fast" for fmt: use one of Debug, Release',
                });
        });

        it('lets a CMake output filename reach the project root, which is one level above the build', async () => {
            await setFakeResult();
            const res = await makeFakeCmakeJson('I am a program', {compilerOptions: {customOutputFilename: '../out.s'}})
                .expect('Content-Type', /json/)
                .expect(200);
            expect(res.body.input.options.backendOptions.customOutputFilename).toEqual('../out.s');

            for (const customOutputFilename of ['../../escape', '../../ce-compilation-dir/x']) {
                await makeFakeCmakeJson('I am a program', {compilerOptions: {customOutputFilename}})
                    .expect('Content-Type', /json/)
                    .expect(400, {error: true, message: 'Invalid filename'});
            }
        });

        it('lets a CMake project inspect a library it linked from the project root', async () => {
            await setFakeResult();
            const customOutputFilename = '../fmt/lib/libfmtd.a';
            const res = await makeFakeCmakeJson('I am a program', {compilerOptions: {customOutputFilename}})
                .expect('Content-Type', /json/)
                .expect(200);
            expect(res.body.input.options.backendOptions.customOutputFilename).toEqual(customOutputFilename);
        });

        it('handles JSON output', async () => {
            await setFakeResult({
                code: 0,
                stdout: [{text: 'Something from stdout'}],
                stderr: [{text: 'Something from stderr'}],
                asm: [{text: 'ASMASMASM'}],
            });
            await makeFakeJson('I am a program')
                .expect('Content-Type', /json/)
                .expect(200, {
                    asm: [{text: 'ASMASMASM'}],
                    code: 0,
                    input: {
                        backendOptions: {},
                        files: [],
                        filters: {},
                        options: [],
                        source: 'I am a program',
                        tools: [],
                    },
                    stderr: [{text: 'Something from stderr'}],
                    stdout: [{text: 'Something from stdout'}],
                });
        });

        it('responds with an error when the result cannot be serialised', async () => {
            await setFakeResult({
                code: 0,
                toJSON() {
                    throw new RangeError('Invalid string length');
                },
            });
            const res = await makeFakeJson('I am a program').expect(200);
            const body = JSON.parse(res.text);
            expect(body.code).toEqual(-1);
            expect(body.stderr[0].text).toContain('RangeError: Invalid string length');
        });

        it('parses options and filters', async () => {
            await setFakeResult();
            const res = await makeFakeJson('I am a program', {
                userArguments: '-O1 -monkey "badger badger"',
                filters: {a: true, b: true, c: true},
            })
                .expect('Content-Type', /json/)
                .expect(200);
            expect(res.body.input.options).toEqual(['-O1', '-monkey', 'badger badger']);
            expect(res.body.input.filters).toEqual({a: true, b: true, c: true});
        });

        it('parses tools with array args', async () => {
            await setFakeResult();
            const res = await makeFakeJson('I am a program', {
                tools: [{id: 'tool', args: ['one', 'two', 'and three'], stdin: ''} as ActiveTool],
            })
                .expect('Content-Type', /json/)
                .expect(200);
            expect(res.body.input.tools).toEqual([{id: 'tool', args: ['one', 'two', 'and three'], stdin: ''}]);
        });
        it('parses tools with string args', async () => {
            await setFakeResult();
            const res = await makeFakeJson('I am a program', {
                tools: [{id: 'tool', args: 'one two "and three" and string', stdin: ''} as LegacyCompatibleActiveTool],
            })
                .expect('Content-Type', /json/)
                .expect(200);
            expect(res.body.input.tools).toEqual([
                {
                    id: 'tool',
                    args: ['one', 'two', 'and three', 'and', 'string'],
                    stdin: '',
                },
            ]);
        });

        it('parses extra files', async () => {
            await setFakeResult();
            const res = await makeFakeWithExtraFilesJson(
                'I am a program',
                {
                    userArguments: '-O1 -monkey "badger badger"',
                    filters: {a: true, b: true, c: true},
                },
                [
                    {
                        filename: 'myresource.txt',
                        contents: 'Hello, World!\nHow are you?\n',
                    },
                ],
            )
                .expect('Content-Type', /json/)
                .expect(200);
            expect(res.body.input.options).toEqual(['-O1', '-monkey', 'badger badger']);
            expect(res.body.input.filters).toEqual({a: true, b: true, c: true});
            expect(res.body.input.files).toEqual([
                {
                    filename: 'myresource.txt',
                    contents: 'Hello, World!\nHow are you?\n',
                },
            ]);
        });

        it('cmakes', async () => {
            await setFakeResult();
            const res = await makeFakeCmakeJson(
                'I am a program',
                {
                    userArguments: '-O1 -monkey "badger badger"',
                    filters: {a: true, b: true, c: true},
                },
                [
                    {
                        filename: 'myresource.txt',
                        contents: 'Hello, World!\nHow are you?\n',
                    },
                ],
            )
                .expect('Content-Type', /json/)
                .expect(200);
            expect(res.body.input.options).toEqual({
                backendOptions: {},
                bypassCache: BypassCache.None,
                executeParameters: {
                    args: [],
                    runtimeTools: [],
                    stdin: '',
                },
                filters: {
                    a: true,
                    b: true,
                    c: true,
                },
                libraries: [],
                options: ['-O1', '-monkey', 'badger badger'],
                source: 'I am a program',
                tools: [],
            });
            expect(res.body.input.files).toEqual([
                {
                    filename: 'myresource.txt',
                    contents: 'Hello, World!\nHow are you?\n',
                },
            ]);
        });

        it('builds projects through the generic build endpoint', async () => {
            await setFakeResult();
            const res = await request(app)
                .post('/fake-for-test/build/cmake')
                .set('Accept', 'application/json')
                .send({options: {userArguments: '-O1'}, source: 'I am a program', files: []})
                .expect('Content-Type', /json/)
                .expect(200);
            expect(res.body.input.options.options).toEqual(['-O1']);
        });

        it.each(['cmake', 'build/cmake'])('rejects a %s request not sent as JSON with 400', async endpoint => {
            await setFakeResult();
            const res = await request(app)
                .post(`/fake-for-test/${endpoint}`)
                .type('text/plain')
                .send(JSON.stringify({options: {}, source: '', files: []}))
                .expect(400);
            expect(res.body).toEqual({error: true, message: 'Missing files property'});
        });

        it('rejects unknown build systems', async () => {
            await setFakeResult();
            await request(app)
                .post('/fake-for-test/build/nosuchbuildsystem')
                .set('Accept', 'application/json')
                .send({options: {}, source: '', files: []})
                .expect(404);
        });
    });

    describe('Query API', () => {
        function makeFakeQuery(source?: any, query?: any) {
            return request(app)
                .post('/fake-for-test/compile')
                .query(query || {})
                .set('Accept', 'application/json')
                .send(source || '');
        }

        it('error on empty request body', async () => {
            await setFakeResult();
            const res = await request(app).post('/fake-for-test/compile').set('Accept', 'application/json').expect(400);
            expect(res.body).toEqual({error: true, message: 'No source found in request'});
        });

        it('error on a request without a body', async () => {
            await setFakeResult();
            const server = app.listen(0, '127.0.0.1');
            try {
                await once(server, 'listening');
                const {port} = server.address() as AddressInfo;
                const req = http.request({port, host: '127.0.0.1', method: 'POST', path: '/fake-for-test/compile'});
                // Like `curl -X POST`: without either header the body parsers don't run, unlike with a zero length.
                req.removeHeader('Content-Length');
                req.removeHeader('Transfer-Encoding');
                req.end();
                const [res] = (await once(req, 'response')) as [http.IncomingMessage];
                expect(res.statusCode).toBe(400);
                expect(await json(res)).toEqual({error: true, message: 'No source found in request'});
            } finally {
                server.close();
            }
        });

        it('handles filters set directly', async () => {
            await setFakeResult();
            const res = await makeFakeQuery('source', {filters: 'a,b,c'}).expect('Content-Type', /json/).expect(200);
            expect(res.body.input.options).toEqual([]);
            expect(res.body.input.filters).toEqual({a: true, b: true, c: true});
        });

        it('handles filters added', async () => {
            await setFakeResult();
            const res = await makeFakeQuery('source', {filters: 'a', addFilters: 'e,f'})
                .expect('Content-Type', /json/)
                .expect(200);
            expect(res.body.input.options).toEqual([]);
            expect(res.body.input.filters).toEqual({a: true, e: true, f: true});
        });

        it('handles filters removed', async () => {
            await setFakeResult();
            const res = await makeFakeQuery('source', {filters: 'a,b,c', removeFilters: 'b,c,d'})
                .expect('Content-Type', /json/)
                .expect(200);
            expect(res.body.input.options).toEqual([]);
            expect(res.body.input.filters).toEqual({a: true});
        });

        it('handles filters added and removed', async () => {
            await setFakeResult();
            const res = await makeFakeQuery('source', {filters: 'a,b,c', addFilters: 'c,g,h', removeFilters: 'b,c,d,h'})
                .expect('Content-Type', /json/)
                .expect(200);
            expect(res.body.input.options).toEqual([]);
            expect(res.body.input.filters).toEqual({a: true, g: true});
        });
    });

    describe('Popular and optimization arguments', () => {
        beforeEach(async () => {
            await setFakeResult();
            compileHandler.findCompiler('fake-lang', 'fake-for-test').possibleArguments.populateOptions({
                '-O2': {description: 'optimization level 2', timesused: 0},
                '-O3': {description: 'optimization level 3', timesused: 0},
                '-Wall': {description: 'enable warnings', timesused: 0},
            });
        });

        it('leaves out the options in a usedOptions string', async () => {
            const res = await request(app)
                .post('/fake-for-test/popularArguments')
                .send({usedOptions: '-O2 -Wall', presplit: false})
                .expect(200);
            expect(Object.keys(res.body)).toEqual(['-O3']);
        });

        it('leaves out the options in a presplit usedOptions array', async () => {
            const res = await request(app)
                .post('/fake-for-test/optimizationArguments')
                .send({usedOptions: ['-O2'], presplit: true})
                .expect(200);
            expect(Object.keys(res.body)).toEqual(['-O3']);
        });

        it('leaves nothing out without a body', async () => {
            const res = await request(app).post('/fake-for-test/popularArguments').expect(200);
            expect(Object.keys(res.body).sort()).toEqual(['-O2', '-O3', '-Wall']);
        });

        it.each([{usedOptions: null}, {usedOptions: null, presplit: true}])('treats %j as no options', async body => {
            const res = await request(app).post('/fake-for-test/popularArguments').send(body).expect(200);
            expect(Object.keys(res.body).sort()).toEqual(['-O2', '-O3', '-Wall']);
        });

        describe.each(['popularArguments', 'optimizationArguments'])('%s', endpoint => {
            it.each([
                [{usedOptions: ['-O2']}, 'usedOptions must be a string'],
                [{usedOptions: 2}, 'usedOptions must be a string'],
                [{usedOptions: '-O2', presplit: true}, 'usedOptions must be an array of strings when presplit is set'],
                [{usedOptions: [2], presplit: true}, 'usedOptions must be an array of strings when presplit is set'],
            ])('rejects %j as a bad request', async (body, message) => {
                const res = await request(app).post(`/fake-for-test/${endpoint}`).send(body).expect(400);
                expect(res.body).toEqual({error: true, message});
            });
        });
    });

    describe('Multi language', () => {
        async function setFakeCompilers() {
            await compileHandler.setCompilers(
                [
                    {
                        compilerType: 'fake-for-test',
                        id: 'a',
                        lang: 'a',
                        fakeResult: {code: 0, stdout: [], stderr: [], asm: [{text: 'LANG A'}]},
                    },
                    {
                        compilerType: 'fake-for-test',
                        id: 'b',
                        lang: 'b',
                        fakeResult: {code: 0, stdout: [], stderr: [], asm: [{text: 'LANG B'}]},
                    },
                    {
                        compilerType: 'fake-for-test',
                        id: 'a',
                        lang: 'b',
                        fakeResult: {code: 0, stdout: [], stderr: [], asm: [{text: 'LANG B but A'}]},
                    },
                ],
                null,
            );
        }

        function makeFakeJson(compiler: string, lang: any) {
            return request(app).post(`/${compiler}/compile`).set('Accept', 'application/json').send({
                lang: lang,
                options: {},
                source: '',
            });
        }

        it('finds without language', async () => {
            await setFakeCompilers();
            const res = await makeFakeJson('b', {}).expect('Content-Type', /json/).expect(200);
            expect(res.body.asm).toEqual([{text: 'LANG B'}]);
        });

        it('disambiguates by language, choosing A', async () => {
            await setFakeCompilers();
            const res = await makeFakeJson('b', 'a').expect('Content-Type', /json/).expect(200);
            expect(res.body.asm).toEqual([{text: 'LANG B'}]);
        });

        it('disambiguates by language, choosing B', async () => {
            await setFakeCompilers();
            const res = await makeFakeJson('a', 'b');
            expect(res.body.asm).toEqual([{text: 'LANG B but A'}]);
        });
    });

    describe('Chained compiles', () => {
        afterEach(() => vi.restoreAllMocks());

        const upstream = {compiler: 'up', lang: 'a', source: 'upstream source', options: {userArguments: '-x'}};

        async function compileDownstreamOf(
            handoff: unknown,
            canHandOn = true,
            madeUnits?: FiledataPair[],
            onlyWhenBypassing = false,
            downstreamResult: object = {code: 0},
        ) {
            await compileHandler.setCompilers(
                [
                    {
                        compilerType: 'fake-for-test',
                        id: 'up',
                        name: 'Upstream',
                        lang: 'a',
                        handoffLanguage: canHandOn ? 'b' : undefined,
                        fakeResult: {code: 0, handoff},
                    },
                    {compilerType: 'fake-for-test', id: 'down', lang: 'b', fakeResult: downstreamResult},
                ],
                null,
            );
            compileHandler.compilerEnv.setCompilerFinder(compileHandler.findCompiler.bind(compileHandler));
            const up = unwrap(compileHandler.findCompiler('a', 'up'));
            const upstreamCompile = vi.spyOn(up, 'compile');
            // As a real compile that made its hand-off, rather than found it in the cache.
            if (madeUnits)
                upstreamCompile.mockImplementation((...args: any[]) => {
                    if (args[10] && (!onlyWhenBypassing || args[4])) args[10].extraUnits = madeUnits;
                    return FakeCompiler.prototype.compile.apply(up, args as any);
                });
            const res = await request(app)
                .post('/down/compile')
                .set('Accept', 'application/json')
                .send({
                    lang: 'b',
                    source: '',
                    files: [{filename: 'own.h', contents: 'own'}],
                    options: {compilerOptions: {upstream}},
                })
                .expect(200);
            return {body: res.body, upstreamCompile};
        }

        const unitsHandoff = {
            lang: 'b',
            mainFile: 'out.cpp',
            files: [{filename: 'out.cpp', contents: 'handed on'}],
            extraUnits: ['out.c'],
            extraUnitsDigest: 'digest',
        };

        it("compiles the upstream's hand-off in place of the request's source", async () => {
            const cacheGet = vi
                .spyOn(compileHandler.compilerEnv, 'cacheGet')
                .mockResolvedValue([{filename: 'out.c', contents: 'unit'}]);
            const {body, upstreamCompile} = await compileDownstreamOf(unitsHandoff);
            expect(cacheGet).toHaveBeenCalledWith(extraUnitsCacheKey('digest'));
            expect(body.input.source).toEqual('handed on');
            expect(body.input.backendOptions).toEqual({extraUnits: ['out.c']});
            expect(body.input.files).toEqual([
                {filename: 'own.h', contents: 'own'},
                {filename: 'out.c', contents: 'unit'},
            ]);
            // As an upstream, which isn't run.
            expect(upstreamCompile.mock.lastCall?.at(-1)).toEqual({});
        });

        it("takes the upstream's displayed asm, from any compiler, with no hand-off", async () => {
            await compileHandler.setCompilers(
                [
                    {
                        compilerType: 'fake-for-test',
                        id: 'up',
                        lang: 'a',
                        fakeResult: {code: 0, asm: [{text: 'square:'}, {text: '  ret'}]},
                    },
                    {compilerType: 'fake-for-test', id: 'down', lang: 'analysis', fakeResult: {code: 0}},
                ],
                null,
            );
            compileHandler.compilerEnv.setCompilerFinder(compileHandler.findCompiler.bind(compileHandler));
            const upstreamCompile = vi.spyOn(unwrap(compileHandler.findCompiler('a', 'up')), 'compile');
            const res = await request(app)
                .post('/down/compile')
                .set('Accept', 'application/json')
                .send({
                    lang: 'analysis',
                    source: '',
                    options: {compilerOptions: {upstream: {...upstream, output: 'displayed'}}},
                })
                .expect(200);
            expect(res.body.input.source).toEqual('square:\n  ret');
            expect(upstreamCompile.mock.lastCall?.[2]).not.toHaveProperty('produceHandoff');
            expect(upstreamCompile.mock.lastCall?.[3]).toMatchObject({demangle: false});
        });

        it('asks the upstream for the asm syntax the downstream reads', async () => {
            for (const [supportsIntel, defaultIntel, intel, expected] of [
                [true, false, true, true],
                [true, true, false, false],
                // Like OSACA: no Intel option, so the pane's intel filter means nothing, and it gets AT&T.
                [false, true, true, false],
                // A request that leaves the filter out gets the downstream's default, as llvm-mca's is Intel.
                [true, true, undefined, true],
                [true, false, undefined, false],
            ]) {
                await compileHandler.setCompilers(
                    [
                        {compilerType: 'fake-for-test', id: 'up', lang: 'a', fakeResult: {code: 0, asm: []}},
                        {compilerType: 'fake-for-test', id: 'down', lang: 'analysis', supportsIntel},
                    ],
                    null,
                );
                compileHandler.compilerEnv.setCompilerFinder(compileHandler.findCompiler.bind(compileHandler));
                const upstreamCompile = vi.spyOn(unwrap(compileHandler.findCompiler('a', 'up')), 'compile');
                vi.spyOn(unwrap(compileHandler.findCompiler('analysis', 'down')), 'getDefaultFilters').mockReturnValue({
                    intel: defaultIntel,
                } as any);
                await request(app)
                    .post('/down/compile')
                    .set('Accept', 'application/json')
                    .send({
                        lang: 'analysis',
                        source: '',
                        options: {
                            filters: intel === undefined ? {} : {intel},
                            compilerOptions: {upstream: {...upstream, output: 'displayed'}},
                        },
                    })
                    .expect(200);
                expect(upstreamCompile.mock.lastCall?.[3]).toMatchObject({intel: expected});
            }
        });

        it('resolves the upstream for a remote compiler, and sends it the result', async () => {
            vi.spyOn(compileHandler.compilerEnv, 'cacheGet').mockResolvedValue([{filename: 'out.c', contents: 'unit'}]);
            vi.spyOn(FakeCompiler.prototype, 'getRemote').mockImplementation(function (this: FakeCompiler) {
                return this.getInfo().id === 'down' ? {target: 'http://remote.invalid', path: '/down/compile'} : null;
            } as any);
            const sent = vi.spyOn(globalThis, 'fetch').mockResolvedValue(Response.json({code: 0, asm: [{text: 'x'}]}));
            const {body} = await compileDownstreamOf(unitsHandoff);
            const [url, init] = sent.mock.calls[0];
            expect(url).toEqual('http://remote.invalid/down/compile');
            const remoteRequest = JSON.parse(String(init?.body));
            expect(remoteRequest).toMatchObject({
                source: 'handed on',
                files: [
                    {filename: 'own.h', contents: 'own'},
                    {filename: 'out.c', contents: 'unit'},
                ],
            });
            expect(remoteRequest.options.compilerOptions).toEqual({extraUnits: ['out.c']});
            expect(body.asm).toEqual([{text: 'x'}]);
        });

        it("builds a remote compiler's project on its own server", async () => {
            const remote = {target: 'http://remote.invalid', path: '/r/compile', cmakePath: '/r/cmake'};
            const compiler = {getRemote: () => remote, lang: languages.b} as unknown as BaseCompiler;
            const sent = vi.spyOn(globalThis, 'fetch').mockResolvedValue(Response.json({code: 0}));
            const parsed = {source: 'project(p)', filters: {execute: true}};
            const files = [{filename: 'a.c', contents: 'a'}];

            await compileHandler.buildHere(getBuildSystem('cmake'), compiler, parsed, files);
            const [url, init] = sent.mock.calls[0];
            expect(url).toEqual('http://remote.invalid/r/cmake');
            expect(JSON.parse(String(init?.body))).toMatchObject({
                source: 'project(p)',
                lang: 'b',
                files,
                options: {filters: {execute: true}},
            });

            await expect(compileHandler.buildHere(getBuildSystem('make'), compiler, parsed, files)).rejects.toThrow(
                "Build system 'make' is not available",
            );
        });

        it("tells the asm lines of the hand-off itself from those of the upstream's source", async () => {
            const handoff = {
                lang: 'b',
                mainFile: 'out.c',
                files: [{filename: 'out.c', contents: 'handed on'}],
                lineSources: {file: 'example.up', lines: [null, 1]},
            };
            const line = (source: object) => ({text: 'x', source: {line: 2, ...source}});
            const {body} = await compileDownstreamOf(handoff, true, undefined, false, {
                code: 0,
                asm: [
                    line({file: '/app/example.up', mainsource: true}),
                    line({file: 'example.up'}),
                    line({file: 'example.c', mainsource: true}),
                    line({file: 'header.h', mainsource: false}),
                ],
                devices: {gpu: {code: 0, asm: [line({file: 'example.up', mainsource: true})]}},
            });
            expect(body.input.filters.dontMaskFilenames).toBe(true);
            expect(body.asm.map((asm: {source: object}) => asm.source)).toEqual([
                {file: null, line: 2},
                {file: null, line: 2},
                {file: 'example.c', line: 2, mainsource: false},
                {file: 'header.h', line: 2, mainsource: false},
            ]);
            expect(body.devices.gpu.asm[0].source).toEqual({file: null, line: 2});
        });

        it('takes extra units from an upstream compile that made them, with no cache', async () => {
            vi.spyOn(compileHandler.compilerEnv, 'cacheGet').mockResolvedValue(null);
            const unit = {filename: 'out.c', contents: 'unit'};
            const {body, upstreamCompile} = await compileDownstreamOf(unitsHandoff, true, [unit]);
            expect(upstreamCompile).toHaveBeenCalledOnce();
            expect(body.input.files).toEqual([{filename: 'own.h', contents: 'own'}, unit]);
        });

        it("compiles the upstream again when its extra units aren't cached", async () => {
            vi.spyOn(compileHandler.compilerEnv, 'cacheGet').mockResolvedValue(null);
            const unit = {filename: 'out.c', contents: 'unit'};
            const {body, upstreamCompile} = await compileDownstreamOf(unitsHandoff, true, [unit], true);
            expect(upstreamCompile.mock.calls.map(call => call[4])).toEqual([0, BypassCache.Compilation]);
            expect(body.input.files).toEqual([{filename: 'own.h', contents: 'own'}, unit]);
        });

        it("fails when compiling the upstream again doesn't make its extra units", async () => {
            vi.spyOn(compileHandler.compilerEnv, 'cacheGet').mockResolvedValue(null);
            const {body} = await compileDownstreamOf(unitsHandoff);
            expect(body.stderr).toEqual([{text: "<Upstream's extra units weren't kept>"}]);
        });

        it("fails with the upstream's hand-off error", async () => {
            const {body} = await compileDownstreamOf({error: 'The compilation failed'});
            expect(body).toEqual({
                code: -1,
                timedOut: false,
                stdout: [],
                stderr: [{text: '<Upstream: The compilation failed>'}],
            });
        });

        it("doesn't compile an upstream that can't hand on its output", async () => {
            const {body, upstreamCompile} = await compileDownstreamOf(undefined, false);
            expect(body.stderr).toEqual([{text: "<Upstream can't hand on its output>"}]);
            expect(upstreamCompile).not.toHaveBeenCalled();
        });

        it('rejects an upstream or extra units on a project build', async () => {
            const files = [{filename: 'out.c', contents: 'unit'}];
            for (const compilerOptions of [{upstream}, {extraUnits: ['out.c']}]) {
                const res = await request(app)
                    .post('/up/build/cmake')
                    .send({source: '', files, options: {compilerOptions}})
                    .expect(400);
                expect(res.text).toContain("A project build can't take an upstream or extra units");
            }
        });
    });

    describe('Compiler executable discovery', () => {
        afterEach(() => vi.restoreAllMocks());

        function makeCompiler(skipExeCheck: boolean): PreliminaryCompilerInfo {
            return {
                id: 'remote-only',
                lang: 'a',
                exe: '/remote-only/compiler',
                compilerType: 'fake-for-test',
                skipExeCheck,
            } as unknown as PreliminaryCompilerInfo;
        }

        it('initialises a compiler that skips the exe check without statting it', async () => {
            const stat = vi.spyOn(fs, 'stat');
            const initialise = vi.spyOn(FakeCompiler.prototype, 'initialise').mockResolvedValue({} as BaseCompiler);

            const compiler = await compileHandler.create(makeCompiler(true));

            expect(compiler).not.toBeNull();
            expect(stat).not.toHaveBeenCalled();
            expect(initialise).toHaveBeenCalledWith(expect.any(Date), null, false);
        });

        it('still rejects a missing local compiler exe', async () => {
            const stat = vi.spyOn(fs, 'stat').mockRejectedValue(new Error('ENOENT'));
            const initialise = vi.spyOn(FakeCompiler.prototype, 'initialise');

            const compiler = await compileHandler.create(makeCompiler(false));

            expect(compiler).toBeNull();
            expect(stat).toHaveBeenCalledWith('/remote-only/compiler');
            expect(initialise).not.toHaveBeenCalled();
        });

        it('rejects a compiler whose exe is not on the PATH', async () => {
            const initialise = vi.spyOn(FakeCompiler.prototype, 'initialise');

            const compiler = await compileHandler.create({
                ...makeCompiler(false),
                exe: 'no-such-compiler-exe-on-path',
            });

            expect(compiler).toBeNull();
            expect(initialise).not.toHaveBeenCalled();
        });

        it('resolves a compiler exe from the PATH and initialises it', async () => {
            const initialise = vi.spyOn(FakeCompiler.prototype, 'initialise').mockResolvedValue({} as BaseCompiler);
            const info = {...makeCompiler(false), exe: 'node'};

            const compiler = await compileHandler.create(info);

            expect(compiler).not.toBeNull();
            expect(path.isAbsolute(info.exe)).toBe(true);
            expect(initialise).toHaveBeenCalledOnce();
        });
    });
});

describe('Compile request logging', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it("leaves an upstream's source and files out of the log", () => {
        const info = vi.spyOn(logger, 'info').mockImplementation(() => logger);
        const handler = Object.create(CompileHandler.prototype);
        Object.assign(handler, {compilerEnv: {logCompilationCacheAccesses: true}});
        const upstream = {
            compiler: 'cppfront',
            lang: 'cpp2',
            source: 'secret source',
            options: {},
            files: [{filename: 'other.h', contents: 'secret file'}],
        };
        const req = {
            body: {source: '', options: {userArguments: '-O2', compilerOptions: {upstream}}},
            query: {},
            get: () => 'application/json',
        };

        handler.logCompileRequest(req, {getInfo: () => ({id: 'g130'})});

        const logged = String(info.mock.calls[0][0]);
        expect(logged).not.toContain('secret');
        expect(logged).toContain('"upstream":{"compiler":"cppfront","lang":"cpp2"}');
        expect(logged).toContain('"userArguments":"-O2"');
    });
});

describe('Compile request log fields', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    function logged(body: unknown) {
        const info = vi.spyOn(logger, 'info').mockImplementation(() => logger);
        const handler = Object.create(CompileHandler.prototype);
        Object.assign(handler, {compilerEnv: {logCompilationCacheAccesses: true}});
        const req = {body, query: {}, get: () => 'application/json'};
        handler.logCompileRequest(req, {
            getInfo: () => ({id: 'g130'}),
            getDefaultFilters: () => ({intel: true, binary: false}),
        });
        return String(info.mock.calls[0][0]);
    }

    it('logs only the known fields of a JSON request', () => {
        const line = logged({
            compiler: 'g130',
            source: '',
            unknownField: 'secret',
            options: {
                userArguments: '-O2',
                filters: {intel: true},
                libraries: [{id: 'fmt', version: '1000'}],
                tools: [{id: 'pahole', args: '-x', stdin: 'secret stdin'}],
                executeParameters: {args: 'secret args', stdin: 'secret input'},
                compilerOptions: {overrides: [{name: 'env', values: [{name: 'TOKEN', value: 'secret env'}]}]},
            },
        });

        expect(line).not.toContain('secret');
        expect(line).toContain(
            'body={"compiler":"g130","options":{"userArguments":"-O2","filters":{"intel":true},' +
                '"libraries":[{"id":"fmt","version":"1000"}],"tools":[{"id":"pahole","args":"-x"}]}}',
        );
    });

    it('logs the arguments and filters of a form request', () => {
        const line = logged({
            compiler: 'g130',
            source: 'secret source',
            userArguments: '-O2',
            intel: 'true',
            executeParametersStdin: 'secret input',
        });

        expect(line).not.toContain('secret');
        expect(line).toContain('body={"compiler":"g130","userArguments":"-O2","intel":"true"}');
    });
});
