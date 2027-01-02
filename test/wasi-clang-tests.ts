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

import {execFileSync} from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';

import {describe, expect, it, vi} from 'vitest';

import {WasiClangCompiler} from '../lib/compilers/wasi-clang.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, newTempDir} from './utils.js';

describe('WASI SDK clang hand-off', () => {
    it('links a module, and hands on the WAT that wasm-tools prints', async () => {
        const languages = {c: {id: 'c'}} as const;
        const env = makeCompilationEnvironment({languages, props: {wasmTools: '/opt/wasm-tools'}});
        const compiler = new WasiClangCompiler(
            makeFakeCompilerInfo({exe: '/opt/wasi/bin/clang', lang: 'c', libPath: []}),
            env,
        );
        const dir = newTempDir();
        const outputFilename = path.join(dir, 'output.s');
        const exec = vi.spyOn(compiler, 'exec').mockImplementation(async (_exe, args) => {
            if (args[0] === 'print') await fs.writeFile(args[args.indexOf('-o') + 1], '(module)');
            return {code: 0} as any;
        });
        const compilationOptions = ['-g', '-o', outputFilename, '-S', 'example.c'];
        const handoff = await (compiler as any).getHandoff(
            {code: 0, dirPath: dir, compilationOptions},
            outputFilename,
            {},
        );
        const module = path.join(dir, 'handoff', 'handoff.wasm');
        expect(exec.mock.calls.map(call => [call[0], call[1]])).toEqual([
            [
                '/opt/wasi/bin/clang',
                [
                    '-g',
                    '-o',
                    module,
                    'example.c',
                    '-nostdlib',
                    '-Wl,--no-entry',
                    '-Wl,--export-all',
                    '-Wl,--allow-undefined',
                    '-Wl,--strip-debug',
                ],
            ],
            ['/opt/wasm-tools', ['print', module, '-o', path.join(dir, 'handoff', 'handoff.wat')]],
        ]);
        expect(handoff.lang).toEqual('wasm');
        expect(handoff.files).toEqual([{filename: 'handoff.wat', contents: '(module)'}]);
    });
});

describe('WASI SDK clang programs', () => {
    const languages = {c: {id: 'c'}} as const;
    const make = (props: Record<string, unknown>) =>
        new WasiClangCompiler(
            makeFakeCompilerInfo({
                exe: '/opt/wasi/bin/clang',
                lang: 'c',
                libPath: [],
                externalparser: {id: 'CEAsmParser', exe: process.execPath, args: ''},
            }),
            makeCompilationEnvironment({languages, props}),
        ) as any;
    const result = {
        stdout: '',
        stderr: '',
        execTime: 40,
        timedOut: false,
        okToCache: true,
        filenameTransform: (f: string) => f,
    };
    const linker = async (_exe: string, args: string[]) => {
        await fs.writeFile(args[args.indexOf('-o') + 1], '\0asm\x01\0\0\0');
        return {...result, code: 0};
    };
    const build = (compiler: any, dir: string, output = 'output.s') => {
        const options = ['-O2', '-o', path.join(dir, output), 'example.c'];
        return compiler.buildExecutable('/opt/wasi/bin/clang', options, path.join(dir, 'example.c'), {timeoutMs: 100});
    };

    it('links a module and compiles it to native code in what is left of the time', async () => {
        for (const name of ['output.s', 'mine']) {
            const compiler = make({wasmtime: '/opt/wasmtime-1/wasmtime'});
            const dir = newTempDir();
            const exec = vi.spyOn(compiler, 'exec').mockImplementation(linker as any);
            const built = await build(compiler, dir, name);
            const [linking, compiling] = exec.mock.calls as any[];
            expect(linking[1]).toEqual([
                '-O2',
                '-o',
                path.join(dir, name),
                'example.c',
                `-Wl,--allow-undefined-file=${path.join(dir, 'output.undefined')}`,
            ]);
            expect(compiling[0]).toBe('/opt/wasmtime-1/wasmtime');
            expect(compiling[1].slice(-3)).toEqual([path.join(dir, `${name}.wasm`), '-o', path.join(dir, name)]);
            expect(compiling[2].timeoutMs).toBe(60);
            expect(built).toMatchObject({code: 0, execTime: 80, timedOut: false, okToCache: true});
        }
    });

    it("doesn't cache a build whose second half timed out", async () => {
        const compiler = make({wasmtime: '/opt/wasmtime-1/wasmtime'});
        vi.spyOn(compiler, 'exec')
            .mockImplementationOnce(linker as any)
            .mockResolvedValueOnce({...result, code: -1, stderr: 'Killed', timedOut: true, okToCache: false});
        const built = await build(compiler, newTempDir());
        expect(built).toMatchObject({code: -1, timedOut: true, okToCache: false});
        expect(built.stderr.at(-1).text).toBe('Killed');
    });

    it("compiles a project's module, and leaves anything else that it built", async () => {
        const compiler = make({wasmtime: '/opt/wasmtime-1/wasmtime'});
        const dir = newTempDir();
        const exec = vi.spyOn(compiler, 'exec').mockResolvedValue({...result, code: 1});
        const artifact = path.join(dir, 'output.s');
        await compiler.prepareArtifactExecution(artifact);
        await fs.writeFile(artifact, '#!/bin/sh');
        await compiler.prepareArtifactExecution(artifact);
        // Opening a named pipe would wait for something to write to it.
        const pipe = path.join(dir, 'pipe');
        if (process.platform !== 'win32') execFileSync('mkfifo', [pipe]);
        await compiler.prepareArtifactExecution(pipe);
        expect(exec).not.toHaveBeenCalled();
        await fs.writeFile(artifact, '\0asm\x01\0\0\0');
        await compiler.prepareArtifactExecution(artifact);
        expect(exec).toHaveBeenCalledTimes(1);
        // wasmtime couldn't, so the module is what there is to run.
        expect((await fs.readFile(artifact)).length).toBe(8);
        // It isn't kept, and its disassembly is still parsed, which takes a result that could be.
        const project = {executableFilename: artifact, result: {okToCache: true}};
        expect(await compiler.storePackageWithExecutable('hash', dir, project)).toBe(false);
        expect(project.result.okToCache).toBe(true);
    });

    it("shows a project's main, and doesn't cache a project without a package", async () => {
        const compiler = make({wasmtime: '/opt/wasmtime-1/wasmtime'});
        // The site's own parser would hide it before it is renamed.
        expect(compiler.externalparser).toBeNull();
        expect(compiler.postProcessObjdumpOutput('000000a1 <__original_main>:')).toBe('000000a1 <main>:');
        const cachePut = vi.spyOn(compiler.env, 'cachePut').mockResolvedValue(undefined);
        expect(await compiler.cacheProjectBuild({}, {result: {okToCache: true}, packageStoreFailed: true})).toBe(false);
        expect(await compiler.cacheProjectBuild({}, {result: {okToCache: true}})).toBe(true);
        expect(cachePut).toHaveBeenCalledTimes(1);
    });

    it('has the tools that read a binary look at the module', async () => {
        const compiler = make({wasmtime: '/opt/wasmtime-1/wasmtime'});
        const dir = newTempDir();
        const key = {backendOptions: {}, libraries: []};
        const tooled = () => path.basename(compiler.getCompilationInfo(key, {}, dir).executableFilename);
        expect(tooled()).toBe('output.s');
        await fs.writeFile(path.join(dir, 'output.s.wasm'), '');
        expect(tooled()).toBe('output.s.wasm');
    });

    it('links a project as it links a single file', async () => {
        const dir = newTempDir();
        const params = (compiler: any) =>
            compiler.createCmakeExecParams({env: {}}, dir, {libraries: [], options: []}, undefined).env.LDFLAGS;
        const plain = params(make({}));
        expect(plain).not.toContain('undefined');
        expect(params(make({wasmtime: '/opt/wasmtime-1/wasmtime'}))).toBe(
            `${plain} -Wl,--allow-undefined-file=${path.join(dir, 'output.undefined')}`,
        );
    });

    it('is any other clang where there is no wasmtime', async () => {
        const compiler = make({});
        const exec = vi.spyOn(compiler, 'exec').mockResolvedValue({...result, code: 0});
        await build(compiler, newTempDir());
        expect(exec).toHaveBeenCalledTimes(1);
        expect(compiler.runner).toBeUndefined();
    });
});
