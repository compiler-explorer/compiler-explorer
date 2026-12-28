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

import * as fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

import {afterEach, describe, expect, it, vi} from 'vitest';

import {GCCCompiler, NvcppCompiler} from '../../lib/compilers/index.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, makeFakeParseFiltersAndOutputOptions} from '../utils.js';

describe('nvcpp tests', () => {
    const languages = {'c++': {id: 'c++'}};

    function makeNvcpp(infoOverrides: Record<string, any> = {}, props: Record<string, any> = {}): NvcppCompiler {
        const info = makeFakeCompilerInfo({
            id: 'nvcxx_x86_cxx26_9',
            exe: '/opt/nvhpc/bin/nvc++',
            remote: {target: '', path: '', cmakePath: '', basePath: ''},
            lang: 'c++',
            ldPath: [],
            nvdisasm: '/opt/nvhpc/cuda/bin/nvdisasm',
            ...infoOverrides,
        });
        return new NvcppCompiler(info as any, makeCompilationEnvironment({languages, props}));
    }

    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('extends GCCCompiler and enables device asm view and preprocessed handoff', () => {
        const nvcpp = makeNvcpp();
        expect(nvcpp).toBeInstanceOf(GCCCompiler);
        expect(NvcppCompiler.key).toBe('nvcpp');
        expect(nvcpp.compiler.supportsDeviceAsmView).toBe(true);
        expect(nvcpp.compiler.handoffFromOptions).toBe(true);
        expect(nvcpp.getHandoffLanguage(['-E'])).toBe('c++');
        expect(nvcpp.getHandoffLanguage([])).toEqual({error: expect.stringContaining('-E')});
    });

    describe('optionsForFilter', () => {
        const asmFilters = makeFakeParseFiltersAndOutputOptions({
            binary: false,
            binaryObject: false,
            execute: false,
        });

        it.each([
            {name: 'empty options', userOptions: []},
            {name: 'undefined options', userOptions: undefined},
            {name: 'host-only flags', userOptions: ['-O2', '-std=c++20']},
            {name: '-gpu without a programming model', userOptions: ['-gpu=cc80']},
            {name: '-acc=host', userOptions: ['-acc=host']},
            {name: '-acc=multicore', userOptions: ['-acc=multicore']},
            {name: '-acc=host,verystrict', userOptions: ['-acc=host,verystrict']},
            {name: '-acc=multicore,noautopar', userOptions: ['-acc=multicore,noautopar']},
            {name: '-acc disabled by -noacc', userOptions: ['-acc', '-noacc']},
            {name: '-acc overridden by -acc=host', userOptions: ['-acc', '-acc=host']},
            {name: 'bare -mp (CPU multicore)', userOptions: ['-mp']},
            {name: '-mp=multicore', userOptions: ['-mp=multicore']},
            {name: '-mp=ompt', userOptions: ['-mp=ompt']},
            {name: '-mp=gpu overridden by -mp=multicore', userOptions: ['-mp=gpu', '-mp=multicore']},
            {name: '-mp=gpu disabled by -nomp', userOptions: ['-mp=gpu', '-nomp']},
            {name: '-stdpar=multicore', userOptions: ['-stdpar=multicore']},
            {name: '-stdpar overridden by -stdpar=multicore', userOptions: ['-stdpar', '-stdpar=multicore']},
            {name: '-stdpar disabled by -nostdpar', userOptions: ['-stdpar', '-nostdpar']},
            {name: 'explicit -gpu=keep', userOptions: ['-cuda', '-gpu=keep']},
            {name: 'explicit -gpu=cc80,keep', userOptions: ['-cuda', '-gpu=cc80,keep']},
            {name: 'explicit -gpu=nokeep', userOptions: ['-cuda', '-gpu=nokeep']},
            {name: 'explicit -gpu=cc80,nokeep', userOptions: ['-cuda', '-gpu=cc80,nokeep']},
            {name: 'separate -gpu=cc80 and -gpu=nokeep', userOptions: ['-cuda', '-gpu=cc80', '-gpu=nokeep']},
        ])('does not add -gpu=keep for $name', ({userOptions}) => {
            const nvcpp = makeNvcpp();
            expect(nvcpp.optionsForFilter(asmFilters, 'output.s', userOptions)).not.toContain('-gpu=keep');
        });

        it.each([
            {name: '-cuda', userOptions: ['-cuda']},
            {name: '-cuda with -gpu=cc80', userOptions: ['-cuda', '-gpu=cc80']},
            {name: '-cuda with -gpu=keepptx', userOptions: ['-cuda', '-gpu=keepptx']},
            {name: 'bare -acc', userOptions: ['-acc']},
            {name: '-acc=gpu', userOptions: ['-acc=gpu']},
            {name: '-acc=gpu,verystrict', userOptions: ['-acc=gpu,verystrict']},
            {name: '-acc=verystrict (defaults to gpu)', userOptions: ['-acc=verystrict']},
            {name: '-acc=noautopar (defaults to gpu)', userOptions: ['-acc=noautopar']},
            {name: '-acc=host overridden by -acc=gpu', userOptions: ['-acc=host', '-acc=gpu']},
            {name: '-acc=host overridden by bare -acc', userOptions: ['-acc=host', '-acc']},
            {
                name: '-acc=host reset by -noacc then -acc=verystrict',
                userOptions: ['-acc=host', '-noacc', '-acc=verystrict'],
            },
            {name: '-mp=gpu', userOptions: ['-mp=gpu']},
            {name: '-mp=gpu,ompt', userOptions: ['-mp=gpu,ompt']},
            {name: '-mp=ompt,gpu', userOptions: ['-mp=ompt,gpu']},
            {name: 'bare -stdpar', userOptions: ['-stdpar']},
            {name: '-stdpar=gpu', userOptions: ['-stdpar=gpu']},
            {name: '-stdpar=multicore overridden by -stdpar=gpu', userOptions: ['-stdpar=multicore', '-stdpar=gpu']},
            {name: '-stdpar=multicore overridden by bare -stdpar', userOptions: ['-stdpar=multicore', '-stdpar']},
            {name: 'mixed host OpenACC and GPU stdpar', userOptions: ['-acc=host', '-stdpar=gpu']},
        ])('adds -gpu=keep for $name', ({userOptions}) => {
            const nvcpp = makeNvcpp();
            expect(nvcpp.optionsForFilter(asmFilters, 'output.s', userOptions)).toContain('-gpu=keep');
        });

        it('adds -gpu=keep for binaryObject output', () => {
            const nvcpp = makeNvcpp({}, {'compiler.nvcxx_x86_cxx26_9.cuobjdump': '/opt/nvhpc/cuda/bin/cuobjdump'});
            const filters = makeFakeParseFiltersAndOutputOptions({
                binary: false,
                binaryObject: true,
                execute: false,
            });
            expect(nvcpp.optionsForFilter(filters, 'output.o', ['-cuda'])).toContain('-gpu=keep');
        });

        it('omits -gpu=keep for execute builds', () => {
            const nvcpp = makeNvcpp();
            const filters = makeFakeParseFiltersAndOutputOptions({
                binary: true,
                binaryObject: false,
                execute: true,
            });
            expect(nvcpp.optionsForFilter(filters, 'output.out', ['-cuda'])).not.toContain('-gpu=keep');
        });

        it('omits -gpu=keep in binary mode when cuobjdump is configured, and keeps it otherwise', () => {
            const binaryFilters = makeFakeParseFiltersAndOutputOptions({
                binary: true,
                binaryObject: false,
                execute: false,
            });
            const withCuobjdump = makeNvcpp(
                {},
                {'compiler.nvcxx_x86_cxx26_9.cuobjdump': '/opt/nvhpc/cuda/bin/cuobjdump'},
            );
            expect(withCuobjdump.optionsForFilter(binaryFilters, 'output.s', ['-cuda'])).not.toContain('-gpu=keep');

            const withoutCuobjdump = makeNvcpp();
            expect(withoutCuobjdump.optionsForFilter(binaryFilters, 'output.s', ['-cuda'])).toContain('-gpu=keep');
        });
    });

    describe('extractDeviceCode', () => {
        const ptx = '.version 8.0\n.target sm_80\n.address_size 64\n\n.visible .entry _Z6kernelv()\n{\n\tret;\n}\n';

        it('extracts PTX and disassembles cubin files from dirPath', async () => {
            const dirPath = await fs.mkdtemp(path.join(os.tmpdir(), 'ce-nvcpp-device-'));
            const ptxPath = path.join(dirPath, 'example.n001.ptx');
            const cubinPath = path.join(dirPath, 'example.n001.cubin');
            await fs.writeFile(ptxPath, ptx);
            await fs.writeFile(cubinPath, 'cubin bytes');

            try {
                const nvcpp = makeNvcpp();
                const execSpy = vi.spyOn(nvcpp as any, 'exec').mockResolvedValue({
                    code: 0,
                    stdout: '_Z6kernelv:\n        /*0000*/                   EXIT ;                     /* 0x000000000000794d */\n',
                    stderr: '',
                });

                const result = await nvcpp.extractDeviceCode(
                    {dirPath, devices: {}} as any,
                    {...nvcpp.getDefaultFilters(), binary: false, commentOnly: false, demangle: false},
                    {} as any,
                );

                expect(execSpy).toHaveBeenCalledWith(
                    '/opt/nvhpc/cuda/bin/nvdisasm',
                    ['-c', '-g', '-hex', cubinPath],
                    expect.objectContaining({customCwd: dirPath}),
                );
                expect(result.devices?.['PTX (n001)']?.asm).toEqual(
                    expect.arrayContaining([expect.objectContaining({text: expect.stringContaining('ret;')})]),
                );
                expect(result.devices?.['SASS (n001)']?.asm).toEqual(
                    expect.arrayContaining([expect.objectContaining({text: expect.stringContaining('EXIT')})]),
                );
            } finally {
                await fs.rm(dirPath, {recursive: true, force: true});
            }
        });

        it('runs cuobjdump in binary mode when cuobjdump is configured', async () => {
            const dirPath = await fs.mkdtemp(path.join(os.tmpdir(), 'ce-nvcpp-binary-'));
            try {
                const nvcpp = makeNvcpp({}, {'compiler.nvcxx_x86_cxx26_9.cuobjdump': '/opt/nvhpc/cuda/bin/cuobjdump'});
                const execSpy = vi.spyOn(nvcpp as any, 'exec').mockResolvedValue({
                    code: 0,
                    stdout: '',
                    stderr: '',
                });

                await nvcpp.extractDeviceCode(
                    {dirPath, devices: {}} as any,
                    {...nvcpp.getDefaultFilters(), binary: true, commentOnly: false, demangle: false},
                    {executableFilename: path.join(dirPath, 'output.s')} as any,
                );

                expect(execSpy).toHaveBeenCalledWith(
                    '/opt/nvhpc/cuda/bin/cuobjdump',
                    ['-xelf', 'all', path.join(dirPath, 'output.s')],
                    expect.objectContaining({customCwd: dirPath}),
                );
                expect(execSpy).toHaveBeenCalledWith(
                    '/opt/nvhpc/cuda/bin/cuobjdump',
                    ['-xptx', 'all', path.join(dirPath, 'output.s')],
                    expect.objectContaining({customCwd: dirPath}),
                );
            } finally {
                await fs.rm(dirPath, {recursive: true, force: true});
            }
        });
    });
});
