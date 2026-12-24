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

import fs from 'node:fs/promises';
import path from 'node:path';

import {beforeEach, describe, expect, it, vi} from 'vitest';

import {ISPCCompiler} from '../../lib/compilers/index.js';
import type {CompilationInfo, CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, newTempDir} from '../utils.js';

describe('ISPC with several targets', () => {
    let compiler: ISPCCompiler;
    let dirPath: string;

    beforeEach(() => {
        compiler = new ISPCCompiler(
            makeFakeCompilerInfo({
                id: 'ispc',
                exe: 'ispc',
                lang: 'ispc',
                objdumper: 'objdump',
                objdumperType: 'default',
            }),
            makeCompilationEnvironment({
                languages: {ispc: {id: 'ispc'}},
                props: {'compiler.ispc.executableLinker': 'gcc'},
            }),
        );
        dirPath = newTempDir();
    });

    const write = (name: string, contents: string) => fs.writeFile(path.join(dirPath, name), contents);

    async function targetsOf(outputFilename: string, filters: ParseFiltersAndOutputOptions = {}, code = 0) {
        const result = await compiler.extractDeviceCode(
            {code, dirPath, asmSize: 1, asm: 'dispatch code'} as unknown as CompilationResult,
            filters,
            {outputFilename: path.join(dirPath, outputFilename), options: [] as string[]} as CompilationInfo,
        );
        expect(result.asm).toEqual('dispatch code');
        return Object.fromEntries(
            Object.entries(result.devices!).map(([target, {asm}]) => [
                target,
                (asm as {text: string}[]).map(line => line.text),
            ]),
        );
    }

    it('shows the assembly of each target', async () => {
        await write('output.s', 'scale:\n\tcallq\t__system_best_isa\n');
        await write('output_avx2.s', 'scale_avx2:\n\tvmulps\t(%rdi,%rax,4), %ymm1, %ymm2\n');
        await write('output_avx512skx.s', 'scale_avx512skx:\n\tvmulps\t(%rdi,%rax,4), %zmm1, %zmm2\n');

        expect(compiler.getInfo().supportsDeviceAsmView).toBe(true);
        expect(await targetsOf('output.s')).toEqual({
            avx2: ['scale_avx2:', '        vmulps  (%rdi,%rax,4), %ymm1, %ymm2'],
            avx512skx: ['scale_avx512skx:', '        vmulps  (%rdi,%rax,4), %zmm1, %zmm2'],
        });
    });

    it('shows the object code of each target', async () => {
        for (const name of ['output.o', 'output_avx2.o', 'output_avx512skx.o']) await write(name, '');
        vi.spyOn(compiler, 'exec').mockImplementation(async (_exe, args) => {
            const target = path.basename(args.find(arg => arg.endsWith('.o'))!, '.o').replace('output', 'scale');
            const stdout = `0000000000000000 <${target}>:\n   0:\tc3                   \tret\n`;
            return {code: 0, stdout, stderr: '', execTime: 0, timedOut: false} as any;
        });

        expect(await targetsOf('output.o', {binaryObject: true})).toEqual({
            avx2: ['scale_avx2:', ' ret'],
            avx512skx: ['scale_avx512skx:', ' ret'],
        });
    });

    it('lists no targets when there is only one or the compilation failed', async () => {
        await write('output.s', 'scale:\n\tretq\n');
        await write('output_ispc.h', '#pragma once\n');
        expect(await targetsOf('output.s')).toEqual({});

        await write('output_avx2.s', 'scale_avx2:\n');
        expect(await targetsOf('output.s', {}, 1)).toEqual({});
    });

    it('links the code of every target into the program', async () => {
        for (const name of ['output.o', 'output_avx2.o', 'output_avx512skx.o']) await write(name, '');
        const exec = vi.spyOn(compiler, 'exec').mockResolvedValue({code: 0} as any);
        const output = path.join(dirPath, 'output.o');

        await compiler.linkExecutable(['-g', '-o', output], {} as any);

        const targetFiles = ['output_avx2.o', 'output_avx512skx.o'].map(name => path.join(dirPath, name));
        expect(exec).toHaveBeenCalledWith('gcc', ['-o', output, `${output}.tmp`, ...targetFiles], {});
        expect(await targetsOf('output.o', {binary: true})).toEqual({});
    });
});
