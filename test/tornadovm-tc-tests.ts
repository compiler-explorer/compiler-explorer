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
import os from 'node:os';
import path from 'node:path';

import {beforeAll, describe, expect, it, vi} from 'vitest';

import {CompilationEnvironment} from '../lib/compilation-env.js';
import {TornadoVmTcCompiler} from '../lib/compilers/index.js';
import {CompilerInfo} from '../types/compiler.interfaces.js';
import {makeCompilationEnvironment} from './utils.js';

const languages = {
    java: {id: 'java'},
};

const info = {
    exe: null,
    remote: true,
    lang: languages.java.id,
} as unknown as CompilerInfo;

describe('TornadoVM TC', () => {
    let env: CompilationEnvironment;

    beforeAll(() => {
        env = makeCompilationEnvironment({languages});
    });

    it('maps each statement to the Java line in its trailing comment', async () => {
        const compiler = new TornadoVmTcCompiler(info, env);
        const cuda = [
            '// ===== Saxpy.saxpy =====',
            'extern "C" __global__ void Saxpy_saxpy(float alpha) {',
            '  i = (int) (blockIdx.x * blockDim.x + threadIdx.x);',
            '    y_data[v6] = fmaf(alpha, x_data[v6], y_data[v6]);  // Saxpy.java:9',
            '}',
            '',
        ].join('\n');
        const result = await compiler.processAsm({asm: cuda});
        expect(result.asm).toEqual([
            {text: '// ===== Saxpy.saxpy =====', source: null},
            {text: 'extern "C" __global__ void Saxpy_saxpy(float alpha) {', source: null},
            {text: '  i = (int) (blockIdx.x * blockDim.x + threadIdx.x);', source: null},
            {text: '    y_data[v6] = fmaf(alpha, x_data[v6], y_data[v6]);', source: {file: null, line: 9}},
            {text: '}', source: null},
        ]);
    });

    it('passes an error document through', async () => {
        const compiler = new TornadoVmTcCompiler(info, env);
        expect((await compiler.processAsm({asm: '<No output file>'})).asm).toEqual([
            {text: '<No output file>', source: null},
        ]);
    });

    it('gives the target options to TC and the rest to javac', () => {
        const compiler = new TornadoVmTcCompiler(info, env);
        expect(compiler.splitOptions(['--cc', '90', '-Xlint:all', '--fp16', 'off'])).toEqual({
            tc: ['--cc', '90', '--fp16', 'off'],
            javac: ['-Xlint:all'],
        });
    });

    it('reports success when any kernel compiled, so one refusal does not hide the others', () => {
        const compiler = new TornadoVmTcCompiler(info, env);
        const refused = '// ===== K.a =====\n// K.java:3: error: TC-E4010 TileContext kernels ...\n\n';
        const compiled = '// ===== K.b =====\nextern "C" __global__ void K_b() {\n}\n';
        expect(compiler.compiledAnyKernel(refused)).toBe(false);
        expect(compiler.compiledAnyKernel(refused + compiled)).toBe(true);
    });

    it('passes --arg to TC', () => {
        const compiler = new TornadoVmTcCompiler(info, env);
        expect(compiler.splitOptions(['--arg', 'n=1024', '-Xlint:all']).tc).toEqual(['--arg', 'n=1024']);
    });

    it('never asks for javap', () => {
        const compiler = new TornadoVmTcCompiler(info, env);
        const filters = {binary: true} as any;
        compiler.optionsForFilter(filters);
        expect(filters.binary).toBe(false);
    });

    it('shows HIP output as CUDA, the language CE lists HIP compilers under', () => {
        const compiler = new TornadoVmTcCompiler(info, env);
        compiler.target = 'hip';
        expect(compiler.getCompilerResultLanguageId()).toEqual('cuda');
        expect(compiler.getOutputFilename('/tmp/ce')).toMatch(/\.hip$/);
    });

    it('runs TC on the JDK of the configured runtime, not on JAVA_HOME or the PATH', () => {
        const compiler = new TornadoVmTcCompiler(info, env);
        compiler.javaRuntime = '/opt/compiler-explorer/jdk-25.0.2/bin/java';
        expect(compiler.javaHome()).toEqual('/opt/compiler-explorer/jdk-25.0.2');
    });

    describe('runCompiler', () => {
        async function run(options: (inputFilename: string) => string[]) {
            const compiler = new TornadoVmTcCompiler(info, env);
            compiler.tornadovmHome = '/opt/tornadovm';
            compiler.javaRuntime = '/opt/compiler-explorer/jdk-25.0.2/bin/java';
            compiler.tornadoApiJars = async () => ['/opt/tornadovm/share/java/tornado/tornado-api.jar'];
            compiler.needsPreview = async () => false;
            const calls: {exe: string; args: string[]}[] = [];
            (compiler as any).exec = async (exe: string, args: string[]) => {
                calls.push({exe, args});
                return {
                    code: 0,
                    stdout: '',
                    stderr: '',
                    okToCache: true,
                    timedOut: false,
                    truncated: false,
                    filenameTransform: (f: string) => f,
                };
            };
            const dirPath = await fs.mkdtemp(path.join(os.tmpdir(), 'tornadovm-tc-tests-'));
            try {
                const inputFilename = path.join(dirPath, 'example.java');
                await compiler.runCompiler('javac', options(inputFilename), inputFilename, {} as any);
                return {dirPath, inputFilename, javac: calls[0].args, tc: calls[1].args};
            } finally {
                await fs.rm(dirPath, {recursive: true, force: true});
            }
        }

        it('puts library jars on the classpath rather than passing them to javac as files', async () => {
            const jar = '/opt/compiler-explorer/libs/java/foo/foo.jar';
            const {dirPath, inputFilename, javac, tc} = await run(input => [
                '-g',
                '--cc',
                '90',
                '-Xlint:all',
                input,
                jar,
            ]);
            expect(javac).toEqual([
                '-cp',
                `/opt/tornadovm/share/java/tornado/tornado-api.jar:${jar}`,
                '-d',
                dirPath,
                '-g',
                '-Xlint:all',
                inputFilename,
            ]);
            expect(tc).toEqual(['emit', '--target', 'cuda', '--cc', '90', '--cp', `${dirPath}:${jar}`, '--all']);
        });
    });

    it('finds the source file itself, so a user option ending in .java keeps the options after it', async () => {
        const compiler = new TornadoVmTcCompiler(info, env);
        compiler.javaRuntime = '/opt/jdk/bin/java';
        vi.spyOn(compiler, 'needsPreview').mockResolvedValue(false);
        vi.spyOn(compiler, 'tornadoApiJars').mockResolvedValue([]);
        const calls: string[][] = [];
        vi.spyOn(compiler, 'exec').mockImplementation(async (_exe, args) => {
            calls.push(args);
            return {code: 1, stdout: '', stderr: '', filenameTransform: (f: string) => f} as any;
        });
        const input = '/tmp/ce-tornado-test/Example.java';
        await compiler.runCompiler('javac', ['-Afile=Notes.java', '--cc', '90', input], input, {env: {}} as any);
        expect(calls[0]).toEqual(['-cp', '', '-d', '/tmp/ce-tornado-test', '-Afile=Notes.java', input]);
    });
});
