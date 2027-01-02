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
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS AND CONTRIBUTORS BE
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

import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {BaseCompiler} from '../lib/base-compiler.js';
import {DotNetCoreClrCompiler} from '../lib/compilers/dotnet.js';
import {CompilationResult} from '../types/compilation/compilation.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from './utils.js';

const languages = {csharp: {id: 'csharp'}};
const compilerInfo = {
    targetFramework: 'net10.0',
    sdkVersion: '10.0.100',
    sdkMajorVersion: 10,
    compilerPath: '/fake/csc.dll',
};

function result(code: number, text = ''): CompilationResult {
    return {code, okToCache: true, stdout: text ? [{text}] : [], stderr: [], timedOut: false} as CompilationResult;
}

const cs8805 = '<source>(2,1): error CS8805: Program using top-level statements must be an executable.';

describe('.NET Roslyn compilers', () => {
    let compiler: DotNetCoreClrCompiler;
    let dir: string;

    beforeEach(async () => {
        const ce = makeCompilationEnvironment({
            languages,
            props: {
                'compiler.dotnettest.buildConfig': 'Release',
                'compiler.dotnettest.clrDir': '/fake/clr',
                'compiler.dotnettest.langVersion': 'latest',
            },
        });
        compiler = new DotNetCoreClrCompiler(
            makeFakeCompilerInfo({
                remote: {target: 'foo', path: 'bar', cmakePath: 'cmake', basePath: '/'},
                lang: 'csharp' as any,
                ldPath: [],
                libPath: [],
                supportsExecute: false,
                options: '',
                exe: '/fake/dotnet',
                id: 'dotnettest',
                group: 'dotnetcoreclr',
            }),
            ce,
        );
        vi.spyOn(compiler, 'getRefAssembliesAndAnalyzers').mockResolvedValue({refAssemblies: [], analyzers: []});
        dir = await fs.mkdtemp(path.join(os.tmpdir(), 'ce-dotnet-'));
    });

    afterEach(async () => {
        vi.restoreAllMocks();
        await fs.rm(dir, {recursive: true, force: true});
    });

    async function run(compilerOptions: string[], buildToBinary: boolean, results: CompilationResult[]) {
        const targets: string[][] = [];
        vi.spyOn(BaseCompiler.prototype, 'runCompiler').mockImplementation(async (_c, options) => {
            targets.push(options.filter(o => /^[-/](target|t):/.test(o)));
            return results.shift()!;
        });
        const res = await compiler.runCsc(
            '/fake/dotnet',
            compilerInfo,
            path.join(dir, 'example.cs'),
            path.join(dir, 'out.dll'),
            compiler.getDefaultExecOptions(),
            compilerOptions,
            buildToBinary,
        );
        return {res, targets};
    }

    it.each(['cs', 'vb'])('compiles all .%s sources in a project exactly once', async ext => {
        const main = path.join(dir, `example.${ext}`);
        const nested = path.join(dir, 'parts', `Other half.${ext}`);
        const other = path.join(dir, ext === 'cs' ? 'ignore.vb' : 'ignore.cs');
        const info = path.join(dir, `AssemblyInfo.${ext}`);
        await fs.mkdir(path.dirname(nested));
        await Promise.all([main, nested, other].map(file => fs.writeFile(file, '')));

        const roslyn = vi.spyOn(BaseCompiler.prototype, 'runCompiler').mockResolvedValue(result(0));
        const compile = ext === 'cs' ? compiler.runCsc : compiler.runVbc;
        await compile.call(
            compiler,
            '/fake/dotnet',
            compilerInfo,
            main,
            path.join(dir, 'out.dll'),
            compiler.getDefaultExecOptions(),
            [],
        );

        const args = roslyn.mock.calls[0][1];
        expect(args.filter(arg => arg.endsWith(`.${ext}`))).toEqual([main, nested, info]);
        expect(args).not.toContain(other);
    });

    it.each(['AssemblyInfo.cs', 'Properties/AssemblyInfo.cs'])('uses project-supplied %s', async name => {
        const file = path.join(dir, name);
        await fs.mkdir(path.dirname(file), {recursive: true});
        const source = '[assembly: System.Reflection.AssemblyTitle("MyProject")]';
        await fs.writeFile(file, source);
        await run([], false, [result(0)]);
        expect(await fs.readFile(file, 'utf8')).toBe(source);
        const args = vi.mocked(BaseCompiler.prototype.runCompiler).mock.calls[0][1];
        expect(args.filter(arg => arg.endsWith('AssemblyInfo.cs'))).toEqual([file]);
    });

    it('retries top-level statements as an executable', async () => {
        const {res, targets} = await run([], false, [result(1, cs8805), result(0)]);
        expect(targets).toEqual([['-target:library'], ['-target:exe']]);
        expect(res.code).toEqual(0);
    });

    it('does not retry on other errors', async () => {
        const {targets} = await run([], false, [result(1, 'error CS1002: ; expected')]);
        expect(targets).toEqual([['-target:library']]);
    });

    it('does not retry when the user chose a target', async () => {
        const {targets} = await run(['-target:library'], false, [result(1, cs8805)]);
        expect(targets).toHaveLength(1);
    });

    it.each(['--targetarch riscv64', '--targetarch=riscv64', '--targetarch= riscv64'])('handles %s', async args => {
        compiler.compiler.group = 'dotnetnativeaot';
        vi.spyOn(compiler, 'getCompilerInfo').mockResolvedValue(compilerInfo);
        vi.spyOn(compiler, 'buildToDll').mockResolvedValue(result(0));
        const runIlc = vi.spyOn(compiler, 'runIlc').mockResolvedValue(result(0));
        await compiler.runCompiler('', [...args.split(' '), 'example.cs'], 'example.cs', {env: {}} as any, {} as any);
        expect(runIlc.mock.calls[0][1]).toEqual('riscv64');
    });
});
