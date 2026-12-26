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
import type {CompilationEnvironment} from '../lib/compilation-env.js';
import {DotNetCoreClrCompiler, DotNetCrossgen2Compiler} from '../lib/compilers/dotnet.js';
import type {ClientOptionsType} from '../lib/options-handler.js';
import type {CompilationResult} from '../types/compilation/compilation.interfaces.js';
import {CompilerOverrideType} from '../types/compilation/compiler-overrides.interfaces.js';
import type {PreliminaryCompilerInfo} from '../types/compiler.interfaces.js';
import type {UnprocessedExecResult} from '../types/execution/execution.interfaces.js';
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

describe('.NET C# compiler target', () => {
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
                libsArr: [],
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
});

describe('.NET C# compiler options routing', () => {
    let dir: string;

    const okExecResult: UnprocessedExecResult = {
        code: 0,
        stdout: '',
        stderr: '',
        okToCache: true,
        timedOut: false,
        truncated: false,
        execTime: 0,
        filenameTransform: x => x,
    };

    function createCompiler<T extends DotNetCoreClrCompiler | DotNetCrossgen2Compiler>(
        CompilerClass: new (info: PreliminaryCompilerInfo, env: CompilationEnvironment) => T,
        options: {lang?: string; group?: string; clrDir?: string; explicitVersion?: string} = {},
    ): T {
        const lang = options.lang ?? 'csharp';
        const group = options.group ?? 'dotnetcoreclr';
        const clrDir = options.clrDir ?? path.join(dir, 'clr');
        const ce = makeCompilationEnvironment({
            languages: {[lang]: {id: lang}},
            props: {
                'compiler.dotnettest.buildConfig': 'Release',
                'compiler.dotnettest.clrDir': clrDir,
                'compiler.dotnettest.langVersion': 'latest',
            },
        });
        const compiler = new CompilerClass(
            makeFakeCompilerInfo({
                lang: lang as any,
                ldPath: [],
                libPath: [],
                libsArr: [],
                supportsExecute: false,
                options: '',
                exe: '/fake/dotnet',
                id: 'dotnettest',
                group,
                explicitVersion: options.explicitVersion,
            }),
            ce,
        );
        const dotnetCompiler = compiler as unknown as DotNetCoreClrCompiler;
        vi.spyOn(dotnetCompiler, 'getCompilerInfo').mockResolvedValue({
            ...compilerInfo,
            compilerPath: lang === 'vb' ? '/fake/vbc.dll' : '/fake/csc.dll',
        });
        vi.spyOn(dotnetCompiler, 'getRefAssembliesAndAnalyzers').mockResolvedValue({refAssemblies: [], analyzers: []});
        return compiler;
    }

    beforeEach(async () => {
        dir = await fs.mkdtemp(path.join(os.tmpdir(), 'ce-dotnet-opts-'));
    });

    afterEach(async () => {
        vi.restoreAllMocks();
        await fs.rm(dir, {recursive: true, force: true});
    });

    it('forwards standard C# compiler options directly without -compopt', async () => {
        const compiler = createCompiler(DotNetCoreClrCompiler);
        const inputFilename = path.join(dir, 'example.cs');
        const cscCalls: string[][] = [];
        const execCalls: Array<{cmd: string; args: string[]}> = [];

        vi.spyOn(BaseCompiler.prototype, 'runCompiler').mockImplementation(async (_c, args) => {
            cscCalls.push(args);
            return result(0);
        });
        vi.spyOn(compiler, 'exec').mockImplementation(async (cmd, args) => {
            execCalls.push({cmd, args});
            return okExecResult;
        });

        const directFlags = [
            '-optimize+',
            '-optimize-',
            '/optimize-',
            '-o-',
            '-checked+',
            '-unsafe-',
            '-define:TEST',
            '-d:FOO;BAR',
            '-langversion:preview',
            '-nullable:disable',
            '-features:strict',
            '-warn:4',
            '-nowarn:CS0168',
            '-warnaserror+',
            '-warnaserror+:CS0168',
            '-platform:x64',
            '-deterministic-',
            '-debug:embedded',
        ];

        const res = await compiler.runCompiler(
            '/fake/dotnet',
            [...directFlags, inputFilename],
            inputFilename,
            compiler.getDefaultExecOptions(),
            compiler.getDefaultFilters(),
        );

        expect(res.code).toEqual(0);
        expect(cscCalls).toHaveLength(1);
        for (const flag of directFlags) {
            expect(cscCalls[0]).toContain(flag);
        }

        expect(execCalls).toHaveLength(1);
        const corerunArgs = execCalls[0].args;
        for (const flag of directFlags) {
            expect(corerunArgs).not.toContain(flag);
        }
    });

    it('routes mixed C#, -compopt, env, and downstream tool options accurately', async () => {
        const compiler = createCompiler(DotNetCrossgen2Compiler, {group: 'dotnetcrossgen2'});
        const inputFilename = path.join(dir, 'example.cs');
        const cscCalls: string[][] = [];
        const execCalls: Array<{cmd: string; args: string[]}> = [];

        vi.spyOn(BaseCompiler.prototype, 'runCompiler').mockImplementation(async (_c, args) => {
            cscCalls.push(args);
            return result(0);
        });
        vi.spyOn(compiler, 'exec').mockImplementation(async (cmd, args) => {
            execCalls.push({cmd, args});
            return okExecResult;
        });

        const userOptions = [
            '-optimize-',
            '-O',
            '--optimize',
            '--codegenopt',
            'JitDisasm=MyMethod',
            '--targetarch',
            'arm64',
            '-define:TEST',
            '-compopt',
            '-customflag',
            '--compiler-options',
            '-otherflag',
            '--feature:System.Foo=false',
        ];

        await compiler.runCompiler(
            '/fake/dotnet',
            [...userOptions, inputFilename],
            inputFilename,
            compiler.getDefaultExecOptions(),
            compiler.getDefaultFilters(),
        );

        expect(cscCalls).toHaveLength(1);
        expect(cscCalls[0]).toContain('-optimize-');
        expect(cscCalls[0]).toContain('-define:TEST');
        expect(cscCalls[0]).toContain('-customflag');
        expect(cscCalls[0]).toContain('-otherflag');
        expect(cscCalls[0]).not.toContain('-O');
        expect(cscCalls[0]).not.toContain('--optimize');
        expect(cscCalls[0]).not.toContain('--codegenopt');
        expect(cscCalls[0]).not.toContain('--targetarch');
        expect(cscCalls[0]).not.toContain('--feature:System.Foo=false');

        expect(execCalls).toHaveLength(1);
        const crossgenArgs = execCalls[0].args;
        expect(crossgenArgs).toContain('-O');
        expect(crossgenArgs).toContain('--optimize');
        expect(crossgenArgs).toContain('--codegenopt');
        expect(crossgenArgs).toContain('JitDisasm=MyMethod');
        expect(crossgenArgs).toContain('--targetarch');
        expect(crossgenArgs).toContain('arm64');
        expect(crossgenArgs).toContain('--feature:System.Foo=false');
        expect(crossgenArgs).not.toContain('-optimize-');
        expect(crossgenArgs).not.toContain('-define:TEST');
        expect(crossgenArgs).not.toContain('-compopt');
        expect(crossgenArgs).not.toContain('-customflag');
        expect(crossgenArgs).not.toContain('--compiler-options');
        expect(crossgenArgs).not.toContain('-otherflag');
    });

    it('keeps -e env vars in CoreCLR .env and ignores dangling -compopt', async () => {
        const compiler = createCompiler(DotNetCoreClrCompiler);
        const inputFilename = path.join(dir, 'example.cs');
        const cscCalls: string[][] = [];

        vi.spyOn(BaseCompiler.prototype, 'runCompiler').mockImplementation(async (_c, args) => {
            cscCalls.push(args);
            return result(0);
        });
        vi.spyOn(compiler, 'exec').mockResolvedValue(okExecResult);

        await compiler.runCompiler(
            '/fake/dotnet',
            ['-e', 'DOTNET_TieredCompilation=1', '-checked+', '-compopt', inputFilename],
            inputFilename,
            compiler.getDefaultExecOptions(),
            compiler.getDefaultFilters(),
        );

        expect(cscCalls[0]).toContain('-checked+');
        expect(cscCalls[0]).not.toContain('DOTNET_TieredCompilation=1');

        const envContent = await fs.readFile(path.join(dir, '.env'), 'utf8');
        expect(envContent).toContain('DOTNET_TieredCompilation=1');
        expect(envContent).not.toContain('DOTNET_TieredCompilation=0');
    });

    it('does not misclassify downstream ildasm/ilspy flags as C# compiler options', () => {
        const compiler = createCompiler(DotNetCoreClrCompiler);
        const inputFilename = path.join(dir, 'example.cs');

        const extracted = compiler.extractCompilerOptions(
            ['-bytes', '-all', '-il', '-t', 'MyType', '-p', '-lv', 'CSharp11', '-O', '-optimize-', inputFilename],
            inputFilename,
        );

        expect(extracted).toEqual(['-optimize-']);
    });

    it('forwards direct C# compiler options in buildExecutable', async () => {
        const compiler = createCompiler(DotNetCoreClrCompiler);
        const inputFilename = path.join(dir, 'example.cs');
        const cscCalls: string[][] = [];

        vi.spyOn(BaseCompiler.prototype, 'runCompiler').mockImplementation(async (_c, args) => {
            cscCalls.push(args);
            return result(0);
        });

        await compiler.buildExecutable(
            '/fake/dotnet',
            ['-optimize-', '-checked+', '-define:TEST', '-e', 'DOTNET_TieredCompilation=1', inputFilename],
            inputFilename,
            compiler.getDefaultExecOptions(),
        );

        expect(cscCalls).toHaveLength(1);
        expect(cscCalls[0]).toContain('-target:exe');
        expect(cscCalls[0]).toContain('-optimize-');
        expect(cscCalls[0]).toContain('-checked+');
        expect(cscCalls[0]).toContain('-define:TEST');
        expect(cscCalls[0]).not.toContain('DOTNET_TieredCompilation=1');
    });

    it('does not auto-forward C# flags for non-C# .NET languages unless -compopt is used', () => {
        const vbCompiler = createCompiler(DotNetCoreClrCompiler, {lang: 'vb'});
        const inputFilename = path.join(dir, 'example.vb');

        const extracted = vbCompiler.extractCompilerOptions(
            ['-optimize-', '-define:TEST', '-compopt', '-optionstrict+', inputFilename],
            inputFilename,
        );

        expect(extracted).toEqual(['-optionstrict+']);
    });

    it('respects direct -target:library and preserves flags across CS8805 retry in runCompiler', async () => {
        const compiler = createCompiler(DotNetCoreClrCompiler);
        const inputFilename = path.join(dir, 'example.cs');
        const cscCalls: string[][] = [];

        vi.spyOn(BaseCompiler.prototype, 'runCompiler')
            .mockImplementationOnce(async (_c, args) => {
                cscCalls.push(args);
                return result(1, cs8805);
            })
            .mockImplementationOnce(async (_c, args) => {
                cscCalls.push(args);
                return result(0);
            });
        vi.spyOn(compiler, 'exec').mockResolvedValue(okExecResult);

        await compiler.runCompiler(
            '/fake/dotnet',
            ['-optimize-', inputFilename],
            inputFilename,
            compiler.getDefaultExecOptions(),
            compiler.getDefaultFilters(),
        );
        expect(cscCalls).toHaveLength(2);
        expect(cscCalls[0]).toContain('-target:library');
        expect(cscCalls[1]).toContain('-target:exe');
        expect(cscCalls[1]).toContain('-optimize-');

        cscCalls.length = 0;
        vi.spyOn(BaseCompiler.prototype, 'runCompiler').mockImplementationOnce(async (_c, args) => {
            cscCalls.push(args);
            return result(1, cs8805);
        });
        await compiler.runCompiler(
            '/fake/dotnet',
            ['-target:library', inputFilename],
            inputFilename,
            compiler.getDefaultExecOptions(),
            compiler.getDefaultFilters(),
        );
        expect(cscCalls).toHaveLength(1);
    });

    it('does not double-split pre-tokenized -compopt arguments containing spaces', () => {
        const compiler = createCompiler(DotNetCoreClrCompiler);
        const inputFilename = path.join(dir, 'example.cs');

        const extracted = compiler.extractCompilerOptions(
            ['-compopt', '-define:FOO BAR', '--compiler-options', '-customflag', inputFilename],
            inputFilename,
        );

        expect(extracted).toEqual(['-define:FOO BAR', '-customflag']);
    });

    it('applies compiler_options override through prepareArguments for C# and VB', async () => {
        const csCompiler = createCompiler(DotNetCoreClrCompiler);
        await csCompiler.populatePossibleOverrides();

        expect(csCompiler.compiler.possibleOverrides).toEqual(
            expect.arrayContaining([
                expect.objectContaining({
                    type: 'string',
                    name: CompilerOverrideType.compiler_options,
                    flags: ['--compiler-options', '<value>'],
                }),
            ]),
        );

        const inputFilename = path.join(dir, 'example.cs');
        const prepared = csCompiler.prepareArguments(
            ['-e', 'DOTNET_TieredCompilation=1'],
            csCompiler.getDefaultFilters(),
            {},
            inputFilename,
            path.join(dir, 'output.s'),
            [],
            [{name: CompilerOverrideType.compiler_options, value: '-optimize- -checked+ -define:"FOO BAR"'}],
        );

        const cscCalls: string[][] = [];
        const execCalls: Array<{cmd: string; args: string[]}> = [];
        vi.spyOn(BaseCompiler.prototype, 'runCompiler').mockImplementation(async (_c, args) => {
            cscCalls.push(args);
            return result(0);
        });
        vi.spyOn(csCompiler, 'exec').mockImplementation(async (cmd, args) => {
            execCalls.push({cmd, args});
            return okExecResult;
        });

        await csCompiler.runCompiler(
            '/fake/dotnet',
            prepared,
            inputFilename,
            csCompiler.getDefaultExecOptions(),
            csCompiler.getDefaultFilters(),
        );

        expect(cscCalls).toHaveLength(1);
        expect(cscCalls[0]).toContain('-optimize-');
        expect(cscCalls[0]).toContain('-checked+');
        expect(cscCalls[0]).toContain('-define:FOO BAR');
        expect(execCalls[0].args).not.toContain('--compiler-options');

        const vbCompiler = createCompiler(DotNetCoreClrCompiler, {lang: 'vb'});
        await vbCompiler.populatePossibleOverrides();
        const vbInput = path.join(dir, 'example.vb');
        const vbPrepared = vbCompiler.prepareArguments(
            [],
            vbCompiler.getDefaultFilters(),
            {},
            vbInput,
            path.join(dir, 'output.s'),
            [],
            [{name: CompilerOverrideType.compiler_options, value: '-optionstrict+ -nowarn:42016'}],
        );

        const vbcCalls: string[][] = [];
        vi.spyOn(BaseCompiler.prototype, 'runCompiler').mockImplementation(async (_c, args) => {
            vbcCalls.push(args);
            return result(0);
        });
        vi.spyOn(vbCompiler, 'exec').mockResolvedValue(okExecResult);

        await vbCompiler.runCompiler(
            '/fake/dotnet',
            vbPrepared,
            vbInput,
            vbCompiler.getDefaultExecOptions(),
            vbCompiler.getDefaultFilters(),
        );

        expect(vbcCalls).toHaveLength(1);
        expect(vbcCalls[0][0]).toBe('/fake/vbc.dll');
        expect(vbcCalls[0]).toContain('-optionstrict+');
        expect(vbcCalls[0]).toContain('-nowarn:42016');
    });

    it('populates C# popular arguments via DotNetParser without spawning gcc parser probes', async () => {
        const clientOptions = {libs: {}} as ClientOptionsType;
        const csCompiler = createCompiler(DotNetCoreClrCompiler, {explicitVersion: '10.0'});
        const execSpy = vi.spyOn(csCompiler, 'exec');

        const initialised = await csCompiler.initialise(new Date(), clientOptions, false);

        expect(initialised).toBe(csCompiler);
        expect(execSpy).not.toHaveBeenCalled();
        expect(csCompiler.compiler.cachedPossibleArguments).toBeUndefined();
        expect(Object.keys(csCompiler.possibleArguments.getPopularArguments())).toEqual([
            '-optimize-',
            '-checked+',
            '-define:TEST',
            '-langversion:preview',
            '-nullable:disable',
        ]);
        expect(Object.keys(csCompiler.possibleArguments.getPopularArguments(['-define:MY_SYM']))).toEqual([
            '-optimize-',
            '-checked+',
            '-langversion:preview',
            '-nullable:disable',
            '-unsafe-',
        ]);
        expect(csCompiler.compiler.possibleOverrides).toEqual(
            expect.arrayContaining([
                expect.objectContaining({
                    type: 'string',
                    name: CompilerOverrideType.compiler_options,
                }),
            ]),
        );

        const prediscovered = createCompiler(DotNetCoreClrCompiler, {explicitVersion: '10.0'});
        prediscovered.compiler.cachedPossibleArguments = {...csCompiler.possibleArguments.possibleArguments};
        await prediscovered.initialise(new Date(), clientOptions, true);
        expect(prediscovered.compiler.cachedPossibleArguments).toBeUndefined();
        expect(Object.keys(prediscovered.possibleArguments.getPopularArguments())).toEqual([
            '-optimize-',
            '-checked+',
            '-define:TEST',
            '-langversion:preview',
            '-nullable:disable',
        ]);

        const vbCompiler = createCompiler(DotNetCoreClrCompiler, {lang: 'vb', explicitVersion: '10.0'});
        const vbExecSpy = vi.spyOn(vbCompiler, 'exec');
        await vbCompiler.initialise(new Date(), clientOptions, false);
        expect(vbExecSpy).not.toHaveBeenCalled();
        expect(vbCompiler.possibleArguments.getPopularArguments()).toEqual({});
        expect(vbCompiler.compiler.possibleOverrides).toEqual(
            expect.arrayContaining([
                expect.objectContaining({
                    type: 'string',
                    name: CompilerOverrideType.compiler_options,
                }),
            ]),
        );
    });
});
