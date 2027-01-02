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

import fs from 'node:fs';
import path from 'node:path';

import PromClient from '@prometheus-io/client';
import {afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi} from 'vitest';

import {BaseCompiler, completedExecution, extractFlattenedClangir} from '../lib/base-compiler.js';
import {BuildEnvSetupError} from '../lib/buildenvsetup/base.js';
import {BuildEnvSetupBase} from '../lib/buildenvsetup/index.js';
import {CompilationEnvironment} from '../lib/compilation-env.js';
import {ClangCompiler} from '../lib/compilers/clang.js';
import {RustCompiler} from '../lib/compilers/rust.js';
import {Win32Compiler} from '../lib/compilers/win32.js';
import {ZigCXX} from '../lib/compilers/zigcxx.js';
import * as exec from '../lib/exec.js';
import {LocalExecutionEnvironment} from '../lib/execution/base-execution-env.js';
import {RemoteExecutionQuery} from '../lib/execution/execution-query.js';
import {getExecutionTriplesForCurrentHost} from '../lib/execution/execution-triple.js';
import {logger} from '../lib/logger.js';
import * as props from '../lib/properties.js';
import {splitArguments} from '../shared/common-utils.js';
import {
    BypassCache,
    CompilationResult,
    CompilerBackendOptions,
    WEBSOCKET_SIZE_THRESHOLD,
} from '../types/compilation/compilation.interfaces.js';
import {CompilerOverrideType, ConfiguredOverrides} from '../types/compilation/compiler-overrides.interfaces.js';
import {CompilerInfo} from '../types/compiler.interfaces.js';
import {RuntimeToolType} from '../types/execution/execution.interfaces.js';
import {ParseFiltersAndOutputOptions} from '../types/features/filters.interfaces.js';
import {SelectedLibraryVersion} from '../types/libraries/libraries.interfaces.js';
import {
    makeCompilationEnvironment,
    makeFakeCompilerInfo,
    makeFakeLlvmIrBackendOptions,
    makeFakeParseFiltersAndOutputOptions,
    newTempDir,
} from './utils.js';

const languages = {
    'c++': {id: 'c++'},
    rust: {id: 'rust'},
} as const;

describe('Basic compiler invariants', () => {
    let ce: CompilationEnvironment;
    let compiler: BaseCompiler;

    const info: Partial<CompilerInfo> = {
        exe: '',
        remote: {
            target: 'foo',
            path: 'bar',
            cmakePath: 'cmake',
            basePath: '/',
        },
        lang: 'c++',
        ldPath: [],
    };

    beforeAll(() => {
        ce = makeCompilationEnvironment({languages});
        compiler = new BaseCompiler(info as CompilerInfo, ce);
    });

    it('drops binaryObject for a compiler that does not support it, without needing -E', () => {
        const filters: ParseFiltersAndOutputOptions = {binaryObject: true, intel: true};
        compiler.fixFiltersForCompiler(filters, ['-O2'], [], {});
        expect(filters).toEqual({intel: true});
    });

    it('keeps binaryObject for a compiler that supports it', () => {
        const supporting = new BaseCompiler({...info, supportsBinaryObject: true} as CompilerInfo, ce);
        const filters: ParseFiltersAndOutputOptions = {binaryObject: true};
        supporting.fixFiltersForCompiler(filters, ['-O2'], [], {});
        expect(filters).toEqual({binaryObject: true});
    });

    it('should recognize when optOutput has been request', () => {
        expect(compiler.optOutputRequested(['please', 'recognize', '-fsave-optimization-record'])).toBe(true);
        expect(compiler.optOutputRequested(['please', "don't", 'recognize'])).toBe(false);
    });

    it('should keep /app/ on the arguments it reports to the user', () => {
        expect(
            compiler['maskPathsInArgumentsForUser']([
                '-O3',
                '-o',
                '/tmp/compiler-explorer-compiler123-4-abc/output.s',
                '/tmp/compiler-explorer-compiler123-4-abc/example.cpp',
            ]),
        ).toEqual(['-O3', '-o', '/app/output.s', '/app/example.cpp']);
    });

    it('should mask the options of nested results the user is shown', () => {
        const empty = {code: 0, timedOut: false, stdout: [], stderr: []};
        const tmp = '/tmp/compiler-explorer-compiler123-4-abc';
        const result: CompilationResult = {
            ...empty,
            compilationOptions: [`${tmp}/example.cpp`],
            buildResult: {
                ...empty,
                downloads: [],
                executableFilename: `${tmp}/output.s`,
                compilationOptions: ['-O3', `${tmp}/example.cpp`],
            },
            result: {
                ...empty,
                compilationOptions: ['-DFOO', `${tmp}/main.cpp`],
                inputFilename: `${tmp}/main.cpp`,
            },
        };

        compiler.cleanupResult(result);

        expect(result.compilationOptions).toEqual(['/app/example.cpp']);
        expect(result.buildResult?.compilationOptions).toEqual(['-O3', '/app/example.cpp']);
        expect(result.result?.compilationOptions).toEqual(['-DFOO', '/app/main.cpp']);
        expect(result.result?.inputFilename).toEqual('main.cpp');
    });

    it('should check the final output path, whatever produced it', () => {
        expect(() => compiler.assertInsideDir('/tmp/ce-dir', '/tmp/ce-dir/output.s')).not.toThrow();
        for (const outside of ['/etc/passwd', '/tmp/ce-dir', '/tmp/ce-dir/../other', '/tmp/ce-dir-sibling/output.s']) {
            expect(() => compiler.assertInsideDir('/tmp/ce-dir', outside)).toThrow('Invalid filename');
        }
    });

    it('should assert on an escaping custom output filename that reached compile()', async () => {
        await expect(
            compiler.compile(
                'int main(){}',
                [],
                {customOutputFilename: '../../escape'},
                makeFakeParseFiltersAndOutputOptions({}),
                BypassCache.None,
                [],
                {},
                [],
                [],
            ),
        ).rejects.toThrow('Invalid filename');
    });

    it('should refuse to compile when the output path is outside the directory', async () => {
        const runCompiler = vi.spyOn(compiler, 'runCompiler');
        vi.spyOn(compiler, 'getOutputFilename').mockReturnValue('/somewhere/else/output.s');
        await expect(
            compiler.doCompilation(
                '/tmp/ce-dir/example.cpp',
                '/tmp/ce-dir',
                {backendOptions: {}} as any,
                [],
                makeFakeParseFiltersAndOutputOptions({}),
                {},
                [],
                [],
            ),
        ).rejects.toThrow('Invalid filename');
        expect(runCompiler).not.toHaveBeenCalled();
    });

    it('should skip version check if forced to', async () => {
        const newConfig: Partial<CompilerInfo> = {...info, explicitVersion: '123'};
        const forcedVersionCompiler = new BaseCompiler(newConfig as CompilerInfo, ce);
        const result = await forcedVersionCompiler.getVersion();
        expect(result?.stdout).toEqual('123');
    });
});

describe('LLVM IR compilation', () => {
    class MainInvocationIrCompiler extends BaseCompiler {
        protected override addIrToMainOptions(options: string[]): string[] {
            return [...options, '--with-ir'];
        }
    }

    const assembly = 'main:\n\tret\n';
    const ir = '; a comment\ndefine i32 @main() {\nentry:\n  ret i32 0\n}\n';
    const irOptions = makeFakeLlvmIrBackendOptions({filterComments: true});
    const compilationModes = [
        {name: 'the default separate invocation', Compiler: BaseCompiler, invocations: 2},
        {name: 'the opted-in main invocation', Compiler: MainInvocationIrCompiler, invocations: 1},
    ];

    afterEach(() => vi.restoreAllMocks());

    function makeCompiler(Compiler: typeof BaseCompiler, writeIr = true) {
        const ce = makeCompilationEnvironment({languages, props: {cacheConfig: 'InMemory(10)'}});
        const compiler = new Compiler(
            makeFakeCompilerInfo({
                exe: 'fake-compiler',
                options: '',
                lang: 'c++',
                ldPath: [],
                libPath: [],
                supportsIrView: true,
                irArg: ['-emit-llvm'],
            }),
            ce,
        );
        const runCompiler = vi.spyOn(compiler, 'runCompiler');
        runCompiler.mockImplementation(async (_exe, options, inputFilename) => {
            const dirPath = path.dirname(inputFilename);
            const isSeparateIr = options.includes('-emit-llvm');
            const makesIr = isSeparateIr || options.includes('--with-ir');
            if (!isSeparateIr) {
                await fs.promises.writeFile(compiler.getOutputFilename(dirPath, compiler.outputFilebase), assembly);
            }
            if (makesIr && writeIr) {
                await fs.promises.writeFile(compiler.getIrOutputFilename(inputFilename), ir);
            }
            return {code: 0, stdout: [], stderr: [], timedOut: false, okToCache: true, inputFilename, dirPath};
        });
        return {ce, compiler, runCompiler};
    }

    function compile(compiler: BaseCompiler) {
        return compiler.compile(
            'int main() {}',
            ['-O2'],
            {produceIr: irOptions},
            makeFakeParseFiltersAndOutputOptions({}),
            BypassCache.None,
            [],
            {},
            [],
            [],
        );
    }

    function doCompilation(compiler: BaseCompiler, dirPath: string) {
        const inputFilename = path.join(dirPath, 'example.cpp');
        const backendOptions = {produceIr: irOptions, produceCfg: {asm: false, ir: true}};
        const key = compiler.getCacheKey('', ['-O2'], backendOptions, {}, [], [], []);
        return compiler.doCompilation(inputFilename, dirPath, key, key.options, {}, backendOptions, [], []);
    }

    it.each(compilationModes)(
        'returns assembly, filtered IR, and a CFG with $name',
        async ({Compiler, invocations}) => {
            const {compiler, runCompiler} = makeCompiler(Compiler);

            const [result] = await doCompilation(compiler, newTempDir());

            expect(runCompiler).toHaveBeenCalledTimes(invocations);
            expect(result.code).toBe(0);
            expect(result.asm).toBe(assembly);
            const irText = result.irOutput.asm.map(line => line.text).join('\n');
            expect(irText).toContain('ret i32 0');
            expect(irText).not.toContain('; a comment');
            expect(Object.keys(result.irOutput.cfg)).toHaveLength(1);
        },
    );

    it('reports a failed main compilation without reading its IR', async () => {
        const {compiler, runCompiler} = makeCompiler(MainInvocationIrCompiler);
        const readIr = vi.spyOn(compiler, 'processIrOutput');
        runCompiler.mockResolvedValueOnce({code: 1, stdout: [], stderr: [], timedOut: false});

        const [result] = await doCompilation(compiler, newTempDir());

        expect(result).toMatchObject({code: 1, asm: '<Compilation failed>', irOutput: {code: 1}});
        expect(readIr).not.toHaveBeenCalled();
    });

    it.each(compilationModes)(
        'keeps the assembly, logs the error and retries next time after an IR failure with $name',
        async ({Compiler}) => {
            const {compiler} = makeCompiler(Compiler);
            const logError = vi.spyOn(logger, 'error').mockImplementation(() => logger);
            const error = new Error('Unreadable /tmp/some-dir/example.ll');
            vi.spyOn(compiler, 'processIrOutput').mockRejectedValueOnce(error);

            const failed = await compile(compiler);

            expect(failed.asm).toContainEqual(expect.objectContaining({text: expect.stringMatching(/^\s*ret$/)}));
            expect(failed).toMatchObject({code: 0, okToCache: false, irOutput: {code: 1}});
            expect(failed.irOutput!.asm).toEqual([{text: 'Failed to produce LLVM IR'}]);
            expect(failed.irOutput!.compilationOptions).toContain('-O2');
            expect(logError).toHaveBeenCalledWith(expect.any(String), error);

            expect((await compile(compiler)).irOutput?.code).toBe(0);
            expect((await compile(compiler)).retreivedFromCache).toBe(true);
        },
    );

    it.each([
        {name: 'caches a failed IR run', irCode: 1, okToCache: true},
        {name: 'does not cache an IR run that timed out', irCode: -1, okToCache: false},
    ])('$name', async ({irCode, okToCache}) => {
        const {compiler, runCompiler} = makeCompiler(BaseCompiler);
        const runNormally = runCompiler.getMockImplementation()!;
        runCompiler.mockImplementation(async (...args) => {
            const [, options, inputFilename] = args;
            if (!options.includes('-emit-llvm')) return runNormally(...args);
            return {code: irCode, okToCache, timedOut: irCode === -1, stdout: [], stderr: [], inputFilename};
        });

        expect(await compile(compiler)).toMatchObject({code: 0, okToCache, irOutput: {code: irCode}});
        expect(Boolean((await compile(compiler)).retreivedFromCache)).toBe(okToCache);
    });

    it('caches the message about a missing IR file', async () => {
        const {compiler} = makeCompiler(MainInvocationIrCompiler, false);

        const result = await compile(compiler);

        expect(result.irOutput!.asm).toEqual([{text: 'Internal error; unable to open output path'}]);
        expect((await compile(compiler)).retreivedFromCache).toBe(true);
    });
});

describe('Finding the optimisation remarks file', () => {
    afterEach(() => vi.restoreAllMocks());

    it.each([
        {name: 'the output', file: 'output.opt.yaml', filters: {}},
        {name: 'the source, as clang does when linking', file: 'example.opt.yaml', filters: {binary: true}},
    ])('reads remarks named after $name', async ({file, filters}) => {
        const compiler = new BaseCompiler(
            makeFakeCompilerInfo({
                exe: 'fake-compiler',
                lang: 'c++',
                ldPath: [],
                libPath: [],
                supportsOptOutput: true,
                optArg: '-fsave-optimization-record',
            }),
            makeCompilationEnvironment({languages}),
        );
        const dirPath = newTempDir();
        vi.spyOn(compiler, 'runCompiler').mockImplementation(async (_exe, _options, inputFilename) => {
            await fs.promises.writeFile(
                path.join(dirPath, file),
                '--- !Missed\nPass: inline\nName: NeverInline\n' +
                    'DebugLoc: { File: example.cpp, Line: 4, Column: 21 }\nFunction: main\nArgs: []\n...\n',
            );
            return {code: 0, stdout: [], stderr: [], timedOut: false, inputFilename, dirPath};
        });
        vi.spyOn(compiler, 'postProcess').mockImplementation(async result => [
            result,
            await compiler.processOptOutput(result),
            [],
        ]);

        const backendOptions = {produceOptInfo: true};
        const key = compiler.getCacheKey('', ['-O2'], backendOptions, filters, [], [], []);
        const [, remarks] = await compiler.doCompilation(
            path.join(dirPath, 'example.cpp'),
            dirPath,
            key,
            key.options,
            filters,
            backendOptions,
            [],
            [],
        );

        expect(remarks).toMatchObject([{Name: 'NeverInline', optType: 'Missed', Function: 'main'}]);
    });
});

describe('Compiler execution', () => {
    let ce: CompilationEnvironment;
    let compiler: BaseCompiler;
    // let compilerNoExec: BaseCompiler;
    let win32compiler: Win32Compiler;

    const executingCompilerInfo = makeFakeCompilerInfo({
        remote: {
            target: 'foo',
            path: 'bar',
            cmakePath: 'cmake',
            basePath: '/',
        },
        lang: 'c++',
        ldPath: [],
        libPath: [],
        supportsExecute: true,
        supportsBinary: true,
        options: '--hello-abc -I"/opt/some thing 1.0/include" -march="magic 8bit"',
        exe: 'compiler-exe',
    });
    const win32CompilerInfo = makeFakeCompilerInfo({
        remote: {
            target: 'foo',
            path: 'bar',
            cmakePath: 'cmake',
            basePath: '/',
        },
        lang: 'c++',
        ldPath: [],
        supportsExecute: true,
        supportsBinary: true,
        options: '/std=c++17 /I"C:/program files (x86)/Company name/Compiler 1.2.3/include" /D "MAGIC=magic 8bit"',
        exe: 'compiler.exe',
    });
    const noExecuteSupportCompilerInfo = makeFakeCompilerInfo({
        remote: {
            target: 'foo',
            path: 'bar',
            cmakePath: 'cmake',
            basePath: '/',
        },
        lang: 'c++',
        ldPath: [],
        libPath: [],
        exe: 'g++',
    });
    const someOptionsCompilerInfo = makeFakeCompilerInfo({
        remote: {
            target: 'foo',
            path: 'bar',
            cmakePath: 'cmake',
            basePath: '/',
        },
        lang: 'c++',
        ldPath: [],
        libPath: [],
        supportsExecute: true,
        supportsBinary: true,
        options: '--hello-abc -I"/opt/some thing 1.0/include"',
        exe: 'clang++',
    });

    beforeAll(() => {
        ce = makeCompilationEnvironment({languages});
        compiler = new BaseCompiler(executingCompilerInfo, ce);
        win32compiler = new Win32Compiler(win32CompilerInfo, ce);
        // compilerNoExec = new BaseCompiler(noExecuteSupportCompilerInfo, ce);
    });

    // afterEach(() => restore());

    // function stubOutCallToExec(execStub, compiler, content, result, nthCall) {
    //     execStub.onCall(nthCall || 0).callsFake((compiler, args) => {
    //         const minusO = args.indexOf('-o');
    //         expect(minusO).toBeGreaterThanOrEqual(0);
    //         const output = args[minusO + 1];
    //         // Maybe we should mock out the FS too; but that requires a lot more work.
    //         fs.writeFileSync(output, content);
    //         result.filenameTransform = (x: string) => x;
    //         return Promise.resolve(result);
    //     });
    // }

    describe('a selected library with no package', () => {
        beforeEach(() => {
            vi.restoreAllMocks();
        });

        afterEach(() => {
            vi.restoreAllMocks();
        });

        const unavailable = {downloads: [], unavailableLibraries: [{id: 'date', version: 'trunk'}]};
        const note = 'Library date version trunk is not available for this compiler and options';
        const compilerError = {text: "'date/date.h': No such file"};
        const failedBuild = () => ({code: 2, timedOut: false, stdout: [], stderr: [compilerError]});

        it('is noted ahead of the compiler output', async () => {
            vi.spyOn(compiler, 'setupBuildEnvironment').mockResolvedValue(unavailable);
            vi.spyOn(compiler, 'runCompiler').mockImplementation(async () => failedBuild());
            const [result] = await compiler.doCompilation(
                '/tmp/ce-dir/example.cpp',
                '/tmp/ce-dir',
                {backendOptions: {}} as any,
                [],
                makeFakeParseFiltersAndOutputOptions({}),
                {},
                [],
                [],
            );
            expect(result.stderr).toEqual([{text: note}, compilerError]);
        });

        it('is noted ahead of the build output for execution', async () => {
            vi.spyOn(compiler as any, 'writeAllFiles').mockResolvedValue({inputFilename: '/tmp/ce-dir/example.cpp'});
            vi.spyOn(compiler, 'setupBuildEnvironment').mockResolvedValue(unavailable);
            vi.spyOn(compiler, 'buildExecutable').mockImplementation(async () => failedBuild());
            const result = await compiler.buildExecutableInFolder(
                {source: '', files: [], options: [], filters: {}, backendOptions: {}, libraries: []} as any,
                '/tmp/ce-dir',
            );
            expect(result.stderr).toEqual([{text: note}, compilerError]);
        });

        it('leaves the output alone when every library was found', async () => {
            vi.spyOn(compiler, 'setupBuildEnvironment').mockResolvedValue({downloads: [], unavailableLibraries: []});
            vi.spyOn(compiler, 'runCompiler').mockImplementation(async () => failedBuild());
            const [result] = await compiler.doCompilation(
                '/tmp/ce-dir/example.cpp',
                '/tmp/ce-dir',
                {backendOptions: {}} as any,
                [],
                makeFakeParseFiltersAndOutputOptions({}),
                {},
                [],
                [],
            );
            expect(result.stderr).toEqual([compilerError]);
        });
    });

    it('basecompiler should handle spaces in options correctly', () => {
        const userOptions: string[] = [];
        const filters = makeFakeParseFiltersAndOutputOptions({});
        const backendOptions = {};
        const inputFilename = 'example.cpp';
        const outputFilename = 'example.s';
        const libraries: SelectedLibraryVersion[] = [];

        const args = compiler.prepareArguments(
            userOptions,
            filters,
            backendOptions,
            inputFilename,
            outputFilename,
            libraries,
            [],
        );
        expect(args).toEqual([
            '-g',
            '-o',
            'example.s',
            '-S',
            '--hello-abc',
            '-I/opt/some thing 1.0/include',
            '-march=magic 8bit',
            'example.cpp',
        ]);
    });

    it('compiles extra units after the source, only when linking', () => {
        const args = ['-o', 'out', '/tmp/dir/example.c', '-lfoo'];
        const withUnits = (filters: Record<string, boolean>, extraUnits = ['other.c']) =>
            (compiler as any).withExtraUnits(args, '/tmp/dir/example.c', {extraUnits}, filters);
        const unit = path.join('/tmp/dir', 'other.c');
        expect(withUnits({binary: true})).toEqual(['-o', 'out', '/tmp/dir/example.c', unit, '-lfoo']);
        expect(withUnits({})).toEqual(args);
        expect(withUnits({binary: true, binaryObject: true})).toEqual(args);
        expect(() => withUnits({binary: true}, ['../escape.c'])).toThrow();
    });

    it('win32 compiler should handle spaces in options correctly', () => {
        const userOptions: string[] = [];
        const filters = makeFakeParseFiltersAndOutputOptions({});
        const backendOptions = {};
        const inputFilename = 'example.cpp';
        const outputFilename = 'example.s';
        const libraries: SelectedLibraryVersion[] = [];

        const win32args = win32compiler.prepareArguments(
            userOptions,
            filters,
            backendOptions,
            inputFilename,
            outputFilename,
            libraries,
            [],
        );
        expect(win32args).toEqual([
            '/nologo',
            '/FA',
            '/c',
            '/Faexample.s',
            '/Foexample.s.obj',
            '/Zi',
            '/Fdexample.s.pdb',
            '/std=c++17',
            '/IC:/program files (x86)/Company name/Compiler 1.2.3/include',
            '/D',
            'MAGIC=magic 8bit',
            'example.cpp',
        ]);
    });

    it('should not execute on compilers with execution turned off', () => {
        const noExecCompiler = new BaseCompiler(
            makeFakeCompilerInfo({...noExecuteSupportCompilerInfo, supportsBinary: true, supportsExecute: false}),
            ce,
        );
        const filters = makeFakeParseFiltersAndOutputOptions({binary: true, execute: true});
        noExecCompiler.fixFiltersForCompiler(filters, [], [], {});
        expect(filters.binary).toBe(true);
        expect(filters.execute).toBeUndefined();

        const execFilters = makeFakeParseFiltersAndOutputOptions({binary: true, execute: true});
        compiler.fixFiltersForCompiler(execFilters, [], [], {});
        expect(execFilters.execute).toBe(true);
    });

    it('buildenv should handle spaces correctly', () => {
        const buildenv = new BuildEnvSetupBase(executingCompilerInfo, ce);
        expect(buildenv.getCompilerArch()).toEqual('magic 8bit');
    });

    it('buildenv compiler without target/march', () => {
        const buildenv = new BuildEnvSetupBase(noExecuteSupportCompilerInfo, ce);
        expect(buildenv.getCompilerArch()).toBe(false);
        expect(buildenv.compilerSupportsX86).toBe(true);
    });

    it('buildenv compiler without target/march but with options', () => {
        const buildenv = new BuildEnvSetupBase(someOptionsCompilerInfo, ce);
        expect(buildenv.getCompilerArch()).toBe(false);
        expect(buildenv.compilerSupportsX86).toBe(true);
    });

    it('compiler overrides should be sanitized', () => {
        const original_overrides: ConfiguredOverrides = [
            {
                name: CompilerOverrideType.env,
                values: [
                    {
                        name: 'somevar',
                        value: '123',
                    },
                    {
                        name: 'ABC$#%@6@5',
                        value: '456',
                    },
                    {
                        name: 'LD_PRELOAD',
                        value: '/path/to/my/malloc.so /bin/ls',
                    },
                ],
            },
        ];

        const sanitized = compiler.sanitizeCompilerOverrides(original_overrides);

        const execOptions = compiler.getDefaultExecOptions();

        compiler.applyOverridesToExecOptions(execOptions, sanitized);

        expect(execOptions.env).toHaveProperty('SOMEVAR');
        expect(execOptions.env['SOMEVAR']).toEqual('123');
        expect(execOptions.env).not.toHaveProperty('LD_PRELOAD');
        expect(execOptions.env).not.toHaveProperty('ABC$#%@6@5');
    });

    // it('should compile', async () => {
    //     const execStub = stub(compiler, 'exec');
    //     stubOutCallToExec(
    //         execStub,
    //         compiler,
    //         'This is the output file',
    //         {
    //             code: 0,
    //             okToCache: true,
    //             stdout: 'stdout',
    //             stderr: 'stderr',
    //         },
    //         undefined,
    //     );
    //     const result = await compiler.compile('source', 'options', {}, {}, false, [], {}, [], undefined);
    //     result.code.should.equal(0);
    //     result.compilationOptions.should.contain('options');
    //     result.compilationOptions.should.contain(result.inputFilename);
    //     result.okToCache.should.be.true;
    //     result.asm.should.deep.equal([{source: null, text: 'This is the output file', labels: []}]);
    //     result.stdout.should.deep.equal([{text: 'stdout'}]);
    //     result.stderr.should.deep.equal([{text: 'stderr'}]);
    //     result.popularArguments.should.deep.equal({});
    //     result.tools.should.deep.equal([]);
    //     execStub.called.should.be.true;
    // });
    //
    // it('should handle compilation failures', async () => {
    //     const execStub = stub(compiler, 'exec');
    //     stubOutCallToExec(
    //         execStub,
    //         compiler,
    //         'This is the output file',
    //         {
    //             code: 1,
    //             okToCache: true,
    //             stdout: '',
    //             stderr: 'oh noes',
    //         },
    //         undefined,
    //     );
    //     const result = await compiler.compile('source', 'options', {}, {}, false, [], {}, [], undefined);
    //     result.code.should.equal(1);
    //     result.asm.should.deep.equal([{labels: [], source: null, text: '<Compilation failed>'}]);
    // });
    //
    // it('should cache results (when asked)', async () => {
    //     const ceMock = mock(ce);
    //     const fakeExecResults = {
    //         code: 0,
    //         okToCache: true,
    //         stdout: 'stdout',
    //         stderr: 'stderr',
    //     };
    //     const execStub = stub(compiler, 'exec');
    //     stubOutCallToExec(execStub, compiler, 'This is the output file', fakeExecResults, undefined);
    //     const source = 'Some cacheable source';
    //     const options = 'Some cacheable options';
    //     ceMock
    //         .expects('cachePut')
    //         .withArgs(
    //             match({source, options}),
    //             match({
    //                 ...fakeExecResults,
    //                 stdout: [{text: 'stdout'}],
    //                 stderr: [{text: 'stderr'}],
    //             }),
    //         )
    //         .resolves();
    //     const uncachedResult = await compiler.compile(source, options, {}, {}, false, [], {}, [], undefined);
    //     uncachedResult.code.should.equal(0);
    //     ceMock.verify();
    // });
    //
    // it('should not cache results (when not asked)', async () => {
    //     const ceMock = mock(ce);
    //     const fakeExecResults = {
    //         code: 0,
    //         okToCache: false,
    //         stdout: 'stdout',
    //         stderr: 'stderr',
    //     };
    //     const execStub = stub(compiler, 'exec');
    //     stubOutCallToExec(execStub, compiler, 'This is the output file', fakeExecResults, undefined);
    //     ceMock.expects('cachePut').never();
    //     const source = 'Some cacheable source';
    //     const options = 'Some cacheable options';
    //     const uncachedResult = await compiler.compile(source, options, {}, {}, false, [], {}, [], undefined);
    //     uncachedResult.code.should.equal(0);
    //     ceMock.verify();
    // });
    //
    // it('should read from the cache (when asked)', async () => {
    //     const ceMock = mock(ce);
    //     const source = 'Some previously cached source';
    //     const options = 'Some previously cached options';
    //     ceMock.expects('cacheGet').withArgs(match({source, options})).resolves({code: 123});
    //     const cachedResult = await compiler.compile(source, options, {}, {}, false, [], {}, [], undefined);
    //     cachedResult.code.should.equal(123);
    //     ceMock.verify();
    // });
    //
    // it('should note read from the cache (when bypassed)', async () => {
    //     const ceMock = mock(ce);
    //     const fakeExecResults = {
    //         code: 0,
    //         okToCache: true,
    //         stdout: 'stdout',
    //         stderr: 'stderr',
    //     };
    //     const source = 'Some previously cached source';
    //     const options = 'Some previously cached options';
    //     ceMock.expects('cacheGet').never();
    //     const execStub = stub(compiler, 'exec');
    //     stubOutCallToExec(execStub, compiler, 'This is the output file', fakeExecResults, undefined);
    //     const uncachedResult = await compiler.compile(source, options, {}, {}, true, [], {}, [], undefined);
    //     uncachedResult.code.should.equal(0);
    //     ceMock.verify();
    // });
    //
    // it('should execute', async () => {
    //     const execMock = mock(exec);
    //     const execStub = stub(compiler, 'exec');
    //     stubOutCallToExec(
    //         execStub,
    //         compiler,
    //         'This is the output asm file',
    //         {
    //             code: 0,
    //             okToCache: true,
    //             stdout: 'asm stdout',
    //             stderr: 'asm stderr',
    //         },
    //         0,
    //     );
    //     stubOutCallToExec(
    //         execStub,
    //         compiler,
    //         'This is the output binary file',
    //         {
    //             code: 0,
    //             okToCache: true,
    //             stdout: 'binary stdout',
    //             stderr: 'binary stderr',
    //         },
    //         1,
    //     );
    //     execMock.expects('sandbox').withArgs(match.string, match.array, match.object).resolves({
    //         code: 0,
    //         stdout: 'exec stdout',
    //         stderr: 'exec stderr',
    //     });
    //     const result = await compiler.compile('source', 'options', {}, {execute: true}, false, [], {}, [], undefined);
    //     result.code.should.equal(0);
    //     result.execResult.didExecute.should.be.true;
    //     result.stdout.should.deep.equal([{text: 'asm stdout'}]);
    //     result.execResult.stdout.should.deep.equal([{text: 'exec stdout'}]);
    //     result.execResult.buildResult.stdout.should.deep.equal([{text: 'binary stdout'}]);
    //     result.stderr.should.deep.equal([{text: 'asm stderr'}]);
    //     result.execResult.stderr.should.deep.equal([{text: 'exec stderr'}]);
    //     result.execResult.buildResult.stderr.should.deep.equal([{text: 'binary stderr'}]);
    //     execMock.verify();
    // });
    //
    // it('should execute with an execution wrapper', async () => {
    //     const executionWrapper = '/some/wrapper/script.sh';
    //     (compiler as any).compiler.executionWrapper = executionWrapper;
    //     const execMock = mock(exec);
    //     const execStub = stub(compiler, 'exec');
    //     stubOutCallToExec(
    //         execStub,
    //         compiler,
    //         'This is the output asm file',
    //         {
    //             code: 0,
    //             okToCache: true,
    //             stdout: 'asm stdout',
    //             stderr: 'asm stderr',
    //         },
    //         0,
    //     );
    //     stubOutCallToExec(
    //         execStub,
    //         compiler,
    //         'This is the output binary file',
    //         {
    //             code: 0,
    //             okToCache: true,
    //             stdout: 'binary stdout',
    //             stderr: 'binary stderr',
    //         },
    //         1,
    //     );
    //     execMock.expects('sandbox').withArgs(executionWrapper, match.array, match.object).resolves({
    //         code: 0,
    //         stdout: 'exec stdout',
    //         stderr: 'exec stderr',
    //     });
    //     await compiler.compile('source', 'options', {}, {execute: true}, false, [], {}, [], undefined);
    //     execMock.verify();
    // });
    //
    // it('should not execute where not supported', async () => {
    //     const execMock = mock(exec);
    //     const execStub = stub(compilerNoExec, 'exec');
    //     stubOutCallToExec(
    //         execStub,
    //         compilerNoExec,
    //         'This is the output asm file',
    //         {
    //             code: 0,
    //             okToCache: true,
    //             stdout: 'asm stdout',
    //             stderr: 'asm stderr',
    //         },
    //         0,
    //     );
    //     stubOutCallToExec(
    //         execStub,
    //         compilerNoExec,
    //         'This is the output binary file',
    //         {
    //             code: 0,
    //             okToCache: true,
    //             stdout: 'binary stdout',
    //             stderr: 'binary stderr',
    //         },
    //         1,
    //     );
    //     const result = await compilerNoExec.compile(
    //         'source',
    //         'options',
    //         {},
    //         {execute: true},
    //         false,
    //         [],
    //         {},
    //         [],
    //         undefined,
    //     );
    //     result.code.should.equal(0);
    //     result.execResult.didExecute.should.be.false;
    //     result.stdout.should.deep.equal([{text: 'asm stdout'}]);
    //     result.execResult.stdout.should.deep.equal([]);
    //     result.execResult.buildResult.stdout.should.deep.equal([{text: 'binary stdout'}]);
    //     result.stderr.should.deep.equal([{text: 'asm stderr'}]);
    //     result.execResult.stderr.should.deep.equal([{text: 'Compiler does not support execution'}]);
    //     result.execResult.buildResult.stderr.should.deep.equal([{text: 'binary stderr'}]);
    //     execMock.verify();
    // });
    //
    // it('should demangle', async () => {
    //     const withDemangler = {...noExecuteSupportCompilerInfo, demangler: 'demangler-exe', demanglerType: 'cpp'};
    //     const compiler = new BaseCompiler(withDemangler, ce);
    //     const execStub = stub(compiler, 'exec');
    //     stubOutCallToExec(
    //         execStub,
    //         compiler,
    //         'someMangledSymbol:\n',
    //         {
    //             code: 0,
    //             okToCache: true,
    //             stdout: 'stdout',
    //             stderr: 'stderr',
    //         },
    //         undefined,
    //     );
    //     execStub.onCall(1).callsFake((demangler, args, options) => {
    //         demangler.should.equal('demangler-exe');
    //         options.input.should.equal('someMangledSymbol');
    //         return Promise.resolve({
    //             code: 0,
    //             filenameTransform: (x: any) => x,
    //             stdout: 'someDemangledSymbol\n',
    //             stderr: '',
    //         });
    //     });
    //
    //     const result = await compiler.compile('source', 'options', {}, {demangle: true}, false, [], {}, [], undefined);
    //     result.code.should.equal(0);
    //     result.asm.should.deep.equal([{source: null, labels: [], text: 'someDemangledSymbol:'}]);
    //     // TODO all with demangle: false
    // });
    //
    // async function objdumpTest(type, expectedArgs) {
    //     const withObjdumper = {
    //         ...noExecuteSupportCompilerInfo,
    //         objdumper: 'objdump-exe',
    //         objdumperType: type,
    //     };
    //     const compiler = new BaseCompiler(withObjdumper, ce);
    //     const execStub = stub(compiler, 'exec');
    //     execStub.onCall(0).callsFake((objdumper, args, options) => {
    //         objdumper.should.equal('objdump-exe');
    //         args.should.deep.equal(expectedArgs);
    //         options.maxOutput.should.equal(123456);
    //         return Promise.resolve({
    //             code: 0,
    //             filenameTransform: x => x,
    //             stdout: '<No output file output>',
    //             stderr: '',
    //         });
    //     });
    //     compiler.supportsObjdump().should.be.true;
    //     const result = await compiler.objdump(
    //         'output',
    //         {},
    //         123456,
    //         true,
    //         true,
    //         false,
    //         false,
    //         makeFakeParseFiltersAndOutputOptions({}),
    //     );
    //     result.asm.should.deep.equal('<No output file output>');
    // }

    // it('should run default objdump properly', async () => {
    //     return objdumpTest('default', ['-d', 'output', '-l', '--insn-width=16', '-C', '-M', 'intel']);
    // });
    //
    // it('should run binutils objdump properly', async () => {
    //     return objdumpTest('binutils', ['-d', 'output', '-l', '--insn-width=16', '-C', '-M', 'intel']);
    // });
    //
    // it('should run ELF Tool Chain objdump properly', async () => {
    //     return objdumpTest('elftoolchain', ['-d', 'output', '-l', '-C', '-M', 'intel']);
    // });
    //
    // it('should run LLVM objdump properly', async () => {
    //     return objdumpTest('llvm', ['-d', 'output', '-l', '-C', '--x86-asm-syntax=intel']);
    // });
});

describe('getDefaultExecOptions', () => {
    let ce: CompilationEnvironment;

    const noExecuteSupportCompilerInfo = makeFakeCompilerInfo({
        remote: {
            target: 'foo',
            path: 'bar',
            cmakePath: 'cmake',
            basePath: '/',
        },
        lang: 'c++',
        ldPath: [],
        libPath: [],
        extraPath: ['/tmp/p1', '/tmp/p2'],
        exe: 'g++',
    });

    beforeAll(() => {
        ce = makeCompilationEnvironment({
            languages,
            props: {
                environmentPassThrough: '',
                ninjaPath: '/usr/local/ninja',
            },
        });
    });

    it('Have all the paths', () => {
        const compiler = new BaseCompiler(noExecuteSupportCompilerInfo, ce);
        const options = compiler.getDefaultExecOptions();
        expect(options.env).toHaveProperty('PATH');

        const paths = options.env.PATH.split(path.delimiter);
        expect(paths).toEqual(['/usr/local/ninja', '/tmp/p1', '/tmp/p2']);
    });

    it('sets the compiler envVars, still putting the extra paths ahead of its PATH', () => {
        const compiler = new BaseCompiler(
            {
                ...noExecuteSupportCompilerInfo,
                envVars: [
                    ['GOARCH', 'arm64'],
                    ['PATH', '/opt/bin'],
                ],
            },
            ce,
        );
        const env = compiler.getDefaultExecOptions().env;
        expect(env.GOARCH).toEqual('arm64');
        expect(env.PATH.split(path.delimiter)).toEqual(['/usr/local/ninja', '/tmp/p1', '/tmp/p2', '/opt/bin']);
    });
});

describe('Target hints', () => {
    let ce: CompilationEnvironment;

    const noExecuteSupportCompilerInfo = makeFakeCompilerInfo({
        exe: '/usr/bin/clang++',
        lang: 'c++',
        supportsTargetIs: true,
        supportsTarget: true,
        ldPath: [],
        libPath: [],
        extraPath: [],
    });

    beforeAll(() => {
        ce = makeCompilationEnvironment({
            languages,
            props: {
                environmentPassThrough: '',
                ninjaPath: '/usr/local/ninja',
            },
        });
    });

    it('Should determine the target for Clang', async () => {
        const compiler = new ClangCompiler(noExecuteSupportCompilerInfo, ce);

        const args =
            '-g -o output.s -mllvm --x86-asm-syntax=intel -S --gcc-toolchain=/opt/compiler-explorer/gcc-13.2.0 -fcolor-diagnostics -fno-crash-diagnostics --target=riscv64 example.cpp -isystem/opt/compiler-explorer/libs/abseil';
        const argArray = splitArguments(args);
        const hint = compiler.getTargetHintFromCompilerArgs(argArray);
        expect(hint).toBe('riscv64');
        const iset = await compiler.getInstructionSetFromCompilerArgs(argArray);
        expect(iset).toBe('riscv64');
    });
});

describe('Configured -march versus user-selected CPU', () => {
    let ce: CompilationEnvironment;

    const riscvOptions = '-target riscv64-unknown-linux-gnu -march=rv64gc -mabi=lp64d';

    function makeCompiler(options: string) {
        return new ClangCompiler(makeFakeCompilerInfo({exe: 'clang', lang: 'c++', ldPath: [], options}), ce);
    }

    function prepareArguments(compiler: ClangCompiler, userOptions: string[]) {
        return compiler.prepareArguments(
            userOptions,
            makeFakeParseFiltersAndOutputOptions({}),
            {},
            'example.cpp',
            'output.s',
            [],
            [],
        );
    }

    beforeAll(() => {
        ce = makeCompilationEnvironment({languages});
    });

    it('keeps the configured -march when the user does not pick a CPU or architecture', () => {
        const args = prepareArguments(makeCompiler(riscvOptions), ['-O3']);
        expect(args).toContain('-march=rv64gc');
    });

    it('drops the configured RISC-V -march when the user picks a CPU', () => {
        const args = prepareArguments(makeCompiler(riscvOptions), ['-O3', '-mcpu=sifive-p670']);
        expect(args.filter(arg => arg.startsWith('-march='))).toEqual([]);
        expect(args).toContain('-mcpu=sifive-p670');
        expect(args).toContain('-mabi=lp64d');
        expect(args).toContain('riscv64-unknown-linux-gnu');
    });

    it('leaves only the user -march when the user picks a RISC-V architecture', () => {
        const args = prepareArguments(makeCompiler(riscvOptions), ['-march=rv64gcv_zbb']);
        expect(args.filter(arg => arg.startsWith('-march='))).toEqual(['-march=rv64gcv_zbb']);
    });

    it('keeps the configured -march for other architectures', () => {
        const compiler = makeCompiler('-target aarch64-linux-gnu -march=armv8.8-a+sve2');
        const args = prepareArguments(compiler, ['-mcpu=cortex-a53']);
        expect(args).toContain('-march=armv8.8-a+sve2');
    });
});

describe('Clang demangling for Windows MSVC targets', () => {
    let ce: CompilationEnvironment;
    let compiler: ClangCompiler;
    let binDir: string;

    beforeAll(() => {
        ce = makeCompilationEnvironment({languages});
        binDir = newTempDir();
        for (const tool of ['clang++', 'llvm-cxxfilt', 'llvm-undname']) fs.writeFileSync(path.join(binDir, tool), '');
        compiler = new ClangCompiler(
            makeFakeCompilerInfo({
                exe: path.join(binDir, 'clang++'),
                lang: 'c++',
                ldPath: [],
                // What ClangParser detects from clang --help: -target is a hidden alias
                supportsTargetIs: true,
                demanglerType: 'cpp',
                demanglerArgs: [],
            }),
            ce,
        );
    });

    afterEach(() => {
        vi.restoreAllMocks();
    });

    function mockDemanglerExec(c: ClangCompiler = compiler) {
        return vi.spyOn(c, 'exec').mockImplementation(async (exe, _args, options) => ({
            code: 0,
            okToCache: true,
            filenameTransform: f => f,
            // Like llvm-undname: echo each name, then its demangling, then an empty line
            stdout: exe.endsWith('llvm-undname') ? `${options.input?.trim()}\nint square(int)\n\n` : '',
            stderr: '',
            execTime: 0,
            timedOut: false,
            truncated: false,
        }));
    }

    function demangle(options: string[], c: ClangCompiler = compiler) {
        return c.postProcessAsm(
            {okToCache: true, asm: [{text: '"?square@@YAHH@Z":'}, {text: '        imul    ecx, ecx'}]},
            makeFakeParseFiltersAndOutputOptions({demangle: true}),
            options,
        );
    }

    it.each([
        ['--target=x86_64-pc-windows-msvc'],
        ['--target=aarch64-pc-windows-msvc19.40.0'],
        ['-target', 'x86_64-pc-win32'],
        ['--target', 'x86_64-pc-windows-msvc'],
        ['--target=x86_64-pc-linux-gnu', '-target', 'x86_64-pc-windows-msvc'],
    ])('uses llvm-undname for %s', async (...target) => {
        const execSpy = mockDemanglerExec();
        const result = await demangle(['-O2', ...target, 'example.cpp']);
        expect(execSpy.mock.calls[0][0]).toBe(path.join(binDir, 'llvm-undname'));
        expect(result.asm[0].text).toBe('int square(int):');
    });

    it.each([
        [[]],
        [['--target=x86_64-pc-windows-gnu']],
        [['-target', 'x86_64-pc-windows-msvc', '--target=x86_64-pc-linux-gnu']],
    ])('does not use llvm-undname for %j', async options => {
        const execSpy = mockDemanglerExec();
        const result = await demangle(options);
        expect(execSpy.mock.calls.map(([exe]) => exe)).not.toContain(path.join(binDir, 'llvm-undname'));
        expect(result.asm[0].text).toBe('"?square@@YAHH@Z":');
    });

    it('uses the target from the actual compilation arguments in afterCompilation', async () => {
        const execSpy = mockDemanglerExec();
        vi.spyOn(ce, 'cachePut').mockResolvedValue();
        const key = {
            compiler: {id: 'clang'},
            source: '',
            options: ['-O2'],
            backendOptions: {},
            tools: [],
            libraries: [],
            files: [],
        };
        const {result} = await compiler.afterCompilation(
            {
                code: 0,
                timedOut: false,
                stdout: [],
                stderr: [],
                okToCache: true,
                externalParserUsed: true,
                asm: [{text: '"?square@@YAHH@Z":'}],
                // As if --target came from the compiler's configured options rather than the user
                compilationOptions: ['-O2', '--target=x86_64-pc-windows-msvc', 'example.cpp'],
            } as CompilationResult,
            false,
            key,
            key,
            {} as any,
            [],
            {skipPopArgs: true},
            makeFakeParseFiltersAndOutputOptions({demangle: true}),
            ['-O2'],
            undefined,
            undefined,
            BypassCache.None,
        );
        expect(execSpy.mock.calls[0][0]).toBe(path.join(binDir, 'llvm-undname'));
        expect((result.asm as any)[0].text).toBe('int square(int):');
    });

    it('only uses llvm-undname for zig with an explicit -msvc target', async () => {
        const zig = new ZigCXX(
            makeFakeCompilerInfo({
                exe: path.join(binDir, 'zig'),
                lang: 'c++',
                ldPath: [],
                semver: '0.14.0',
                supportsHyphenTarget: true,
                demanglerType: 'cpp',
                demanglerArgs: [],
            }),
            ce,
        );
        const execSpy = mockDemanglerExec(zig);
        expect((await demangle(['-target', 'x86_64-windows'], zig)).asm[0].text).toBe('"?square@@YAHH@Z":');
        expect((await demangle(['-target', 'x86_64-windows-msvc'], zig)).asm[0].text).toBe('int square(int):');
        expect(execSpy.mock.calls.map(([exe]) => exe)).toEqual([path.join(binDir, 'llvm-undname')]);
    });
});

describe('Rust options', () => {
    let ce: CompilationEnvironment;
    const executingCompilerInfo = makeFakeCompilerInfo({
        remote: {
            target: '',
            path: '',
            cmakePath: '',
            basePath: '/',
        },
        semver: 'nightly',
        lang: 'rust',
        ldPath: [],
        libPath: [],
        supportsExecute: true,
        supportsBinary: true,
        options: '',
    });

    beforeAll(() => {
        ce = makeCompilationEnvironment({
            languages,
        });
        props.initialize(path.resolve('./test/test-properties/rust'), ['local']);
    });

    afterAll(() => {
        props.reset();
    });

    it('does not pass `--crate-type` when specified by user', () => {
        const compiler = new RustCompiler(executingCompilerInfo, ce);
        const options = compiler.optionsForFilter({}, 'output.o', ['--crate-type=bin']);
        expect(options).not.toContain('--crate-type');
        const optionsTwoArgs = compiler.optionsForFilter({}, 'output.o', ['--crate-type', 'bin']);
        expect(optionsTwoArgs).not.toContain('--crate-type');
    });
});

describe('Rust IR emit filtering', () => {
    beforeAll(() => props.initialize(path.resolve('./test/test-properties/rust'), ['local']));
    afterAll(() => props.reset());
    afterEach(() => vi.restoreAllMocks());

    it('removes only asm and mir emits, in any spelling', async () => {
        const compiler = new RustCompiler(
            makeFakeCompilerInfo({semver: 'nightly', lang: 'rust', options: ''}),
            makeCompilationEnvironment({languages}),
        );
        const superIR = vi.spyOn(BaseCompiler.prototype, 'generateIR').mockResolvedValue({asm: [], code: 0});
        const options = ['--crate-name', 'asm', '--emit=asm=/tmp/x.s,llvm-ir', '--emit', 'mir', 'a.rs', '--emit'];
        await compiler.generateIR('/tmp/dir/example.rs', options, {} as any, false, {});
        expect(superIR.mock.calls[0][1]).toEqual([
            '--crate-name',
            'asm',
            '--emit=llvm-ir',
            'a.rs',
            '--emit',
            '--codegen',
            'extra-filename=llvm-ir-gen',
        ]);
    });
});

describe('Rust overrides', () => {
    let ce: CompilationEnvironment;
    const executingCompilerInfo = makeFakeCompilerInfo({
        remote: {
            target: '',
            path: '',
            cmakePath: '',
            basePath: '/',
        },
        semver: 'nightly',
        lang: 'rust',
        ldPath: [],
        libPath: [],
        supportsExecute: true,
        supportsBinary: true,
        options: '',
    });

    beforeAll(() => {
        ce = makeCompilationEnvironment({
            languages,
        });
        props.initialize(path.resolve('./test/test-properties/rust'), ['local']);
    });

    afterAll(() => {
        props.reset();
    });

    it('Empty options check', () => {
        const compiler = new RustCompiler(executingCompilerInfo, ce);
        expect(compiler.changeOptionsBasedOnOverrides([], [])).toEqual([]);
    });

    it('Should change linker if target is aarch64', () => {
        const compiler = new RustCompiler(executingCompilerInfo, ce);
        const originalOptions = compiler.optionsForFilter(
            {
                binary: true,
                execute: true,
            },
            'output.txt',
            [],
        );
        expect(originalOptions).toEqual([
            '-C',
            'debuginfo=2',
            '-o',
            'output.txt',
            '--crate-type',
            'bin',
            '-Clinker=/usr/amd64/bin/gcc',
        ]);
        expect(
            compiler.changeOptionsBasedOnOverrides(originalOptions, [
                {
                    name: CompilerOverrideType.arch,
                    value: 'aarch64-linux-something',
                },
            ]),
        ).toEqual(['-C', 'debuginfo=2', '-o', 'output.txt', '--crate-type', 'bin', '-Clinker=/usr/aarch64/bin/gcc']);
    });
});

describe('A remote execution being waited for', () => {
    afterEach(() => vi.restoreAllMocks());

    const info = {remote: undefined, lang: 'c++', exe: '/dev/null', options: '', supportsExecute: true} as const;
    const languages = {'c++': {id: 'c++', supportsExecute: true}} as any;

    // The slot is given back once the run is started, which each way into the compiler has to do.
    it.each([
        ['compile() answered from the cache', {code: 0, stdout: [], stderr: [], asm: []}],
        ['an executor request', null],
    ])('frees the compile slot for %s', async (_name, cached) => {
        const env = makeCompilationEnvironment({languages, concurrency: 1});
        const compiler = new BaseCompiler(makeFakeCompilerInfo(info), env);
        vi.spyOn(env, 'cacheGet').mockResolvedValue(cached);
        const finish = vi.fn(() => new Promise<CompilationResult>(() => {}));
        vi.spyOn(compiler as any, 'handleExecution').mockResolvedValue({remote: true, finish, cancel: vi.fn()});
        const onWaiting = vi.fn();

        compiler.compile(
            'int main() {}',
            [],
            {executorRequest: !cached},
            makeFakeParseFiltersAndOutputOptions({execute: true}),
            BypassCache.None,
            [],
            {args: [], stdin: ''} as any,
            [],
            [],
            onWaiting,
        );
        await vi.waitFor(() => expect(finish).toHaveBeenCalled());

        expect(onWaiting).toHaveBeenCalledOnce();
        expect(await env.enqueue(async () => 'second compile')).toEqual('second compile');
    });

    it('frees the compile slot for buildProject(), and cancels the run if finishing the build throws', async () => {
        const env = makeCompilationEnvironment({languages, concurrency: 1});
        const compiler = new BaseCompiler(makeFakeCompilerInfo(info), env);
        const stubs: Record<string, unknown> = {
            createLibsAndOptions: {libraries: [], options: []},
            getBuildProjectCacheKey: {},
            getExecutablePackageHash: 'hash',
            prepareProjectBuild: {outputFilename: 'out'},
            runProjectBuild: {result: {code: 0}},
        };
        for (const [name, value] of Object.entries(stubs)) vi.spyOn(compiler as any, name).mockReturnValue(value);
        for (const name of ['fetchExecutablePackage', 'finishProjectBuild']) {
            vi.spyOn(compiler as any, name).mockResolvedValue(undefined);
        }
        vi.spyOn(env, 'cachePut').mockResolvedValue();
        const run = {result: new Promise<any>(() => {}), cancel: vi.fn()};
        vi.spyOn(compiler as any, 'executeProjectArtifact').mockResolvedValue(run);
        const onWaiting = vi.fn();
        const buildSystem = {getUnsupportedReason: async () => undefined, applyRequestDefaults: () => {}} as any;
        const request = {filters: {execute: true}, backendOptions: {}} as any;

        compiler.buildProject(buildSystem, [], request, BypassCache.None, onWaiting);
        await vi.waitFor(() => expect(onWaiting).toHaveBeenCalledOnce());
        expect(await env.enqueue(async () => 'second compile')).toEqual('second compile');

        vi.spyOn(compiler as any, 'finishProjectBuild').mockRejectedValue(new Error('post-processing fell over'));
        await expect(compiler.buildProject(buildSystem, [], request, BypassCache.None)).rejects.toThrow(
            'post-processing fell over',
        );
        expect(run.cancel).toHaveBeenCalledOnce();
    });
});

describe('An executor request whose result is too large to send', () => {
    // Executor requests return before afterCompilation, so if this path does not store an oversized
    // result nothing else will, and it goes to the router inline - which at websocket message size
    // closes the shared connection rather than failing on its own.
    it('is stored rather than returned bare', async () => {
        const languages = {
            'c++': {id: 'c++', name: 'C++', monaco: 'cppp', extensions: ['.cpp'], supportsExecute: true},
        } as any;
        const env = makeCompilationEnvironment({languages});
        const compiler = new BaseCompiler(
            makeFakeCompilerInfo({
                remote: undefined,
                lang: 'c++',
                exe: '/dev/null',
                options: '',
                supportsExecute: true,
            }),
            env,
        );

        const execResult = {code: 0, stdout: [], stderr: [], okToCache: true} as unknown as CompilationResult;
        vi.spyOn(compiler as any, 'handleExecution').mockResolvedValue(completedExecution(execResult));
        const stored = vi.spyOn(compiler as any, 'storeOversizedResult').mockResolvedValue(undefined);

        const result = await compiler.compile(
            'int main() {}',
            [],
            {executorRequest: true},
            makeFakeParseFiltersAndOutputOptions({execute: true}),
            BypassCache.None,
            [],
            {args: [], stdin: ''} as any,
            [],
            [],
        );

        expect(result).toBe(execResult);
        expect(stored).toHaveBeenCalledOnce();
        expect(stored.mock.calls[0][0]).toBe(execResult);
    });
});

describe('Deciding a compilation result is too large to send', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    // The frame limit is in bytes: output under the limit in characters can be well over it in UTF-8.
    it('counts bytes, not characters', async () => {
        const env = makeCompilationEnvironment({languages: {'c++': {id: 'c++'}} as any});
        const compiler = new BaseCompiler(
            makeFakeCompilerInfo({remote: undefined, lang: 'c++', exe: '/dev/null', options: ''}),
            env,
        );
        (compiler as any).isCompilationWorker = true;
        vi.spyOn(env, 'tempCachePutWithTTL').mockResolvedValue('temp/abc123');
        const result = {
            code: 0,
            stdout: [{text: '\u00e9'.repeat(WEBSOCKET_SIZE_THRESHOLD * 0.75)}],
        } as unknown as CompilationResult;

        await (compiler as any).storeOversizedResult(result, {some: 'key'}, false);

        expect(result.s3Key).toEqual('temp/abc123');
    });
});

describe('Execution results', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    async function cachedFor(result: Partial<CompilationResult>) {
        const env = makeCompilationEnvironment({languages});
        const compiler = new BaseCompiler(
            makeFakeCompilerInfo({remote: undefined, lang: 'c++', exe: '/dev/null', options: ''}),
            env,
        );
        const cachePut = vi.spyOn(env, 'cachePut').mockResolvedValue(undefined);
        vi.spyOn(env, 'cacheGet').mockResolvedValue(null);
        vi.spyOn(compiler, 'doExecution').mockResolvedValue(
            completedExecution({
                code: 0,
                stdout: [],
                stderr: [],
                timedOut: false,
                ...result,
            } as CompilationResult),
        );
        await (await compiler.handleExecution({} as any, {} as any, BypassCache.None)).finish();
        return cachePut.mock.calls.length > 0;
    }

    it('are cached when nothing says otherwise', async () => {
        expect(await cachedFor({buildResult: {code: 0, stdout: [], stderr: []} as any})).toBe(true);
        expect(await cachedFor({okToCache: true, buildResult: {code: 0, okToCache: true} as any})).toBe(true);
    });

    it('are not cached when the build was not cacheable', async () => {
        expect(await cachedFor({code: -1, buildResult: {code: -1, okToCache: false} as any})).toBe(false);
    });

    it('are not cached when the execution was not cacheable', async () => {
        expect(await cachedFor({okToCache: false, buildResult: {code: 0, okToCache: true} as any})).toBe(false);
    });

    it('are not cached when the program ran out of time', async () => {
        expect(
            await cachedFor({okToCache: false, timedOut: true, buildResult: {code: 0, okToCache: true} as any}),
        ).toBe(false);
    });

    it('is reported as the compilation result, uncached, and its directory removed', async () => {
        const env = makeCompilationEnvironment({languages});
        const compiler = new BaseCompiler(
            makeFakeCompilerInfo({remote: undefined, lang: 'c++', exe: '/dev/null', options: ''}),
            env,
        );
        let dirPath = '';
        vi.spyOn(compiler, 'doCompilation').mockImplementation(async (_input, dir) => {
            dirPath = dir;
            throw new BuildEnvSetupError(new Error('conan unreachable'));
        });

        const result = await compiler.compile(
            'int main() {}',
            [],
            {},
            makeFakeParseFiltersAndOutputOptions({}),
            BypassCache.None,
            [],
            {args: [], stdin: ''} as any,
            [],
            [],
        );

        expect(result.okToCache).toBe(false);
        expect(result.stderr).toEqual([{text: '<Library setup failed: conan unreachable>'}]);
        expect(dirPath).not.toEqual('');
        expect(fs.existsSync(dirPath)).toBe(false);
    });

    it('that is anything else still propagates', async () => {
        const env = makeCompilationEnvironment({languages});
        const compiler = new BaseCompiler(
            makeFakeCompilerInfo({remote: undefined, lang: 'c++', exe: '/dev/null', options: ''}),
            env,
        );
        vi.spyOn(compiler, 'doCompilation').mockRejectedValue(new Error('something internal'));
        await expect(
            compiler.compile(
                'int main() {}',
                [],
                {},
                makeFakeParseFiltersAndOutputOptions({}),
                BypassCache.None,
                [],
                {args: [], stdin: ''} as any,
                [],
                [],
            ),
        ).rejects.toThrow('something internal');
    });
});

describe('Dark background colours given to the compiler', () => {
    function adapted(supportsDarkBackgroundColours: boolean, backendOptions: CompilerBackendOptions) {
        const compiler = new BaseCompiler(
            makeFakeCompilerInfo({exe: '/dev/null', lang: 'c++', options: '', supportsDarkBackgroundColours}),
            makeCompilationEnvironment({languages}),
        );
        compiler.fixBackendOptionsForCompiler(backendOptions);
        return backendOptions;
    }

    it("aren't passed on to a compiler that ignores the background", () => {
        expect(adapted(false, {darkBackgroundColours: true})).toEqual({});
        expect(adapted(false, {})).toEqual({});
    });

    it('are passed on to a compiler that colours for it, defaulting to light', () => {
        expect(adapted(true, {darkBackgroundColours: true})).toEqual({darkBackgroundColours: true});
        expect(adapted(true, {darkBackgroundColours: false})).toEqual({darkBackgroundColours: false});
        expect(adapted(true, {})).toEqual({darkBackgroundColours: false});
    });
});

describe('LLVM IR demangling', () => {
    it('keeps overlapping compilations apart', async () => {
        const compiler = new BaseCompiler(
            makeFakeCompilerInfo({lang: 'c++', exe: 'clang', options: '', demangler: 'c++filt'}),
            makeCompilationEnvironment({languages}),
        );
        const demangled: Record<string, string> = {_Z7secretAi: 'secretA(int)', _Z7secretBi: 'secretB(int)'};
        const pendingDemangles: (() => void)[] = [];
        const execSpy = vi.spyOn(compiler, 'exec').mockImplementation(async (_exe, _args, options) => {
            await new Promise<void>(resolve => pendingDemangles.push(resolve));
            return {
                code: 0,
                okToCache: true,
                filenameTransform: (f: string) => f,
                stdout: (options.input ?? '')
                    .split('\n')
                    .map(symbol => demangled[symbol])
                    .join('\n'),
                stderr: '',
                execTime: 0,
                timedOut: false,
                truncated: false,
            };
        });
        const filters = makeFakeParseFiltersAndOutputOptions({demangle: true});
        const irFor = (symbol: string) => `define i32 @${symbol}(i32 %x) {\n  ret i32 %x\n}`;

        const compilationA = compiler.processAsm({asm: irFor('_Z7secretAi')}, filters, ['-emit-llvm']);
        const compilationB = compiler.processAsm({asm: irFor('_Z7secretBi')}, filters, ['-emit-llvm']);
        await vi.waitFor(() => expect(pendingDemangles).toHaveLength(2));
        for (const release of pendingDemangles) release();
        const [resultA, resultB] = await Promise.all([compilationA, compilationB]);

        expect(resultA.asm.map(line => line.text)).toEqual(['define i32 @secretA(int)(i32 %x) {', '  ret i32 %x', '}']);
        expect(resultB.asm.map(line => line.text)).toEqual(['define i32 @secretB(int)(i32 %x) {', '  ret i32 %x', '}']);
        expect(execSpy.mock.calls.map(([, , options]) => options.input)).toEqual(['_Z7secretAi', '_Z7secretBi']);
    });
});

describe('Rust MIR opt pipeline output cap', () => {
    it('returns Exceeded max output limit when dump directory exceeds max-asm-size and removes temp dir', async () => {
        const tmpDir = newTempDir();
        const inputFilename = path.join(tmpDir, 'example.rs');
        fs.writeFileSync(inputFilename, 'pub fn f() {}');

        const compiler = new RustCompiler(
            makeFakeCompilerInfo({lang: 'rust', exe: 'rustc', options: '', semver: 'nightly'}),
            makeCompilationEnvironment({languages, props: {'max-asm-size': 32}}),
        );

        let capturedDumpDir = '';
        vi.spyOn(compiler, 'runCompiler').mockImplementation(async (_exe, args) => {
            const dirArg = args.find(arg => arg.startsWith('-Zdump-mir-dir='));
            expect(dirArg).toBeDefined();
            capturedDumpDir = dirArg!.slice('-Zdump-mir-dir='.length);
            const mirBody = '// oversized mir pass content\n'.repeat(4);
            fs.writeFileSync(path.join(capturedDumpDir, 'f.0001.SimplifyCfg.before.mir'), mirBody);
            fs.writeFileSync(path.join(capturedDumpDir, 'f.0001.SimplifyCfg.after.mir'), mirBody);
            return {
                code: 0,
                timedOut: false,
                stdout: [],
                stderr: [],
            };
        });

        const output = await compiler.generateRustMirOptPipeline(inputFilename, []);

        expect(output.error).toBe('Exceeded max output limit');
        expect(output.results).toEqual({});
        expect(fs.existsSync(capturedDumpDir)).toBe(false);
    });
});

describe('Flat ClangIR', () => {
    const header = '// -----// IR Dump After CIRFlattenCFG: cir-flatten-cfg //----- //';
    const module = ['!s32i = !cir.int<s, 32>', 'module @"<source>" {', '  cir.func @f() {', '  }', '}'];
    const stderr = [
        "<source>:1:18: warning: unused variable 'y' [-Wunused-variable]",
        `\x1b[0m${header}`,
        ...module,
        '',
        '',
        '1 warning generated.',
    ].join('\n');

    it('pulls the flattened module out of the diagnostics', () => {
        expect(extractFlattenedClangir(stderr)).toEqual(module);
    });

    it('returns null when there is no dump', () => {
        expect(extractFlattenedClangir('error: unknown argument')).toBeNull();
    });

    function makeClangCompiler() {
        return new ClangCompiler(
            makeFakeCompilerInfo({exe: 'clang', lang: 'c++', ldPath: []}),
            makeCompilationEnvironment({languages}),
        );
    }

    it('dumps after cir-flatten-cfg instead of using -emit-cir-flat', async () => {
        const compiler = makeClangCompiler();
        const run = vi.spyOn(compiler, 'runCompilerRawOutput').mockResolvedValue({
            code: 0,
            okToCache: true,
            filenameTransform: x => x,
            stdout: '',
            stderr,
            execTime: 0,
            timedOut: false,
            truncated: false,
            inputFilename: '/tmp/example.cpp',
        });

        const result = await compiler.generateClangir(
            '/tmp/example.cpp',
            [
                '-S',
                '-fcolor-diagnostics',
                '-fsave-optimization-record',
                '-fsave-optimization-record=yaml',
                '-foptimization-record-file=/tmp/r.yaml',
                '-o',
                '/tmp/output.s',
                '/tmp/example.cpp',
            ],
            {flatCFG: true},
        );

        expect(result.map(line => line.text)).toEqual(module);
        const args = run.mock.calls[0][1];
        expect(args).not.toContain('-emit-cir-flat');
        expect(args).not.toContain('-fcolor-diagnostics');
        expect(args).not.toContain('-fsave-optimization-record');
        expect(args).not.toContain('-fsave-optimization-record=yaml');
        expect(args).not.toContain('-foptimization-record-file=/tmp/r.yaml');
        expect(args).not.toContain('/tmp/output.s');
        const clangir = args.indexOf('-fclangir');
        expect(args.slice(clangir - 1, clangir + 1)).toEqual(['-Xclang', '-fclangir']);
        const printAfter = args.indexOf('--mlir-print-ir-after=cir-flatten-cfg');
        expect(args.slice(printAfter - 1, printAfter + 1)).toEqual(['-mmlir', '--mlir-print-ir-after=cir-flatten-cfg']);
        const emitLlvm = args.indexOf('-emit-llvm');
        expect(args.slice(emitLlvm - 1, emitLlvm + 2)).toEqual([
            '-S',
            '-emit-llvm',
            '-Wno-unused-command-line-argument',
        ]);
        expect(args.slice(-2)).toEqual(['-o', '/tmp/example.cir']);
    });

    it('still shows the dump when a later stage fails', async () => {
        const compiler = makeClangCompiler();
        vi.spyOn(compiler, 'runCompilerRawOutput').mockResolvedValue({
            code: 1,
            okToCache: true,
            filenameTransform: x => x,
            stdout: '',
            stderr: `${stderr}\nerror: lowering failed`,
            execTime: 0,
            timedOut: false,
            truncated: false,
            inputFilename: '/tmp/example.cpp',
        });

        const result = await compiler.generateClangir('/tmp/example.cpp', ['-o', '/tmp/output.s'], {flatCFG: true});
        expect(result.map(line => line.text)).toEqual(module);
    });

    it('reports a failure when the compiler fails without a dump', async () => {
        const compiler = makeClangCompiler();
        vi.spyOn(compiler, 'runCompilerRawOutput').mockResolvedValue({
            code: 1,
            okToCache: true,
            filenameTransform: x => x,
            stdout: '',
            stderr: 'error: unknown argument',
            execTime: 0,
            timedOut: false,
            truncated: false,
            inputFilename: '/tmp/example.cpp',
        });

        const result = await compiler.generateClangir('/tmp/example.cpp', ['-o', '/tmp/output.s'], {flatCFG: true});
        expect(result).toEqual([
            {text: 'Failed to run compiler to get ClangIR code'},
            {text: 'error: unknown argument'},
        ]);
    });

    it('treats a dump with no end as missing', () => {
        expect(extractFlattenedClangir(`${header}\n${module.slice(0, 3).join('\n')}\nKilled`)).toBeNull();
    });

    it('copes with CRLF line endings', () => {
        expect(extractFlattenedClangir(stderr.replaceAll('\n', '\r\n'))).toEqual(module);
    });

    it('reports truncated output', async () => {
        const compiler = makeClangCompiler();
        vi.spyOn(compiler, 'runCompilerRawOutput').mockResolvedValue({
            code: 0,
            okToCache: true,
            filenameTransform: x => x,
            stdout: '',
            stderr: '',
            execTime: 0,
            timedOut: false,
            truncated: true,
            inputFilename: '/tmp/example.cpp',
        });

        const result = await compiler.generateClangir('/tmp/example.cpp', ['-o', '/tmp/output.s'], {flatCFG: true});
        expect(result).toEqual([{text: 'Exceeded max output limit'}]);
    });
});

describe('Preprocessor output options', () => {
    it('drops every -o pair so the output goes to stdout', async () => {
        const compiler = new ClangCompiler(
            makeFakeCompilerInfo({exe: 'clang', lang: 'c++', ldPath: []}),
            makeCompilationEnvironment({languages}),
        );
        const run = vi
            .spyOn(compiler, 'runCompilerRawOutput')
            .mockResolvedValue({code: 0, stdout: '', stderr: '', filenameTransform: (x: string) => x} as any);
        await compiler.generatePP('/tmp/example.cpp', ['-o', '/tmp/output.s', '-o', 'user.o'], {} as any);
        expect(run.mock.calls[0][1]).toEqual(['-E']);
    });
});

describe('Counting benchmark runs', () => {
    let ce: CompilationEnvironment;
    let compiler: BaseCompiler;
    const benchmark = {args: [], stdin: '', runtimeTools: [{name: RuntimeToolType.googlebenchmark, options: []}]};

    beforeAll(() => {
        ce = makeCompilationEnvironment({languages});
        compiler = new BaseCompiler(makeFakeCompilerInfo({exe: '', lang: 'c++'}), ce);
    });

    afterEach(() => {
        vi.restoreAllMocks();
    });

    async function runs(): Promise<number> {
        const counter = PromClient.register.getSingleMetric(
            'ce_benchmark_runs_total',
        ) as PromClient.Counter<'language'>;
        const metric = await counter.get();
        return metric.values.find(v => v.labels.language === 'c++')?.value ?? 0;
    }

    async function runsAfter(execute: () => Promise<unknown>): Promise<number> {
        const before = await runs();
        await execute();
        return (await runs()) - before;
    }

    it('counts a benchmark that ran', async () => {
        vi.spyOn(ce, 'cacheGet').mockResolvedValue(null);
        vi.spyOn(ce, 'cachePut').mockResolvedValue();
        vi.spyOn(compiler, 'doExecution').mockResolvedValue(completedExecution({didExecute: true} as any));
        expect(
            await runsAfter(async () =>
                (await compiler.handleExecution({} as any, {...benchmark} as any, BypassCache.None)).finish(),
            ),
        ).toEqual(1);
    });

    it('does not count one whose build failed', async () => {
        vi.spyOn(ce, 'cacheGet').mockResolvedValue(null);
        vi.spyOn(ce, 'cachePut').mockResolvedValue();
        vi.spyOn(compiler, 'doExecution').mockResolvedValue(completedExecution({didExecute: false} as any));
        expect(
            await runsAfter(async () =>
                (await compiler.handleExecution({} as any, {...benchmark} as any, BypassCache.None)).finish(),
            ),
        ).toEqual(0);
    });

    function projectBuild() {
        const buildSystem = {prepareExecution: async () => ({executable: 'output.s'})};
        return {
            buildSystem,
            buildContext: {},
            dirPath: '/tmp',
            executablePackageHash: 'hash',
            outputFilename: 'output.s',
            executeOptions: {...benchmark},
        };
    }

    it('counts a project build benchmark run here', async () => {
        vi.spyOn(RemoteExecutionQuery, 'guessExecutionTripleForBuildresult').mockResolvedValue(
            getExecutionTriplesForCurrentHost()[0],
        );
        const run = vi.spyOn(compiler, 'runExecutable').mockResolvedValue({code: 0} as any);
        const result: any = {result: {code: 0}};
        expect(await runsAfter(() => (compiler as any).executeProjectArtifact(projectBuild(), result))).toEqual(1);
        expect(run).toHaveBeenCalledOnce();
    });

    it('does not count a remote project benchmark before its result is in', async () => {
        const elsewhere = getExecutionTriplesForCurrentHost()[0];
        elsewhere.specialty = 'nonexistent-specialty' as any;
        vi.spyOn(RemoteExecutionQuery, 'guessExecutionTripleForBuildresult').mockResolvedValue(elsewhere);
        vi.spyOn(RemoteExecutionQuery, 'isPossible').mockResolvedValue(true);
        const run = vi
            .spyOn(compiler as any, 'runExecutableRemotely')
            .mockResolvedValue({result: Promise.resolve({code: 0}), cancel: vi.fn()} as any);
        const result: any = {result: {code: 0}};
        expect(await runsAfter(() => (compiler as any).executeProjectArtifact(projectBuild(), result))).toEqual(0);
        expect(run).toHaveBeenCalledOnce();
    });

    it('does not send a project build elsewhere to run when its package could not be stored', async () => {
        const elsewhere = getExecutionTriplesForCurrentHost()[0];
        elsewhere.specialty = 'nonexistent-specialty' as any;
        vi.spyOn(RemoteExecutionQuery, 'guessExecutionTripleForBuildresult').mockResolvedValue(elsewhere);
        vi.spyOn(RemoteExecutionQuery, 'isPossible').mockResolvedValue(true);
        const run = vi.spyOn(compiler as any, 'runExecutableRemotely');
        const result: any = {result: {code: 0}, packageStoreFailed: true};
        expect(await (compiler as any).executeProjectArtifact(projectBuild(), result)).toBeUndefined();
        expect(run).not.toHaveBeenCalled();
        expect(result.didExecute).toBe(false);
        expect(result.execResult.stderr[0].text).toContain('Could not prepare the program to run');
    });

    it('does not send a build elsewhere to run when its package could not be stored', async () => {
        const elsewhere = getExecutionTriplesForCurrentHost()[0];
        elsewhere.specialty = 'nonexistent-specialty' as any;
        vi.spyOn(RemoteExecutionQuery, 'guessExecutionTripleForBuildresult').mockResolvedValue(elsewhere);
        vi.spyOn(RemoteExecutionQuery, 'isPossible').mockResolvedValue(true);
        const run = vi.spyOn(compiler as any, 'runExecutableRemotely');
        const buildResult = {
            code: 0,
            executableFilename: __filename,
            preparedLdPaths: [],
            packageStoreFailed: true,
        };
        const started = await (compiler as any).executeBuildResult(
            {libraries: []},
            {...benchmark, env: {}},
            'hash',
            buildResult,
        );
        const result = await started.finish();
        expect(run).not.toHaveBeenCalled();
        expect(result.didExecute).toBe(false);
        expect(result.stderr[0].text).toContain('Could not prepare the program to run');
    });

    it('does not count a project build that failed', async () => {
        const result: any = {result: {code: 1}};
        expect(await runsAfter(() => (compiler as any).executeProjectArtifact(projectBuild(), result))).toEqual(0);
    });

    it('does not count one answered from the cache', async () => {
        vi.spyOn(ce, 'cacheGet').mockResolvedValue({didExecute: true} as any);
        const execute = vi.spyOn(compiler, 'doExecution');
        expect(
            await runsAfter(async () =>
                (await compiler.handleExecution({} as any, {...benchmark} as any, BypassCache.None)).finish(),
            ),
        ).toEqual(0);
        expect(execute).not.toHaveBeenCalled();
    });
});

describe('Caching a project build', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    async function cachedProjectBuild(execResult: Partial<CompilationResult> | undefined) {
        const env = makeCompilationEnvironment({languages: {'c++': {id: 'c++'}} as any});
        const compiler = new BaseCompiler(
            makeFakeCompilerInfo({remote: undefined, lang: 'c++', exe: '/dev/null', options: ''}),
            env,
        );
        const cachePut = vi.spyOn(env, 'cachePut').mockResolvedValue(undefined);
        const inner = {code: 0, okToCache: true} as CompilationResult;
        const fullResult = {result: inner, execResult} as unknown as CompilationResult;

        await compiler.cacheProjectBuild({} as any, fullResult);
        return cachePut;
    }

    it('caches a build whose run went normally', async () => {
        expect(await cachedProjectBuild({code: 0, okToCache: true})).toHaveBeenCalledOnce();
    });

    // "No execution available", a timeout or a remote failure may not happen next time.
    it('does not cache a build whose run may go differently next time', async () => {
        expect(await cachedProjectBuild({code: -1, okToCache: false})).not.toHaveBeenCalled();
    });
});

describe('Timeouts', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    function makeCompiler() {
        return new BaseCompiler(
            makeFakeCompilerInfo({remote: undefined, lang: 'c++', exe: '/dev/null', options: ''}),
            makeCompilationEnvironment({languages}),
        );
    }

    const timedOutStep = {code: 143, timedOut: true, stdout: [], stderr: []};

    it('labels the compiler as compiling', () => {
        expect(makeCompiler().getDefaultExecOptions().timeoutSubject).toEqual('compilation');
    });

    it('keeps the label out of the compiler cache key', () => {
        const compiler = makeCompiler() as any;
        const options = compiler.getDefaultExecOptions();
        const {timeoutSubject, ...unlabelled} = options;
        const key = (opts: object) => JSON.stringify(compiler.getCompilerCacheKey('/dev/null', ['--version'], opts));
        expect(key(options)).toEqual(key(unlabelled));
    });

    it('labels a user program as executing', async () => {
        const sandbox = vi.spyOn(exec, 'sandbox').mockResolvedValue({
            ...timedOutStep,
            stdout: '',
            stderr: '',
        } as any);
        const execEnv = new LocalExecutionEnvironment(makeCompilationEnvironment({languages}));

        await execEnv.execBinary(process.execPath, {args: [], stdin: '', ldPath: [], env: {}}, '/tmp');

        expect(sandbox.mock.calls[0][2].timeoutSubject).toEqual('execution');
    });

    it('reports an execution whose build timed out as timed out', async () => {
        const compiler = makeCompiler();
        vi.spyOn(compiler, 'getOrBuildExecutable').mockResolvedValue(timedOutStep as any);
        vi.spyOn(compiler as any, 'getExecutablePackageHash').mockReturnValue('hash');

        const result = await (await compiler.doExecution({} as any, {} as any, BypassCache.None)).finish();

        expect(result.didExecute).toBe(false);
        expect(result.timedOut).toBe(true);
    });

    it('reports a project build with a step that timed out as timed out', async () => {
        const compiler = makeCompiler();
        vi.spyOn(compiler, 'doBuildstep').mockResolvedValue(timedOutStep as any);
        const result = {code: 0, timedOut: false, buildsteps: []} as unknown as CompilationResult;
        const plan = {
            steps: [{name: 'build', exe: 'cmake', args: [], execParams: {}, failureMessage: '<Build failed>'}],
            getCompilationOptions: () => [],
        };

        await (compiler as any).runBuildPlanSteps('/tmp', result, plan);

        expect(result.timedOut).toBe(true);
        expect(result.result?.timedOut).toBe(true);
    });
});
