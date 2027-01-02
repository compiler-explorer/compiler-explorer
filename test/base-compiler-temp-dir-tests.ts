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

import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {BaseCompiler, completedExecution} from '../lib/base-compiler.js';
import {CompilationEnvironment} from '../lib/compilation-env.js';
import {ClangCompiler} from '../lib/compilers/clang.js';
import {NvccCompiler} from '../lib/compilers/nvcc.js';
import {LocalExecutionEnvironment} from '../lib/execution/base-execution-env.js';
import {RemoteExecutionQuery} from '../lib/execution/execution-query.js';
import {getExecutionTriplesForCurrentHost} from '../lib/execution/execution-triple.js';
import {Packager} from '../lib/packager.js';
import * as temp from '../lib/temp.js';
import * as utils from '../lib/utils.js';
import {BypassCache, CompilationResult} from '../types/compilation/compilation.interfaces.js';
import {BasicExecutionResult} from '../types/execution/execution.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, newTempDir} from './utils.js';

const languages = {'c++': {id: 'c++'}, javascript: {id: 'javascript'}};

const executedFine: BasicExecutionResult = {
    code: 0,
    okToCache: true,
    filenameTransform: x => x,
    stdout: [],
    stderr: [],
    execTime: 1,
    timedOut: false,
};

async function cachedPackage(result?: CompilationResult) {
    const dir = newTempDir();
    await fs.mkdir(path.join(dir, 'build'));
    await fs.writeFile(path.join(dir, 'build', 'output.s'), 'old build');
    if (result) await fs.writeFile(path.join(dir, 'compilation-result.json'), JSON.stringify(result));
    const archive = path.join(newTempDir(), 'package.tgz');
    await new Packager().package(dir, archive);
    return fs.readFile(archive);
}

function compiledResult(dirPath: string): CompilationResult {
    return {code: 0, okToCache: false, stdout: [], stderr: [], asm: '', timedOut: false, dirPath};
}

/** The directories a compiler made, in the order it made them, so a test can check what became of each. */
function trackTempDirs(compiler: BaseCompiler): string[] {
    const made: string[] = [];
    const original = compiler.newTempDir.bind(compiler);
    vi.spyOn(compiler, 'newTempDir').mockImplementation(async options => {
        const dir = await original(options);
        made.push(dir);
        return dir;
    });
    return made;
}

// Each flow here makes a temporary directory, and is expected to have removed it by the time it answers: the sweep
// that would otherwise reclaim it only runs when the queue is idle.
describe('Per-request temp directory cleanup', () => {
    let ce: CompilationEnvironment;
    let compiler: BaseCompiler;

    beforeEach(() => {
        ce = makeCompilationEnvironment({languages, doCache: false});
        compiler = new BaseCompiler(
            makeFakeCompilerInfo({
                exe: 'fake-compiler',
                lang: 'c++',
                ldPath: [],
                libPath: [],
                supportsBinary: true,
                supportsExecute: true,
            }),
            ce,
        );
    });

    afterEach(() => vi.restoreAllMocks());

    describe('compile()', () => {
        const compileSource = () => compiler.compile('int main() {}', [], {}, {}, BypassCache.None, [], {}, [], []);

        it('removes the directory when writing the source fails', async () => {
            const dirs = trackTempDirs(compiler);
            vi.spyOn(compiler as any, 'writeAllFiles').mockRejectedValue(new Error('disk full'));

            const result = await compileSource();

            expect(result.code).toBe(-1);
            expect(dirs).toHaveLength(1);
            expect(await utils.dirExists(dirs[0])).toBe(false);
        });

        it('starts no write it would race when one of the extra files is refused', async () => {
            const dirs = trackTempDirs(compiler);
            const files = [
                {filename: 'nested/fine.h', contents: ''},
                {filename: '../escapes.h', contents: ''},
            ];

            const result = await compiler.compile('int main() {}', [], {}, {}, BypassCache.None, [], {}, [], files);

            expect(result.code).toBe(-1);
            expect(result.dirPath).toBeUndefined();
            // Let a stray write that had started regardless run to completion, recreating what it needed.
            await new Promise(resolve => setTimeout(resolve, 50));
            expect(await utils.dirExists(dirs[0])).toBe(false);
        });

        it('removes the directory when compilation throws', async () => {
            const dirs = trackTempDirs(compiler);
            vi.spyOn(compiler, 'doCompilation').mockRejectedValue(new Error('compiler fell over'));

            await expect(compileSource()).rejects.toThrow('compiler fell over');

            expect(dirs).toHaveLength(1);
            expect(await utils.dirExists(dirs[0])).toBe(false);
        });

        it('lets the other views finish with the source before removing the directory when one throws', async () => {
            const dirs = trackTempDirs(compiler);
            compiler.compiler.supportsAstView = true;
            vi.spyOn(compiler, 'runCompiler').mockRejectedValue(new Error('compiler fell over'));
            let sourceWasThere: boolean | undefined;
            vi.spyOn(compiler, 'generateAST').mockImplementation(async inputFilename => {
                await new Promise(resolve => setTimeout(resolve, 50));
                sourceWasThere = await utils.fileExists(inputFilename);
                return [];
            });

            await expect(
                compiler.compile('int main() {}', [], {produceAst: true}, {}, BypassCache.None, [], {}, [], []),
            ).rejects.toThrow('compiler fell over');

            expect(sourceWasThere).toBe(true);
            expect(await utils.dirExists(dirs[0])).toBe(false);
        });

        it('removes the directory after a successful compilation', async () => {
            const dirs = trackTempDirs(compiler);
            vi.spyOn(compiler, 'doCompilation').mockImplementation(async (_input, dirPath) => [
                compiledResult(dirPath),
                [],
                [],
            ]);

            const result = await compileSource();

            expect(result.code).toBe(0);
            expect(result.dirPath).toBeUndefined();
            expect(dirs).toHaveLength(1);
            expect(await utils.dirExists(dirs[0])).toBe(false);
        });
    });

    describe('handleInterpreting()', () => {
        it('removes the directory it ran the source from', async () => {
            const dirs = trackTempDirs(compiler);
            let ranFrom: string | undefined;
            vi.spyOn(compiler, 'runExecutable').mockImplementation(async (_exe, _params, homeDir) => {
                ranFrom = homeDir;
                expect(await utils.dirExists(homeDir)).toBe(true);
                return executedFine;
            });

            const key = compiler.getCacheKey('print(1)', [], {}, {}, [], [], []);
            const result = await compiler.handleInterpreting(key, {args: [], stdin: '', ldPath: [], env: {}});

            expect(result.didExecute).toBe(true);
            expect(ranFrom).toBe(dirs[0]);
            expect(await utils.dirExists(dirs[0])).toBe(false);
        });

        it('removes the directory even when running the source throws', async () => {
            const dirs = trackTempDirs(compiler);
            vi.spyOn(compiler, 'runExecutable').mockRejectedValue(new Error('no interpreter'));

            const key = compiler.getCacheKey('print(1)', [], {}, {}, [], [], []);
            await expect(compiler.handleInterpreting(key, {args: [], stdin: '', ldPath: [], env: {}})).rejects.toThrow(
                'no interpreter',
            );

            expect(await utils.dirExists(dirs[0])).toBe(false);
        });
    });

    describe('getOrBuildExecutable()', () => {
        const executeParameters = () => ({args: [], stdin: '', ldPath: [], env: {}});
        const key = () => compiler.getCacheKey('int main() {}', [], {}, {}, [], [], []);

        it('keeps a truncated cache entry out of the rebuilt package', async () => {
            const dirs = trackTempDirs(compiler);
            const archive = await cachedPackage(compiledResult('previous'));
            vi.spyOn(compiler, 'fetchExecutablePackage').mockResolvedValue(archive.subarray(0, -8));
            vi.spyOn(compiler, 'buildExecutableInFolder').mockImplementation(async (_key, dirPath) => {
                // An entry from the failed unpack can still be opened once the rebuild has started.
                await fs.mkdir(dirs[0], {recursive: true});
                await fs.writeFile(path.join(dirs[0], 'late.o'), 'old build');
                const executableFilename = path.join(dirPath, 'output.s');
                await fs.writeFile(executableFilename, 'new build');
                return {
                    ...compiledResult(dirPath),
                    okToCache: true,
                    downloads: [],
                    executableFilename,
                    compilationOptions: [],
                };
            });
            const rebuilt = newTempDir();
            vi.spyOn(ce, 'executablePut').mockImplementation(async (_hash, file) => {
                await new Packager().unpack(file, rebuilt);
                return true;
            });

            const result = await compiler.getOrBuildExecutable(key(), BypassCache.None, 'hash_exec');

            expect((await fs.readdir(rebuilt)).sort()).toEqual(['compilation-result.json', 'output.s']);
            expect(result.dirPath).toBe(dirs[1]);
            await compiler.removeTempDir(dirs[0]);
            await compiler.removeTempDir(dirs[1]);
        });

        it('hands back the directory of a failed build so the caller can remove it', async () => {
            const dirs = trackTempDirs(compiler);
            vi.spyOn(compiler, 'buildExecutableInFolder').mockResolvedValue({
                code: 1,
                okToCache: false,
                stdout: [],
                stderr: [{text: 'nope'}],
                timedOut: false,
                downloads: [],
                executableFilename: '',
                compilationOptions: [],
            });

            const buildResult = await compiler.getOrBuildExecutable(key(), BypassCache.Compilation, 'hash');

            expect(buildResult.code).toBe(1);
            expect(buildResult.dirPath).toBe(dirs[0]);
            expect(await utils.dirExists(dirs[0])).toBe(true);
        });

        it('removes the directory when the build throws past the user error handler', async () => {
            const dirs = trackTempDirs(compiler);
            vi.spyOn(compiler, 'buildExecutableInFolder').mockImplementation(async (_key, dirPath) => ({
                code: 0,
                okToCache: true,
                stdout: [],
                stderr: [],
                timedOut: false,
                downloads: [],
                executableFilename: `${dirPath}/output.s`,
                compilationOptions: [],
            }));
            vi.spyOn(compiler, 'storePackageWithExecutable').mockRejectedValue(new Error('no cache'));

            await expect(compiler.getOrBuildExecutable(key(), BypassCache.Compilation, 'hash')).rejects.toThrow(
                'no cache',
            );

            expect(await utils.dirExists(dirs[0])).toBe(false);
        });

        it('leaves a failed build for compile() to remove once it has reported it', async () => {
            const dirs = trackTempDirs(compiler);
            vi.spyOn(compiler, 'buildExecutableInFolder').mockResolvedValue({
                code: 1,
                okToCache: false,
                stdout: [],
                stderr: [{text: 'nope'}],
                timedOut: false,
                downloads: [],
                executableFilename: '',
                compilationOptions: [],
            });

            const result = await compiler.compile(
                'int main() {}',
                [],
                {executorRequest: true},
                {},
                BypassCache.Compilation,
                [],
                executeParameters(),
                [],
                [],
            );

            expect(result.didExecute).toBe(false);
            expect(result.buildResult?.dirPath).toBeUndefined();
            expect(dirs).toHaveLength(1);
            expect(await utils.dirExists(dirs[0])).toBe(false);
        });

        it('removes the build directory when running the executable throws', async () => {
            const dirs = trackTempDirs(compiler);
            vi.spyOn(compiler, 'buildExecutableInFolder').mockImplementation(async (_key, dirPath) => ({
                code: 0,
                okToCache: true,
                stdout: [],
                stderr: [],
                timedOut: false,
                downloads: [],
                executableFilename: `${dirPath}/output.s`,
                compilationOptions: [],
            }));
            vi.spyOn(compiler, 'storePackageWithExecutable').mockResolvedValue(true);
            vi.spyOn(utils, 'fileExists').mockResolvedValue(true);
            vi.spyOn(RemoteExecutionQuery, 'guessExecutionTripleForBuildresult').mockResolvedValue(
                getExecutionTriplesForCurrentHost()[0],
            );
            vi.spyOn(compiler, 'runExecutable').mockRejectedValue(new Error('sandbox missing'));

            await expect(compiler.doExecution(key(), executeParameters(), BypassCache.Compilation)).rejects.toThrow(
                'sandbox missing',
            );

            expect(await utils.dirExists(dirs[0])).toBe(false);
        });

        // Java, Kotlin and Cerberus run the built executable themselves from handleInterpreting, through this.
        it('removes the build directory when what withBuiltExecutable runs throws', async () => {
            const dirs = trackTempDirs(compiler);
            vi.spyOn(compiler, 'buildExecutableInFolder').mockResolvedValue({
                code: 0,
                okToCache: true,
                stdout: [],
                stderr: [],
                timedOut: false,
                downloads: [],
                executableFilename: '',
                compilationOptions: [],
            });
            vi.spyOn(compiler, 'storePackageWithExecutable').mockResolvedValue(true);

            await expect(
                (compiler as any).withBuiltExecutable(key(), BypassCache.Compilation, 'hash', async () => {
                    throw new Error('no main class');
                }),
            ).rejects.toThrow('no main class');

            expect(dirs).toHaveLength(1);
            expect(await utils.dirExists(dirs[0])).toBe(false);
        });
    });

    describe('buildProject()', () => {
        const parsedRequest = () => ({
            source: 'cmake_minimum_required(VERSION 3.5)',
            options: [],
            backendOptions: {},
            filters: {},
            bypassCache: BypassCache.Compilation,
            tools: [],
            executeParameters: {args: [], stdin: ''},
            libraries: [],
        });
        const files = [{filename: 'main.cpp', contents: 'int main() {}'}];

        const builtOk = (dirPath: string) => ({
            code: 0,
            timedOut: false,
            stdout: [],
            stderr: [],
            buildsteps: [],
            result: compiledResult(dirPath),
        });

        it('rebuilds in an empty directory when the package has no compilation result', async () => {
            const dirs = trackTempDirs(compiler);
            vi.spyOn(compiler, 'fetchExecutablePackage').mockResolvedValue(await cachedPackage());
            vi.spyOn(compiler as any, 'runProjectBuild').mockImplementation(async (build: any) => {
                expect(await fs.readdir(build.dirPath)).toEqual([]);
                return builtOk(build.dirPath);
            });

            const result = await compiler.cmake(files, parsedRequest(), BypassCache.None);

            expect(result.code).toBe(0);
            for (const dir of dirs) expect(await utils.dirExists(dir)).toBe(false);
        });

        it('uses the unpacked project for post-processing on a cache hit', async () => {
            const dirs = trackTempDirs(compiler);
            vi.spyOn(compiler, 'fetchExecutablePackage').mockResolvedValue(await cachedPackage(builtOk('previous')));
            const build = vi.spyOn(compiler as any, 'runProjectBuild');
            const postProcess = vi.spyOn(compiler, 'afterCmakeCompilation').mockImplementation(async result => {
                const executable = path.join(dirs[0], 'build', 'output.s');
                expect(result.executableFilename).toBe(executable);
                expect(await fs.readFile(executable, 'utf8')).toBe('old build');
                expect(result.result?.dirPath).toBe(dirs[0]);
                return result;
            });

            const result = await compiler.cmake(files, parsedRequest(), BypassCache.None);

            expect(result.retreivedFromCache).toBe(true);
            expect(build).not.toHaveBeenCalled();
            expect(postProcess).toHaveBeenCalledOnce();
            expect(dirs).toHaveLength(1);
            expect(await utils.dirExists(dirs[0])).toBe(false);
        });

        it('removes the project directory once the build has been post-processed', async () => {
            const dirs = trackTempDirs(compiler);
            vi.spyOn(compiler as any, 'runProjectBuild').mockImplementation(async (build: any) => {
                expect(await utils.dirExists(build.dirPath)).toBe(true);
                return {
                    code: 0,
                    timedOut: false,
                    stdout: [],
                    stderr: [],
                    buildsteps: [],
                    result: compiledResult(build.dirPath),
                };
            });

            const result = await compiler.cmake(files, parsedRequest(), BypassCache.Compilation);

            expect(result.code).toBe(0);
            expect(result.dirPath).toBeUndefined();
            expect(result.result?.dirPath).toBeUndefined();
            expect(dirs).toHaveLength(1);
            expect(await utils.dirExists(dirs[0])).toBe(false);
        });

        it('removes the project directory when the build throws', async () => {
            const dirs = trackTempDirs(compiler);
            vi.spyOn(compiler as any, 'runProjectBuild').mockRejectedValue(new Error('cmake exploded'));

            await expect(compiler.cmake(files, parsedRequest(), BypassCache.Compilation)).rejects.toThrow(
                'cmake exploded',
            );

            expect(dirs).toHaveLength(1);
            expect(await utils.dirExists(dirs[0])).toBe(false);
        });

        it('removes the project directory when preparing the build throws', async () => {
            const dirs = trackTempDirs(compiler);
            vi.spyOn(compiler as any, 'getSharedLibraryPathsAsLdLibraryPathsForExecution').mockImplementation(() => {
                throw new Error('bad setup');
            });

            await expect(compiler.cmake(files, parsedRequest(), BypassCache.Compilation)).rejects.toThrow('bad setup');

            expect(dirs).toHaveLength(1);
            expect(await utils.dirExists(dirs[0])).toBe(false);
        });

        it('leaves the project directory for the sweep when delayCleanupTemp is set', async () => {
            const dirs = trackTempDirs(compiler);
            (compiler as any).delayCleanupTemp = true;
            vi.spyOn(compiler as any, 'runProjectBuild').mockImplementation(async (build: any) =>
                builtOk(build.dirPath),
            );

            await compiler.cmake(files, parsedRequest(), BypassCache.Compilation);

            expect(await utils.dirExists(dirs[0])).toBe(true);
            await fs.rm(dirs[0], {recursive: true, force: true});
        });
    });

    describe('execCompilerCached()', () => {
        it('releases and removes the scratch directory when the compiler throws', async () => {
            const dirs = trackTempDirs(compiler);
            (compiler as any).mtime = new Date();
            vi.spyOn(compiler, 'exec').mockRejectedValue(new Error('cannot spawn'));

            await expect(
                compiler.execCompilerCached('fake-compiler', ['--version'], {
                    ...compiler.getDefaultExecOptions(),
                    createAndUseTempDir: true,
                }),
            ).rejects.toThrow('cannot spawn');

            expect(dirs).toHaveLength(1);
            await vi.waitFor(async () => expect(await utils.dirExists(dirs[0])).toBe(false));
        });

        it('runs identical concurrent probes once', async () => {
            (compiler as any).mtime = new Date();
            const result = {code: 0, okToCache: true, stdout: 'v1'} as any;
            const execSpy = vi.spyOn(compiler, 'exec').mockResolvedValue(result);
            const probe = () =>
                compiler.execCompilerCached('fake-compiler', ['--version'], compiler.getDefaultExecOptions());

            expect(await Promise.all([probe(), probe()])).toEqual([result, result]);
            expect(execSpy).toHaveBeenCalledOnce();
        });

        it('runs a probe again after it failed', async () => {
            (compiler as any).mtime = new Date();
            const execSpy = vi.spyOn(compiler, 'exec').mockRejectedValue(new Error('cannot spawn'));
            const probe = () =>
                compiler.execCompilerCached('fake-compiler', ['--version'], compiler.getDefaultExecOptions());

            await expect(probe()).rejects.toThrow('cannot spawn');
            await expect(probe()).rejects.toThrow('cannot spawn');
            expect(execSpy).toHaveBeenCalledTimes(2);
        });
    });
});

describe('LocalExecutionEnvironment cleanup', () => {
    let ce: CompilationEnvironment;

    beforeEach(() => {
        ce = makeCompilationEnvironment({languages, doCache: false});
    });

    afterEach(() => vi.restoreAllMocks());

    it('removes what it downloaded', async () => {
        const env = new LocalExecutionEnvironment(ce);
        let downloadedTo: string | undefined;
        vi.spyOn(env as any, 'loadPackageWithExecutable').mockImplementation(async (_hash, dirPath) => {
            downloadedTo = dirPath as string;
            return {code: 0, executableFilename: 'a.out'};
        });

        await env.downloadExecutablePackage('hash');
        expect(await utils.dirExists(downloadedTo!)).toBe(true);

        await env.cleanup();
        expect(await utils.dirExists(downloadedTo!)).toBe(false);
    });

    it('is harmless before anything was downloaded', async () => {
        const env = new LocalExecutionEnvironment(ce);
        await expect(env.cleanup()).resolves.toBeUndefined();
    });

    it('keeps the temp sweep off what it downloaded until it is cleaned up', async () => {
        const env = new LocalExecutionEnvironment(ce);
        let downloadedTo: string | undefined;
        vi.spyOn(env as any, 'loadPackageWithExecutable').mockImplementation(async (_hash, dirPath) => {
            downloadedTo = dirPath as string;
            return {code: 0, executableFilename: 'a.out'};
        });

        await env.downloadExecutablePackage('hash');
        await temp.cleanup();
        expect(await utils.dirExists(downloadedTo!)).toBe(true);

        await env.cleanup();
        expect(await utils.dirExists(downloadedTo!)).toBe(false);
    });

    it('leaves what it downloaded for the sweep when delayCleanupTemp is set', async () => {
        const env = new LocalExecutionEnvironment(
            makeCompilationEnvironment({languages, doCache: false, props: {delayCleanupTemp: true}}),
        );
        let downloadedTo: string | undefined;
        vi.spyOn(env as any, 'loadPackageWithExecutable').mockImplementation(async (_hash, dirPath) => {
            downloadedTo = dirPath as string;
            return {code: 0, executableFilename: 'a.out'};
        });

        await env.downloadExecutablePackage('hash');
        await env.cleanup();
        expect(await utils.dirExists(downloadedTo!)).toBe(true);

        await temp.cleanup();
        expect(await utils.dirExists(downloadedTo!)).toBe(false);
    });
});

describe('ClangCompiler.afterCompilation', () => {
    afterEach(() => vi.restoreAllMocks());

    const afterCompilation = (clang: ClangCompiler, result: CompilationResult, delayCaching: boolean) => {
        const key = clang.getCacheKey('int main() {}', [], {}, {}, [], [], []);
        return clang.afterCompilation(
            result,
            false,
            key,
            key,
            {args: [], stdin: '', ldPath: [], env: {}},
            [],
            {skipAsm: true},
            {} as any,
            [],
            undefined,
            undefined,
            BypassCache.Compilation,
            undefined,
            delayCaching,
        );
    };

    let clang: ClangCompiler;
    let dir: string;

    beforeEach(async () => {
        const ce = makeCompilationEnvironment({languages, doCache: false});
        clang = new ClangCompiler(makeFakeCompilerInfo({exe: 'clang', lang: 'c++', ldPath: [], libPath: []}), ce);
        vi.spyOn(clang, 'addTimeTraceToResult').mockResolvedValue(undefined);
        dir = await clang.newTempDir();
    });

    afterEach(async () => {
        await fs.rm(dir, {recursive: true, force: true});
    });

    it('cleans up after itself when it is the whole of a compilation', async () => {
        await afterCompilation(clang, compiledResult(dir), false);

        expect(await utils.dirExists(dir)).toBe(false);
    });

    it('leaves the directory to the project build when told the caller is not finished with it', async () => {
        await afterCompilation(clang, compiledResult(dir), true);

        expect(await utils.dirExists(dir)).toBe(true);
    });
});

describe('NvccCompiler.extractDeviceCode', () => {
    afterEach(() => vi.restoreAllMocks());

    it('lets every device file be read before rejecting, so none outlives the directory', async () => {
        const ce = makeCompilationEnvironment({languages: {cuda: {id: 'cuda'}}});
        const nvcc = new NvccCompiler(makeFakeCompilerInfo({exe: 'nvcc', lang: 'cuda'}), ce);
        const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'ce-nvcc-device-test-'));
        try {
            await fs.writeFile(path.join(dir, 'example.sm_90.ptx'), '');
            await fs.writeFile(path.join(dir, 'example.sm_80.ptx'), '');
            let slowReadDone = false;
            vi.spyOn(nvcc, 'readOutputText').mockImplementation(async filename => {
                if (filename.includes('sm_90')) throw new Error('read failed');
                await new Promise(resolve => setTimeout(resolve, 20));
                slowReadDone = true;
                return '';
            });

            await expect(nvcc.extractDeviceCode(compiledResult(dir), {} as any, {} as any)).rejects.toThrow(
                'read failed',
            );

            expect(slowReadDone).toBe(true);
        } finally {
            await fs.rm(dir, {recursive: true, force: true});
        }
    });
});

describe('afterCompilation with an execution under way', () => {
    afterEach(() => vi.restoreAllMocks());

    let compiler: BaseCompiler;

    beforeEach(() => {
        const ce = makeCompilationEnvironment({languages, doCache: false});
        compiler = new BaseCompiler(
            makeFakeCompilerInfo({exe: 'fake-compiler', lang: 'c++', ldPath: [], libPath: [], supportsExecute: true}),
            ce,
        );
    });

    const afterCompilationExecuting = (result: CompilationResult) => {
        const key = compiler.getCacheKey('int main() {}', [], {}, {}, [], [], []);
        return compiler.afterCompilation(
            result,
            true,
            key,
            key,
            {args: [], stdin: '', ldPath: [], env: {}},
            [],
            {skipAsm: true, skipPopArgs: true},
            {} as any,
            [],
            undefined,
            undefined,
            BypassCache.Compilation,
        );
    };

    it('waits for the execution and removes its build directory when the compilation side throws', async () => {
        const compileDir = await compiler.newTempDir();
        const buildDir = await compiler.newTempDir();
        let executionFinished = false;
        vi.spyOn(compiler, 'handleExecution').mockImplementation(async () => {
            await new Promise(resolve => setTimeout(resolve, 20));
            executionFinished = true;
            return completedExecution({
                ...executedFine,
                buildResult: {...compiledResult(buildDir), downloads: []},
            } as any);
        });
        vi.spyOn(compiler, 'extractDeviceCode').mockRejectedValue(new Error('device code fell over'));

        await expect(afterCompilationExecuting(compiledResult(compileDir))).rejects.toThrow('device code fell over');

        expect(executionFinished).toBe(true);
        expect(await utils.dirExists(buildDir)).toBe(false);
        await fs.rm(compileDir, {recursive: true, force: true});
    });

    it('cancels a remote execution instead of waiting for it when the compilation side throws', async () => {
        const compileDir = await compiler.newTempDir();
        const cancel = vi.fn();
        const finish = vi.fn();
        vi.spyOn(compiler, 'handleExecution').mockResolvedValue({remote: true, finish, cancel});
        vi.spyOn(compiler, 'extractDeviceCode').mockRejectedValue(new Error('device code fell over'));

        await expect(afterCompilationExecuting(compiledResult(compileDir))).rejects.toThrow('device code fell over');

        expect(cancel).toHaveBeenCalledOnce();
        expect(finish).not.toHaveBeenCalled();
        await fs.rm(compileDir, {recursive: true, force: true});
    });

    it('reports an execution that fails while the compilation side is still working', async () => {
        const compileDir = await compiler.newTempDir();
        // Not a spy: a spy observes the promise it returns, which would hide the rejection being unhandled.
        compiler.handleExecution = () => Promise.reject(new Error('execution fell over'));
        vi.spyOn(compiler, 'extractDeviceCode').mockImplementation(async result => {
            await new Promise(resolve => setTimeout(resolve, 20));
            return result;
        });

        // The server treats an unhandled rejection as fatal; Vitest forgives one that is handled later.
        const unhandled: unknown[] = [];
        const onUnhandled = (reason: unknown) => unhandled.push(reason);
        process.on('unhandledRejection', onUnhandled);
        try {
            await expect(afterCompilationExecuting(compiledResult(compileDir))).rejects.toThrow('execution fell over');
        } finally {
            process.off('unhandledRejection', onUnhandled);
        }

        expect(unhandled).toEqual([]);
        await fs.rm(compileDir, {recursive: true, force: true});
    });
});
