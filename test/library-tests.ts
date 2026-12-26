// Copyright (c) 2024, Compiler Explorer Authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

import fs from 'node:fs/promises';
import path from 'node:path';

import {afterEach, beforeAll, describe, expect, it, vi} from 'vitest';

import {BaseCompiler, completedExecution} from '../lib/base-compiler.js';
import {BuildEnvSetupBase} from '../lib/buildenvsetup/base.js';
import {CompilationEnvironment} from '../lib/compilation-env.js';
import {FortranCompiler} from '../lib/compilers/fortran.js';
import {HaskellCompiler} from '../lib/compilers/haskell.js';
import {ClientOptionsType, OptionsHandlerLibrary} from '../lib/options-handler.js';
import {BypassCache} from '../types/compilation/compilation.interfaces.js';
import {CompilerInfo} from '../types/compiler.interfaces.js';
import {makeCompilationEnvironment, makeFakeParseFiltersAndOutputOptions, newTempDir} from './utils.js';

const languages = {
    'c++': {
        id: 'c++',
    },
    fortran: {
        id: 'fortran',
    },
    haskell: {
        id: 'haskell',
    },
} as const;

describe('Library directories (c++)', () => {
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
        libPath: [],
        libsArr: ['fmt.10', 'qt.660', 'cpptrace.030'],
    };

    beforeAll(() => {
        ce = makeCompilationEnvironment({languages});
        compiler = new BaseCompiler(info as CompilerInfo, ce);
        (compiler as any).buildenvsetup = new BuildEnvSetupBase(info as CompilerInfo, ce);
        compiler.initialiseLibraries({
            libs: {
                'c++': {
                    fmt: {
                        id: 'fmt',
                        name: '{fmt}',
                        versions: {
                            10: {
                                version: '1.0',
                                liblink: ['fmtd'],
                                libpath: [],
                                path: ['/opt/compiler-explorer/libs/fmt/1.0/include'],
                                packagedheaders: false,
                            },
                        },
                    } as unknown as OptionsHandlerLibrary,
                    qt: {
                        id: 'qt',
                        name: 'Qt',
                        versions: {
                            660: {
                                version: '6.6.0',
                                liblink: ['Qt6Core'],
                                libpath: [],
                                path: ['/opt/compiler-explorer/libs/qt/6.6.0/include'],
                                options: ['-DQT_NO_VERSION_TAGGING'],
                                packagedheaders: true,
                            },
                        },
                    } as unknown as OptionsHandlerLibrary,
                    cpptrace: {
                        id: 'cpptrace',
                        name: 'cpptrace',
                        versions: {
                            '030': {
                                version: '0.3.0',
                                staticliblink: ['cpptrace'],
                                dependencies: ['dwarf', 'dl', 'z'],
                                libpath: [],
                                path: ['/opt/compiler-explorer/libs/cpptrace/v0.3.0/include'],
                                packagedheaders: true,
                            },
                        },
                    } as unknown as OptionsHandlerLibrary,
                },
            },
        } as unknown as ClientOptionsType);
    });

    it('should add libpaths and link to libraries 1', () => {
        const links = compiler.getSharedLibraryLinks([{id: 'fmt', version: '10'}]);
        expect(links).toContain('-lfmtd');

        const fmtpaths = (compiler as any).getSharedLibraryPathsAsArguments(
            [{id: 'fmt', version: '10'}],
            undefined,
            undefined,
            '/tmp/compiler-explorer-compiler-123',
        );
        expect(fmtpaths).toContain('-L./lib');

        const qtpaths = (compiler as any).getSharedLibraryPathsAsArguments(
            [{id: 'qt', version: '660'}],
            undefined,
            undefined,
            '/tmp/compiler-explorer-compiler-123',
        );

        expect(qtpaths).toContain('-L' + path.normalize('/tmp/compiler-explorer-compiler-123/qt/lib'));
    });

    it('should add libpaths and link to libraries 2', () => {
        const fmtpaths = (compiler as any).getSharedLibraryPathsAsArguments(
            [{id: 'fmt', version: '10'}],
            undefined,
            undefined,
            '/tmp/compiler-explorer-compiler-123',
        );

        expect(fmtpaths).toContain('-L' + path.normalize('/tmp/compiler-explorer-compiler-123/fmt/lib'));

        const qtpaths = (compiler as any).getSharedLibraryPathsAsArguments(
            [{id: 'qt', version: '660'}],
            undefined,
            undefined,
            '/tmp/compiler-explorer-compiler-123',
        );

        expect(qtpaths).toContain('-L' + path.normalize('/tmp/compiler-explorer-compiler-123/qt/lib'));
    });

    it('should add extra include paths when using packagedheaders', () => {
        const fmtpaths = (compiler as any).getIncludeArguments(
            [{id: 'fmt', version: '10'}],
            '/tmp/compiler-explorer-compiler-123',
        );
        expect(fmtpaths).not.toContain('-I/tmp/compiler-explorer-compiler-123/fmt/include');
        expect(fmtpaths).toContain('-I/opt/compiler-explorer/libs/fmt/1.0/include');

        const qtpaths = (compiler as BaseCompiler).getIncludeArguments(
            [{id: 'qt', version: '660'}],
            '/tmp/compiler-explorer-compiler-123',
        );

        expect(qtpaths).toContain('-I/opt/compiler-explorer/libs/qt/6.6.0/include');
        // paths in options are passed through, but this is a composited path and so is windows formatted
        expect(qtpaths).toContain('-I' + path.normalize('/tmp/compiler-explorer-compiler-123/qt/include'));
    });

    it('should set LD_LIBRARY_PATH when executing', () => {
        const qtpaths = (compiler as BaseCompiler).getSharedLibraryPathsAsLdLibraryPathsForExecution(
            {
                libraries: [{id: 'qt', version: '660'}],
                compiler: {id: compiler.getInfo().id},
                source: '',
                options: [],
                backendOptions: undefined,
                tools: [],
                files: [],
            },
            '/tmp/compiler-explorer-compiler-123',
        );

        expect(qtpaths).toContain(path.normalize('/tmp/compiler-explorer-compiler-123/qt/lib'));
    });

    it('carries a requested library build type to the build environment only when asked', async () => {
        const details = await compiler.getRequiredLibraryVersions([
            {id: 'cpptrace', version: '030', buildType: 'Release'},
            {id: 'fmt', version: '10'},
        ]);
        expect(details['cpptrace'].buildType).toEqual('Release');
        expect(details['fmt'].buildType).toBeUndefined();
        // The copy is per compilation: the shared library definition is untouched.
        expect(compiler.findLibVersion({id: 'cpptrace', version: '030'})?.buildType).toBeUndefined();
    });

    it('should add libpaths and link when statically linking', () => {
        const staticlinks = compiler.getStaticLibraryLinks([{id: 'cpptrace', version: '030'}], []);
        expect(staticlinks).toContain('-lcpptrace');
        expect(staticlinks).toContain('-ldwarf');
        expect(staticlinks).toContain('-ldl');
        expect(staticlinks).toContain('-lz');

        const libpaths = (compiler as any).getSharedLibraryPathsAsArguments(
            [{id: 'cpptrace', version: '030'}],
            undefined,
            undefined,
            '/tmp/compiler-explorer-compiler-123',
        );

        expect(libpaths).toContain('-L' + path.normalize('/tmp/compiler-explorer-compiler-123/cpptrace/lib'));
    });
});

describe('Library directories (fortran)', () => {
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
        lang: 'fortran',
        ldPath: [],
        libPath: [],
        libsArr: ['json_fortran.830', 'curl.7831'],
    };

    beforeAll(() => {
        ce = makeCompilationEnvironment({languages});
        compiler = new FortranCompiler(info as CompilerInfo, ce);
        (compiler as any).buildenvsetup = new BuildEnvSetupBase(info as CompilerInfo, ce);
        compiler.initialiseLibraries({
            libs: {
                fortran: {
                    json_fortran: {
                        id: 'json_fortran',
                        name: 'json-fortran',
                        versions: {
                            830: {
                                version: '8.3.0',
                                liblink: [],
                                staticliblink: ['json-fortran'],
                                libpath: [],
                                path: [],
                                packagedheaders: true,
                            },
                        },
                    } as unknown as OptionsHandlerLibrary,
                    curl: {
                        id: 'curl',
                        name: 'curl',
                        versions: {
                            7831: {
                                version: '7.83.1',
                                liblink: ['curl-d'],
                                staticliblink: [],
                                libpath: [],
                                path: ['/opt/compiler-explorer/libs/curl/7.83.1/include'],
                            },
                        },
                    } as unknown as OptionsHandlerLibrary,
                },
            },
        } as unknown as ClientOptionsType);
    });

    it('should not add libpaths and link to libraries when they dont exist', async () => {
        const dirPath = await compiler.newTempDir();

        const libPath = path.join(dirPath, 'json_fortran/lib');
        await fs.mkdir(libPath, {recursive: true});

        const libPaths = compiler.getSharedLibraryPaths([{id: 'json_fortran', version: '830'}], dirPath);
        expect(libPaths).toContain(libPath);

        const libJsonFilepath = path.join(libPath, 'libjson-fortran.a');

        const failedLinks = compiler.getStaticLibraryLinks([{id: 'json_fortran', version: '830'}], libPaths);
        expect(failedLinks).not.toContain(libJsonFilepath);
    });

    it('should add libpaths and link to libraries', async () => {
        const dirPath = await compiler.newTempDir();
        const libPath = path.join(dirPath, 'json_fortran/lib');
        await fs.mkdir(libPath, {recursive: true});
        const libJsonFilepath = path.join(libPath, 'libjson-fortran.a');

        const libPaths = compiler.getSharedLibraryPaths([{id: 'json_fortran', version: '830'}], dirPath);
        expect(libPaths).toContain(libPath);

        await fs.writeFile(libJsonFilepath, 'hello, world!');

        // the file is now here and Should be linked to
        const links = compiler.getStaticLibraryLinks([{id: 'json_fortran', version: '830'}], libPaths);
        expect(links).toContain(libJsonFilepath);

        const paths = (compiler as any).getSharedLibraryPathsAsArguments(
            [{id: 'json_fortran', version: '830'}],
            undefined,
            undefined,
            dirPath,
        );
        expect(paths).toContain('-L' + libPath);
    });

    it('should add includes for packaged libraries', async () => {
        (compiler as any).compiler.includeFlag = '-isystem';

        const dirPath = await compiler.newTempDir();
        const fortranInclude = path.join(dirPath, 'json_fortran/mod');
        const cInclude = path.join(dirPath, 'json_fortran/include');

        const paths = (compiler as any).getIncludeArguments([{id: 'json_fortran', version: '830'}], dirPath);
        expect(paths).toContain('-I' + fortranInclude);
        expect(paths).toContain('-isystem' + cInclude);
    });

    it('should add includes for non-packaged C libraries', async () => {
        (compiler as any).compiler.includeFlag = '-isystem';

        const dirPath = await compiler.newTempDir();

        const paths = (compiler as any).getIncludeArguments([{id: 'curl', version: '7831'}], dirPath);
        expect(paths).toContain('-isystem/opt/compiler-explorer/libs/curl/7.83.1/include');
    });
});

describe('Library directories (haskell)', () => {
    let ce: CompilationEnvironment;
    let compiler: HaskellCompiler;

    const info: Partial<CompilerInfo> = {
        exe: '/dev/null',
        lang: 'haskell',
        ldPath: [],
        libPath: [],
        libsArr: ['vector.01320'],
    };

    const vector = [{id: 'vector', version: '01320'}];

    beforeAll(() => {
        ce = makeCompilationEnvironment({languages});
        compiler = new HaskellCompiler(info as CompilerInfo, ce);
        compiler.initialiseLibraries({
            libs: {
                haskell: {
                    vector: {
                        id: 'vector',
                        name: 'vector',
                        versions: {
                            '01320': {
                                version: '0.13.2.0',
                                liblink: [],
                                libpath: [],
                                path: [],
                                options: ['-package', 'vector-0.13.2.0'],
                                packagedheaders: true,
                            },
                        },
                    } as unknown as OptionsHandlerLibrary,
                },
            },
        } as unknown as ClientOptionsType);
    });

    it('should pass the library as a GHC package', () => {
        expect(compiler.getLibraryOptions(vector)).toEqual(['-package', 'vector-0.13.2.0']);
    });

    it('should not add include paths for libraries', () => {
        expect(compiler.getIncludeArguments()).toEqual([]);
    });

    it('should add -package to the compiler arguments without -I or -l flags', () => {
        const args = compiler.prepareArguments(
            [],
            makeFakeParseFiltersAndOutputOptions({binary: false}),
            {},
            '/tmp/example.hs',
            '/tmp/example.s',
            vector,
            [],
        );
        expect(args).toContain('-package');
        expect(args).toContain('vector-0.13.2.0');
        expect(args.some(arg => arg.startsWith('-I'))).toBe(false);
        expect(args.some(arg => arg.startsWith('-l'))).toBe(false);
    });
});

describe('Library directories (glibc sysroot)', () => {
    let ce: CompilationEnvironment;
    let compiler: BaseCompiler;

    const glibcRoot = '/opt/compiler-explorer/glibc/2.42/x86_64-linux-gnu';
    const glibc = [{id: 'glibc', version: '242'}];
    const fmt = [{id: 'fmt', version: '10'}];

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
        libPath: [],
        libsArr: ['glibc.242', 'fmt.10'],
    };

    beforeAll(() => {
        ce = makeCompilationEnvironment({languages});
        compiler = new BaseCompiler(info as CompilerInfo, ce);
        (compiler as any).alwaysResetLdPath = true;
        compiler.initialiseLibraries({
            libs: {
                'c++': {
                    glibc: {
                        id: 'glibc',
                        name: 'glibc',
                        versions: {
                            242: {
                                version: '2.42',
                                liblink: [],
                                libpath: [glibcRoot + '/lib'],
                                path: [],
                                sysroot: glibcRoot,
                                dynamicLinker: glibcRoot + '/lib/ld-linux-x86-64.so.2',
                            },
                        },
                    } as unknown as OptionsHandlerLibrary,
                    fmt: {
                        id: 'fmt',
                        name: '{fmt}',
                        versions: {
                            10: {
                                version: '1.0',
                                liblink: ['fmtd'],
                                libpath: ['/opt/compiler-explorer/libs/fmt/1.0/lib'],
                                path: ['/opt/compiler-explorer/libs/fmt/1.0/include'],
                            },
                        },
                    } as unknown as OptionsHandlerLibrary,
                },
            },
        } as unknown as ClientOptionsType);
    });

    it('should pass the sysroot as an include argument', () => {
        const args = compiler.getIncludeArguments(glibc, '/tmp/compiler-explorer-compiler-123');
        expect(args).toContain('--sysroot=' + glibcRoot);
    });

    it('should select the dynamic linker and search the toolchain runtime directories', () => {
        const args = (compiler as any).getSharedLibraryPathsAsArguments(
            glibc,
            undefined,
            '/opt/compiler-explorer/gcc-15.2.0',
            '/tmp/compiler-explorer-compiler-123',
        );
        expect(args).toContain('-Wl,--dynamic-linker=' + glibcRoot + '/lib/ld-linux-x86-64.so.2');
        expect(args).toContain('-L' + path.join('/opt/compiler-explorer/gcc-15.2.0', 'lib64'));
    });

    it('should not search the toolchain runtime directories without a sysroot library', () => {
        const args = (compiler as any).getSharedLibraryPathsAsArguments(
            fmt,
            undefined,
            '/opt/compiler-explorer/gcc-15.2.0',
            '/tmp/compiler-explorer-compiler-123',
        );
        expect(args).not.toContain('-L' + path.join('/opt/compiler-explorer/gcc-15.2.0', 'lib64'));
        expect(args.some((arg: string) => arg.startsWith('-Wl,--dynamic-linker='))).toBe(false);
    });

    it('should keep a library with its own dynamic linker out of LD_LIBRARY_PATH', () => {
        const libraries = [...glibc, ...fmt];
        const compileLdPaths = (compiler as any).getSharedLibraryPathsAsLdLibraryPaths(libraries);
        expect(compileLdPaths).not.toContain(glibcRoot + '/lib');
        expect(compileLdPaths).toContain('/opt/compiler-explorer/libs/fmt/1.0/lib');

        const executionLdPaths = compiler.getSharedLibraryPathsAsLdLibraryPathsForExecution(
            {
                libraries,
                compiler: {id: compiler.getInfo().id},
                source: '',
                options: [],
                backendOptions: undefined,
                tools: [],
                files: [],
            },
            '/tmp/compiler-explorer-compiler-123',
        );
        expect(executionLdPaths).not.toContain(glibcRoot + '/lib');
        expect(executionLdPaths).toContain('/opt/compiler-explorer/libs/fmt/1.0/lib');
    });
});

describe('Library directories (cross toolchain sysroot)', () => {
    let compiler: BaseCompiler;
    let toolchainPath: string;
    let sysrootLib: string;

    const glibcRoot = '/opt/compiler-explorer/glibc/2.42/aarch64-linux-gnu';
    const dirPath = '/tmp/compiler-explorer-compiler-123';

    beforeAll(async () => {
        toolchainPath = path.join(newTempDir(), 'aarch64-unknown-linux-gnu');
        sysrootLib = path.join(toolchainPath, 'aarch64-unknown-linux-gnu', 'sysroot', 'lib');
        await fs.mkdir(sysrootLib, {recursive: true});
        for (const file of ['ld-2.30.so', 'ld-linux-aarch64.so.1', 'libc.so.6', 'libstdc++.so.6']) {
            await fs.writeFile(path.join(sysrootLib, file), '');
        }

        const info: Partial<CompilerInfo> = {
            exe: path.join(toolchainPath, 'bin', 'aarch64-unknown-linux-gnu-g++'),
            lang: 'c++',
            ldPath: [],
            libPath: [],
            libsArr: ['glibc.242'],
        };
        compiler = new BaseCompiler(info as CompilerInfo, makeCompilationEnvironment({languages}));
        (compiler as any).alwaysResetLdPath = true;
        compiler.initialiseLibraries({
            libs: {
                'c++': {
                    glibc: {
                        id: 'glibc',
                        name: 'glibc',
                        versions: {
                            242: {
                                version: '2.42',
                                liblink: [],
                                libpath: [glibcRoot + '/lib'],
                                path: [],
                                sysroot: glibcRoot,
                                dynamicLinker: glibcRoot + '/lib/ld-linux-aarch64.so.1',
                            },
                        },
                    } as unknown as OptionsHandlerLibrary,
                },
            },
        } as unknown as ClientOptionsType);
    });

    it('should link against the dynamic linker of the sysroot whose libc runs the program', () => {
        const args = (compiler as any).getSharedLibraryPathsAsArguments([], undefined, toolchainPath, dirPath);
        expect(args).toContain('-Wl,--dynamic-linker=' + path.join(sysrootLib, 'ld-linux-aarch64.so.1'));
        expect(args).toContain('-Wl,-rpath,' + sysrootLib);

        const executionLdPaths = compiler.getSharedLibraryPathsAsLdLibraryPathsForExecution(
            {
                libraries: [],
                compiler: {id: compiler.getInfo().id},
                source: '',
                options: [],
                backendOptions: undefined,
                tools: [],
                files: [],
            },
            dirPath,
        );
        expect(executionLdPaths).toContain(sysrootLib);
    });

    it('should leave the dynamic linker to a libc library', () => {
        const args = (compiler as any).getSharedLibraryPathsAsArguments(
            [{id: 'glibc', version: '242'}],
            undefined,
            toolchainPath,
            dirPath,
        );
        const dynamicLinkers = args.filter((arg: string) => arg.startsWith('-Wl,--dynamic-linker='));
        expect(dynamicLinkers).toEqual(['-Wl,--dynamic-linker=' + glibcRoot + '/lib/ld-linux-aarch64.so.1']);
        expect(args).not.toContain('-Wl,-rpath,' + sysrootLib);
    });

    it('should not set a dynamic linker for a toolchain without a sysroot', () => {
        const args = (compiler as any).getSharedLibraryPathsAsArguments([], undefined, newTempDir(), dirPath);
        expect(args.some((arg: string) => arg.startsWith('-Wl,--dynamic-linker='))).toBe(false);
    });
});

describe('Caching a compilation whose libraries did not resolve', () => {
    let ce: CompilationEnvironment;
    let compiler: BaseCompiler;

    const info: Partial<CompilerInfo> = {
        envVars: [],
        exe: '/dev/null',
        lang: 'c++',
        ldPath: [],
        libPath: [],
        libsArr: ['fmt.10'],
    };

    beforeAll(() => {
        ce = makeCompilationEnvironment({languages});
        compiler = new BaseCompiler(info as CompilerInfo, ce);
        compiler.initialiseLibraries({
            libs: {
                'c++': {
                    fmt: {
                        id: 'fmt',
                        name: '{fmt}',
                        versions: {
                            10: {
                                version: '1.0',
                                liblink: ['fmtd'],
                                libpath: [],
                                path: ['/opt/compiler-explorer/libs/fmt/1.0/include'],
                                packagedheaders: false,
                            },
                        },
                    } as unknown as OptionsHandlerLibrary,
                },
            },
        } as unknown as ClientOptionsType);
    });

    afterEach(() => vi.restoreAllMocks());

    // Drives compile() far enough that it decides whether to cache, without running the compiler: exec() fails, which
    // CE reports as an ordinary compilation error, and afterCompilation() then makes the caching decision.
    function compileWith(libraries: {id: string; version: string}[]) {
        const put = vi.spyOn(ce, 'cachePut').mockResolvedValue();
        vi.spyOn(ce, 'cacheGet').mockResolvedValue(null);
        vi.spyOn(compiler, 'exec').mockResolvedValue({
            code: 1,
            okToCache: true,
            filenameTransform: (x: string) => x,
            stdout: '',
            stderr: 'fatal error: fmt/core.h: No such file or directory',
            execTime: 1,
            timedOut: false,
        } as any);
        return compiler
            .compile(
                '#include <fmt/core.h>\nint main(){}',
                [],
                {},
                makeFakeParseFiltersAndOutputOptions({}),
                BypassCache.None,
                [],
                {args: [], stdin: ''} as any,
                libraries,
                [],
            )
            .then(result => ({result, put}));
    }

    it('caches a compilation that resolved every library it was asked for', async () => {
        const {result, put} = await compileWith([{id: 'fmt', version: '10'}]);
        expect(result.okToCache).toBe(true);
        expect(put).toHaveBeenCalledOnce();
    });

    it('does not cache a compilation that left a requested library version out', async () => {
        const {result, put} = await compileWith([{id: 'fmt', version: 'trunk'}]);
        expect(result.okToCache).toBe(false);
        expect(put).not.toHaveBeenCalled();
    });

    // Drives handleExecution() without running anything: doExecution is stubbed out, so only the caching decision runs.
    function executeWith(libraries: {id: string; version: string}[]) {
        const put = vi.spyOn(ce, 'cachePut').mockResolvedValue();
        vi.spyOn(ce, 'cacheGet').mockResolvedValue(null);
        vi.spyOn(compiler, 'doExecution').mockResolvedValue(completedExecution({okToCache: true} as any));
        return compiler
            .handleExecution({compiler: {id: 'gcc'}, libraries} as any, {args: [], stdin: ''} as any, BypassCache.None)
            .then(started => started.finish())
            .then(result => ({result, put}));
    }

    it('caches an execution that resolved every library it was asked for', async () => {
        const {result, put} = await executeWith([{id: 'fmt', version: '10'}]);
        expect(result.okToCache).toBe(true);
        expect(put).toHaveBeenCalledOnce();
    });

    it('does not cache an execution that left a requested library version out', async () => {
        const {result, put} = await executeWith([{id: 'fmt', version: 'trunk'}]);
        expect(result.okToCache).toBe(false);
        expect(put).not.toHaveBeenCalled();
    });

    function packageHashFor(libraries: {id: string; version: string}[]): string {
        return (compiler as any).getExecutablePackageHash({compiler: {id: 'gcc'}, libraries});
    }

    it('packages an executable that resolved every library under the hash of the request', () => {
        const libraries = [{id: 'fmt', version: '10'}];
        expect(packageHashFor(libraries)).toEqual(ce.getExecutableHash({compiler: {id: 'gcc'}, libraries} as any));
    });

    it('packages an executable that left a library version out under the hash of the build without it', () => {
        // Built without it, so it must not answer a later request for the version once that resolves, and is just
        // what a request without the library builds.
        const hash = packageHashFor([{id: 'fmt', version: 'trunk'}]);
        expect(hash).toEqual(packageHashFor([]));
        expect(hash).not.toEqual(
            ce.getExecutableHash({compiler: {id: 'gcc'}, libraries: [{id: 'fmt', version: 'trunk'}]} as any),
        );
    });

    it('builds an execution under that package hash', async () => {
        const build = vi.spyOn(compiler, 'getOrBuildExecutable').mockResolvedValue({code: 1} as any);
        const libraries = [{id: 'fmt', version: 'trunk'}];
        await compiler.doExecution({compiler: {id: 'gcc'}, libraries} as any, {} as any, BypassCache.None);
        expect(build.mock.calls[0][2]).toEqual(packageHashFor([]));
    });
});
