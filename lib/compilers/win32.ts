// Copyright (c) 2018, Microsoft Corporation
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

import _ from 'underscore';

import {splitArguments} from '../../shared/common-utils.js';
import type {
    BuildResult,
    CacheKey,
    CompilerBackendOptions,
    ExecutionOptions,
} from '../../types/compilation/compilation.interfaces.js';
import type {ConfiguredOverrides} from '../../types/compilation/compiler-overrides.interfaces.js';
import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import {UnprocessedExecResult} from '../../types/execution/execution.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {SelectedLibraryVersion} from '../../types/libraries/libraries.interfaces.js';
import {assert, unwrap} from '../assert.js';
import {BaseCompiler} from '../base-compiler.js';
import {copyNeededDlls} from '../binaries/win-utils.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {MapFileReaderVS} from '../mapfiles/map-file-vs.js';
import {VcObjdumper} from '../objdumper/vc.js';
import {AsmParser} from '../parsers/asm-parser.js';
import {VcAsmParser} from '../parsers/asm-parser-vc.js';
import {PELabelReconstructor} from '../pe32-support.js';
import * as utils from '../utils.js';

export class Win32Compiler extends BaseCompiler {
    static get key() {
        return 'win32';
    }

    binaryAsmParser: AsmParser;
    supportsMapFile = true;
    private readonly mapFileReaders = new WeakMap<ParseFiltersAndOutputOptions, MapFileReaderVS>();

    constructor(compilerInfo: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(compilerInfo, env);

        // VcAsmParser only passes dumpbin's output through; objdump's is what AsmParser filters and labels.
        this.binaryAsmParser =
            this.compiler.objdumperType === VcObjdumper.key ? new VcAsmParser() : new AsmParser(this.compilerProps);
    }

    private findExistingLibFile(libName: string, libPaths: string[]): string | null {
        const fullLibName = libName.endsWith('.lib') ? libName : libName + '.lib';

        for (const libPath of libPaths) {
            const fullPath = path.join(libPath, fullLibName);
            if (fs.existsSync(fullPath)) {
                return libName;
            }

            // Try without 'd' suffix for debug libraries
            if (fullLibName.endsWith('d.lib')) {
                const releaseLibName = fullLibName.slice(0, -5) + '.lib';
                const releaseFullPath = path.join(libPath, releaseLibName);
                if (fs.existsSync(releaseFullPath)) {
                    return libName.slice(0, -1);
                }
            }
        }

        // If fullLibName is an absolute path (not just a filename), try it directly
        if (path.isAbsolute(fullLibName)) {
            if (fs.existsSync(fullLibName)) {
                return libName;
            }

            // Try without 'd' suffix for debug libraries
            if (fullLibName.endsWith('d.lib')) {
                const releaseLibName = fullLibName.slice(0, -5) + '.lib';
                if (fs.existsSync(releaseLibName)) {
                    return libName.slice(0, -1);
                }
            }
        }
        return null;
    }

    override getStdverFlags(): string[] {
        return ['/std:<value>'];
    }

    override getExecutableFilename(dirPath: string, outputFilebase: string, key?: CacheKey) {
        return this.getOutputFilename(dirPath, outputFilebase, key) + '.exe';
    }

    getMapFilename(outputFilename: string) {
        return outputFilename + '.map';
    }

    private useMapFile(filters: ParseFiltersAndOutputOptions, mapFilename: string, programLibraries: string[] = []) {
        const mapFileReader = new MapFileReaderVS(mapFilename);
        this.mapFileReaders.set(filters, mapFileReader);

        filters.preProcessBinaryAsmLines = asmLines => {
            const reconstructor = new PELabelReconstructor(asmLines, false, mapFileReader, true, programLibraries);
            reconstructor.run('output.s.obj');

            return reconstructor.asmLines;
        };
    }

    override async prepareArtifactDisassembly(artifactFilename: string, filters: ParseFiltersAndOutputOptions) {
        if (!this.supportsMapFile) return;
        // Where `link /MAP` puts it without being given a name
        const mapFilename = artifactFilename.replace(/\.exe$/i, '') + '.map';
        if (!(await utils.fileExists(mapFilename))) return;

        // The project's own library targets are its code as much as its executable's objects are
        const buildFiles = await fs.promises.readdir(path.dirname(artifactFilename), {recursive: true});
        const programLibraries = buildFiles
            .filter(file => file.toLowerCase().endsWith('.lib'))
            .map(file => path.basename(file).slice(0, -'.lib'.length));
        this.useMapFile(filters, mapFilename, programLibraries);
    }

    /**
     * What CMake needs to build like CE builds with a compiler that takes MSVC's options
     */
    protected getMsvcStyleCMakeArgs(linkerFlags: string[] = []): string[] {
        // The map the disassembly is labelled and filtered with
        if (this.supportsMapFile) linkerFlags = ['/MAP', ...linkerFlags];
        return [
            // Debug information in the object file, rather than in a pdb written through mspdbsrv
            '-DCMAKE_POLICY_DEFAULT_CMP0141=NEW',
            '-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded',
            // CMake builds Debug by default, which needs the debug runtime (ucrtbased.dll), so use /MD like other compiles
            '-DCMAKE_POLICY_DEFAULT_CMP0091=NEW',
            '-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL',
            // _INIT so these add to the project's own linker flags
            ...(linkerFlags.length > 0 ? [`-DCMAKE_EXE_LINKER_FLAGS_INIT=${linkerFlags.join(' ')}`] : []),
        ];
    }

    override getObjdumpInputFilename(baseFilename: string, filters?: ParseFiltersAndOutputOptions): string {
        if (filters?.binary) {
            return baseFilename + '.exe';
        }
        if (filters?.binaryObject) {
            return baseFilename + '.obj';
        }
        assert(false, 'getObjdumpInputFilename called without binary or binaryObject filter');
    }

    override getSharedLibraryPathsAsArguments(
        libraries: SelectedLibraryVersion[],
        libDownloadPath: string | undefined,
        toolchainPath: string | undefined,
        dirPath: string,
    ): string[] {
        const libPathFlag = '/LIBPATH:';

        return this.getSharedLibraryPaths(libraries, dirPath).map(path => libPathFlag + path);
    }

    // Ofek: foundVersion having 'liblink' makes me suspicious of the decision to annotate everywhere
    // with `SelectedLibraryVersion`, but can't test at this time
    override getSharedLibraryLinks(libraries: any[]): string[] {
        return _.flatten(
            libraries
                .map(selectedLib => [selectedLib, this.findLibVersion(selectedLib)])
                .filter(([selectedLib, foundVersion]) => !!foundVersion)
                .map(([selectedLib, foundVersion]) => {
                    // Combine compiler libPath with library-specific paths
                    const compilerLibPaths = this.compiler.libPath || [];
                    const libraryPaths = this.getSharedLibraryPaths(libraries);
                    const libPaths = [...compilerLibPaths, ...libraryPaths];

                    return foundVersion.liblink.filter(Boolean).map((lib: string) => {
                        const existingLib = this.findExistingLibFile(lib, libPaths);
                        if (existingLib) {
                            return `"${existingLib}.lib"`;
                        }
                        // Fall back to original behavior if file not found
                        return `"${lib}.lib"`;
                    });
                })
                .map(([selectedLib, foundVersion]) => selectedLib),
        );
    }

    override getStaticLibraryLinks(libraries: SelectedLibraryVersion[], providedLibPaths: string[] = []) {
        // Combine provided library paths with compiler libPath and library-specific paths
        const compilerLibPaths = this.compiler.libPath || [];
        const libraryPaths = this.getSharedLibraryPaths(libraries);
        const libPaths = [...providedLibPaths, ...compilerLibPaths, ...libraryPaths];

        return super.getSortedStaticLibraries(libraries).map(lib => {
            const existingLib = this.findExistingLibFile(lib, libPaths);
            if (existingLib) {
                return '"' + existingLib + '.lib"';
            }
            // Fall back to original behavior if file not found
            return '"' + lib + '.lib"';
        });
    }

    override prepareArguments(
        userOptions: string[],
        filters: ParseFiltersAndOutputOptions,
        backendOptions: CompilerBackendOptions,
        inputFilename: string,
        outputFilename: string,
        libraries: SelectedLibraryVersion[],
        overrides: ConfiguredOverrides,
    ) {
        let options = this.optionsForFilter(filters, outputFilename, userOptions);
        backendOptions = backendOptions || {};

        if (this.compiler.options) {
            options = options.concat(splitArguments(this.compiler.options));
        }

        if (this.compiler.supportsOptOutput && backendOptions.produceOptInfo) {
            options = options.concat(unwrap(this.compiler.optArg));
        }

        const dirPath = path.dirname(inputFilename);

        const libIncludes = this.getIncludeArguments(libraries, dirPath);
        const libOptions = this.getLibraryOptions(libraries);
        let libLinks: any[] = [];
        let libPaths: string[] = [];
        let preLink: string[] = [];
        let staticlibLinks: string[] = [];

        if (filters.binary) {
            preLink = ['/link'];
            // Asked of the linker rather than with /Fm, which clang-cl doesn't pass on
            if (this.supportsMapFile) preLink.push('/MAP:' + this.filename(this.getMapFilename(outputFilename)));
            libLinks = this.getSharedLibraryLinks(libraries);
            libPaths = this.getSharedLibraryPathsAsArguments(libraries, undefined, undefined, dirPath);
            const libPathsForLinking = this.getSharedLibraryPaths(libraries, dirPath);
            staticlibLinks = this.getStaticLibraryLinks(libraries, libPathsForLinking);
        }

        userOptions = this.filterUserOptions(userOptions) || [];
        [options, overrides] = this.fixIncompatibleOptions(options, userOptions, overrides);
        this.changeOptionsBasedOnOverrides(options, overrides);

        // `/link` (or `-link`) and all that follows must come after the filename
        const linkIndex = userOptions.findIndex(option => option === '/link' || option === '-link');
        let linkUserOptions: string[] = [];
        let compileUserOptions = userOptions;
        if (linkIndex !== -1) {
            linkUserOptions = userOptions.slice(linkIndex + 1);
            compileUserOptions = userOptions.slice(0, linkIndex);
            if (preLink.length === 0) preLink = ['/link'];
        }

        return options.concat(
            libIncludes,
            libOptions,
            compileUserOptions,
            [this.filename(inputFilename)],
            preLink,
            linkUserOptions,
            libPaths,
            libLinks,
            staticlibLinks,
        );
    }

    override fixIncompatibleOptions(
        options: string[],
        userOptions: string[],
        overrides: ConfiguredOverrides,
    ): [string[], ConfiguredOverrides] {
        // cl.exe accepts either '/' or '-' as the option prefix, and rejects /utf-8 alongside an explicit charset
        if (userOptions.some(option => /^[/-](source|execution)-charset/.test(option))) {
            options = options.filter(option => option !== '/utf-8' && option !== '-utf-8');
        }

        // test for debug/release switches to override with, default is /MDd because libraries use that
        if (userOptions.some(option => option.startsWith('/MD') || option.startsWith('/MT'))) {
            options = options.filter(option => option !== '/MDd');
        }

        return [options, overrides];
    }

    override optionsForFilter(filters: ParseFiltersAndOutputOptions, outputFilename: string, userOptions?: string[]) {
        if (filters.binary) {
            const options = [
                '/nologo',
                '/FA', // assembly listing with source and machine code
                '/Fa' + this.filename(outputFilename.replace(/\.exe$/, '')), // assembly listing
                '/Fo' + this.filename(outputFilename.replace(/\.exe$/, '') + '.obj'), // object file
                '/Fe' + this.filename(this.getExecutableFilename(path.dirname(outputFilename), 'output')),
                '/Zi', // complete debugging information
            ];

            if (this.supportsMapFile) this.useMapFile(filters, this.getMapFilename(outputFilename));

            return options;
        }
        return [
            '/nologo',
            '/FA',
            '/c', // compile only, do not link
            '/Fa' + this.filename(outputFilename),
            '/Fo' + this.filename(outputFilename + '.obj'),
            '/Zi',
            '/Fd' + this.filename(outputFilename + '.pdb'), // default pdb name for obj is vcXXX.pdb
        ];
    }

    override async processAsm(result, filters: ParseFiltersAndOutputOptions) {
        if (filters.binary) {
            filters.dontMaskFilenames = true;
            const mapFileReader = this.mapFileReaders.get(filters);
            if (mapFileReader) {
                this.mapFileReaders.delete(filters);
                const isErrorDoc =
                    typeof result.asm === 'string' &&
                    result.asm.startsWith('<') &&
                    utils.splitLines(result.asm).length === 1;
                if (!(this.binaryAsmParser instanceof VcAsmParser) && !isErrorDoc) {
                    await mapFileReader.run();
                }
            }
            return this.binaryAsmParser.process(result.asm, filters);
        }
        return this.asm.process(result.asm, filters);
    }

    override async exec(compiler: string, args: string[], options_: ExecutionOptions): Promise<UnprocessedExecResult> {
        const options = Object.assign({}, options_);
        options.env = Object.assign({}, options.env);

        if (this.compiler.includePath) {
            options.env['INCLUDE'] = this.compiler.includePath;
        }
        if (this.compiler.libPath) {
            options.env['LIB'] = this.compiler.libPath.join(';');
        }
        for (const [env, to] of this.compiler.envVars) {
            options.env[env] = to;
        }

        return super.exec(compiler, args, options);
    }

    override async buildExecutableInFolder(key: CacheKey, dirPath: string): Promise<BuildResult> {
        const result = await super.buildExecutableInFolder(key, dirPath);

        if (result.code === 0) {
            const execOptions = this.getDefaultExecOptions();
            execOptions.customCwd = dirPath;

            await copyNeededDlls(
                dirPath,
                result.executableFilename,
                this.exec.bind(this),
                this.compiler.objdumper,
                execOptions,
            );
        }

        return result;
    }
}
