// Copyright (c) 2023, Compiler Explorer Authors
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

import path from 'node:path';

import {
    BuildResult,
    BypassCache,
    CacheKey,
    CompilationCacheKey,
} from '../../types/compilation/compilation.interfaces.js';
import {ExecutableExecutionOptions} from '../../types/execution/execution.interfaces.js';
import {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import type {BaseCompiler, StartedExecution} from '../base-compiler.js';
import {copyNeededDlls} from '../binaries/win-utils.js';
import * as utils from '../utils.js';
import {ClangCompiler} from './clang.js';
import {GCCCompiler} from './gcc.js';

/** The compiler class given, as it runs on Windows with MinGW. */
function onMinGW<Compiler extends new (...args: any[]) => BaseCompiler>(Base: Compiler) {
    return class extends Base {
        override getExtraPaths(): string[] {
            const paths: string[] = super.getExtraPaths();

            return [...paths, path.normalize(path.dirname(this.compiler.exe))];
        }

        // As CMake names an executable on Windows, whatever its target name already ends with
        override getExecutableFilename(dirPath: string, outputFilebase: string, key?: CacheKey | CompilationCacheKey) {
            return this.getOutputFilename(dirPath, outputFilebase, key) + '.exe';
        }

        override optionsForFilter(
            filters: ParseFiltersAndOutputOptions,
            outputFilename: string,
            userOptions?: string[],
        ): string[] {
            if (filters.binary) {
                filters.dontMaskFilenames = true;
            }

            return super.optionsForFilter(filters, outputFilename, userOptions);
        }

        override orderArguments(
            options: string[],
            inputFilename: string,
            libIncludes: string[],
            libOptions: string[],
            libPaths: string[],
            libLinks: string[],
            userOptions: string[],
            staticLibLinks: string[],
        ) {
            const newUserOptions: string[] = [];
            const newLinkOptions: string[] = [];
            for (let i = 0; i < userOptions.length; i++) {
                const opt = userOptions[i];
                if (!opt.startsWith('-l')) {
                    newUserOptions.push(opt);
                } else if (opt === '-l' && i + 1 < userOptions.length) {
                    // The separate form "-l name" must stay together when moved after the input file.
                    newLinkOptions.push(opt, userOptions[++i]);
                } else {
                    newLinkOptions.push(opt);
                }
            }

            return options.concat(
                newUserOptions,
                [this.filename(inputFilename)],
                libIncludes,
                libOptions,
                libPaths,
                newLinkOptions,
                libLinks,
                staticLibLinks,
            );
        }

        override async buildExecutableInFolder(key: CacheKey, dirPath: string): Promise<BuildResult> {
            const result = await super.buildExecutableInFolder(key, dirPath);

            if (result.code === 0) await this.prepareArtifactExecution(result.executableFilename);

            return result;
        }

        override async prepareArtifactExecution(artifactFilename: string) {
            if (!(await utils.fileExists(artifactFilename))) return;
            const execOptions = this.getDefaultExecOptions();
            // Where the sandbox lets objdump read the executable
            execOptions.customCwd = path.dirname(artifactFilename);
            await copyNeededDlls(
                path.dirname(artifactFilename),
                artifactFilename,
                this.exec,
                this.compiler.objdumper,
                execOptions,
            );
        }

        override async handleExecution(
            key: CacheKey,
            executeParameters: ExecutableExecutionOptions,
            bypassCache: BypassCache,
        ): Promise<StartedExecution> {
            const execOptions = this.getDefaultExecOptions();
            return super.handleExecution(key, {...executeParameters, env: execOptions.env}, bypassCache);
        }
    };
}

export class Win32MingWGcc extends onMinGW(GCCCompiler) {
    static override get key() {
        return 'win32-mingw-gcc';
    }
}

export class Win32MingWClang extends onMinGW(ClangCompiler) {
    static override get key() {
        return 'win32-mingw-clang';
    }
}
