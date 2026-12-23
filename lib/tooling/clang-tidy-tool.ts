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

import fs from 'node:fs/promises';
import path from 'node:path';

import {splitArguments} from '../../shared/common-utils.js';
import {CompilationInfo} from '../../types/compilation/compilation.interfaces.js';
import {ToolInfo} from '../../types/tool.interfaces.js';
import {OptionsHandlerLibrary} from '../options-handler.js';
import {ToolEnv} from './base-tool.interface.js';
import {BaseTool} from './base-tool.js';

export class ClangTidyTool extends BaseTool {
    static get key() {
        return 'clang-tidy-tool';
    }

    override async getToolExe(compilationInfo: CompilationInfo): Promise<string> {
        const exe = path.format({dir: path.dirname(compilationInfo.compiler.exe), base: 'clang-tidy'});
        try {
            await fs.access(exe);
            return exe;
        } catch {
            return this.tool.exe;
        }
    }

    constructor(toolInfo: ToolInfo, env: ToolEnv) {
        super(toolInfo, env);

        this.addOptionsToToolArgs = false;
    }

    override getToolExe(compilationInfo: CompilationInfo): string {
        if (compilationInfo.compiler.compilerType !== 'clang-cuda') {
            return super.getToolExe(compilationInfo);
        }

        const compilerPath = path.parse(compilationInfo.compiler.exe);
        const clangTidyName = compilerPath.base.replace(/^clang(?:\+\+)?/, 'clang-tidy');

        return clangTidyName === compilerPath.base
            ? super.getToolExe(compilationInfo)
            : path.join(compilerPath.dir, clangTidyName);
    }

    override async runTool(
        compilationInfo: CompilationInfo,
        inputFilepath: string,
        args?: string[],
        stdin?: string,
        supportedLibraries?: Record<string, OptionsHandlerLibrary>,
    ) {
        const sourcefile = inputFilepath;
        const options = compilationInfo.options;
        const dir = path.dirname(sourcefile);
        const includeflags = super.getIncludeArguments(compilationInfo.libraries, supportedLibraries || {}, dir);
        const libOptions = super.getLibraryOptions(compilationInfo.libraries, supportedLibraries || {});

        let source = '';
        args = args || [];
        const wantsFix = args.find(option => option.includes('-fix'));
        if (wantsFix) {
            args = args.filter(option => !option.includes('-header-filter='));

            source = await fs.readFile(sourcefile, 'utf-8');
        }

        // The tool's own options are only defaults, so they go first: for options like --gcc-toolchain the last one
        // wins, and the compiler's configuration (e.g. a cross clang's own toolchain) and the user's options must
        // override them.
        const compileFlags = this.replacePathsIfNeededForSandbox(
            [
                ...this.tool.options,
                ...splitArguments(compilationInfo.compiler.options),
                ...includeflags,
                ...libOptions,
                ...options.filter(option => option !== sourcefile),
            ],
            dir,
        );

        // TODO: do we want compile_flags.txt rather than prefixing everything with -extra-arg=
        await fs.writeFile(path.join(dir, 'compile_flags.txt'), compileFlags.join('\n'));
        await this.writeDefaultConfig(dir);
        const result = await super.runTool(compilationInfo, sourcefile, args);
        result.sourcechanged = false;

        if (wantsFix) {
            const data = await fs.readFile(sourcefile);
            const newSource = data.toString();
            if (newSource !== source) {
                result.sourcechanged = true;
                result.newsource = newSource;
            }
        }

        return result;
    }

    // From LLVM 22, clang-tidy enables no checks by default and fails when none are given. This file brings back the
    // checks it used to enable: a user's -checks adds to them and a --config replaces them, as it always did. A
    // .clang-tidy that came with the user's files is theirs, and is kept.
    private async writeDefaultConfig(dir: string) {
        try {
            await fs.writeFile(path.join(dir, '.clang-tidy'), "Checks: 'clang-analyzer-*'\n", {flag: 'wx'});
        } catch (e) {
            if ((e as NodeJS.ErrnoException).code !== 'EEXIST') throw e;
        }
    }
}
