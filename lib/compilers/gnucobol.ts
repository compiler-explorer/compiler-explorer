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

import fs from 'node:fs/promises';
import path from 'node:path';

import type {CompilationResult, ExecutionOptionsWithEnv} from '../../types/compilation/compilation.interfaces.js';
import {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {SelectedLibraryVersion} from '../../types/libraries/libraries.interfaces.js';
import {unwrap} from '../assert.js';
import {BaseCompiler} from '../base-compiler.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {GnuCobolParser} from './argument-parsers.js';

export class GnuCobolCompiler extends BaseCompiler {
    private readonly configDir: string;
    private readonly copyDir: string;
    private readonly includeDir: string;
    private readonly libDir: string;

    constructor(compilerInfo: PreliminaryCompilerInfo & {disabledFilters?: string[]}, env: CompilationEnvironment) {
        super(compilerInfo, env);
        const root = path.resolve(path.join(path.dirname(this.compiler.exe), '..'));
        this.includeDir = path.join(root, 'include');
        this.libDir = path.join(root, 'lib');
        this.configDir = path.join(root, 'share/gnucobol/config');
        this.copyDir = path.join(root, 'share/gnucobol/copy');
    }

    static get key() {
        return 'gnucobol';
    }

    override optionsForFilter(filters: ParseFiltersAndOutputOptions, outputFilename: string) {
        let options = ['-o', this.filename(outputFilename), '-I', this.includeDir, '-L', this.libDir, '-A', '-g'];
        if (this.compiler.intelAsm && filters.intel && !filters.binary && !filters.binaryObject) {
            options = options.concat(this.compiler.intelAsm.split(' '));
        }
        if (!filters.binary && !filters.binaryObject) options = options.concat('-S');
        else if (filters.binaryObject) options = options.concat('-c');
        else options = options.concat('-x');
        return options;
    }

    override getCompilerResultLanguageId(filters?: ParseFiltersAndOutputOptions): string | undefined {
        return 'asm';
    }

    // cobc emits `X` as an entry wrapper and `X_` with the program body. The CFG view preselects
    // the first function, so list the program bodies first.
    override postCompilationPreCacheHook(result: CompilationResult): CompilationResult {
        if (!result.cfg) return result;
        const cfg = result.cfg;
        const isProgramBody = (name: string) => name.endsWith('_:') && `${name.slice(0, -2)}:` in cfg;
        const names = Object.keys(cfg);
        const ordered = [...names.filter(isProgramBody), ...names.filter(name => !isProgramBody(name))];
        result.cfg = Object.fromEntries(ordered.map(name => [name, cfg[name]]));
        return result;
    }

    // cobc deletes the C it compiles, and keeping it (--save-temps) would name it after the source, which the asm
    // parser then takes for the user's source. So cobc writes it again, apart, with the same options (-C for -S), and
    // a fixed date so the same source hands on the same text. It includes two headers of its own, beside it.
    protected override async getHandoffOutputs(
        result: CompilationResult,
        outputFilename: string,
        filters: ParseFiltersAndOutputOptions,
    ) {
        const outputs = await super.getHandoffOutputs(result, outputFilename, filters);
        if ('error' in outputs) return outputs;
        const dirPath = path.join(path.dirname(outputFilename), 'handoff');
        try {
            await fs.mkdir(dirPath, {recursive: true});
        } catch {
            return {error: `a file named ${path.basename(dirPath)} is in the way of cobc's C`};
        }
        const main = path.join(dirPath, `${path.parse(this.compileFilename).name}.c`);
        const output = this.filename(outputFilename);
        const options = unwrap(result.compilationOptions).map(option =>
            option === '-S' ? '-C' : option === output ? this.filename(main) : option,
        );
        const execOptions = this.getDefaultExecOptions();
        execOptions.customCwd = path.dirname(outputFilename);
        execOptions.env.SOURCE_DATE_EPOCH = '0';
        execOptions.env.TZ = 'UTC';
        const written = await this.exec(this.compiler.exe, options, execOptions);
        if (written.code !== 0) return {error: "cobc couldn't write its C"};
        return {main, headers: [`${main}.h`, `${main}.l.h`], extraUnits: []};
    }

    override getDefaultExecOptions(): ExecutionOptionsWithEnv {
        const result = super.getDefaultExecOptions();
        result.env.COB_CONFIG_DIR = this.configDir;
        result.env.COB_COPY_DIR = this.copyDir;
        return result;
    }

    override async objdump(
        outputFilename: string,
        result: any,
        maxSize: number,
        intelAsm: boolean,
        demangle: boolean,
        staticReloc: boolean,
        dynamicReloc: boolean,
        filters: ParseFiltersAndOutputOptions,
    ) {
        const objdumpResult = await super.objdump(
            outputFilename,
            result,
            maxSize,
            intelAsm,
            demangle,
            staticReloc,
            dynamicReloc,
            filters,
        );

        objdumpResult.languageId = 'asm';
        return objdumpResult;
    }

    override getOutputFilename(dirPath: string, outputFilebase: string, key?: any): string {
        let filename;
        if (key?.backendOptions?.customOutputFilename) {
            filename = key.backendOptions.customOutputFilename;
        } else if (key.filters.binary) {
            // note: interesting fact about gnucobol, if you name the outputfile output.s it will always output assembly
            filename = outputFilebase;
        } else if (key.filters.binaryObject) {
            filename = `${outputFilebase}.o`;
        } else {
            filename = `${outputFilebase}.s`;
        }

        if (dirPath) {
            return path.join(dirPath, filename);
        }
        return filename;
    }

    override getExecutableFilename(dirPath: string, outputFilebase: string) {
        return path.join(dirPath, outputFilebase);
    }

    override getSharedLibraryPathsAsArguments(libraries: SelectedLibraryVersion[], libDownloadPath?: string) {
        return [];
    }

    override getSharedLibraryLinks(libraries: SelectedLibraryVersion[]): string[] {
        return [];
    }

    protected override getArgumentParserClass() {
        return GnuCobolParser;
    }
}
