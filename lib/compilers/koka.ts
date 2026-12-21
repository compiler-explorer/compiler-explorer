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
import path from 'node:path';

import type {CompilationResult, ExecutionOptionsWithEnv} from '../../types/compilation/compilation.interfaces.js';
import type {BasicExecutionResult, UnprocessedExecResult} from '../../types/execution/execution.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {BaseCompiler} from '../base-compiler.js';

export class KokaCompiler extends BaseCompiler {
    static get key() {
        return 'koka';
    }

    override getDefaultExecOptions(): ExecutionOptionsWithEnv {
        // Koka looks into a node_modules directory where it runs, and fails with "invalid argument" on Compiler
        // Explorer's own. Compilations run in their temporary directory anyway; this moves the version and help
        // probes, which would otherwise run in Compiler Explorer's directory, into one too.
        return {...super.getDefaultExecOptions(), createAndUseTempDir: true};
    }

    override optionsForFilter(filters: ParseFiltersAndOutputOptions, outputFilename: string): string[] {
        // Koka writes its generated C, the C compiler's output and its build cache into these directories, so keep
        // them all inside the compilation's own temporary directory.
        const dirPath = path.dirname(outputFilename);
        // -v0 drops the list of every standard library module Koka loads, but keeps errors and warnings.
        const options = ['-v0', '--builddir=' + dirPath, '--outputdir=' + dirPath];

        if (filters.binary) {
            options.push('-o', outputFilename);
        } else {
            // In library mode Koka compiles the module to an object file without linking it into a program, so no
            // main function is needed. -save-temps=obj keeps the C compiler's assembly next to that object file.
            // The debug line info points into the generated example.c, which the asm parser would take for lines of
            // the Koka source, so -g0 drops it.
            options.push('--library', '--ccopts=-save-temps=obj', '--ccopts=-g0');
        }
        return options;
    }

    override getOutputFilename(dirPath: string): string {
        // Koka names its output after the module, which is the input file's name.
        return path.join(dirPath, `${path.parse(this.compileFilename).name}.s`);
    }

    // Koka writes a C file and a header for each module, the standard library's included, into the output directory.
    // The user's module's C goes with its own header; the other modules' C as units compiled and linked with it, and
    // their headers unseen beside it.
    protected override async getHandoffOutputs(
        result: CompilationResult,
        outputFilename: string,
        filters: ParseFiltersAndOutputOptions,
    ) {
        const outputs = await super.getHandoffOutputs(result, outputFilename, filters);
        if ('error' in outputs) return outputs;
        const dirPath = path.dirname(outputFilename);
        const module = path.parse(this.compileFilename).name;
        const mainName = `${module}.c`;
        const ownHeader = `${module}.h`;
        const others = (await fs.readdir(dirPath)).sort().filter(file => file !== mainName && file !== ownHeader);
        const inDir = (file: string) => path.join(dirPath, file);
        return {
            main: inDir(mainName),
            headers: [inDir(ownHeader)],
            extraUnits: others.filter(file => file.endsWith('.c')).map(inDir),
            support: others.filter(file => file.endsWith('.h')).map(inDir),
        };
    }

    override getExecutableFilename(dirPath: string, outputFilebase: string) {
        return path.join(dirPath, outputFilebase);
    }

    override getSharedLibraryPathsAsArguments(): string[] {
        return [];
    }

    override processExecutionResult(input: UnprocessedExecResult, inputFilename?: string): BasicExecutionResult {
        // Koka reports positions as `file(line, col)`, and the shared output parser only finds the column without
        // the space after the comma.
        const fixPositions = (text: string) => text.replaceAll(/^(\S*\.kk)\((\d+), (\d+)\)/gm, '$1($2:$3)');
        return super.processExecutionResult(
            {...input, stdout: fixPositions(input.stdout), stderr: fixPositions(input.stderr)},
            inputFilename,
        );
    }
}
