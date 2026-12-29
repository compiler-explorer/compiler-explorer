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

import path from 'node:path';

import type {
    CompilationResult,
    ExecutionOptionsWithEnv,
    FiledataPair,
} from '../../types/compilation/compilation.interfaces.js';
import type {BasicExecutionResult, UnprocessedExecResult} from '../../types/execution/execution.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {DiagnosticSeverity, type ResultLine} from '../../types/resultline/resultline.interfaces.js';
import {BaseCompiler} from '../base-compiler.js';
import * as utils from '../utils.js';

// `roc build` exits with this when it built the program but had warnings
const warningsOnlyExitCode = 2;

// e.g. `── ✗ type mismatch ───────── example.roc:5:18`, with `●` in place of `✗` for warnings
const diagnosticHeaderRe = /^── (\S) ([^─]+) ─+ ([^─]+):(\d+):(\d+)$/;

function tagDiagnosticHeader(line: ResultLine): ResultLine {
    const match = utils.filterEscapeSequences(line.text).trimEnd().match(diagnosticHeaderRe);
    if (!match) return line;
    const [, marker, message, file, lineNumber, column] = match;
    return {
        ...line,
        tag: {
            file,
            line: Number.parseInt(lineNumber, 10),
            column: Number.parseInt(column, 10),
            text: message,
            severity: marker === '●' ? DiagnosticSeverity.Warning : DiagnosticSeverity.Error,
        },
    };
}

export class RocCompiler extends BaseCompiler {
    static get key() {
        return 'roc';
    }

    override fixFiltersForCompiler(
        filters: ParseFiltersAndOutputOptions,
        options: string[],
        files: FiledataPair[],
        backendOptions: Record<string, any>,
    ) {
        // `roc build` produces linked binaries rather than textual assembly.
        filters.binary = true;
        super.fixFiltersForCompiler(filters, options, files, backendOptions);
    }

    override optionsForFilter(filters: ParseFiltersAndOutputOptions, outputFilename: string): string[] {
        filters.binary = true;
        return ['build', '--no-cache', `--output=${this.filename(outputFilename)}`];
    }

    override filterUserOptions(userOptions: string[]): string[] {
        return userOptions.filter(option => option !== '--watch' && !option.startsWith('--output='));
    }

    override getSharedLibraryPathsAsArguments(): string[] {
        return [];
    }

    override processExecutionResult(input: UnprocessedExecResult, inputFilename?: string): BasicExecutionResult {
        const result = super.processExecutionResult(input, inputFilename);
        return {
            ...result,
            stdout: result.stdout.map(tagDiagnosticHeader),
            stderr: result.stderr.map(tagDiagnosticHeader),
        };
    }

    override async runCompiler(
        compiler: string,
        options: string[],
        inputFilename: string,
        execOptions: ExecutionOptionsWithEnv,
        filters?: ParseFiltersAndOutputOptions,
    ): Promise<CompilationResult> {
        if (!execOptions) {
            execOptions = this.getDefaultExecOptions();
        }
        const dir = path.dirname(inputFilename);
        // Roc creates temporary build directories under $XDG_CACHE_HOME/roc/tmp (falling back to $HOME/.cache)
        // and aborts with NoHomeDirectory if neither points to a writable directory.
        execOptions = {
            ...execOptions,
            env: {
                ...execOptions.env,
                HOME: dir,
            },
        };
        const result = await super.runCompiler(compiler, options, inputFilename, execOptions, filters);
        return result.code === warningsOnlyExitCode ? {...result, code: 0} : result;
    }
}
