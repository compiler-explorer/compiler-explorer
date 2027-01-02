// Copyright (c) 2022, Compiler Explorer Authors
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

import type {ParsedAsmResult} from '../../types/asmresult/asmresult.interfaces.js';
import {
    CompilationResult,
    CompilerBackendOptions,
    ExecutionOptionsWithEnv,
} from '../../types/compilation/compilation.interfaces.js';
import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import type {ResultLine} from '../../types/resultline/resultline.interfaces.js';
import {unwrap} from '../assert.js';
import {BaseCompiler} from '../base-compiler.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {BaseParser} from './argument-parsers.js';

// Options for the `carbon` driver itself, which go ahead of the subcommand. With these, `COLORTERM` and
// `--terminal-background`, the output panes show the colours and line drawing that Carbon's diagnostics are designed to
// have in a terminal. By default the driver only uses colour on a terminal, and only draws with Unicode in a UTF-8
// locale. The design, including the palette, is described in
// https://github.com/carbon-language/carbon-lang/blob/trunk/toolchain/docs/diagnostics_rendering.md
const carbonDiagnosticOptions = ['--color=always', '--terminal-unicode=always'];

export class CarbonCompiler extends BaseCompiler {
    static get key() {
        return 'carbon';
    }

    constructor(compilerInfo: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(compilerInfo, env);
        this.compiler.supportsDarkBackgroundColours = true;
    }

    override getDefaultExecOptions(): ExecutionOptionsWithEnv {
        const execOptions = super.getDefaultExecOptions();
        // Carbon has its own 24-bit palette, which it uses in a terminal that supports it. The output panes do, but the
        // driver only learns that from the environment: `--color` just says whether to use colour. Otherwise it can
        // fall back to the 16 named ANSI colours, which have fewer shades to tell the parts of a diagnostic apart.
        execOptions.env.COLORTERM = 'truecolor';
        return execOptions;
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
    ): string[] {
        return options.concat(
            userOptions,
            [this.filename(inputFilename)],
            // We don't support libraries in Carbon, so drop all the `-L` args
        );
    }

    override optionsForFilter(filters: ParseFiltersAndOutputOptions, outputFilename: string): string[] {
        const args = [`--output=${outputFilename}`];
        if (!filters.binary && !filters.binaryObject) args.push('--asm-output');
        return args;
    }

    private getOutputPathFileFromOptions(options: string[]): string {
        // `--output=<filename>` was added in optionsForFilter().
        const outputArg = unwrap(options.filter(opt => opt.startsWith('--output='))[0]);
        const outputFile = outputArg.split('=', 2)[1];
        return outputFile;
    }

    override optionsForBackend(backendOptions: CompilerBackendOptions, outputFilename: string): string[] {
        // Carbon's palette has a set of colours for each background, chosen to contrast with it while keeping errors,
        // warnings and notes equally prominent. Few terminals tell the driver which background they have, and it then
        // assumes a dark one. Here the viewer's theme decides.
        const background = backendOptions.darkBackgroundColours ? 'dark' : 'light';
        return [...super.optionsForBackend(backendOptions, outputFilename), `--terminal-background=${background}`];
    }

    private removeOptionFromOptions(options: string[], prefix: string): [string, string[]] {
        const findArg = opt => opt.startsWith(prefix);
        const foundOpt = unwrap(options.filter(findArg)[0]);
        const otherOptions = options.filter(opt => !findArg(opt));
        return [foundOpt, otherOptions];
    }

    async moveFileToTemp(sourceFilePath: string): Promise<string> {
        const tempFilePath = sourceFilePath + '.tmp';
        await fs.rename(sourceFilePath, tempFilePath);
        return tempFilePath;
    }

    override async runCompiler(
        compiler: string,
        options: string[],
        inputFilename: string,
        execOptions: ExecutionOptionsWithEnv,
        filters?: ParseFiltersAndOutputOptions,
    ): Promise<CompilationResult> {
        // `options` are all fed into the compile step except for two that go ahead of the subcommand:
        // `--prebuilt-runtimes` when linking, and `--terminal-background` for both steps.
        const [runtimesOpt, nonRuntimesOptions] = this.removeOptionFromOptions(options, '--prebuilt-runtimes=');
        const [backgroundOpt, otherOptions] = this.removeOptionFromOptions(
            nonRuntimesOptions,
            '--terminal-background=',
        );
        const driverOptions = [...carbonDiagnosticOptions, backgroundOpt];
        const compileOptions = [...driverOptions, 'compile', ...otherOptions];
        const result = await super.runCompiler(compiler, compileOptions, inputFilename, execOptions, filters);
        if (result.code !== 0) {
            return result;
        }

        // The output of runCompiler is either an asm file or object file. It is an object file if
        // we want to produce a binary, in which case we link it into a binary, overwriting the output
        // path of the compile step.
        if (filters?.binary) {
            const compileOutputFilePath = this.getOutputPathFileFromOptions(options);
            const objectFilePath = await this.moveFileToTemp(compileOutputFilePath);
            const linkOptions = [
                runtimesOpt,
                ...driverOptions,
                'link',
                `--output=${compileOutputFilePath}`,
                objectFilePath,
            ];
            const linkResult = await this.exec(this.compiler.exe, linkOptions, execOptions);
            return {...result, ...this.transformToCompilationResult(linkResult, inputFilename)};
        }

        return result;
    }
}

export class CarbonExplorerCompiler extends BaseCompiler {
    static get key() {
        return 'carbon-explorer';
    }

    constructor(compilerInfo: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(compilerInfo, env);
        this.compiler.demangler = '';
        this.demanglerClass = null;
    }

    override optionsForFilter(filters: ParseFiltersAndOutputOptions, outputFilename: string): string[] {
        return ['--color', `--trace_file=${outputFilename}`];
    }

    override async processAsm(
        result,
        filters: ParseFiltersAndOutputOptions,
        options: string[],
    ): Promise<ParsedAsmResult> {
        // Really should write a custom parser, but for now just don't filter anything.
        return await super.processAsm(
            result,
            {
                labels: false,
                binary: false,
                commentOnly: false,
                demangle: false,
                optOutput: false,
                directives: false,
                dontMaskFilenames: false,
                execute: false,
                intel: false,
                libraryCode: false,
                trim: false,
                debugCalls: false,
            },
            options,
        );
    }

    lastLine(lines?: ResultLine[]): string {
        if (!lines || lines.length === 0) return '';
        return lines[lines.length - 1].text;
    }

    override postCompilationPreCacheHook(result: CompilationResult): CompilationResult {
        if (result.code === 0) {
            // Hook to parse out the "result: 123" line at the end of the interpreted execution run.
            const re = /^result: (\d+)$/;
            const match = re.exec(this.lastLine(result.asm as ResultLine[]));
            const code = match ? Number.parseInt(match[1], 10) : -1;
            result.execResult = {
                stdout: result.stdout,
                stderr: [],
                code: code,
                didExecute: true,
                timedOut: false,
                buildResult: {
                    code: 0,
                    timedOut: false,
                    stdout: [],
                    stderr: [],
                    downloads: [],
                    executableFilename: '',
                    compilationOptions: [],
                },
            };
            result.stdout = [];
            result.languageId = 'no-highlight';
        }
        return result;
    }

    override getArgumentParserClass() {
        // TODO: may need a custom one, based on/borrowing from ClangParser
        return BaseParser;
    }
}
