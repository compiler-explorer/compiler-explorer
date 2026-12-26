// Copyright (c) 2017, Jared Wyles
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

import * as Sentry from '@sentry/node';
import _ from 'underscore';

import {splitArguments} from '../../shared/common-utils.js';
import {CompilerOverrideOptions} from '../../types/compilation/compiler-overrides.interfaces.js';
import type {Argument, PossibleArguments} from '../../types/compiler-arguments.interfaces.js';
import type {UnprocessedExecResult} from '../../types/execution/execution.interfaces.js';
import {BaseCompiler} from '../base-compiler.js';
import {logger} from '../logger.js';
import {getExamplesRoot} from '../sources/builtin.js';
import * as utils from '../utils.js';
import {JuliaCompiler} from './julia.js';
import type {MachCompiler} from './mach.js';

type OptionRegexes = [withDescription: RegExp, withoutDescription?: RegExp];

export class BaseParser {
    protected readonly compiler: BaseCompiler;

    /** The command lines that make the compiler print help listing its options. Each is a separate run. */
    readonly helpArgs: string[] = [];
    readonly optionRegexes: OptionRegexes = [
        /^ *(--?[\d#+,<=>[\]a-z|-]* ?[\d+,<=>[\]a-z|-]*) {2,}(.*)/i,
        /^ *(--?[\d#+,<=>[\]a-z|-]* ?[\d+,<=>[\]a-z|-]*)/i,
    ];
    /** Set for a compiler that exits with an error even though it printed its help. */
    readonly helpExitsWithError: boolean = false;
    /** Set for a compiler whose stderr must not be searched for options. */
    readonly helpOnStdoutOnly: boolean = false;

    constructor(compiler: BaseCompiler) {
        this.compiler = compiler;
    }
    async setCompilerSettingsFromOptions(options: Record<string, Argument>) {}

    hasSupport(options: Record<string, Argument>, forOption: string) {
        return _.keys(options).find(option => option.includes(forOption));
    }

    hasSupportStartsWith(options: Record<string, Argument>, forOption: string) {
        return _.keys(options).find(option => option.startsWith(forOption));
    }

    parseLines(stdout: string, optionWithDescRegex: RegExp, optionWithoutDescRegex?: RegExp) {
        let previousOption: false | string = false;
        const options: Record<string, Argument> = {};

        utils.eachLine(stdout, line => {
            const match1 = line.match(optionWithDescRegex);
            if (match1?.[1] && match1[2]) {
                previousOption = match1[1].trim();
                if (previousOption) {
                    options[previousOption] = {
                        description: this.spaceCompress(match1[2].trim()),
                        timesused: 0,
                    };
                }
                return;
            }
            if (optionWithoutDescRegex) {
                const match2 = line.match(optionWithoutDescRegex);
                if (match2?.[1]) {
                    previousOption = match2[1].trim();

                    if (previousOption) {
                        options[previousOption] = {
                            description: '',
                            timesused: 0,
                        };
                    }
                    return;
                }
            }

            if (previousOption && line.trim().length > 0) {
                if (options[previousOption].description.endsWith('-'))
                    options[previousOption].description += line.trim();
                else {
                    if (options[previousOption].description.length > 0) {
                        const combined = options[previousOption].description + ' ' + line.trim();
                        options[previousOption].description = combined;
                    } else {
                        options[previousOption].description = line.trim();
                    }
                }

                options[previousOption].description = this.spaceCompress(options[previousOption].description);
            } else {
                previousOption = false;
            }
        });

        return options;
    }

    spaceCompress(text: string): string {
        return text.replaceAll('  ', ' ');
    }

    async getPossibleTargets(): Promise<string[]> {
        return [];
    }

    async getPossibleStdvers(): Promise<CompilerOverrideOptions> {
        return [];
    }

    // Currently used only for Rust
    async getPossibleEditions(): Promise<string[]> {
        return [];
    }

    // Currently used only for TableGen
    async getPossibleActions(): Promise<CompilerOverrideOptions> {
        return [];
    }

    runHelp(helpArg: string): Promise<UnprocessedExecResult> {
        return this.compiler.execCompilerCached(this.compiler.compiler.exe, splitArguments(helpArg));
    }

    parseHelp(help: string, helpArg: string): Record<string, Argument> {
        return this.parseLines(help, ...this.optionRegexes);
    }

    readOptions(result: UnprocessedExecResult, helpArg: string): Record<string, Argument> {
        if (result.code !== 0 && !this.helpExitsWithError) return {};
        return this.parseHelp(this.helpOnStdoutOnly ? result.stdout : result.stdout + result.stderr, helpArg);
    }

    async getOptions(helpArg: string) {
        const options = this.readOptions(await this.runHelp(helpArg), helpArg);
        this.compiler.possibleArguments.populateOptions(options);
        return options;
    }

    async parse() {
        const results = await Promise.all(this.helpArgs.map(helpArg => this.getOptions(helpArg)));
        await this.setCompilerSettingsFromOptions(Object.assign({}, ...results));
        return this.compiler;
    }
}

export class GCCParser extends BaseParser {
    override readonly helpArgs = [
        '-fsyntax-only --target-help',
        '-fsyntax-only --help=common',
        '-fsyntax-only --help=warnings',
        '-fsyntax-only --help=optimizers',
        '-fsyntax-only --help=target',
        '-fsyntax-only --help',
    ];

    override async parse() {
        const results = await Promise.all(
            this.helpArgs.map(async helpArg => this.readOptions(await this.runHelp(helpArg), helpArg)),
        );
        const options = Object.assign({}, ...results);
        this.compiler.possibleArguments.populateOptions(options);
        await this.setCompilerSettingsFromOptions(options);
        return this.compiler;
    }

    async checkAndSetMasmIntelIfSupported() {
        // -masm= may be available but unsupported by the compiler.
        const res = await this.compiler.execCompilerCached(this.compiler.compiler.exe, [
            '-fsyntax-only',
            '--target-help',
            '-masm=intel',
        ]);
        if (res.code === 0) {
            this.compiler.compiler.intelAsm = '-masm=intel';
            this.compiler.compiler.supportsIntel = true;
        }
    }

    override async setCompilerSettingsFromOptions(options: Record<string, Argument>) {
        const keys = _.keys(options);
        logger.debug(`gcc-like compiler options: ${keys.join(' ')}`);
        if (this.hasSupport(options, '-masm=')) {
            await this.checkAndSetMasmIntelIfSupported();
        }
        if (this.hasSupport(options, '-fstack-usage')) {
            this.compiler.compiler.stackUsageArg = '-fstack-usage';
            this.compiler.compiler.supportsStackUsageOutput = true;
        }
        if (this.hasSupport(options, '-fdiagnostics-color')) {
            if (this.compiler.compiler.options) this.compiler.compiler.options += ' ';
            this.compiler.compiler.options += '-fdiagnostics-color=always';
        }
        if (this.hasSupport(options, '-fverbose-asm')) {
            this.compiler.compiler.supportsVerboseAsm = true;
        }
        if (this.hasSupport(options, '-fopt-info')) {
            this.compiler.compiler.optArg = '-fopt-info-all=all.opt';
            this.compiler.compiler.supportsOptOutput = true;
        }
        // This check is not infallible, but takes care of Rust and Swift being picked up :)
        if (_.find(keys, key => key.startsWith('-fdump-'))) {
            this.compiler.compiler.supportsGccDump = true;

            // By default, consider the compiler to be a regular GCC (eg. gcc,
            // g++) and do the extra work of filtering out enabled pass that did
            // not produce anything.
            this.compiler.compiler.removeEmptyGccDump = true;
        }
        if (this.hasSupportStartsWith(options, '-march=')) this.compiler.compiler.supportsMarch = true;
        if (this.hasSupportStartsWith(options, '--target=')) this.compiler.compiler.supportsTargetIs = true;
        if (this.hasSupportStartsWith(options, '--target ')) this.compiler.compiler.supportsTarget = true;
    }

    override async getPossibleTargets(): Promise<string[]> {
        const re = /Known valid arguments for -march= option:\s+(.*)/;
        const result = await this.compiler.execCompilerCached(this.compiler.compiler.exe, [
            '-fsyntax-only',
            '--target-help',
        ]);
        const match = result.stdout.match(re);
        if (match) {
            return match[1].split(' ');
        }
        return [];
    }

    getLanguageSpecificHelpFlags(): string[] {
        return ['-fsyntax-only', '--help=c++'];
    }

    override async getPossibleStdvers(): Promise<CompilerOverrideOptions> {
        const possible: CompilerOverrideOptions = [];
        const options = await this.getOptionsStrict(this.getLanguageSpecificHelpFlags());
        for (const opt in options) {
            if (opt.startsWith('-std=') && !options[opt].description?.startsWith('Deprecated')) {
                const stdver = opt.substring(5);
                possible.push({
                    name: stdver + ': ' + options[opt].description,
                    value: stdver,
                });
            }
        }
        return possible;
    }

    async getOptionsStrict(helpArgs: string[]) {
        const optionFinder = /^ {2}(--?[\d+,<=>[\]a-z|-]*) *(.*)/i;
        const result = await this.compiler.execCompilerCached(this.compiler.compiler.exe, helpArgs);
        return result.code === 0 ? this.parseLines(result.stdout + result.stderr, optionFinder) : {};
    }
}

export class ClangParser extends BaseParser {
    override readonly helpArgs = ['--help'];
    override readonly optionRegexes: OptionRegexes = [
        /^ {2}?(--?[\d#+,<=>A-Z[\]a-z|-]*\s?[\d+,<=>A-Z[\]a-z|-]*)\s+([A-Z].*)/,
        /^ {2}?(--?[\d#+,<=>[\]a-z|-]*\s?[\d+,<=>[\]a-z|-]*)/i,
    ];
    mllvmOptions = new Set<string>();

    override async setCompilerSettingsFromOptions(options: Record<string, Argument>) {
        const keys = _.keys(options);
        logger.debug(`clang-like compiler options: ${keys.join(' ')}`);

        if (keys.length === 0) {
            logger.error(`compiler options appear empty for ${this.compiler.compiler.id}`);
        }

        if (this.hasSupport(options, '-fsave-optimization-record')) {
            this.compiler.compiler.optArg = '-fsave-optimization-record';
            this.compiler.compiler.supportsOptOutput = true;
        }
        if (this.hasSupport(options, '-fstack-usage')) {
            this.compiler.compiler.stackUsageArg = '-fstack-usage';
            this.compiler.compiler.supportsStackUsageOutput = true;
        }
        if (this.hasSupport(options, '-fverbose-asm')) {
            this.compiler.compiler.supportsVerboseAsm = true;
        }

        if (this.hasSupport(options, '-emit-llvm')) {
            this.compiler.compiler.supportsIrView = true;
            this.compiler.compiler.irArg = ['-Xclang', '-emit-llvm', '-fsyntax-only'];
            this.compiler.compiler.minIrArgs = ['-emit-llvm'];
        }

        // -emit-cir is a cc1 option, so it never shows up in --help, and only recent trunk builds have ClangIR.
        // Compilers opt in with the supportsClangirView property; compilers named "clangir" still get it for free.
        if (this.compiler.compiler.name?.includes('clangir')) {
            this.compiler.compiler.supportsClangirView = true;
        }

        if (
            this.hasSupport(options, '-mllvm') &&
            this.mllvmOptions.has('--print-before-all') &&
            this.mllvmOptions.has('--print-after-all')
        ) {
            this.compiler.compiler.optPipeline = {
                arg: ['-mllvm', '--print-before-all', '-mllvm', '--print-after-all'],
                moduleScopeArg: [],
                noDiscardValueNamesArg: [],
            };
            if (this.mllvmOptions.has('--print-module-scope')) {
                this.compiler.compiler.optPipeline.moduleScopeArg = ['-mllvm', '-print-module-scope'];
            }
            if (this.hasSupport(options, '-fno-discard-value-names')) {
                this.compiler.compiler.optPipeline.noDiscardValueNamesArg = ['-fno-discard-value-names'];
            }
        }

        if (this.hasSupport(options, '-fcolor-diagnostics')) this.compiler.compiler.options += ' -fcolor-diagnostics';
        if (this.hasSupport(options, '-fno-crash-diagnostics'))
            this.compiler.compiler.options += ' -fno-crash-diagnostics';

        if (this.hasSupportStartsWith(options, '--target=')) this.compiler.compiler.supportsTargetIs = true;
        if (this.hasSupportStartsWith(options, '--target ')) this.compiler.compiler.supportsTarget = true;
    }

    getHiddenHelpOptions(): string[] {
        return ['-mllvm', '--help-list-hidden', '-x', 'c++', '/dev/null', '-c'];
    }

    getStdVersHelpOptions(): string[] {
        return ['-std=c++9999999', '-x', 'c++', '/dev/null', '-c'];
    }

    getTargetsHelpOptions(): string[] {
        return ['--print-targets'];
    }

    override async parse() {
        try {
            const options = await this.getOptions(this.helpArgs[0]);

            this.mllvmOptions = new Set(
                _.keys(await this.getOptions(this.getHiddenHelpOptions().join(' '), false, true)),
            );
            await this.setCompilerSettingsFromOptions(options);
        } catch (error) {
            const err = `Error while trying to generate llvm backend arguments for ${this.compiler.compiler.id}: ${error}`;
            logger.error(err);
            Sentry.captureMessage(err);
        }
        return this.compiler;
    }

    getRegexMatchesAsStdver(match: RegExpMatchArray | null, maxToMatch: number): CompilerOverrideOptions {
        if (!match) return [];
        if (!match[maxToMatch]) return [];

        const arr: CompilerOverrideOptions = [];

        for (let i = 1; i < maxToMatch; i++) {
            if (!match[i]) return [];

            arr.push({
                name: match[i] + ': ' + match[maxToMatch],
                value: match[i],
            });
        }

        return arr;
    }

    extractPossibleStdvers(lines: string[]): CompilerOverrideOptions {
        const possible: CompilerOverrideOptions = [];
        const re1 = /note: use '([\w+:]*)' for '(.*)' standard/;
        const re2 = /note: use '([\w+:]*)' or '([\w+:]*)' for '(.*)' standard/;
        const re3 = /note: use '([\w+:]*)', '([\w+:]*)', or '([\w+:]*)' for '(.*)' standard/;
        const re4 = /note: use '([\w+:]*)', '([\w+:]*)', '([\w+:]*)', or '([\w+:]*)' for '(.*)' standard/;
        for (const line of lines) {
            let match = line.match(re1);
            let stdvers = this.getRegexMatchesAsStdver(match, 2);
            possible.push(...stdvers);
            if (stdvers.length > 0) continue;

            match = line.match(re2);
            stdvers = this.getRegexMatchesAsStdver(match, 3);
            possible.push(...stdvers);
            if (stdvers.length > 0) continue;

            match = line.match(re3);
            stdvers = this.getRegexMatchesAsStdver(match, 4);
            possible.push(...stdvers);
            if (stdvers.length > 0) continue;

            match = line.match(re4);
            stdvers = this.getRegexMatchesAsStdver(match, 5);
            possible.push(...stdvers);
        }
        return possible;
    }

    override async getPossibleStdvers(): Promise<CompilerOverrideOptions> {
        let possible: CompilerOverrideOptions = [];

        const result = await this.compiler.execCompilerCached(
            this.compiler.compiler.exe,
            this.getStdVersHelpOptions(),
            {
                ...this.compiler.getDefaultExecOptions(),
                createAndUseTempDir: true,
            },
        );
        if (result.stderr) {
            const lines = utils.splitLines(result.stderr);

            possible = this.extractPossibleStdvers(lines);
            possible.sort((a, b) => {
                return a.value === b.value ? 0 : a.value > b.value ? 1 : -1;
            });
        }

        return possible;
    }

    extractPossibleTargets(lines: string[]): string[] {
        const re = /\s+([\w-]*)\s*-\s.*/;
        return lines
            .map(line => {
                const match = line.match(re);
                if (match) {
                    return match[1];
                }
                return false;
            })
            .filter(Boolean) as string[];
    }

    override async getPossibleTargets(): Promise<string[]> {
        const result = await this.compiler.execCompilerCached(this.compiler.compiler.exe, this.getTargetsHelpOptions());
        return this.extractPossibleTargets(utils.splitLines(result.stdout));
    }

    override async getOptions(helpArg: string, populate = true, isolate = false) {
        const execOptions = {...this.compiler.getDefaultExecOptions()};
        if (isolate) execOptions.createAndUseTempDir = true;
        const result = await this.compiler.execCompilerCached(
            this.compiler.compiler.exe,
            splitArguments(helpArg),
            execOptions,
        );
        const options = this.readOptions(result, helpArg);
        if (populate) this.compiler.possibleArguments.populateOptions(options);
        return options;
    }
}

export class ClangirParser extends ClangParser {
    override async setCompilerSettingsFromOptions(options: Record<string, Argument>) {
        await super.setCompilerSettingsFromOptions(options);

        this.compiler.compiler.optPipeline = {
            arg: [],
            moduleScopeArg: ['-mmlir', '--mlir-print-ir-before-all', '-mmlir', '--mlir-print-ir-after-all'],
            noDiscardValueNamesArg: [],
            supportedOptions: ['demangle-symbols'],
            supportedFilters: [],
            initialOptionsState: {
                'dump-full-module': true,
                'demangle-symbols': true,
                '-fno-discard-value-names': false,
            },
            initialFiltersState: {'filter-debug-info': false, 'filter-instruction-metadata': false},
        };
    }
}

export class GCCCParser extends GCCParser {
    override getLanguageSpecificHelpFlags(): string[] {
        return ['-fsyntax-only', '--help=c'];
    }
}

export class ClangCParser extends ClangParser {
    override getStdVersHelpOptions(): string[] {
        return ['-std=c9999999', '-x', 'c', '/dev/null', '-c'];
    }
}

export class ClangCLParser extends ClangCParser {
    // clang-cl ignores --help with a warning, then fails for lack of input files
    override readonly helpArgs = ['-help'];
}

export class CircleParser extends ClangParser {
    override readonly helpOnStdoutOnly = true;
    override readonly optionRegexes: OptionRegexes = [
        /^ +(--?[\w#,.<=>[\]|-]*) {2,}- (.*)/i,
        /^ +(--?[\w#,.<=>[\]|-]*)/i,
    ];

    override async getOptions(helpArg: string) {
        const options = this.readOptions(await this.runHelp(helpArg), helpArg);
        this.compiler.possibleArguments.populateOptions(options);
        return options;
    }

    override async getPossibleStdvers(): Promise<CompilerOverrideOptions> {
        const possible: CompilerOverrideOptions = [];
        const optionFinder = /^ {4}=([\w+]*) +- +(.*)/i;
        const result = await this.compiler.execCompilerCached(this.compiler.compiler.exe, ['--help']);
        let isInStdVerSection = false;
        for (const line of utils.splitLines(result.stdout)) {
            if (!isInStdVerSection && line.startsWith('  --std=')) {
                isInStdVerSection = true;
                continue;
            }
            if (isInStdVerSection && line.startsWith('  --')) {
                break;
            }

            if (!isInStdVerSection) continue;

            const match = line.match(optionFinder);
            if (match) {
                const stdver = match[1];
                const desc = match[2];
                possible.push({
                    name: stdver + ': ' + desc,
                    value: stdver,
                });
            }
        }
        return possible;
    }
}

export class LDCParser extends BaseParser {
    override readonly helpArgs = ['--help-hidden'];
    override readonly optionRegexes: OptionRegexes = [/^\s*(--?[\d+,<=>[\]a-z|-]*)\s*(.*)/i];

    override async setCompilerSettingsFromOptions(options: Record<string, Argument>) {
        if (this.hasSupport(options, '--fsave-optimization-record')) {
            this.compiler.compiler.optArg = '--fsave-optimization-record';
            this.compiler.compiler.supportsOptOutput = true;
        }

        if (this.hasSupport(options, '-fverbose-asm')) {
            this.compiler.compiler.supportsVerboseAsm = true;
        }

        if (this.hasSupport(options, '--print-before-all') && this.hasSupport(options, '--print-after-all')) {
            this.compiler.compiler.optPipeline = {
                arg: ['--print-before-all', '--print-after-all'],
                moduleScopeArg: [],
                noDiscardValueNamesArg: [],
            };
            if (this.hasSupport(options, '--print-module-scope')) {
                this.compiler.compiler.optPipeline.moduleScopeArg = ['--print-module-scope'];
            }
            if (this.hasSupport(options, '--fno-discard-value-names')) {
                this.compiler.compiler.optPipeline.noDiscardValueNamesArg = ['--fno-discard-value-names'];
            }
        }

        if (this.hasSupport(options, '--enable-color')) {
            this.compiler.compiler.options += ' --enable-color';
        }
    }
}

export class ElixirParser extends BaseParser {
    override readonly helpArgs = ['--help'];
}

export class ErlangParser extends BaseParser {
    override readonly helpArgs = ['-help'];
}

export class PascalParser extends BaseParser {
    override readonly helpArgs = ['-help'];
}

export class MojoParser extends BaseParser {
    override readonly helpArgs = ['build --help'];
    override readonly optionRegexes: OptionRegexes = [
        /^ {8}(--?[\w-]+(?:[ =]<[^>]+>)?) {2,}(.*)$/,
        /^ {8}(--?[\w-]+(?:[ =]<[^>]+>)?)(?:,.*)?$/,
    ];
}

export class MachParser extends BaseParser {
    override readonly helpArgs = ['help build'];
    override readonly helpOnStdoutOnly = true;

    /**
     * `mach help` lists an option as `  -s, --long <value>...  description`. The short form is optional, `--[no-]long`
     * stands for both spellings, a trailing `...` marks an option that repeats, and a description too long for the
     * line starts or continues on the lines after it.
     */
    override parseHelp(help: string) {
        const optionLine = /^ {2}(?:(-\w), | {4})(--(?:\[no-])?[\w-]+)( <[^>]+>)?(?:\.\.\.)?(?: +(.*))?$/;
        const continuation = /^ {24}(\S.*)$/;
        const options: Record<string, Argument> = {};
        let current: string[] = [];
        for (const line of utils.splitLines(help)) {
            const option = line.match(optionLine);
            if (option) {
                const [, short, long, value = '', description = ''] = option;
                const longs = long.startsWith('--[no-]')
                    ? [`--${long.slice('--[no-]'.length)}`, `--no-${long.slice('--[no-]'.length)}`]
                    : [long];
                current = [...(short ? [short] : []), ...longs].map(name => name + value);
                for (const key of current) options[key] = {description, timesused: 0};
                continue;
            }
            const more = line.match(continuation)?.[1];
            if (!more) {
                current = [];
                continue;
            }
            for (const key of current) options[key].description = `${options[key].description} ${more}`.trim();
        }
        return options;
    }

    override async getPossibleTargets(): Promise<string[]> {
        const targets = (this.compiler as MachCompiler).targets();
        return targets.map(target => target.name);
    }
}

export class ICCParser extends GCCParser {
    override readonly helpArgs = ['-fsyntax-only --help'];

    override async setCompilerSettingsFromOptions(options: Record<string, Argument>) {
        const keys = _.keys(options);
        if (this.hasSupport(options, '-masm=')) {
            this.compiler.compiler.intelAsm = '-masm=intel';
            this.compiler.compiler.supportsIntel = true;
        }
        if (this.hasSupport(options, '-fdiagnostics-color')) {
            if (this.compiler.compiler.options) this.compiler.compiler.options += ' ';
            this.compiler.compiler.options += '-fdiagnostics-color=always';
        }
        if (_.find(keys, key => key.startsWith('-fdump-'))) {
            this.compiler.compiler.supportsGccDump = true;
            this.compiler.compiler.removeEmptyGccDump = true;
        }
        if (this.hasSupportStartsWith(options, '-march=')) this.compiler.compiler.supportsMarch = true;
        if (this.hasSupportStartsWith(options, '--target=')) this.compiler.compiler.supportsTargetIs = true;
        if (this.hasSupportStartsWith(options, '--target ')) this.compiler.compiler.supportsTarget = true;
    }

    extractPossibleStdvers(lines: string[]): CompilerOverrideOptions {
        const stdverRe = /-std=<std>/;
        const descRe = /^\s{12}([\w+]*)\s+(.*)/;
        const possible: CompilerOverrideOptions = [];
        let foundStdver = false;
        let skipLine = false;
        for (const line of lines) {
            if (skipLine) {
                skipLine = false;
                continue;
            }

            if (foundStdver) {
                const descMatch = line.match(descRe);
                if (descMatch) {
                    possible.push({
                        name: descMatch[1] + ': ' + descMatch[2],
                        value: descMatch[1],
                    });
                } else {
                    break;
                }
            } else {
                const match = line.match(stdverRe);
                if (match) {
                    foundStdver = true;
                    skipLine = true;
                }
            }
        }
        return possible;
    }

    override async getPossibleStdvers(): Promise<CompilerOverrideOptions> {
        const result = await this.compiler.execCompilerCached(this.compiler.compiler.exe, ['--help']);
        const lines = utils.splitLines(result.stdout);

        return this.extractPossibleStdvers(lines);
    }
}

export class ISPCParser extends BaseParser {
    override readonly helpArgs = ['--help'];
    override readonly optionRegexes: OptionRegexes = [/^\s*\[(--?[\d\s()+,/<=>a-z{|}-]*)]\s*(.*)/i];

    override async setCompilerSettingsFromOptions(options: Record<string, Argument>) {
        if (this.hasSupport(options, '--x86-asm-syntax')) {
            this.compiler.compiler.intelAsm = '--x86-asm-syntax=intel';
            this.compiler.compiler.supportsIntel = true;
        }
    }
}

export class JavaParser extends BaseParser {
    override readonly helpArgs = ['-help'];
}

export class KotlinParser extends BaseParser {
    override readonly helpArgs = ['-help'];
}

export class ScalaParser extends BaseParser {
    override readonly helpArgs = ['-help'];
}

export class VCParser extends BaseParser {
    override readonly helpArgs = ['/help'];
    override readonly helpOnStdoutOnly = true;
    override readonly optionRegexes: OptionRegexes = [/^\s*(\/[\w#+,.:<=>[\]{|}-]*)\s*(.*)/i];

    override parseLines(stdout: string, optionRegex: RegExp) {
        let previousOption: string | false = false;
        const options: Record<string, Argument> = {};

        const matchLine = (line: string) => {
            if (line.startsWith('/?')) return;

            const match = line.match(optionRegex);
            if (!match) {
                if (previousOption && line.trim().length > 0) {
                    if (options[previousOption].description.endsWith(':'))
                        options[previousOption].description += ' ' + line.trim();
                    else {
                        if (options[previousOption].description.length > 0)
                            options[previousOption].description += ', ' + line.trim();
                        else options[previousOption].description = line.trim();
                    }
                } else {
                    previousOption = false;
                }
                return;
            }

            if (match) previousOption = match[1];
            if (previousOption) {
                options[previousOption] = {
                    description: match[2].trim(),
                    timesused: 0,
                };
            }
        };

        utils.eachLine(stdout, line => {
            if (line.length === 0) return;
            if (line.includes('C/C++ COMPILER OPTIONS')) return;
            if (/^\s+-.*-$/.test(line)) return;

            let col1;
            let col2;
            if (line.length > 39 && line[40] === '/') {
                col1 = line.substring(0, 39);
                col2 = line.substring(40);
            } else {
                col1 = line;
                col2 = '';
            }

            if (col1) matchLine(col1);
            if (col2) matchLine(col2);
        });

        return options;
    }

    extractPossibleStdvers(lines: string[]): CompilerOverrideOptions {
        const stdverRe = /\/std:<(.*)>\s.*/;
        const descRe = /(c\+\+.*) - (.*)/;
        const possible: CompilerOverrideOptions = [];
        const stdverValues: string[] = [];
        for (const line of lines) {
            if (stdverValues.length === 0) {
                const match = line.match(stdverRe);
                if (match) {
                    stdverValues.push(...match[1].split('|'));
                }
            } else {
                const descMatch = line.match(descRe);
                if (descMatch) {
                    if (stdverValues.includes(descMatch[1])) {
                        possible.push({
                            name: descMatch[1] + ': ' + descMatch[2],
                            value: descMatch[1],
                        });
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        return possible;
    }

    override async getPossibleStdvers(): Promise<CompilerOverrideOptions> {
        const result = await this.compiler.execCompilerCached(this.compiler.compiler.exe, ['/help']);
        const lines = utils.splitLines(result.stdout);

        return this.extractPossibleStdvers(lines);
    }
}

export class RustParser extends BaseParser {
    override readonly helpArgs = ['--help', '-C help', '--help -v'];

    override async setCompilerSettingsFromOptions(options: Record<string, Argument>) {
        if (this.hasSupport(options, '--color')) {
            if (this.compiler.compiler.options) this.compiler.compiler.options += ' ';
            this.compiler.compiler.options += '--color=always';
        }
        if (this.hasSupportStartsWith(options, '--target=')) this.compiler.compiler.supportsTargetIs = true;
        if (this.hasSupportStartsWith(options, '--target ')) this.compiler.compiler.supportsTarget = true;
    }

    override async getPossibleEditions(): Promise<string[]> {
        const result = await this.compiler.execCompilerCached(this.compiler.compiler.exe, ['--help', '-v']);
        const re = /--edition <?([\w|]*)>?/;

        const match = result.stdout.match(re);
        if (match?.[1]) {
            return match[1].split('|');
        }

        return [];
    }

    override async getPossibleTargets(): Promise<string[]> {
        const result = await this.compiler.execCompilerCached(this.compiler.compiler.exe, ['--print', 'target-list']);
        return utils.splitLines(result.stdout).filter(Boolean);
    }

    parseRustHelpLines(stdout: string) {
        let previousOption: false | string = false;
        const options: Record<string, Argument> = {};

        const doubleOptionFinder = /^\s{4}(-\w, --\w*\s?[\w:=[\]<>]*)\s*(.*)/i;
        const singleOptionFinder = /^\s{8}(--[\w-]*\s?[\w:=[\]|<>-]*)\s*(.*)/i;
        const singleComplexOptionFinder = /^\s{4}(-\w*\s?[\w:=[\]<>]*)\s*(.*)/i;

        utils.eachLine(stdout, line => {
            let description = '';

            const match1 = line.match(doubleOptionFinder);
            const match2 = line.match(singleOptionFinder);
            const match3 = line.match(singleComplexOptionFinder);
            if (!match1 && !match2 && !match3) {
                if (previousOption && line.trim().length > 0) {
                    if (options[previousOption].description.endsWith('-'))
                        options[previousOption].description += line.trim();
                    else {
                        if (options[previousOption].description.length > 0)
                            options[previousOption].description += ' ' + line.trim();
                        else options[previousOption].description = line.trim();
                    }
                } else {
                    previousOption = false;
                }
                return;
            }
            if (match1) {
                previousOption = match1[1].trim();
                if (match1[2]) description = match1[2].trim();
            } else if (match2) {
                previousOption = match2[1].trim();
                if (match2[2]) description = match2[2].trim();
            } else if (match3) {
                previousOption = match3[1].trim();
                if (match3[2]) description = match3[2].trim();
            }

            if (previousOption) {
                options[previousOption] = {
                    description: description,
                    timesused: 0,
                };
            }
        });

        return options;
    }

    override parseHelp(help: string, helpArg: string) {
        if (helpArg === '-C help') return this.parseLines(help, /^\s*(-c\s*[\d=a-z-]*)\s--\s(.*)/i);
        return this.parseRustHelpLines(help);
    }
}

export class ZksolcParser extends RustParser {
    override readonly helpArgs = ['--help'];
}

export class SolxParser extends RustParser {
    override readonly helpArgs = ['--help'];
}

export class ResolcParser extends BaseParser {
    override readonly helpArgs = ['--help'];
}

export class MrustcParser extends BaseParser {
    override readonly helpArgs = ['--help'];
}

export class C2RustParser extends BaseParser {
    override readonly helpArgs = ['--help'];
}

export class NimParser extends BaseParser {
    override readonly helpArgs = ['-help'];
}

export class CrystalParser extends BaseParser {
    override readonly helpArgs = ['build'];
}

export class TableGenParser extends BaseParser {
    override async getPossibleActions(): Promise<CompilerOverrideOptions> {
        const result = await this.compiler.execCompilerCached(this.compiler.compiler.exe, ['--help']);
        return this.extractPossibleActions(utils.splitLines(result.stdout));
    }

    extractPossibleActions(lines: string[]): CompilerOverrideOptions {
        const actions: CompilerOverrideOptions = [];
        let found_actions = false;

        for (const line of lines) {
            // Action options are in a section with this header.
            if (line.includes('Action to perform:')) {
                found_actions = true;
            } else if (found_actions) {
                // Actions are indented 6 spaces. The description follows after
                // a dash, for example:
                // <6 spaces>--do-thing  - Description of thing.
                const action_match = line.match(/^ {6}(--\S+)\s+-\s+(.+)$/);
                // The end of the option section is an option indented only 2 spaces.
                if (action_match == null) {
                    break;
                }

                actions.push({
                    name: action_match[1].substring(2) + ': ' + action_match[2],
                    value: action_match[1],
                });
            }
        }

        return actions;
    }
}

export class TypeScriptNativeParser extends BaseParser {
    override readonly helpArgs = ['--help'];
}

export class TurboCParser extends BaseParser {
    override readonly helpArgs = [''];
}

export class ToitParser extends BaseParser {
    override readonly helpArgs = ['-help'];
}

export class JuliaParser extends BaseParser {
    override readonly helpArgs = ['--help'];
    override readonly optionRegexes: OptionRegexes = [/^\s*(--?[\d+,<=>[\]a-z|-]*)\s*(.*)/i];

    // Get help line from wrapper not Julia runtime
    override runHelp(helpArg: string) {
        const juliaCompiler = this.compiler as JuliaCompiler;
        return this.compiler.execCompilerCached(this.compiler.compiler.exe, [
            juliaCompiler.compilerWrapperPath,
            helpArg,
        ]);
    }
}

export class Z88dkParser extends BaseParser {
    override async getPossibleTargets(): Promise<string[]> {
        const configPath = path.join(path.dirname(this.compiler.compiler.exe), '../share/z88dk/lib/config');
        const targets: string[] = [];
        const dir = await fs.readdir(configPath);
        for (const filename of dir) {
            if (filename.toLowerCase().endsWith('.cfg')) {
                targets.push(filename.substring(0, filename.length - 4));
            }
        }
        return targets;
    }
}

export class WasmtimeParser extends BaseParser {
    override readonly helpArgs = ['--help'];
}

export class ZigParser extends GCCParser {
    override readonly helpArgs = ['build-obj --help'];

    override async setCompilerSettingsFromOptions(options: Record<string, Argument>) {
        await super.setCompilerSettingsFromOptions(options);
        if (this.hasSupportStartsWith(options, '-target ')) this.compiler.compiler.supportsHyphenTarget = true;
    }
}

export class ZigCxxParser extends ClangParser {
    override readonly helpArgs = ['c++ --help'];

    override getHiddenHelpOptions(): string[] {
        return ['c++', '-mllvm', '--help-list-hidden', '-x', 'c++', '/dev/null', '-S', '-o', '/tmp/output.s'];
    }

    override getStdVersHelpOptions(): string[] {
        return ['c++', '-std=c++9999999', '-x', 'c++', '/dev/null', '-S', '-o', '/tmp/output.s'];
    }

    override getTargetsHelpOptions(): string[] {
        return ['c++', '--print-targets'];
    }
}

export class GccFortranParser extends GCCParser {
    override getLanguageSpecificHelpFlags(): string[] {
        return ['-fsyntax-only', '--help=fortran'];
    }
}

export class FlangParser extends ClangParser {
    override getHiddenHelpOptions(): string[] {
        return ['-mllvm', '--help-list-hidden', '-x', 'f95', '/dev/null', '-c'];
    }

    override getStdVersHelpOptions(): string[] {
        return ['-std=f9999999', '-x', 'f95', '/dev/null', '-c'];
    }

    override async setCompilerSettingsFromOptions(options: Record<string, Argument>) {
        await super.setCompilerSettingsFromOptions(options);

        // flang does not allow -emit-llvm to be used as it is with clang
        // as -Xflang -emit-llvm. Instead you just give -emit-llvm to flang
        // directly.
        if (this.hasSupport(options, '-emit-llvm')) {
            this.compiler.compiler.supportsIrView = true;
            this.compiler.compiler.irArg = ['-emit-llvm'];
            this.compiler.compiler.minIrArgs = ['-emit-llvm'];
        }

        this.compiler.compiler.supportsIntel = true;
        this.compiler.compiler.intelAsm = '-masm=intel';
    }

    override hasSupport(options: Record<string, Argument>, param: string) {
        // param is available but we get a warning, so lets not use it
        if (param === '-fcolor-diagnostics') return;

        return super.hasSupport(options, param);
    }

    override extractPossibleStdvers(lines: string[]): CompilerOverrideOptions {
        const possible: CompilerOverrideOptions = [];
        const re1 = /error: Only -std=([\w+]*) is allowed currently./;
        for (const line of lines) {
            const match = line.match(re1);
            if (match?.[1]) {
                possible.push({
                    name: match[1],
                    value: match[1],
                });
            }
        }
        return possible;
    }
}

export class GHCParser extends GCCParser {
    override readonly helpArgs = ['--help'];
    override readonly helpOnStdoutOnly = true;
    override readonly optionRegexes: OptionRegexes = [/^ {4}(-[\w[\]]+)\s+(.*)/i, /^ {4}(-[\w[\]]+)/];
}

export class SwiftParser extends ClangParser {
    override async parse() {
        await this.setCompilerSettingsFromOptions(await this.getOptions(this.helpArgs[0]));
        return this.compiler;
    }

    override async getPossibleStdvers(): Promise<CompilerOverrideOptions> {
        return [];
    }

    override async getPossibleTargets(): Promise<string[]> {
        return [];
    }
}

export class TendraParser extends GCCParser {
    override readonly helpArgs = ['--help'];
    override readonly helpExitsWithError = true;
    override readonly optionRegexes: OptionRegexes = [/^ *(-[\d#+,<=>[\]a-z|-]* ?[\d+,<=>[\]a-z|-]*) : +(.*)/i];

    override async getPossibleStdvers(): Promise<CompilerOverrideOptions> {
        return [];
    }

    override async getPossibleTargets(): Promise<string[]> {
        return [];
    }
}

export class GolangParser extends GCCParser {
    // NB this file _must_ be visible to the jail, if you're using one. This may bite on a local install when your
    // example path may not match paths available in the jail (e.g. `/infra/.deploy/examples`)
    // TODO: find a way to invoke GoLang without needing a real example Go file.
    override readonly helpArgs = [
        'build -o /tmp/output.s "-gcflags=-S --help" ' + path.resolve(getExamplesRoot(), 'go/default.go'),
    ];
    override readonly helpExitsWithError = true;
    override readonly optionRegexes: OptionRegexes = [
        /^\s*(--?[\d#+,<=>[\]a-z|-]* ?[\d+,<=>[\]a-z|-]*)\s+(.*)/i,
        /^\s*(--?[\d#+,<=>[\]a-z|-]* ?[\d+,<=>[\]a-z|-]*)/i,
    ];

    override runHelp(helpArg: string) {
        return this.compiler.execCompilerCached(this.compiler.compiler.exe, splitArguments(helpArg), {
            ...this.compiler.getDefaultExecOptions(),
            createAndUseTempDir: true,
        });
    }
}

export class GnuCobolParser extends GCCParser {
    override getLanguageSpecificHelpFlags(): string[] {
        return ['--help'];
    }

    override async getPossibleStdvers(): Promise<CompilerOverrideOptions> {
        const possible: CompilerOverrideOptions = [];
        const helpFlags = this.getLanguageSpecificHelpFlags();
        const options = await this.getOptionsStrict(helpFlags);
        for (const opt in options) {
            if (opt.startsWith('-std=')) {
                const result = await this.compiler.execCompilerCached(this.compiler.compiler.exe, helpFlags);
                const perLineDialects: CompilerOverrideOptions = [];
                let inStdOption = false;
                for (const line of utils.splitLines(result.stdout + result.stderr)) {
                    if (/^ {2}-/.test(line)) {
                        if (inStdOption) break;
                        inStdOption = /^ {2}-std=/.test(line);
                        continue;
                    }
                    if (!inStdOption) continue;
                    const match = line.match(/^ {3,}([A-Za-z][A-Za-z0-9-]*) {2,}\S/);
                    if (match?.[1]) {
                        perLineDialects.push({
                            name: match[1],
                            value: match[1],
                        });
                    }
                }
                if (perLineDialects.length > 0) return perLineDialects;

                const vers = options[opt].description
                    .split(':')[1]
                    .split(',')
                    .map(v => v.trim());
                vers[vers.length - 1] = vers[vers.length - 1].split(';')[0];
                for (const ver of vers) {
                    possible.push({
                        name: ver,
                        value: ver,
                    });
                }
                break;
            }
        }
        return possible;
    }
}

export class MadpascalParser extends GCCParser {
    // Prints its help when run with no arguments
    override readonly helpArgs = [''];
    override readonly helpExitsWithError = true;
    override readonly optionRegexes: OptionRegexes = [/^(-[\w:<>]*) *(.*)/i];

    override async getPossibleStdvers(): Promise<CompilerOverrideOptions> {
        return [];
    }

    override async getPossibleTargets(): Promise<string[]> {
        return ['a8', 'c64', 'c4p', 'raw', 'neo'];
    }
}

export class GlslangParser extends BaseParser {
    override readonly helpArgs = ['--help'];
    // glslang will return a return code of 1 when calling --help (since it means nothing was compiled)
    override readonly helpExitsWithError = true;
}

export class DucklingParser extends BaseParser {
    override readonly helpArgs = ['compile_module --help'];
    override readonly optionRegexes: OptionRegexes = [
        /^ {2}(?:--?[A-Za-z0-9-]+,\s*)?(--?[A-Za-z0-9-]+(?:\s+<[^>]+>)?)\s{2,}(.*)$/,
        /^ {2}(?:--?[A-Za-z0-9-]+,\s*)?(--?[A-Za-z0-9-]+(?:\s+<[^>]+>)?)/,
    ];

    override async parse() {
        const [helpArg] = this.helpArgs;
        const discoveredOptions = this.readOptions(await this.runHelp(helpArg), helpArg);
        const options: PossibleArguments = {};
        if (discoveredOptions['--asm-syntax <dialect>']) {
            this.compiler.compiler.intelAsm = '--asm-syntax intel';
            this.compiler.compiler.supportsIntel = true;
        }
        const llvmOpt = discoveredOptions['--llvm-opt <level>'];
        if (llvmOpt) {
            options['-O 2'] = {
                ...llvmOpt,
                description: `${llvmOpt.description.replace(/ See https?:\/\/\S+/g, '')} -O is short for --llvm-opt.`,
            };
        }
        const printIr = discoveredOptions['--print-ir <categories>'];
        if (printIr) {
            options['--print-ir hir'] = {
                ...printIr,
                description:
                    'Print intermediate representations to Compiler Output. Values: hir, mir, lir (comma-separated).',
            };
        }
        this.compiler.compiler.cachedPossibleArguments = options;
        this.compiler.possibleArguments.populateOptions(options);
        return this.compiler;
    }
}

const CSHARP_POPULAR_ARGUMENTS: PossibleArguments = {
    '-optimize-': {
        description: 'Disable compiler optimizations (CE enables -optimize+ by default).',
        timesused: 0,
    },
    '-checked+': {
        description: 'Generate overflow-checking arithmetic code (CE defaults to -checked-).',
        timesused: 0,
    },
    '-define:TEST': {
        description: 'Define conditional compilation symbol(s), e.g. -define:FOO;BAR.',
        timesused: 0,
    },
    '-langversion:preview': {
        description: 'Specify C# language version (e.g. preview, latest, 12, 13).',
        timesused: 0,
    },
    '-nullable:disable': {
        description: 'Disable nullable reference type context (CE defaults to -nullable:enable).',
        timesused: 0,
    },
    '-unsafe-': {
        description: 'Disallow unsafe code (CE enables -unsafe+ by default).',
        timesused: 0,
    },
    '-warnaserror+': {
        description: 'Report all warnings as errors.',
        timesused: 0,
    },
    '-nowarn:': {
        description: 'Disable specific warning messages (comma-separated, e.g. -nowarn:CS0168).',
        timesused: 0,
    },
    '-warn:': {
        description: 'Set warning level (0-9999; CE defaults to -warn:9).',
        timesused: 0,
    },
    '-features:strict': {
        description: 'Enable additional C# compiler features (e.g. strict).',
        timesused: 0,
    },
    '-target:exe': {
        description: 'Build a console executable instead of a library assembly.',
        timesused: 0,
    },
    '-platform:x64': {
        description: 'Limit which platforms this code can run on (anycpu, x86, x64, arm64).',
        timesused: 0,
    },
    '-debug:embedded': {
        description: 'Embed debug PDB information into the assembly.',
        timesused: 0,
    },
    '-deterministic-': {
        description: 'Disable deterministic compilation output (CE defaults to -deterministic+).',
        timesused: 0,
    },
};

export class DotNetParser extends BaseParser {
    override async parse() {
        if (this.compiler.lang.id === 'csharp') {
            // Copy each entry so per-compiler S3 usage statistics don't mutate the shared template.
            const options: PossibleArguments = Object.fromEntries(
                Object.entries(CSHARP_POPULAR_ARGUMENTS).map(([flag, arg]) => [flag, {...arg}]),
            );
            this.compiler.compiler.cachedPossibleArguments = options;
            this.compiler.possibleArguments.populateOptions(options);
        }
        return this.compiler;
    }
}
