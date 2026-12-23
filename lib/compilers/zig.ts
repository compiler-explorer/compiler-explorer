// Copyright (c) 2018, Marc Tiehuis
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

import Semver from 'semver';
import _ from 'underscore';

import type {
    CompilationResult,
    CompilerBackendOptions,
    FiledataPair,
} from '../../types/compilation/compilation.interfaces.js';
import type {ConfiguredOverrides} from '../../types/compilation/compiler-overrides.interfaces.js';
import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import type {CompilerOutputOptions, ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import type {SelectedLibraryVersion} from '../../types/libraries/libraries.interfaces.js';
import {BaseCompiler} from '../base-compiler.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {AsmParserCpp} from '../parsers/asm-parser-cpp.js';
import {asSafeVer} from '../utils.js';
import {ZigParser} from './argument-parsers.js';

export class ZigCompiler extends BaseCompiler {
    private readonly self_hosted_cli: boolean;
    // Before 0.11, zig's C output can't be built: its panic handler (see preProcess) has no @trap.
    private readonly c_backend: boolean;

    static get key() {
        return 'zig';
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);
        this.compiler.supportsIntel = true;
        this.compiler.supportsIrView = true;

        this.self_hosted_cli =
            this.compiler.semver === 'trunk' ||
            !!(this.compiler.semver && Semver.gt(asSafeVer(this.compiler.semver), '0.6.0', true));

        if (this.self_hosted_cli) {
            this.compiler.irArg = ['-femit-llvm-ir'];
        } else {
            this.compiler.irArg = ['--emit', 'llvm-ir'];
        }
        this.compiler.minIrArgs = ['--emit llvm-ir', '-femit-llvm-ir'];
        this.c_backend =
            this.compiler.semver === 'trunk' ||
            !!(this.compiler.semver && Semver.gte(asSafeVer(this.compiler.semver), '0.11.0', true));
    }

    /** Whether the options ask for C instead of machine code. */
    private writesC(options: string[]): boolean {
        return this.c_backend && options.findLast(option => option.startsWith('-ofmt=')) === '-ofmt=c';
    }

    override fixFiltersForCompiler(
        filters: ParseFiltersAndOutputOptions,
        options: string[],
        files: FiledataPair[],
        backendOptions: CompilerBackendOptions,
    ) {
        super.fixFiltersForCompiler(filters, options, files, backendOptions);
        if (this.writesC(options)) {
            // The C is the output: there's no machine code to disassemble, nor a control flow graph to draw from it.
            filters.binary = filters.binaryObject = false;
            delete backendOptions.produceCfg;
        }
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
        // What runs is the program, whatever the options ask to be shown.
        if (filters.execute && this.writesC(userOptions))
            userOptions = userOptions.filter(option => !option.startsWith('-ofmt='));
        return super.prepareArguments(
            userOptions,
            filters,
            backendOptions,
            inputFilename,
            outputFilename,
            libraries,
            overrides,
        );
    }

    override getSharedLibraryPathsAsArguments(): string[] {
        return [];
    }

    override preProcess(source: string, filters: CompilerOutputOptions, options: string[]): string {
        if (Semver.eq(asSafeVer(this.compiler.semver), '0.2.0', true)) {
            source += '\n';
            source += 'extern fn zig_panic() noreturn;\n';
            source += 'pub fn panic(msg: []const u8, error_return_trace: ?&@import("builtin").StackTrace) noreturn {\n';
            source += '    zig_panic();\n';
            source += '}\n';
        } else if (
            Semver.gte(asSafeVer(this.compiler.semver), '0.3.0', true) &&
            Semver.lte(asSafeVer(this.compiler.semver), '0.7.1', true)
        ) {
            source += '\n';
            source += 'extern fn zig_panic() noreturn;\n';
            source += 'pub fn panic(msg: []const u8, error_return_trace: ?*@import("builtin").StackTrace) noreturn {\n';
            source += '    zig_panic();\n';
            source += '}\n';
        } else if (
            Semver.gte(asSafeVer(this.compiler.semver), '0.8.0', true) &&
            Semver.lte(asSafeVer(this.compiler.semver), '0.9.0', true)
        ) {
            source += '\n';
            source += 'extern fn zig_panic() noreturn;\n';
            source +=
                'pub fn panic(msg: []const u8, error_return_trace: ' +
                '?*@import("std").builtin.StackTrace) noreturn {\n';
            source += '    _ = msg;\n';
            source += '    _ = error_return_trace;\n';
            source += '    zig_panic();\n';
            source += '}\n';
        } else {
            // C output is compiled and linked by another compiler, where nothing defines zig_panic.
            const writesC = this.writesC(options);
            source += '\n';
            if (!writesC) source += 'extern fn zig_panic() noreturn;\n';
            source +=
                'pub fn panic(msg: []const u8, error_return_trace: ' +
                '?*@import("std").builtin.StackTrace, ret_addr: ?usize) noreturn {\n';
            source += '    _ = msg;\n';
            source += '    _ = error_return_trace;\n';
            source += '    _ = ret_addr;\n';
            source += writesC ? '    @trap();\n' : '    zig_panic();\n';
            source += '}\n';
        }

        return source;
    }

    override optionsForFilter(
        filters: ParseFiltersAndOutputOptions,
        outputFilename: string,
        userOptions: string[],
    ): string[] {
        let options = [filters.execute ? 'build-exe' : 'build-obj'];

        const desiredName = path.basename(outputFilename);
        // strip '.s' if we aren't executing
        const name = filters.execute ? desiredName : desiredName.slice(0, -2);

        const writesC = this.writesC(userOptions);
        // '-fno-strip' only exists from 0.10.0. Older versions have just '--strip', so they keep debug info anyway.
        if (this.compiler.semver) {
            const ver = asSafeVer(this.compiler.semver);
            if (Semver.gt(ver, '0.9.0', true)) {
                options.push('-fno-strip');
            }
            if (Semver.gte(ver, '0.11.0', true) && !filters.binary && !writesC) {
                // Ensures assembtly dump, not needed up to 0.14.1 but added just in case
                // (as of Jul 2025 needed for trunk)
                options.push('-fllvm');
            }
        }

        if (this.self_hosted_cli) {
            // Versions after 0.6.0 use a different command line interface.
            const outputDir = path.dirname(outputFilename);
            // -fno-strip: Do not strip debug info
            options.push('--cache-dir', outputDir, '--name', name);
            // Without a target, zig builds for the CPU of whichever machine runs it, so the same request would give
            // different output on different hosts. Plain x86_64-linux would mean musl, which zig builds from source for
            // -lc and which takes too long to finish here, so name the gnu ABI.
            if (!userOptions.includes('-target')) options.push('-target', 'x86_64-linux-gnu');

            if (filters.binary) {
                options.push('-femit-bin=' + desiredName);
            } else if (writesC) {
                // The C is the "binary". With libc, a main is exported for the C compiler's start code to call.
                options.push('-lc', '-femit-bin=' + desiredName);
            } else {
                options.push('-fno-emit-bin', '-femit-asm=' + desiredName);
            }
            return options;
        }

        if (this.compiler.semver && Semver.gt(asSafeVer(this.compiler.semver), '0.3.0', true)) {
            const outputDir = path.dirname(outputFilename);
            options.push('--cache-dir', outputDir, '--output-dir', outputDir, '--name', name);
        } else if (!filters.binary && Semver.eq(asSafeVer(this.compiler.semver), '0.2.0', true)) {
            // zig 0.2.0 crashes when '--emit asm' is given with '--output'. Named, it writes the assembly to the cache dir.
            options.push('--cache-dir', path.dirname(outputFilename), '--name', name);
        } else {
            // Older versions use a different command line interface (#1304)
            options.push(
                '--cache-dir',
                path.dirname(outputFilename),
                '--output',
                this.filename(outputFilename),
                '--output-h',
                '/dev/null',
            );
        }

        if (!filters.binary) {
            const userRequestedEmit = _.any(userOptions, opt => opt.includes('--emit'));
            if (!userRequestedEmit) {
                options = options.concat('--emit', 'asm');
            }
            if (filters.intel) options = options.concat('-mllvm', '--x86-asm-syntax=intel');
        }
        return options;
    }

    override async processAsm(result, filters: ParseFiltersAndOutputOptions, options: string[]) {
        if (!this.writesC(options)) return super.processAsm(result, filters, options);
        return {...new AsmParserCpp().process(result.asm, filters), languageId: 'c'};
    }

    protected override async getHandoffOutputs(
        result: CompilationResult,
        outputFilename: string,
        filters: ParseFiltersAndOutputOptions,
    ) {
        if (!this.writesC(result.compilationOptions ?? [])) return {error: 'Only C output (-ofmt=c) can be handed on'};
        return super.getHandoffOutputs(result, outputFilename, filters);
    }

    override getIncludeArguments(libraries: SelectedLibraryVersion[]) {
        return libraries.flatMap(selectedLib => {
            const foundVersion = this.findLibVersion(selectedLib);
            if (!foundVersion) return [];
            // Zig should not have more than 1 path, but it's still an array so spread it
            return [
                '--pkg-begin',
                ...(foundVersion.name ? [foundVersion.name] : []),
                ...foundVersion.path,
                '--pkg-end',
            ];
        });
    }

    override getIrOutputFilename(inputFilename: string): string {
        return this.getOutputFilename(path.dirname(inputFilename), this.outputFilebase).replace('.s', '.ll');
    }

    override filterUserOptions(userOptions: string[]): string[] {
        const forbiddenOptions = /^(((--(cache-dir|name|output|verbose))|(-(mllvm|f(no-)?emit-))).*)$/;
        return userOptions.filter(option => !forbiddenOptions.test(option));
    }

    protected override getArgumentParserClass() {
        return ZigParser;
    }

    override isCfgCompiler(): boolean {
        return true;
    }
}
