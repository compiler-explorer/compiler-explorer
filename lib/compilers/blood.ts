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

import type {
    CacheKey,
    CompilationCacheKey,
    CompilerBackendOptions,
    ExecutionOptionsWithEnv,
    FiledataPair,
} from '../../types/compilation/compilation.interfaces.js';
import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import type {BasicExecutionResult, UnprocessedExecResult} from '../../types/execution/execution.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {BaseCompiler} from '../base-compiler.js';
import type {CompilationEnvironment} from '../compilation-env.js';
import {BloodDemangler, bloodPackageName} from '../demangler/blood.js';
import {parseRustOutput} from '../utils.js';

const manifestFilename = 'package.blood';

// Comments, block strings, raw strings, strings and characters. One left open runs to the end of the source, or of its
// line, so that no text is scanned over and over.
const nonCodeRe =
    /\/\/.*|"""(?=[ \t\r]*\n)[\s\S]*?(?:\n[ \t]*"""|$)|\br(#*)"[\s\S]*?(?:"\1|$)|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])'/g;

/** The full name of the program's `main`, which depends on the namespace it's in. */
export function findBloodEntry(source: string): string {
    let namespace = '';
    for (const line of source.replace(nonCodeRe, '').split('\n')) {
        const namespaceMatch = line.match(/^\s*namespace\s+([\w.]+)/);
        if (namespaceMatch) namespace = `${namespaceMatch[1]}.`;
        else if (/\bfn\s+main\s*\(/.test(line)) return `${namespace}main`;
    }
    return 'main';
}

// `blood build` only builds packages, whose manifest names the function to start from, and writes no assembly.
// So each program gets a manifest, and the assembly view is always the executable's disassembly.
export class BloodCompiler extends BaseCompiler {
    static get key() {
        return 'blood';
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);
        this.demanglerClass = BloodDemangler;
        this.compiler.supportsDemangle = true;
    }

    override getDefaultExecOptions(): ExecutionOptionsWithEnv {
        const execOptions = super.getDefaultExecOptions();
        // Use this very toolchain, never one downloaded to match the package.
        execOptions.env.BLOOD_TOOLCHAIN = 'local';
        execOptions.env.BLOOD_TOOLCHAIN_AUTO = '0';
        execOptions.env.BLOOD_CALLS = 'off';
        // Blood refuses a cache inside the package it builds, which is where the default one, in the home directory,
        // would be in the sandbox. There, /tmp is private to each run.
        execOptions.env.BLOOD_CACHE_DIR ??= '/tmp/blood-cache';
        return execOptions;
    }

    protected override async writeAllFiles(dirPath: string, source: string, files: FiledataPair[]) {
        const manifest = [
            'Package {',
            `    name: "${bloodPackageName}"`,
            '    version: "0.1.0"',
            `    entry: "${findBloodEntry(source)}"`,
            '}',
            '',
        ].join('\n');
        // Written first, so that a manifest among the user's files replaces it.
        await fs.writeFile(path.join(dirPath, manifestFilename), manifest);
        return super.writeAllFiles(dirPath, source, files);
    }

    override fixFiltersForCompiler(
        filters: ParseFiltersAndOutputOptions,
        options: string[],
        files: FiledataPair[],
        backendOptions: CompilerBackendOptions,
    ) {
        super.fixFiltersForCompiler(filters, options, files, backendOptions);
        filters.binary = true;
        filters.binaryObject = false;
    }

    override checkOptions(options: string[]) {
        const unsupported = options.find(option =>
            /^(-o|--(emit|emit-ir|dylib|cdylib|staticlib|export-rt|target))(=|$)/.test(option),
        );
        if (unsupported) return `${unsupported} is not supported here: only Linux x86-64 executables can be shown`;
        return super.checkOptions(options);
    }

    override optionsForFilter(
        filters: ParseFiltersAndOutputOptions,
        outputFilename: string,
        userOptions: string[] = [],
    ): string[] {
        // Without --symbols, an optimised executable is stripped.
        const options = ['build', '--symbols', '-o', this.filename(outputFilename)];
        // Optimising inlines most small functions into main and drops them, so it's left for the user to ask for.
        // --dev can't be given along with --release.
        if (!userOptions.some(option => /^--(dev|release|opt|lto|pgo)(=|$)/.test(option))) options.push('--dev');
        return options;
    }

    // The source isn't an argument: the package is the directory that blood runs in.
    override orderArguments(
        options: string[],
        inputFilename: string,
        libIncludes: string[],
        libOptions: string[],
        libPaths: string[],
        libLinks: string[],
        userOptions: string[],
    ) {
        return [...options, ...userOptions];
    }

    override getSharedLibraryPathsAsArguments(): string[] {
        return [];
    }

    override getOutputFilename(dirPath: string, outputFilebase: string, key?: CacheKey | CompilationCacheKey): string {
        return path.join(dirPath, (this.isCacheKey(key) && key.backendOptions.customOutputFilename) || outputFilebase);
    }

    // Blood lays its diagnostics out like rustc: the message, then ` --> file:line:column`.
    override processExecutionResult(input: UnprocessedExecResult, inputFilename?: string): BasicExecutionResult {
        return {
            ...input,
            // Every successful build says so, which is no news here.
            stdout: parseRustOutput(input.stdout.replace(/^ok: built .*\n?/m, ''), inputFilename),
            stderr: parseRustOutput(input.stderr, inputFilename),
        };
    }
}
