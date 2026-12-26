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

import type {CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {unwrap} from '../assert.js';
import {UNREADABLE_HANDOFF} from '../base-compiler.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {ClangCompiler} from './clang.js';

/**
 * A WASI SDK clang. Besides clang's own hand-offs, its WebAssembly goes on to wasmtime as WAT: it links the code into
 * a module (the SDK has wasm-ld), with anything it doesn't define left as an import, and wasm-tools prints it.
 */
export class WasiClangCompiler extends ClangCompiler {
    static override get key() {
        return 'wasi-clang';
    }

    private readonly wasmTools: string | undefined;

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);
        this.wasmTools = this.compilerProps<string>('wasmTools');
    }

    override getHandoffLanguage(options: string[]) {
        if (!this.wasmTools || options.includes('-E') || options.includes('-emit-llvm')) {
            return super.getHandoffLanguage(options);
        }
        return 'wasm';
    }

    protected override getHandoffLineSources(text: string, lang: string) {
        return lang === 'wasm' ? undefined : super.getHandoffLineSources(text, lang);
    }

    protected override async getHandoffOutputs(
        result: CompilationResult,
        outputFilename: string,
        filters: ParseFiltersAndOutputOptions,
    ) {
        const options = unwrap(result.compilationOptions);
        if (filters.binary || filters.binaryObject || this.getHandoffLanguage(options) !== 'wasm') {
            return super.getHandoffOutputs(result, outputFilename, filters);
        }
        // Apart from the user's files, which could have any name.
        const dirPath = path.join(path.dirname(outputFilename), 'handoff');
        try {
            await fs.mkdir(dirPath, {recursive: true});
        } catch {
            return {error: `a file named ${path.basename(dirPath)} is in the way of the module`};
        }
        const module = path.join(dirPath, 'handoff.wasm');
        const main = path.join(dirPath, 'handoff.wat');
        const output = this.filename(outputFilename);
        const execOptions = this.getDefaultExecOptions();
        execOptions.customCwd = path.dirname(outputFilename);
        const linked = await this.exec(
            this.compiler.exe,
            [
                ...options
                    .filter(option => option !== '-S' && option !== '-c')
                    .map(option => (option === output ? this.filename(module) : option)),
                '-nostdlib',
                '-Wl,--no-entry',
                '-Wl,--export-all',
                '-Wl,--allow-undefined',
                '-Wl,--strip-debug',
            ],
            execOptions,
        );
        // Another try may well work, so a timeout isn't cached.
        if (linked.timedOut) return {error: UNREADABLE_HANDOFF};
        if (linked.code !== 0) {
            return {
                error: `clang couldn't link a module: ${this.maskTempDir(linked.stderr, unwrap(result.dirPath), '')}`,
            };
        }
        const printed = await this.exec(
            unwrap(this.wasmTools),
            ['print', this.filename(module), '-o', this.filename(main)],
            execOptions,
        );
        if (printed.timedOut) return {error: UNREADABLE_HANDOFF};
        if (printed.code !== 0) return {error: "wasm-tools couldn't print the module"};
        return {main, extraUnits: []};
    }
}
