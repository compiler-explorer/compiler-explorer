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

import * as fs from 'node:fs/promises';
import path from 'node:path';

import type {CompilationResult, ExecutionOptionsWithEnv} from '../../types/compilation/compilation.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import type {SelectedLibraryVersion} from '../../types/libraries/libraries.interfaces.js';
import {SolidityCompiler} from './solidity.js';

/**
 * oksolc (https://github.com/okcontract/oksolc) is a Solidity compiler that has no solc-style `--combined-json`
 * output. It is driven through its Standard JSON interface instead, and its output is rearranged into the
 * combined JSON layout that the solc compiler class already knows how to display.
 */
export class OksolcCompiler extends SolidityCompiler {
    static override get key() {
        return 'oksolc';
    }

    // oksolc's own version is not the Solidity version it compiles; every target it supports is 0.8.36 or later.
    protected override solidityVersion() {
        return '0.8.36';
    }

    override getIncludeArguments(libraries: SelectedLibraryVersion[]) {
        const libraryPaths = libraries.flatMap(selectedLib => this.findLibVersion(selectedLib)?.path ?? []);
        if (libraryPaths.length === 0) return [];
        return ['--allow-paths', [...new Set(libraryPaths)].join(',')];
    }

    override optionsForFilter() {
        // The Standard JSON output goes to a file, as it can easily outgrow the limit on captured stdout.
        return ['standard-json', '--no-cache', '-o', 'output.json'];
    }

    override async runCompiler(
        compiler: string,
        options: string[],
        inputFilename: string,
        execOptions: ExecutionOptionsWithEnv,
        filters?: ParseFiltersAndOutputOptions,
    ): Promise<CompilationResult> {
        // Like solc, positional `prefix=path` arguments (which is how libraries arrive) are import remappings.
        const remappings = options.filter(option => !option.startsWith('-') && option.includes('='));
        const dirPath = path.dirname(inputFilename);
        const sourceName = path.basename(inputFilename);
        const requestFilename = path.join(dirPath, 'request.json');
        const request = {
            language: 'Solidity',
            sources: {[sourceName]: {content: await fs.readFile(inputFilename, 'utf8')}},
            settings: {
                // Optimised via-IR compilation is the only path oksolc supports.
                viaIR: true,
                optimizer: {enabled: true},
                remappings,
                outputSelection: {
                    '*': {
                        '*': [
                            'evm.legacyAssembly',
                            'evm.bytecode.generatedSources',
                            'evm.deployedBytecode.generatedSources',
                        ],
                        '': ['ast'],
                    },
                },
            },
        };
        await fs.writeFile(requestFilename, JSON.stringify(request));
        // oksolc gets the request in place of the source file.
        const sourceIndex = this.sourceFileIndex(options, inputFilename);
        const args = options
            .map((option, index) => (index === sourceIndex ? requestFilename : option))
            .filter(option => !remappings.includes(option));

        execOptions.customCwd ??= dirPath;
        const result = await this.exec(compiler, args, execOptions);
        // Without an output file, such as after a bad command-line option, oksolc's own messages are all there is.
        let output: any;
        try {
            output = JSON.parse(await fs.readFile(path.join(dirPath, 'output.json'), 'utf8'));
        } catch {
            output = undefined;
        }
        if (output) {
            const errors: any[] = output.errors ?? [];
            if (errors.some(error => error.severity === 'error')) result.code = 1;
            result.stderr += errors.map(error => error.formattedMessage).join('');
            await this.writeCombinedJson(output, this.getOutputFilename(dirPath));
        }
        return {
            ...this.transformToCompilationResult(result, inputFilename),
            languageId: this.getCompilerResultLanguageId(filters),
            instructionSet: this.getInstructionSetFromCompilerArgs(args),
        };
    }

    private async writeCombinedJson(output: any, outputFilename: string) {
        const contracts = {};
        for (const [source, sourceContracts] of Object.entries<any>(output.contracts ?? {})) {
            for (const [name, contract] of Object.entries<any>(sourceContracts)) {
                contracts[`${source}:${name}`] = {
                    asm: contract.evm?.legacyAssembly,
                    'generated-sources': contract.evm?.bytecode?.generatedSources ?? [],
                    'generated-sources-runtime': contract.evm?.deployedBytecode?.generatedSources ?? [],
                };
            }
        }
        const sources = {};
        const sourceList: string[] = [];
        for (const [source, {id, ast}] of Object.entries<any>(output.sources ?? {})) {
            sources[source] = {id, AST: ast};
            sourceList[id] = source;
        }
        await fs.mkdir(path.dirname(outputFilename), {recursive: true});
        await fs.writeFile(outputFilename, JSON.stringify({contracts, sources, sourceList}));
    }
}
