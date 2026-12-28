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

import * as fs from 'node:fs/promises';
import path from 'node:path';

import {CompilationInfo, CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {unwrap} from '../assert.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {PTXAsmParser} from '../parsers/asm-parser-ptx.js';
import {SassAsmParser} from '../parsers/asm-parser-sass.js';
import {allSettledOrThrow} from '../utils.js';
import {GCCCompiler} from './gcc.js';

export class NvcppCompiler extends GCCCompiler {
    protected deviceAsmParser: SassAsmParser;
    protected ptxParser: PTXAsmParser;
    protected cuobjdump: string | undefined;

    static override get key() {
        return 'nvcpp';
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);

        this.cuobjdump = this.compilerProps<string | undefined>(
            'compiler.' + this.compiler.id + '.cuobjdump',
            undefined,
        );

        this.deviceAsmParser = new SassAsmParser(this.compilerProps);
        this.ptxParser = new PTXAsmParser(this.compilerProps);

        this.compiler.supportsDeviceAsmView = true;
    }

    // Passing -gpu=keep without a GPU programming model causes nvc++ to warn on host-only compiles.
    protected shouldKeepDeviceCode(userOptions?: string[]): boolean {
        if (!userOptions || userOptions.length === 0) return false;

        let cuda = false;
        let accEnabled = false;
        let accTarget: 'gpu' | 'host' | 'multicore' = 'gpu';
        let mpGpu = false;
        let stdparEnabled = false;
        let stdparTarget: 'gpu' | 'host' | 'multicore' = 'gpu';
        let hasExplicitKeep = false;

        for (const opt of userOptions) {
            if (opt === '-cuda') {
                cuda = true;
            } else if (opt === '-acc') {
                accEnabled = true;
                accTarget = 'gpu';
            } else if (opt === '-noacc') {
                accEnabled = false;
                accTarget = 'gpu';
            } else if (opt.startsWith('-acc=')) {
                accEnabled = true;
                for (const sub of opt.slice('-acc='.length).split(',')) {
                    if (sub === 'gpu' || sub === 'host' || sub === 'multicore') {
                        accTarget = sub;
                    }
                }
            } else if (opt === '-nomp') {
                mpGpu = false;
            } else if (opt.startsWith('-mp=')) {
                for (const sub of opt.slice('-mp='.length).split(',')) {
                    if (sub === 'gpu') {
                        mpGpu = true;
                    } else if (sub === 'multicore' || sub === 'noomp') {
                        mpGpu = false;
                    }
                }
            } else if (opt === '-stdpar') {
                stdparEnabled = true;
                stdparTarget = 'gpu';
            } else if (opt === '-nostdpar') {
                stdparEnabled = false;
                stdparTarget = 'gpu';
            } else if (opt.startsWith('-stdpar=')) {
                stdparEnabled = true;
                for (const sub of opt.slice('-stdpar='.length).split(',')) {
                    if (sub === 'gpu' || sub === 'host' || sub === 'multicore') {
                        stdparTarget = sub;
                    }
                }
            } else if (opt.startsWith('-gpu=')) {
                for (const sub of opt.slice('-gpu='.length).split(',')) {
                    if (sub === 'keep' || sub === 'nokeep') {
                        hasExplicitKeep = true;
                    }
                }
            }
        }

        const hasGpuModel =
            cuda || (accEnabled && accTarget === 'gpu') || mpGpu || (stdparEnabled && stdparTarget === 'gpu');
        return hasGpuModel && !hasExplicitKeep;
    }

    override optionsForFilter(
        filters: ParseFiltersAndOutputOptions,
        outputFilename: string,
        userOptions?: string[],
    ): string[] {
        const options = super.optionsForFilter(filters, outputFilename, userOptions);
        if (!filters.execute && (!filters.binary || !this.cuobjdump) && this.shouldKeepDeviceCode(userOptions)) {
            options.push('-gpu=keep');
        }
        return options;
    }

    async nvdisasm(outputFilename: string, maxOutput: number) {
        const disasmResult = await this.exec(unwrap(this.compiler.nvdisasm), ['-c', '-g', '-hex', outputFilename], {
            maxOutput,
            customCwd: path.dirname(outputFilename),
        });

        const newResult = {asm: ''};

        if (disasmResult.code === 0) {
            newResult.asm = disasmResult.stdout;
        } else {
            newResult.asm = `<No output: ${path.basename(unwrap(this.compiler.nvdisasm))} returned ${
                disasmResult.code
            }>`;
        }
        return newResult;
    }

    async extractDeviceBinariesFromExecutable(result, compilationInfo: CompilationInfo) {
        if (this.cuobjdump) {
            const execOptions = this.getDefaultExecOptions();
            execOptions.customCwd = result.dirPath;

            if (!result.buildsteps) result.buildsteps = [];

            await this.exec(this.cuobjdump, ['-xelf', 'all', compilationInfo.executableFilename], execOptions);

            // couldn't test this, does this happen?
            await this.exec(this.cuobjdump, ['-xptx', 'all', compilationInfo.executableFilename], execOptions);

            return true;
        }

        return false;
    }

    override async extractDeviceCode(
        result: CompilationResult,
        filters: ParseFiltersAndOutputOptions,
        compilationInfo: CompilationInfo,
    ) {
        const {dirPath} = result;
        const {demangle} = filters;
        const devices = {...result.devices};

        if (filters.binary) {
            await this.extractDeviceBinariesFromExecutable(result, compilationInfo);
        }

        if (dirPath) {
            const files = await fs.readdir(dirPath);
            const maxSize = this.env.ceProps('max-asm-size', 64 * 1024 * 1024);
            await allSettledOrThrow(
                files
                    .filter(f => f.endsWith('.ptx') || f.endsWith('.cubin'))
                    .map(async name => {
                        const type = name.endsWith('.ptx') ? 'PTX' : 'SASS';
                        const {asm} =
                            type === 'PTX'
                                ? {asm: await this.readOutputText(path.join(dirPath, name), 'PTX', maxSize)}
                                : await this.nvdisasm(path.join(dirPath, name), maxSize);
                        const archAndCode = name.split('.').slice(1, -1).join(', ') || '';
                        const nameAndArch = type + (archAndCode ? ` (${archAndCode.toLowerCase()})` : '');
                        const parser = type === 'PTX' ? this.ptxParser : this.deviceAsmParser;
                        Object.assign(devices, {
                            [nameAndArch]: await this.postProcessAsm(
                                {
                                    okToCache: demangle,
                                    ...parser.process(asm, {...filters, binary: type === 'SASS'}),
                                },
                                {...filters, binary: type === 'SASS'},
                            ),
                        });
                    }),
            );
            result.devices = devices;
        }
        return result;
    }
}
