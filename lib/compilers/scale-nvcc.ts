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
import Path from 'node:path';

import type {ParsedAsmResult} from '../../types/asmresult/asmresult.interfaces.js';
import type {CompilationInfo, CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {allSettledOrThrow} from '../utils.js';
import {NvccCompiler} from './nvcc.js';

/**
 * SCALE's nvcc: takes the same options as NVIDIA's, but names the files it keeps the way clang does. Each kind of GPU
 * it can target has its own subclass.
 */
export abstract class ScaleNvccCompiler extends NvccCompiler {
    /** Matches the files kept for a GPU, assembly (`.s`) or LLVM bitcode (`.bc`), and captures the GPU's name. */
    protected abstract readonly deviceFileRe: RegExp;

    /** Adds what should be shown for a GPU's assembly file to `devices`. */
    protected abstract processDeviceAsmFile(
        name: string,
        arch: string,
        dirPath: string,
        filters: ParseFiltersAndOutputOptions,
        devices: Record<string, CompilationResult>,
    ): Promise<void>;

    // TEMP: no `-o`, as scale can't combine it with `-Xcompiler=-S`. It then names its output after the source file
    // instead of a predictable `output.s`, so postProcess() has to go looking for it.
    override optionsForFilter(filters: ParseFiltersAndOutputOptions, outputFilename: string) {
        const opts = ['-g', '-lineinfo', '--keep-device-functions'];
        if (!filters.execute) {
            opts.push('-keep', '-keep-dir', Path.dirname(outputFilename));
            if (!filters.binary) {
                opts.push('-Xcompiler=-S');
            }
        }
        return opts;
    }

    // Temp workaround since -o -S does not work in scale-1.7.1
    // Side effect: it works only if one host assembly file is present.
    // will be cleaned when scale's bug is fixed
    private async findHostAsmFile(dirPath: string): Promise<string | null> {
        try {
            const files = await fs.readdir(dirPath);
            const hostFiles = files.filter(f => f.endsWith('.s') && !this.deviceFileRe.test(f));
            return hostFiles.length === 1 ? Path.join(dirPath, hostFiles[0]) : null;
        } catch {
            return null;
        }
    }

    override async postProcess(result, outputFilename: string, filters: ParseFiltersAndOutputOptions) {
        // TEMP (scale support): outputFilename as originally computed may not
        // exist since we no longer pass `-o`. Try to recover the real file.
        if (!filters.binary && result.dirPath) {
            try {
                await fs.stat(outputFilename);
            } catch {
                const hostAsm = await this.findHostAsmFile(result.dirPath);
                if (hostAsm) {
                    try {
                        result.asmSize = (await fs.stat(hostAsm)).size;
                    } catch {
                        // leave asmSize as-is; nvcc's postProcess reports "no output" below
                    }
                    outputFilename = hostAsm;
                }
            }
        }
        return super.postProcess(result, outputFilename, filters);
    }

    protected async demangleDeviceAsm(asm: ParsedAsmResult, filters: ParseFiltersAndOutputOptions) {
        return this.postProcessAsm({okToCache: !!filters.demangle, ...asm}, filters);
    }

    private async disassembleBitcode(name: string, dirPath: string): Promise<string> {
        const {llvmDisassembler} = this.compiler;
        if (!llvmDisassembler) return '<error: no llvm-dis found to disassemble bitcode>';
        try {
            const {code} = await this.exec(llvmDisassembler, [Path.join(dirPath, name)], {customCwd: dirPath});
            if (code !== 0) return `<llvm-dis failed with code ${code}>`;
            return await this.readOutputText(Path.join(dirPath, `${Path.basename(name, '.bc')}.ll`), 'LLVM IR');
        } catch (err) {
            return `<llvm-dis failed: ${err}>`;
        }
    }

    private async processDeviceBitcodeFile(
        name: string,
        arch: string,
        dirPath: string,
        filters: ParseFiltersAndOutputOptions,
        devices: Record<string, CompilationResult>,
    ): Promise<void> {
        //Tune the display of llvmir here !
        const ir = await this.llvmIr.process(await this.disassembleBitcode(name, dirPath), {
            demangle: !!filters.demangle,
            filterDebugInfo: false,
            filterIRMetadata: false,
            filterAttributes: false,
            filterComments: false,
        });
        Object.assign(devices, {
            [`Device LLVM IR (${arch.toLowerCase()})`]: await this.demangleDeviceAsm(ir, {...filters, binary: false}),
        });
    }

    protected async processDeviceFile(
        name: string,
        arch: string,
        dirPath: string,
        filters: ParseFiltersAndOutputOptions,
        devices: Record<string, CompilationResult>,
    ): Promise<void> {
        if (name.endsWith('.s')) return this.processDeviceAsmFile(name, arch, dirPath, filters, devices);
        return this.processDeviceBitcodeFile(name, arch, dirPath, filters, devices);
    }

    override async extractDeviceCode(
        result: CompilationResult,
        filters: ParseFiltersAndOutputOptions,
        compilationInfo: CompilationInfo,
    ) {
        const {dirPath} = result;
        if (dirPath) {
            const devices: Record<string, CompilationResult> = {...result.devices};
            const files = await fs.readdir(dirPath);
            await allSettledOrThrow(
                files.flatMap(name => {
                    const arch = name.match(this.deviceFileRe)?.[1];
                    return arch ? [this.processDeviceFile(name, arch, dirPath, filters, devices)] : [];
                }),
            );
            result.devices = devices;
        }
        return result;
    }
}
