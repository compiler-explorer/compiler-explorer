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

import Path from 'node:path';

import type {CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {getAmdGpuInstructionSet} from '../instructionsets.js';
import {logger} from '../logger.js';
import {AmdgpuAsmParser} from '../parsers/asm-parser-amdgpu.js';
import {ScaleNvccCompiler} from './scale-nvcc.js';

export class ScaleNvccAMDCompiler extends ScaleNvccCompiler {
    static override get key() {
        return 'scale-nvcc-amd';
    }

    protected override readonly deviceFileRe = /-cuda-amdgcn-amd-amdhsa-scale-(gfx[^./]+)\.(?:s|bc)$/;
    private readonly amdgpuAsmParser = new AmdgpuAsmParser();

    protected override async processDeviceFile(
        name: string,
        arch: string,
        dirPath: string,
        filters: ParseFiltersAndOutputOptions,
        devices: Record<string, CompilationResult>,
    ): Promise<void> {
        try {
            await super.processDeviceFile(name, arch, dirPath, filters, devices);
        } catch (err) {
            // Never let a single device's failure take down the whole result.
            logger.error('[processDeviceFile]: exception processing', name, err);
        }
    }

    protected override async processDeviceAsmFile(
        name: string,
        arch: string,
        dirPath: string,
        filters: ParseFiltersAndOutputOptions,
        devices: Record<string, CompilationResult>,
    ): Promise<void> {
        const asm = await this.readOutputText(Path.join(dirPath, name), 'AMDGPU assembly');
        const asmFilters = {...filters, binary: false};
        const processed = await this.demangleDeviceAsm(this.amdgpuAsmParser.process(asm, asmFilters), asmFilters);
        // Lets the device view find the right asm docs; the label alone is not
        // a valid instruction set. The .bc devices show LLVM IR, so are skipped.
        const instructionSet = getAmdGpuInstructionSet(arch);
        Object.assign(devices, {
            [`AMDGPU (${arch.toLowerCase()})`]: instructionSet ? {...processed, instructionSet} : processed,
        });
    }
}
