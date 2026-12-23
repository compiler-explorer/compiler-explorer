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

import type {ParsedAsmResult} from '../../types/asmresult/asmresult.interfaces.js';
import type {UnprocessedExecResult} from '../../types/execution/execution.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {unwrap} from '../assert.js';
import {logger} from '../logger.js';
import {ScaleNvccCompiler} from './scale-nvcc.js';

export class ScaleNvccNvidiaCompiler extends ScaleNvccCompiler {
    static override get key() {
        return 'scale-nvcc-nvidia';
    }

    protected override readonly deviceFileRe = /-cuda-nvptx64-nvidia-cuda-([^./]+)\.(?:s|bc)$/;

    /**
     * Shows a device's assembly, which is PTX, as `PTX (<arch>)`, then pipes it through ptxas -> nvdisasm to also
     * show the machine code as `SASS (<arch>)`.
     */
    protected override async processDeviceAsmFile(
        name: string,
        arch: string,
        dirPath: string,
        filters: ParseFiltersAndOutputOptions,
    ): Promise<Record<string, ParsedAsmResult>> {
        const {ptxas, nvdisasm} = this.compiler;
        const ptx = await this.readOutputText(Path.join(dirPath, name), 'PTX');
        const ptxFilters = {...filters, binary: false};
        const devices: Record<string, ParsedAsmResult> = {
            [`PTX (${arch.toLowerCase()})`]: await this.demangleDeviceAsm(
                this.ptxParser.process(ptx, ptxFilters),
                ptxFilters,
            ),
        };

        const cubinPath = Path.join(dirPath, `${Path.basename(name, '.s')}.cubin`);
        const execOptions = {customCwd: dirPath};
        let disassembled: UnprocessedExecResult;
        try {
            const assembled = await this.exec(unwrap(ptxas), ['-arch', arch, name, '-o', cubinPath], execOptions);
            if (assembled.code !== 0) return devices;
            // Not nvcc's nvdisasm(), which would take scale's version number for a CUDA version too old for -hex.
            disassembled = await this.exec(unwrap(nvdisasm), [cubinPath, '-c', '-g', '-hex'], execOptions);
        } catch (err) {
            logger.error('[processDeviceAsmFile]: exception running ptxas or nvdisasm for', name, err);
            return devices;
        }
        const sass =
            disassembled.code === 0
                ? this.postProcessObjdumpOutput(disassembled.stdout)
                : `<nvdisasm failed with code ${disassembled.code}>`;

        const sassFilters = {...filters, binary: true};
        devices[`SASS (${arch.toLowerCase()})`] = await this.demangleDeviceAsm(
            this.deviceAsmParser.process(sass, sassFilters),
            sassFilters,
        );
        return devices;
    }
}
