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
import os from 'node:os';
import Path from 'node:path';

import {afterEach, beforeEach, describe, expect, it} from 'vitest';

import {ScaleNvccAMDCompiler, ScaleNvccNvidiaCompiler} from '../../lib/compilers/index.js';
import {makeCompilationEnvironment} from '../utils.js';

describe('SCALE nvcc', () => {
    const env = makeCompilationEnvironment({languages: {cuda: {id: 'cuda'}}});
    const info = {
        exe: 'nvcc',
        remote: true,
        lang: 'cuda',
        ldPath: [],
        ptxas: 'ptxas',
        nvdisasm: 'nvdisasm',
        llvmDisassembler: 'llvm-dis',
    };
    const nvidiaDevice = 'example-cuda-nvptx64-nvidia-cuda-sm_75';
    const amdDevice = 'example-cuda-amdgcn-amd-amdhsa-scale-gfx1100';

    let dirPath: string;
    beforeEach(async () => {
        dirPath = await fs.mkdtemp(Path.join(os.tmpdir(), 'ce-scale-'));
    });
    afterEach(async () => {
        await fs.rm(dirPath, {recursive: true, force: true});
    });

    const write = (name: string, contents: string) => fs.writeFile(Path.join(dirPath, name), contents);

    function make(Compiler: typeof ScaleNvccAMDCompiler | typeof ScaleNvccNvidiaCompiler) {
        const compiler = new Compiler(info as any, env);
        (compiler as any).exec = async (exe: string, args: string[]) => {
            if (exe === 'llvm-dis') await fs.writeFile(args[0].replace(/\.bc$/, '.ll'), 'define void @kernel() {\n}\n');
            return {code: 0, stdout: exe === 'nvdisasm' ? 'MOV R1, R2 ;\n' : '', stderr: ''};
        };
        return compiler;
    }

    const devicesOf = async (compiler: ReturnType<typeof make>) => {
        const {devices} = await compiler.extractDeviceCode({dirPath} as any, {}, {} as any);
        return Object.fromEntries(
            Object.entries(devices!).map(([name, {asm}]) => [name, (asm as any[]).map(line => line.text).join('\n')]),
        );
    };

    it('takes the assembly that is not for a device as the host assembly', async () => {
        await write('example.s', 'main:\n');
        await write(`${nvidiaDevice}.s`, '.version 7.0\n');
        const [result] = await make(ScaleNvccNvidiaCompiler).postProcess({dirPath}, Path.join(dirPath, 'output.s'), {});
        expect(result.asm).toEqual('main:\n');
    });

    it('shows PTX, SASS and LLVM IR for an NVIDIA device', async () => {
        await write(`${nvidiaDevice}.s`, '.version 7.0\n');
        await write(`${nvidiaDevice}.bc`, '');
        const devices = await devicesOf(make(ScaleNvccNvidiaCompiler));
        expect(Object.keys(devices).sort()).toEqual(['Device LLVM IR (sm_75)', 'PTX (sm_75)', 'SASS (sm_75)']);
        expect(devices['PTX (sm_75)']).toContain('.version 7.0');
        expect(devices['Device LLVM IR (sm_75)']).toContain('@kernel');
    });

    it('still shows the rest when one AMD device file cannot be read', async () => {
        await fs.symlink('missing', Path.join(dirPath, `${amdDevice}.s`));
        await write(`${amdDevice}.bc`, '');
        await write('example-cuda-amdgcn-amd-amdhsa-scale-gfx90a.s', 's_endpgm\n');
        const devices = await devicesOf(make(ScaleNvccAMDCompiler));
        expect(Object.keys(devices).sort()).toEqual(['AMDGPU (gfx90a)', 'Device LLVM IR (gfx1100)']);
    });
});
