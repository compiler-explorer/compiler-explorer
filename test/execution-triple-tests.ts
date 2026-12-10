// Copyright (c) 2024, Compiler Explorer Authors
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

import {execFileSync} from 'node:child_process';
import fs from 'node:fs/promises';
import path from 'node:path';

import {afterEach, describe, expect, it} from 'vitest';

import {BinaryInfoLinux} from '../lib/binaries/binary-utils.js';
import {BaseExecutionTriple, ExecutionSpecialty} from '../lib/execution/base-execution-triple.js';
import {RemoteExecutionQuery} from '../lib/execution/execution-query.js';
import {
    getExecutionTriplesForCurrentHost,
    initHostSpecialties,
    matchesCurrentHost,
    parseSpecialtyProperty,
} from '../lib/execution/execution-triple.js';
import {PropertyGetter} from '../lib/properties.interfaces.js';
import {ExecutableExecutionOptions, RuntimeToolType} from '../types/execution/execution.interfaces.js';
import {newTempDir} from './utils.js';

function propsWith(values: Record<string, string>): PropertyGetter {
    return ((key: string, defaultValue?: unknown) => values[key] ?? defaultValue) as PropertyGetter;
}

function tripleFor(text: string) {
    const triple = new BaseExecutionTriple();
    triple.parse(text);
    return triple;
}

/** A triple this machine could run but for its specialty, whatever the machine running the tests. */
function onThisHost(specialty: ExecutionSpecialty) {
    const triple = getExecutionTriplesForCurrentHost()[0];
    triple.specialty = specialty;
    return triple;
}

const benchmarkRun: ExecutableExecutionOptions = {
    args: [],
    stdin: '',
    ldPath: [],
    env: {},
    runtimeTools: [{name: RuntimeToolType.googlebenchmark, options: []}],
};
const plainRun: ExecutableExecutionOptions = {args: [], stdin: '', ldPath: [], env: {}};

describe('Host execution specialty', () => {
    afterEach(() => {
        initHostSpecialties(propsWith({}));
    });

    it('reads a specialty from a property, and refuses one it does not know', () => {
        expect(parseSpecialtyProperty('p', '')).toBeUndefined();
        expect(parseSpecialtyProperty('p', 'nvgpu')).toEqual(ExecutionSpecialty.nvgpu);
        expect(() => parseSpecialtyProperty('p', 'nvpgu')).toThrow('p=nvpgu is not an execution specialty');
    });

    it('is whatever the host is configured as, and can still run plain CPU work', () => {
        initHostSpecialties(propsWith({'execqueue.host_specialty': 'nvgpu'}));
        expect(getExecutionTriplesForCurrentHost()[0].specialty).toEqual(ExecutionSpecialty.nvgpu);
        expect(matchesCurrentHost(onThisHost(ExecutionSpecialty.nvgpu))).toBe(true);
        expect(matchesCurrentHost(onThisHost(ExecutionSpecialty.cpu))).toBe(true);
        expect(matchesCurrentHost(onThisHost(ExecutionSpecialty.amdgpu))).toBe(false);
    });

    it('is plain CPU when nothing is configured', () => {
        initHostSpecialties(propsWith({'execqueue.host_specialty': 'nvgpu'}));
        initHostSpecialties(propsWith({}));
        expect(matchesCurrentHost(onThisHost(ExecutionSpecialty.nvgpu))).toBe(false);
        expect(matchesCurrentHost(onThisHost(ExecutionSpecialty.cpu))).toBe(true);
    });
});

describe('Benchmark routing', () => {
    it('parses the profile specialty', () => {
        expect(tripleFor('amd64-linux-profile').specialty).toEqual(ExecutionSpecialty.profile);
    });

    it('sends benchmarks to the configured specialty and nothing else', () => {
        const props = propsWith({'execqueue.benchmark_specialty': 'profile'});
        expect(RemoteExecutionQuery.benchmarkSpecialty(props, benchmarkRun)).toEqual(ExecutionSpecialty.profile);
        expect(RemoteExecutionQuery.benchmarkSpecialty(props, plainRun)).toBeUndefined();
    });

    it('routes amd64 and x86 benchmarks to the benchmark hosts', () => {
        for (const built of ['amd64-linux-cpu', 'x86-linux-cpu']) {
            const triple = tripleFor(built);
            RemoteExecutionQuery.routeBenchmark(triple, ExecutionSpecialty.profile);
            expect(triple.toString()).toEqual('amd64-linux-profile');
        }
    });

    it('leaves benchmarks the benchmark hosts cannot run where they were going', () => {
        for (const built of ['aarch64-linux-cpu', 'amd64-linux-nvgpu', 'amd64-win32-cpu', 'amd64-darwin-cpu']) {
            const triple = tripleFor(built);
            RemoteExecutionQuery.routeBenchmark(triple, ExecutionSpecialty.profile);
            expect(triple.toString()).toEqual(built);
        }
        const unrouted = tripleFor('amd64-linux-cpu');
        RemoteExecutionQuery.routeBenchmark(unrouted, undefined);
        expect(unrouted.toString()).toEqual('amd64-linux-cpu');
    });

    it('refuses an unknown benchmark specialty', () => {
        const props = propsWith({'execqueue.benchmark_specialty': 'proflie'});
        expect(() => RemoteExecutionQuery.configuredBenchmarkSpecialty(props)).toThrow(
            'execqueue.benchmark_specialty=proflie is not an execution specialty',
        );
    });

    it('leaves benchmarks alone when no specialty is configured', () => {
        expect(RemoteExecutionQuery.benchmarkSpecialty(propsWith({}), benchmarkRun)).toBeUndefined();
    });
});

describe('Execution triple utils', () => {
    it('default always matches', () => {
        const triples: BaseExecutionTriple[] = getExecutionTriplesForCurrentHost();
        expect(matchesCurrentHost(triples[0])).toEqual(true);
    });
    it('can parse a thing', () => {
        const triple = new BaseExecutionTriple();
        triple.parse('aarch64-linux-cpu');
        expect(triple.instructionSet).toEqual('aarch64');
        expect(triple.os).toEqual('linux');
        expect(triple.specialty).toEqual(ExecutionSpecialty.cpu);
    });
    it('would parse nvgpu', () => {
        const triple = new BaseExecutionTriple();
        triple.parse('amd64-linux-nvgpu');
        expect(triple.instructionSet).toEqual('amd64');
        expect(triple.os).toEqual('linux');
        expect(triple.specialty).toEqual(ExecutionSpecialty.nvgpu);
    });
    it('recognizes aarch64', () => {
        const info = BinaryInfoLinux.parseFileInfo(
            'ELF 64-bit LSB pie executable, ARM aarch64, version 1 (SYSV), dynamically linked, interpreter /lib/ld-linux-aarch64.so.1, for GNU/Linux 5.17.0, with debug_info, not stripped',
        );
        expect(info?.instructionSet).toEqual('aarch64');
        expect(info?.os).toEqual('linux');
    });
    it('recognizes arm32', () => {
        const info = BinaryInfoLinux.parseFileInfo(
            'ELF 32-bit LSB executable, ARM, EABI5 version 1 (GNU/Linux), dynamically linked, interpreter /lib/ld-linux-armhf.so.3, for GNU/Linux 4.4.255, with debug_info, not stripped',
        );
        expect(info?.instructionSet).toEqual('arm32');
        expect(info?.os).toEqual('linux');
    });
    it('recognizes lin64', () => {
        const info = BinaryInfoLinux.parseFileInfo(
            'ELF 64-bit LSB executable, x86-64, version 1 (GNU/Linux), dynamically linked, interpreter /lib64/ld-linux-x86-64.so.2, BuildID[sha1]=9def7a0f68cf33177d0d8566b152af24d9ec1ac4, for GNU/Linux 3.2.0, stripped',
        );
        expect(info?.instructionSet).toEqual('amd64');
        expect(info?.os).toEqual('linux');
    });
    it('recognizes win64', () => {
        const info = BinaryInfoLinux.parseFileInfo(
            'PE32+ executable (DLL) (console) x86-64 (stripped to external PDB), for MS Windows, 12 sections',
        );
        expect(info?.instructionSet).toEqual('amd64');
        expect(info?.os).toEqual('win32');
    });
    it('recognizes win alternatives', () => {
        const filteredLine = BinaryInfoLinux.removeComments(
            'PE32+ executable (DLL) (console) Aarch64 (stripped to external PDB)',
        );
        expect(filteredLine).toEqual('PE32+ executable   Aarch64');

        const info = BinaryInfoLinux.parseFileInfo(
            'PE32+ executable (DLL) (console) Aarch64 (stripped to external PDB), for MS Windows, 12 sections',
        );
        expect(info?.instructionSet).toEqual('aarch64');
        expect(info?.os).toEqual('win32');
    });
    it('recognizes win32', () => {
        const info = BinaryInfoLinux.parseFileInfo('PE32 executable (GUI) Intel 80386, for MS Windows, 4 sections');
        expect(info?.instructionSet).toEqual('x86');
        expect(info?.os).toEqual('win32');
    });
    it('recognizes avr', () => {
        const info = BinaryInfoLinux.parseFileInfo(
            'ELF 32-bit LSB executable, Atmel AVR 8-bit, version 1 (SYSV), statically linked, with debug_info, not stripped',
        );
        expect(info?.instructionSet).toEqual('avr');
        expect(info?.os).toEqual('linux');
    });
    it('recognizes 32-bit Intel for file >= v5.46', () => {
        const info = BinaryInfoLinux.parseFileInfo(
            'ELF 32-bit LSB executable, Intel i386, version 1 (SYSV), dynamically linked, interpreter /lib/ld-linux.so.2, BuildID[sha1]=936152b4351a49d381553a593f68286e1069435f, for GNU/Linux 4.4.0, not stripped',
        );
        expect(info?.instructionSet).toEqual('x86');
        expect(info?.os).toEqual('linux');
    });
    it.each([
        ['Mach-O 64-bit arm64 executable, flags:<NOUNDEFS|DYLDLINK|TWOLEVEL|PIE>', 'aarch64'],
        ['Mach-O 64-bit arm64e 00) executable, flags:<NOUNDEFS|DYLDLINK|TWOLEVEL|PIE>', 'aarch64'],
        ['Mach-O 64-bit x86_64 executable, flags:<NOUNDEFS|DYLDLINK|TWOLEVEL|PIE>', 'amd64'],
        ['Mach-O i386 executable, flags:<NOUNDEFS|DYLDLINK|TWOLEVEL>', 'x86'],
    ])('recognizes the architecture of %s', (output, instructionSet) => {
        const info = BinaryInfoLinux.parseFileInfo(output);
        expect(info?.instructionSet).toEqual(instructionSet);
        expect(info?.os).toEqual('darwin');
    });
    it.each([
        'ELF 64-bit LSB executable, NVIDIA CUDA architecture, version 1',
        'ELF 64-bit LSB executable, NVIDIA CUDA architecture,, version 1 (SYSV)',
    ])('recognizes a cubin, which nothing can run, from %s', output => {
        expect(BinaryInfoLinux.parseFileInfo(output)?.instructionSet).toEqual('sass');
        initHostSpecialties(propsWith({'execqueue.host_specialty': 'nvgpu'}));
        try {
            const cubin = onThisHost(ExecutionSpecialty.nvgpu);
            cubin.instructionSet = 'sass';
            expect(matchesCurrentHost(cubin)).toBe(false);
        } finally {
            initHostSpecialties(propsWith({}));
        }
    });
});

describe('Fatbin detection', () => {
    // The start of what nvcc -fatbin writes
    const fatbinHeader = Buffer.from([0x50, 0xed, 0x55, 0xba, 0x01, 0x00, 0x10, 0x00, 0x80, 0x0c, 0x00, 0x00]);

    async function writeTemp(name: string, contents: Buffer | string) {
        const filepath = path.join(newTempDir(), name);
        await fs.writeFile(filepath, contents);
        return filepath;
    }

    it('recognizes a fatbin by its magic, and nothing else', () => {
        expect(BinaryInfoLinux.isFatbin(fatbinHeader)).toBe(true);
        expect(BinaryInfoLinux.isFatbin(Buffer.from([0xba, 0x55, 0xed, 0x50]))).toBe(false);
        expect(BinaryInfoLinux.isFatbin(Buffer.from([0x7f, 0x45, 0x4c, 0x46]))).toBe(false);
        expect(BinaryInfoLinux.isFatbin(fatbinHeader.subarray(0, 3))).toBe(false);
        expect(BinaryInfoLinux.isFatbin(Buffer.alloc(0))).toBe(false);
    });

    // `file` calls a fatbin `data`; on Windows `file` isn't used at all
    it.skipIf(process.platform === 'win32')('gives a fatbin the instruction set nothing runs', async () => {
        const info = await BinaryInfoLinux.readFile(await writeTemp('output.s', fatbinHeader));
        expect(info).toEqual({os: 'linux', instructionSet: 'sass'});
    });

    it.skipIf(process.platform === 'win32')('still knows nothing of other output `file` cannot place', async () => {
        expect(await BinaryInfoLinux.readFile(await writeTemp('output.s', Buffer.from([1, 2, 3, 4, 5])))).toBe(
            undefined,
        );
        expect(await BinaryInfoLinux.readFile(await writeTemp('output.s', 'echo hello\n'))).toBe(undefined);
        expect(await BinaryInfoLinux.readFile(path.join(newTempDir(), 'missing'))).toBe(undefined);
    });

    it.skipIf(process.platform === 'win32')('does not wait for a writer when the output is a FIFO', async () => {
        const fifo = path.join(newTempDir(), 'output.s');
        execFileSync('mkfifo', [fifo]);
        expect(await BinaryInfoLinux.readFile(fifo)).toBe(undefined);
    });
});
