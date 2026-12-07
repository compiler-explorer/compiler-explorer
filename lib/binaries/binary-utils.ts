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

import fs from 'node:fs/promises';
import os from 'node:os';

import {InstructionSet} from '../../types/instructionsets.js';
import {executeDirect} from '../exec.js';
import {logger} from '../logger.js';

export enum OSType {
    linux = 'linux',
    windows = 'win32',
    osx = 'darwin',
}

export type BinaryInfo = {
    instructionSet: InstructionSet;
    os: OSType;
};

export class BinaryInfoLinux {
    private static readonly fatbinMagic = 0xba55ed50;

    static getInstructionSetForArchText(value: string): InstructionSet {
        // Some versions of `file` print a comma of their own after an architecture, giving `NVIDIA CUDA architecture,,`
        switch (value.replace(/,+$/, '')) {
            case 'x86-64':
            case 'x86_64': {
                return 'amd64';
            }
            case 'intel 80386': {
                return 'x86';
            }
            case 'intel i386': {
                return 'x86';
            }
            case '80386':
            case 'i386': {
                return 'x86';
            }
            case 'arm aarch64': {
                return 'aarch64';
            }
            case 'aarch64': {
                return 'aarch64';
            }
            case 'arm': {
                return 'arm32';
            }
            case 'arm64':
            case 'arm64e': {
                return 'aarch64';
            }
            case 'atmel avr 8-bit': {
                return 'avr';
            }
            case 'ucb risc-v': {
                return 'riscv64';
            }
            case '64-bit powerpc or cisco 7500': {
                return 'powerpc';
            }
            case 'powerpc or cisco 4500': {
                return 'powerpc';
            }
            case 'mips': {
                return 'mips';
            }
            case 'loongarch': {
                return 'loongarch';
            }
            case 'nvidia cuda architecture': {
                // A cubin, as built by nvcc -cubin or clang --cuda-device-only: GPU code alone, with no host code that
                // could launch it, so nowhere can run it. A host executable carrying GPU code reports the host's
                // architecture instead.
                return 'sass';
            }
            default: {
                logger.error(`Unknown architecture text: ${value}`);
                return 'amd64';
            }
        }
    }

    static removeComments(value: string): string {
        let filtered = '';
        let inComment = false;
        for (const c of value) {
            if (!inComment && c === '(') {
                inComment = true;
            } else if (inComment && c === ')') {
                inComment = false;
            } else if (!inComment) {
                filtered += c;
            }
        }
        return filtered.trim();
    }

    static parseFileInfo(output: string): BinaryInfo | undefined {
        const csv: string[] = output.split(', ').map(val => val.trim().toLowerCase());
        const isElf = csv[0].startsWith('elf');
        const isPE = csv[0].startsWith('pe32');
        const isMachO = csv[0].startsWith('mach-o');
        if (isElf) {
            return {
                os: OSType.linux,
                instructionSet: BinaryInfoLinux.getInstructionSetForArchText(csv[1]),
            };
        }
        if (isPE) {
            const filteredLine = BinaryInfoLinux.removeComments(csv[0]);
            const lastWordPos = filteredLine.lastIndexOf(' ');
            const lastWord = filteredLine.substring(lastWordPos + 1);

            return {
                os: OSType.windows,
                instructionSet: BinaryInfoLinux.getInstructionSetForArchText(lastWord),
            };
        }
        if (isMachO) {
            // a thin binary reads `Mach-O [64-bit] <arch> <filetype>`
            const words = csv[0].split(' ');
            const arch = /^\d+-bit$/.test(words[1]) ? words[2] : words[1];
            return {
                os: OSType.osx,
                instructionSet: BinaryInfoLinux.getInstructionSetForArchText(arch),
            };
        }

        return undefined;
    }

    static async readFile(filepath: string, instructionSetHint?: InstructionSet): Promise<BinaryInfo | undefined> {
        if (os.platform() === 'win32') {
            return {
                os: OSType.windows,
                instructionSet: instructionSetHint || 'amd64',
            };
        }
        const info = await executeDirect('/usr/bin/file', ['-b', filepath], {});
        if (info.code !== 0) return undefined;
        const parsed = BinaryInfoLinux.parseFileInfo(info.stdout);
        if (parsed) return parsed;
        if (BinaryInfoLinux.isFatbin(await BinaryInfoLinux.readHeader(filepath, 4))) {
            // A fatbin, as built by nvcc -fatbin, which `file` calls `data`: GPU code alone, like a cubin, so it gets
            // the cubin's instruction set and nowhere runs it. It may hold PTX as well as SASS, which changes nothing.
            return {os: OSType.linux, instructionSet: 'sass'};
        }
        return undefined;
    }

    static isFatbin(header: Buffer): boolean {
        return header.length >= 4 && header.readUInt32LE(0) === BinaryInfoLinux.fatbinMagic;
    }

    // `file` exits 0 for whatever it finds at the path, a FIFO or nothing at all included, so anything but a readable
    // regular file must land here too, and gives no header. O_NONBLOCK stops opening a FIFO waiting for a writer.
    private static async readHeader(filepath: string, length: number): Promise<Buffer> {
        try {
            const file = await fs.open(filepath, fs.constants.O_RDONLY | fs.constants.O_NONBLOCK);
            try {
                if (!(await file.stat()).isFile()) return Buffer.alloc(0);
                const {buffer, bytesRead} = await file.read(Buffer.alloc(length), 0, length, 0);
                return buffer.subarray(0, bytesRead);
            } finally {
                await file.close();
            }
        } catch {
            return Buffer.alloc(0);
        }
    }
}
