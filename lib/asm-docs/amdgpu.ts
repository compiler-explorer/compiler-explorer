// Copyright (c) 2025, Compiler Explorer Authors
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

import type {AssemblyInstructionInfo} from '../../types/assembly-docs.interfaces.js';
import {BaseAssemblyDocumentationProvider} from './base.js';
import {getAsmOpcode as getCdna1Opcode} from './generated/asm-docs-amd_cdna1.js';
import {getAsmOpcode as getCdna2Opcode} from './generated/asm-docs-amd_cdna2.js';
import {getAsmOpcode as getCdna3Opcode} from './generated/asm-docs-amd_cdna3.js';
import {getAsmOpcode as getCdna4Opcode} from './generated/asm-docs-amd_cdna4.js';
import {getAsmOpcode as getCdna5Opcode} from './generated/asm-docs-amd_cdna5.js';
import {getAsmOpcode as getRdna1Opcode} from './generated/asm-docs-amd_rdna1.js';
import {getAsmOpcode as getRdna2Opcode} from './generated/asm-docs-amd_rdna2.js';
import {getAsmOpcode as getRdna3Opcode} from './generated/asm-docs-amd_rdna3.js';
import {getAsmOpcode as getRdna35Opcode} from './generated/asm-docs-amd_rdna3_5.js';
import {getAsmOpcode as getRdna4Opcode} from './generated/asm-docs-amd_rdna4.js';

type AsmOpcodeGetter = (opcode: string) => AssemblyInstructionInfo | undefined;

function makeAmdGpuProvider(key: string, getAsmOpcode: AsmOpcodeGetter) {
    return class extends BaseAssemblyDocumentationProvider {
        public static get key() {
            return key;
        }

        public override getInstructionInformation(instruction: string): AssemblyInstructionInfo | null {
            return getAsmOpcode(instruction.toLowerCase()) || null;
        }
    };
}

export const CDNA1DocumentationProvider = makeAmdGpuProvider('amd_cdna1', getCdna1Opcode);
export const CDNA2DocumentationProvider = makeAmdGpuProvider('amd_cdna2', getCdna2Opcode);
export const CDNA3DocumentationProvider = makeAmdGpuProvider('amd_cdna3', getCdna3Opcode);
export const CDNA4DocumentationProvider = makeAmdGpuProvider('amd_cdna4', getCdna4Opcode);
export const CDNA5DocumentationProvider = makeAmdGpuProvider('amd_cdna5', getCdna5Opcode);
export const RDNA1DocumentationProvider = makeAmdGpuProvider('amd_rdna1', getRdna1Opcode);
export const RDNA2DocumentationProvider = makeAmdGpuProvider('amd_rdna2', getRdna2Opcode);
export const RDNA3DocumentationProvider = makeAmdGpuProvider('amd_rdna3', getRdna3Opcode);
export const RDNA35DocumentationProvider = makeAmdGpuProvider('amd_rdna3_5', getRdna35Opcode);
export const RDNA4DocumentationProvider = makeAmdGpuProvider('amd_rdna4', getRdna4Opcode);
