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

import {makeDocumentationProvider} from './base.js';
import {getAsmOpcode as get65c816Opcode} from './generated/asm-docs-65c816.js';
import {getAsmOpcode as get6502Opcode} from './generated/asm-docs-6502.js';
import {getAsmOpcode as getAvrOpcode} from './generated/asm-docs-avr.js';
import {getAsmOpcode as getEvmOpcode} from './generated/asm-docs-evm.js';
import {getAsmOpcode as getJavaOpcode} from './generated/asm-docs-java.js';
import {getAsmOpcode as getLlvmOpcode} from './generated/asm-docs-llvm.js';
import {getAsmOpcode as getPerlOpcode} from './generated/asm-docs-perl.js';
import {getAsmOpcode as getPowerOpcode} from './generated/asm-docs-power.js';
import {getAsmOpcode as getPtxOpcode} from './generated/asm-docs-ptx.js';
import {getAsmOpcode as getPythonOpcode} from './generated/asm-docs-python.js';
import {getAsmOpcode as getRiscv32Opcode} from './generated/asm-docs-riscv32.js';
import {getAsmOpcode as getRiscv64Opcode} from './generated/asm-docs-riscv64.js';
import {getAsmOpcode as getSassOpcode} from './generated/asm-docs-sass.js';

export const AvrDocumentationProvider = makeDocumentationProvider('avr', getAvrOpcode);
export const EvmDocumentationProvider = makeDocumentationProvider('evm', getEvmOpcode);
export const JavaDocumentationProvider = makeDocumentationProvider('java', getJavaOpcode);
export const LLVMDocumentationProvider = makeDocumentationProvider('llvm', getLlvmOpcode);
export const Mos6502DocumentationProvider = makeDocumentationProvider('6502', get6502Opcode);
export const PerlDocumentationProvider = makeDocumentationProvider('perl', getPerlOpcode);
export const PowerDocumentationProvider = makeDocumentationProvider('powerpc', getPowerOpcode);
export const PTXDocumentationProvider = makeDocumentationProvider('ptx', opcode => getPtxOpcode(opcode.toLowerCase()));
export const PythonDocumentationProvider = makeDocumentationProvider('python', getPythonOpcode);
export const Riscv32DocumentationProvider = makeDocumentationProvider('riscv32', getRiscv32Opcode);
export const Riscv64DocumentationProvider = makeDocumentationProvider('riscv64', getRiscv64Opcode);
export const SASSDocumentationProvider = makeDocumentationProvider('sass', opcode =>
    getSassOpcode(opcode.toUpperCase()),
);
export const WDC65c816DocumentationProvider = makeDocumentationProvider('wdc65c816', get65c816Opcode);
