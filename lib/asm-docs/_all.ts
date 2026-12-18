// Copyright (c) 2021, Compiler Explorer Authors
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

export {Amd64DocumentationProvider} from './amd64.js';
export {
    CDNA1DocumentationProvider,
    CDNA2DocumentationProvider,
    CDNA3DocumentationProvider,
    CDNA4DocumentationProvider,
    CDNA5DocumentationProvider,
    RDNA1DocumentationProvider,
    RDNA2DocumentationProvider,
    RDNA3DocumentationProvider,
    RDNA4DocumentationProvider,
    RDNA35DocumentationProvider,
} from './amdgpu.js';
export {Arm32DocumentationProvider, ArmArch64DocumentationProvider} from './arm.js';
export {AvrDocumentationProvider} from './avr.js';
export {EvmDocumentationProvider} from './evm.js';
export {JavaDocumentationProvider} from './java.js';
export {LLVMDocumentationProvider} from './llvm.js';
export {Mos6502DocumentationProvider} from './mos6502.js';
export {PerlDocumentationProvider} from './perl.js';
export {PowerDocumentationProvider} from './power.js';
export {PTXDocumentationProvider} from './ptx.js';
export {PythonDocumentationProvider} from './python.js';
export {Riscv32DocumentationProvider} from './riscv32.js';
export {Riscv64DocumentationProvider} from './riscv64.js';
export {SASSDocumentationProvider} from './sass.js';
export {WDC65c816DocumentationProvider} from './wdc65c816.js';
