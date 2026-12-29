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

import type {ParsedAsmResultLine} from '../../types/asmresult/asmresult.interfaces.js';
import {AsmParser} from './asm-parser.js';

export class WasmtimeAsmParser extends AsmParser {
    // Functions are aligned with zeros, which llvm-objdump only skips in long runs. On x86-64 it decodes the rest as
    // `add`, the last of which can run into the next function. On RISC-V and s390x zeros are a trap, so they are kept.
    protected override removePadding(asm: ParsedAsmResultLine[], nextFunction: number) {
        for (let last = asm.at(-1); last?.opcodes && last.address !== undefined; last = asm.at(-1)) {
            const end = last.address + last.opcodes.length;
            const isPadding =
                last.opcodes.every(byte => byte === '00') || (last.opcodes[0] === '00' && end > nextFunction);
            // `addb` in AT&T syntax
            if (!isPadding || !/^\s*addb?\s/.test(last.text)) return;
            asm.pop();
        }
    }
}
