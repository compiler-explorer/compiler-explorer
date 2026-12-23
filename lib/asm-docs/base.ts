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

import type {AssemblyInstructionInfo} from '../../types/assembly-docs.interfaces.js';

/**
 * Base class for all assembly documentation generators.
 *
 * Implementations of this class are responsible for providing documentation
 * about an instruction set's assembly instructions by instruction opcode.
 *
 * Each implementor should provide a static `get key()` method that returns
 * the name of the instruction set.
 */
export abstract class BaseAssemblyDocumentationProvider {
    /**
     * Gather the assembly instruction information by the instruction name.
     *
     * Implementors should return null if the instruction is not supported.
     */
    public abstract getInstructionInformation(instruction: string): AssemblyInstructionInfo | null;

    /**
     * Gather the information for an instruction as it is written in assembly output, where the mnemonic may carry
     * dotted suffixes. Some are documented as instructions of their own (RISC-V's sext.w), others only without the
     * suffix (Arm's bne.w, PTX's add.s32), so this looks up the longest name there is documentation for.
     */
    public findInstructionInformation(instruction: string): AssemblyInstructionInfo | null {
        for (let name = instruction; name; name = name.substring(0, name.lastIndexOf('.'))) {
            const information = this.getInstructionInformation(name);
            if (information) return information;
        }
        return null;
    }
}

/** Make a provider whose documentation is a single lookup of the opcode, usually in one of the generated files. */
export function makeDocumentationProvider(
    key: string,
    getAsmOpcode: (opcode: string) => AssemblyInstructionInfo | undefined,
) {
    return class extends BaseAssemblyDocumentationProvider {
        public static get key() {
            return key;
        }

        public override getInstructionInformation(instruction: string): AssemblyInstructionInfo | null {
            return getAsmOpcode(instruction) || null;
        }
    };
}
