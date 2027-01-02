// Copyright (c) 2023, Compiler Explorer Authors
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

import {InstructionSet} from '../../../types/instructionsets.js';
import {BaseInstructionSetInfo, InstructionType} from './base.js';

const condition = '(?:eq|ne|cs|hs|cc|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le|al)';
// The names SVE gives the conditions its predicate-setting instructions produce, e.g. GCC's `b.any`
const sveCondition = '(?:none|any|nlast|last|first|nfrst|pmore|plast|tcont|tstop)';
// objdump and Thumb-2 compilers may append the encoding's width
const width = '(?:\\.[nw])?';

export class ArmInstructionSetInfo extends BaseInstructionSetInfo {
    static conditionalJumps = new RegExp(
        '^(?:' +
            [
                `b\\.?${condition}`,
                `b\\.${sveCondition}`,
                // FEAT_HBC
                `bc\\.${condition}`,
                `bxj?${condition}`,
                'cbn?z',
                'tbn?z',
                // FEAT_CMPBR, on whole registers, bytes and halfwords
                `cb[bh]?${condition}`,
                // Armv8.1-M low-overhead loops: skip a loop that has no iterations, and branch back to its start
                'wls(?:tp\\.\\d+)?',
                'le(?:tp)?',
            ].join('|') +
            `)${width}$`,
    );
    static unconditionalJumps = new RegExp(`^b${width}$`);
    // Pointer-authenticating forms included
    static returnInstructions = /^e?ret(?:a[ab](?:sppcr?)?)?$/;
    static indirectJumps = /^(?:bx|bxj|bxns|br|bra[ab]z?)$/;
    static tableJumps = /^tb[bh]$/;
    // 32-bit instructions that jump when their destination is pc, possibly only if a condition holds
    static loadMultiple = new RegExp(`^(?:pop|ldm(?:ia|ib|da|db|fd|fa|ed|ea)?)(${condition})?${width}$`);
    static writesDestination = new RegExp(`^(?:ldr|movs?|adds?|subs?)(${condition})?${width}$`);

    static override get key(): InstructionSet[] {
        return ['arm32', 'aarch64'];
    }

    // Whatever transfers control ends a block, returns included
    override isJmpInstruction(instruction: string) {
        return this.getInstructionType(instruction) !== InstructionType.notRetInst;
    }

    override getInstructionType(instruction: string) {
        const [opcode, ...rest] = instruction.trim().toLowerCase().split(/\s+/);
        const operands = rest.join(' ');
        if (ArmInstructionSetInfo.conditionalJumps.test(opcode)) return InstructionType.conditionalJmpInst;
        if (ArmInstructionSetInfo.unconditionalJumps.test(opcode)) return InstructionType.jmp;
        if (ArmInstructionSetInfo.returnInstructions.test(opcode)) return InstructionType.retInst;
        if (ArmInstructionSetInfo.tableJumps.test(opcode)) return InstructionType.jmp;
        if (ArmInstructionSetInfo.indirectJumps.test(opcode)) {
            return /^lr\b/.test(operands) ? InstructionType.retInst : InstructionType.jmp;
        }
        return this.getPcWriteType(opcode, operands);
    }

    // Loading pc from the stack or copying lr to it returns; any other write to it is an indirect jump
    private getPcWriteType(opcode: string, operands: string) {
        const loadMultiple = opcode.match(ArmInstructionSetInfo.loadMultiple);
        if (loadMultiple && /\bpc\s*\}/.test(operands)) {
            return loadMultiple[1] ? InstructionType.conditionalJmpInst : InstructionType.retInst;
        }
        const write = opcode.match(ArmInstructionSetInfo.writesDestination);
        if (write && /^pc\b/.test(operands)) {
            if (write[1]) return InstructionType.conditionalJmpInst;
            return /^pc,\s*(?:lr\b|\[sp\],)/.test(operands) ? InstructionType.retInst : InstructionType.jmp;
        }
        return InstructionType.notRetInst;
    }
}
