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

import {BaseInstructionSetInfo, InstructionType} from './base.js';

// GolangCompiler.convertNewGoL turns every branch target into a pseudo-label: <function>_pc<offset>, with a _<n>
// suffix when two functions' names collide
const PSEUDO_LABEL = /_pc\d+(?:_\d+)?$/;
// The runtime functions gc knows never return: panics, throws, and the block behind an empty select
const NO_RETURN_CALLEE = /^runtime\.(?:gopanic|panic\w*|throw\w*|block)\(SB\)$/;

// gc prints Plan 9 assembly for every target, in which unconditional jumps and returns are the same
// pseudo-instructions nearly everywhere: JMP and RET
export class GolangInstructionSetInfo extends BaseInstructionSetInfo {
    constructor(private readonly isa?: string | null) {
        super();
    }

    static getBranchTarget(instruction: string): string | undefined {
        const tokens = instruction.trim().split(/\s+/);
        const target = tokens.at(-1);
        return tokens.length > 1 && target && PSEUDO_LABEL.test(target) ? target : undefined;
    }

    // riscv64 calls with JAL too
    static isNoReturnCall(instruction: string) {
        const tokens = instruction.trim().split(/\s+/);
        return (tokens[0] === 'CALL' || tokens[0] === 'JAL') && NO_RETURN_CALLEE.test(tokens.at(-1) ?? '');
    }

    // riscv64 has no JMP or RET: a JAL or JALR that links to X0, discarding the return address, is a jump
    private isJump(tokens: string[]) {
        return (
            tokens[0] === 'JMP' ||
            (this.isa === 'riscv64' && (tokens[0] === 'JAL' || tokens[0] === 'JALR') && tokens[1] === 'X0,')
        );
    }

    // MIPS is the only Go port with branch delay slots, which gc fills with a NOOP. A function that ends in a call
    // that doesn't return gets a nop after it, never executed, that belongs to the call's block much like a delay slot.
    override hasDelaySlot(instruction: string) {
        return (
            GolangInstructionSetInfo.isNoReturnCall(instruction) ||
            (this.isa === 'mips' && this.isJmpInstruction(instruction))
        );
    }

    // Every instruction that ends a block, returns included
    override isJmpInstruction(instruction: string) {
        return this.getInstructionType(instruction) !== InstructionType.notRetInst;
    }

    override getInstructionType(instruction: string) {
        const tokens = instruction.trim().split(/\s+/);
        const isJump = this.isJump(tokens);
        if (GolangInstructionSetInfo.getBranchTarget(instruction)) {
            return isJump ? InstructionType.jmp : InstructionType.conditionalJmpInst;
        }
        // A jump without a pseudo-label leaves the function or goes wherever a register says: a tail call, a jump
        // table, or a return on targets that return through a link register (JMP LR on ppc64, JMP (R31) on MIPS,
        // JALR X0, X1 on riscv64)
        if (isJump || tokens[0] === 'RET') return InstructionType.retInst;
        if (GolangInstructionSetInfo.isNoReturnCall(instruction)) return InstructionType.retInst;
        // A function with a frame on arm32 returns by popping the saved link register into the PC, R15
        if (this.isa === 'arm32' && tokens.at(-1) === 'R15') return InstructionType.retInst;
        return InstructionType.notRetInst;
    }
}
