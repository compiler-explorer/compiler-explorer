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

import {InstructionSet} from '../../../types/instructionsets.js';
import {BaseInstructionSetInfo, InstructionType} from './base.js';

export class PythonInstructionSetInfo extends BaseInstructionSetInfo {
    static override get key(): InstructionSet {
        return 'python';
    }

    static conditionalJumps = new RegExp(
        [
            'FOR_ITER',
            'POP_JUMP_IF_FALSE',
            'POP_JUMP_IF_NONE',
            'POP_JUMP_IF_NOT_NONE',
            'POP_JUMP_IF_TRUE',
            // Python 3.11 includes the jump direction in the opcode.
            'POP_JUMP_FORWARD_IF_FALSE',
            'POP_JUMP_FORWARD_IF_NONE',
            'POP_JUMP_FORWARD_IF_NOT_NONE',
            'POP_JUMP_FORWARD_IF_TRUE',
            'POP_JUMP_BACKWARD_IF_FALSE',
            'POP_JUMP_BACKWARD_IF_NONE',
            'POP_JUMP_BACKWARD_IF_NOT_NONE',
            'POP_JUMP_BACKWARD_IF_TRUE',
            // Short-circuit expressions through Python 3.11 and exception matching in 3.9 and 3.10.
            'JUMP_IF_FALSE_OR_POP',
            'JUMP_IF_TRUE_OR_POP',
            'JUMP_IF_NOT_EXC_MATCH',
        ].join('|'),
    );
    static unconditionalJumps = new RegExp(
        ['JUMP_BACKWARD', 'JUMP_BACKWARD_NO_INTERRUPT', 'JUMP_FORWARD', 'JUMP', 'JUMP_NO_INTERRUPT'].join('|'),
    );
    static returnInstruction = new RegExp(
        ['RETURN_VALUE', 'RETURN_CONST', 'RETURN_GENERATOR', 'YIELD_VALUE', 'SEND'].join('|'),
    );
    override isJmpInstruction(instruction: string) {
        const type = this.getInstructionType(instruction);
        return type === InstructionType.jmp || type === InstructionType.conditionalJmpInst;
    }

    override getInstructionType(instruction: string) {
        // dis prints operand descriptions in parentheses, including strings that can contain opcode names.
        const [inst] = instruction.split('(', 1);
        if (PythonInstructionSetInfo.conditionalJumps.test(inst)) return InstructionType.conditionalJmpInst;
        if (PythonInstructionSetInfo.unconditionalJumps.test(inst)) return InstructionType.jmp;
        if (PythonInstructionSetInfo.returnInstruction.test(inst)) return InstructionType.retInst;
        return InstructionType.notRetInst;
    }
}
