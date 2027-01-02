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

import {describe, expect, it} from 'vitest';

import {Riscv32DocumentationProvider, Riscv64DocumentationProvider} from '../lib/asm-docs/simple.js';

describe('RISC-V asm docs', () => {
    const riscv32 = new Riscv32DocumentationProvider();
    const riscv64 = new Riscv64DocumentationProvider();

    it.each(['ADDIW', 'ADDW', 'LWU', 'SLLIW', 'MULW', 'FCVT.L.S', 'FMV.X.D', 'LR.D', 'C.ADDIW', 'ADD.UW', 'CLZW'])(
        'should not document the RV64-only %s for RV32',
        opcode => {
            expect(riscv32.getInstructionInformation(opcode)).toBeNull();
            expect(riscv64.getInstructionInformation(opcode)).not.toBeNull();
        },
    );

    it.each(['SEXT.W', 'NEGW', 'ZEXT.W'])('should not document the RV64-only pseudoinstruction %s for RV32', opcode => {
        expect(riscv32.getInstructionInformation(opcode)).toBeNull();
    });

    it.each(['ADD', 'SLLI', 'SRAI', 'LW', 'MUL', 'FMV.X.W', 'C.SLLI', 'MV', 'RET', 'CSRR', 'VADD.VV'])(
        'should document %s for RV32',
        opcode => {
            expect(riscv32.getInstructionInformation(opcode)).not.toBeNull();
        },
    );

    it.each(['C.JAL', 'AES32ESI', 'ZIP', 'RDCYCLEH'])('should document the RV32-only %s for RV32', opcode => {
        expect(riscv32.getInstructionInformation(opcode)).not.toBeNull();
    });

    it.each([
        ['RV32', riscv32],
        ['RV64', riscv64],
    ])('should document NEG as a base integer pseudoinstruction on %s (#7875)', (_name, provider) => {
        const info = provider.getInstructionInformation('NEG');
        expect(info).not.toBeNull();
        expect(info?.html).toContain('<b>NEG</b> rd, rs');
        expect(info?.html).toContain('<pre>sub rd, x0, rs</pre>');
        expect(info?.html).toContain('<b>ISA</b>: rv32(pseudo)');
        expect(info?.html).not.toContain('floating-point');
        expect(info?.html).not.toContain('FSGNJ');
        expect(info?.html).not.toContain('f(pseudo)');
        expect(info?.tooltip).toContain('sub rd, x0, rs');
        expect(info?.tooltip).not.toContain('floating-point');
        expect(info?.tooltip).not.toContain('FSGNJ');
        expect(info?.tooltip).not.toContain('f(pseudo)');
        expect(info?.url).not.toContain('/f.html');
    });

    it.each([
        ['RV32', riscv32],
        ['RV64', riscv64],
    ])('should keep floating-point negation pseudoinstructions in the F/D ISAs on %s', (_name, provider) => {
        const fnegS = provider.getInstructionInformation('FNEG.S');
        expect(fnegS?.html).toContain('<b>ISA</b>: f(pseudo)');
        expect(fnegS?.html).toContain('<pre>fsgnjn.s rd, rs, rs</pre>');

        const fnegD = provider.getInstructionInformation('FNEG.D');
        expect(fnegD?.html).toContain('<b>ISA</b>: d(pseudo)');
        expect(fnegD?.html).toContain('<pre>fsgnjn.d rd, rs, rs</pre>');
    });
});
