// Copyright (c) 2022, Compiler Explorer Authors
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

import os from 'node:os';

import {describe, expect, it} from 'vitest';

import {CurrentHostExecHelper} from '../lib/execution/execution-triple.js';
import {InstructionSets} from '../lib/instructionsets.js';

describe('InstructionSets', () => {
    it('should recognize aarch64 for clang target', () => {
        const isets = new InstructionSets();

        expect(isets.getCompilerInstructionSetHint('aarch64-linux-gnu')).toBe('aarch64');
    });

    it('should default to the host instruction set when not apparent', () => {
        const isets = new InstructionSets();

        expect(isets.getCompilerInstructionSetHint(false)).toBe(
            CurrentHostExecHelper.getInstructionSetByNodeJSArch(os.arch()),
        );
    });

    it('should recognize hexagon from compiler target string', () => {
        const isets = new InstructionSets();

        expect(isets.getCompilerInstructionSetHint('hexagon-unknown-linux-musl')).toBe('hexagon');
    });

    it('should recognize hppa from compiler target string', () => {
        const isets = new InstructionSets();

        expect(isets.getCompilerInstructionSetHint('hppa-unknown-linux-gnu')).toBe('hppa');
    });

    it('should recognize alpha from compiler target string', () => {
        const isets = new InstructionSets();

        expect(isets.getCompilerInstructionSetHint('alphaev4-unknown-linux-gnu')).toBe('alpha');
    });
});
