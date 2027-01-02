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

import {beforeEach, describe, expect, it, vi} from 'vitest';

import {SPIRVAsmParser} from '../lib/parsers/asm-parser-spirv.js';

describe('SPIRVAsmParser', () => {
    let parser: SPIRVAsmParser;

    beforeEach(() => {
        parser = new SPIRVAsmParser();
    });

    describe('getUsedLabelsInLine override', () => {
        it('should detect labels in OpFunctionCall', () => {
            const line = 'OpFunctionCall %void %func_main';
            const labels = parser.getUsedLabelsInLine(line);

            expect(labels).toHaveLength(1);
            expect(labels[0].name).toBe('%func_main');
        });

        it('should detect labels in OpBranch', () => {
            const line = 'OpBranch %label_endif';
            const labels = parser.getUsedLabelsInLine(line);

            expect(labels).toHaveLength(1);
            expect(labels[0].name).toBe('%label_endif');
        });

        it('should detect multiple labels in OpBranchConditional', () => {
            const line = 'OpBranchConditional %cond %true_label %false_label';
            const labels = parser.getUsedLabelsInLine(line);

            expect(labels).toHaveLength(2);
            expect(labels[0].name).toBe('%true_label');
            expect(labels[1].name).toBe('%false_label');
        });

        it('should detect labels in OpSelectionMerge', () => {
            const line = 'OpSelectionMerge %merge_label None';
            const labels = parser.getUsedLabelsInLine(line);

            expect(labels).toHaveLength(1);
            expect(labels[0].name).toBe('%merge_label');
        });

        it('should detect labels in OpLoopMerge', () => {
            const line = 'OpLoopMerge %merge_label %continue_label None';
            const labels = parser.getUsedLabelsInLine(line);

            expect(labels).toHaveLength(2);
            expect(labels[0].name).toBe('%merge_label');
            expect(labels[1].name).toBe('%continue_label');
        });

        it('should detect labels in OpSwitch', () => {
            const line = 'OpSwitch %selector %default 1 %case1 2 %case2';
            const labels = parser.getUsedLabelsInLine(line);

            expect(labels).toHaveLength(3);
            expect(labels[0].name).toBe('%default');
            expect(labels[1].name).toBe('%case1');
            expect(labels[2].name).toBe('%case2');
        });

        it('should detect every label in OpSwitch when some cases are negative', () => {
            const line = '               OpSwitch %13 %17 1 %14 -7000000000 %15 7 %16';
            const labels = parser.getUsedLabelsInLine(line);

            expect(labels.map(l => l.name)).toEqual(['%17', '%14', '%15', '%16']);
            for (const {name, range} of labels) {
                const startCol = line.indexOf(name) + 1;
                expect(range).toEqual({startCol, endCol: startCol + 3});
            }
        });

        it('should point the label range at the label, not at a longer id it prefixes', () => {
            const line = '               OpBranchConditional %105 %10 %11';
            const labels = parser.getUsedLabelsInLine(line);

            const startCol = line.indexOf('%10 ') + 1;
            expect(labels.map(l => l.name)).toEqual(['%10', '%11']);
            expect(labels[0].range).toEqual({startCol, endCol: startCol + 3});
            const nextCol = line.indexOf('%11') + 1;
            expect(labels[1].range).toEqual({startCol: nextCol, endCol: nextCol + 3});
        });

        it('should give each occurrence of a repeated label its own range', () => {
            const line = '               OpSwitch %sel %default 1 %case 2 %case';
            const labels = parser.getUsedLabelsInLine(line);

            const first = line.indexOf('%case') + 1;
            const second = line.lastIndexOf('%case') + 1;
            expect(labels.map(l => l.name)).toEqual(['%default', '%case', '%case']);
            expect(labels[1].range).toEqual({startCol: first, endCol: first + 5});
            expect(labels[2].range).toEqual({startCol: second, endCol: second + 5});
        });

        it('should be called during assembly processing', () => {
            const spy = vi.spyOn(parser, 'getUsedLabelsInLine');

            const spirvCode = `
                OpBranch %exit_label
                %exit_label = OpLabel
            `;

            parser.processAsm(spirvCode, {
                directives: false,
                labels: false,
                commentOnly: false,
            });

            expect(spy).toHaveBeenCalled();
        });
    });

    describe('SPIR-V assembly processing', () => {
        it('should detect SPIR-V percent labels with custom getUsedLabelsInLine', () => {
            const spirvCode = [
                '%main = OpFunction %void None %1',
                '%entry = OpLabel',
                'OpBranch %exit',
                '%exit = OpLabel',
                'OpReturn',
            ].join('\n');

            const result = parser.processAsm(spirvCode, {
                directives: false,
                labels: false,
                commentOnly: false,
            });

            // Should detect SPIR-V %label definitions
            expect(result.labelDefinitions).toHaveProperty('%main');
            expect(result.labelDefinitions).toHaveProperty('%entry');
            expect(result.labelDefinitions).toHaveProperty('%exit');

            // Should detect SPIR-V %label usage in OpBranch
            const branchLine = result.asm.find(line => line.text?.includes('OpBranch'));
            expect(branchLine?.labels?.some(label => label.name === '%exit')).toBe(true);
        });

        it('should handle SPIR-V control flow instructions with multiple label references', () => {
            const spirvCode = [
                'OpSelectionMerge %merge None',
                'OpBranchConditional %condition %true_block %false_block',
                '%true_block = OpLabel',
                '%false_block = OpLabel',
                '%merge = OpLabel',
            ].join('\n');

            const result = parser.processAsm(spirvCode, {
                directives: false,
                labels: false,
                commentOnly: false,
            });

            // Should identify all label definitions
            expect(result.labelDefinitions).toHaveProperty('%true_block');
            expect(result.labelDefinitions).toHaveProperty('%false_block');
            expect(result.labelDefinitions).toHaveProperty('%merge');

            // Should detect multiple labels in OpBranchConditional
            const branchCondLine = result.asm.find(line => line.text?.includes('OpBranchConditional'));
            const labelNames = branchCondLine?.labels?.map(label => label.name) || [];
            expect(labelNames).toContain('%true_block');
            expect(labelNames).toContain('%false_block');

            // Should detect label in OpSelectionMerge
            const mergeLine = result.asm.find(line => line.text?.includes('OpSelectionMerge'));
            expect(mergeLine?.labels?.some(label => label.name === '%merge')).toBe(true);
        });

        it('should map NonSemantic.Shader.DebugInfo.100 DebugSource and DebugLine to source lines and columns', () => {
            const spirvCode = [
                '          %2 = OpExtInstImport "NonSemantic.Shader.DebugInfo.100"',
                '          %1 = OpString "src/example.mach"',
                '       %void = OpTypeVoid',
                '          %4 = OpExtInst %void %2 DebugSource %1',
                '       %uint = OpTypeInt 32 0',
                '     %uint_3 = OpConstant %uint 3',
                '     %uint_9 = OpConstant %uint 9',
                '         %11 = OpTypeFunction %void',
                '%main = OpFunction %void None %11',
                '         %12 = OpLabel',
                '         %14 = OpExtInst %void %2 DebugScope %5',
                '         %17 = OpExtInst %void %2 DebugLine %4 %uint_3 %uint_3 %uint_9 %uint_9',
                '               OpReturn',
                '               OpFunctionEnd',
            ].join('\n');

            const result = parser.processAsm(spirvCode, {
                directives: true,
                labels: false,
                commentOnly: true,
            });

            const labelLine = result.asm.find(line => line.text?.includes('OpLabel'));
            const returnLine = result.asm.find(line => line.text?.includes('OpReturn'));
            expect(labelLine?.source).toEqual({
                file: 'src/example.mach',
                line: 3,
                column: 9,
                mainsource: true,
            });
            expect(returnLine?.source).toEqual({
                file: 'src/example.mach',
                line: 3,
                column: 9,
                mainsource: true,
            });
        });

        it('ends a source range at DebugNoLine but not at a string that mentions it', () => {
            const spirvCode = [
                '%1 = OpString "/app/example.cl"',
                '%main = OpFunction %void None %3',
                '%entry = OpLabel',
                'OpLine %1 4 0',
                '%5 = OpString "OpExtInst x DebugNoLine"',
                '%6 = OpIAdd %int %a %b',
                '%7 = OpExtInst %void %2 DebugNoLine',
                '%8 = OpIAdd %int %a %b',
                'OpReturn',
            ].join('\n');

            const result = parser.processAsm(spirvCode, {directives: false, labels: false, commentOnly: false});
            const sourceLine = (text: string) => result.asm.find(line => line.text?.includes(text))?.source?.line;
            expect(sourceLine('%6 = OpIAdd')).toBe(4);
            expect(sourceLine('%8 = OpIAdd')).toBeUndefined();
        });

        it('should not cut a glslang mangled name at its semicolon when stripping comments', () => {
            const spirvCode = [
                '               OpName %main "main"',
                '               OpName %foo_i1_ "foo(i1;"',
                '               OpName %x "x" ; trailing comment',
                '               OpName %y "y" ; says "hi"',
            ].join('\n');

            const result = parser.processAsm(spirvCode, {
                directives: false,
                labels: false,
                commentOnly: true,
            });

            expect(result.asm.map(line => line.text)).toEqual([
                '               OpName %main "main"',
                '               OpName %foo_i1_ "foo(i1;"',
                '               OpName %x "x" ',
                '               OpName %y "y" ',
            ]);
        });
    });
});
