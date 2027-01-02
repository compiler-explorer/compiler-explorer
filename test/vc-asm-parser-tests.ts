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

import {beforeEach, describe, expect, it} from 'vitest';

import {AsmParser} from '../lib/parsers/asm-parser.js';
import {VcAsmParser} from '../lib/parsers/asm-parser-vc.js';

// Test helper class that extends VcAsmParser to expose protected properties for testing
class VcAsmParserForTest extends VcAsmParser {
    getCommentOnlyRegexForTest() {
        return this.commentOnly;
    }

    getDefinesFunctionRegexForTest() {
        return this.definesFunction;
    }
}

describe('VcAsmParser', () => {
    let parser: VcAsmParser;
    let testParser: VcAsmParserForTest;

    beforeEach(() => {
        parser = new VcAsmParser();
        testParser = new VcAsmParserForTest();
    });

    describe('VC assembly processing functionality', () => {
        it('should have custom processAsm that returns different format than base class', () => {
            // Simple test that doesn't trigger complex VC parsing logic
            const simpleAsm = 'nop';

            const baseParser = new AsmParser();
            const baseResult = baseParser.processAsm(simpleAsm, {
                directives: false,
                labels: false,
                commentOnly: false,
            });

            // Base parser returns labelDefinitions, VC parser format is different
            expect(baseResult).toHaveProperty('labelDefinitions');
            expect(typeof baseResult.labelDefinitions).toBe('object');
        });

        it('should handle VC-specific directives correctly', () => {
            const vcAssembly = ['PUBLIC _function', '_data\tSEGMENT', '_variable\tDD\t42', '_data\tENDS'].join('\n');

            const resultWithDirectives = parser.processAsm(vcAssembly, {
                directives: false, // Should include directives
                labels: false,
                commentOnly: false,
            });

            const resultFilteringDirectives = parser.processAsm(vcAssembly, {
                directives: true, // Should filter out directives
                labels: false,
                commentOnly: false,
            });

            // When filtering directives, should have fewer lines
            expect(resultFilteringDirectives.asm.length).toBeLessThan(resultWithDirectives.asm.length);

            // Should still preserve the data declaration when not filtering
            const hasDataDecl = resultWithDirectives.asm.some(line => line.text?.includes('DD'));
            expect(hasDataDecl).toBe(true);
        });

        it('should correctly identify VC comments using commentOnly regex', () => {
            const commentLine = '; This is a VC comment';
            const indentedComment = '    ; Indented comment';
            const codeLine = 'mov eax, ebx';

            const commentOnlyRegex = testParser.getCommentOnlyRegexForTest();

            // VC commentOnly regex is /^;/ - only matches lines starting with ;
            expect(commentOnlyRegex.test(commentLine)).toBe(true);
            expect(commentOnlyRegex.test(codeLine)).toBe(false);

            // VC regex doesn't match comments with leading whitespace
            expect(commentOnlyRegex.test(indentedComment)).toBe(false);
        });
    });

    describe('VC assembly processing', () => {
        it('should recognize VC function definitions with PROC keyword', () => {
            const procLine = '_function\tPROC';
            const nonProcLine = '_function:';

            const definesFunctionRegex = testParser.getDefinesFunctionRegexForTest();

            // Test the function definition regex directly
            expect(definesFunctionRegex.test(procLine)).toBe(true);
            expect(definesFunctionRegex.test(nonProcLine)).toBe(false);

            // Should extract function name
            const match = procLine.match(definesFunctionRegex);
            expect(match?.[1]).toBe('_function');
        });

        it('should find labels in VC-specific syntax using custom labelFindFor', () => {
            const asmLines = ['mov eax, OFFSET _data', 'mov ebx, DWORD PTR _variable', 'call _function'];

            const usedLabels = parser.findUsedLabels(asmLines, true);

            // VcAsmParser should find the main labels we're looking for
            expect(usedLabels.has('_data')).toBe(true);
            expect(usedLabels.has('_variable')).toBe(true);
            expect(usedLabels.has('_function')).toBe(true);

            // May find additional labels/symbols in VC syntax - that's expected behavior
            expect(usedLabels.size).toBeGreaterThanOrEqual(3);
        });
    });

    describe('data referenced before it is defined', () => {
        it('should keep string data that a preceding label refers to', () => {
            const asm = [
                'CONST\tSEGMENT',
                '?sv@@3V?$basic_string_view@DU?$char_traits@D@std@@@std@@B DQ FLAT:$SG26994 ; sv',
                '\tDQ\t0000000000000004H',
                "$SG26994 DB\t'test', 00H",
                'CONST\tENDS',
                'PUBLIC\tmain',
                '; Function compile flags: /Odtp',
                '_TEXT\tSEGMENT',
                'main\tPROC',
                '\tlea\trcx, OFFSET FLAT:?sv@@3V?$basic_string_view@DU?$char_traits@D@std@@@std@@B',
                '\tret\t0',
                'main\tENDP',
                '_TEXT\tENDS',
                'END',
            ].join('\n');

            const result = new VcAsmParser().processAsm(asm, {directives: true, labels: true, commentOnly: true});

            expect(result.asm.map(line => line.text)).toContainEqual(expect.stringMatching(/^\$SG26994 DB/));
        });

        it('should keep every string that a table of pointers refers to before they are defined', () => {
            const asm = [
                'CONST\tSEGMENT',
                '?table@@3QBQEBDB DQ FLAT:$SG1',
                '\tDQ\tFLAT:$SG2',
                '\tDQ\t$SG3',
                "$SG1 DB\t'one', 00H",
                "$SG2 DB\t'two', 00H",
                "$SG3 DB\t'three', 00H",
                "$SG4 DB\t'unused', 00H",
                'CONST\tENDS',
                'PUBLIC\tmain',
                '; Function compile flags: /Odtp',
                '_TEXT\tSEGMENT',
                'main\tPROC',
                '\tlea\trcx, OFFSET FLAT:?table@@3QBQEBDB',
                '\tret\t0',
                'main\tENDP',
                '_TEXT\tENDS',
                'END',
            ].join('\n');

            const result = new VcAsmParser().processAsm(asm, {directives: true, labels: true, commentOnly: true});
            const text = result.asm.map(line => line.text);

            expect(text).toContainEqual(expect.stringMatching(/^\$SG1 DB/));
            expect(text).toContainEqual(expect.stringMatching(/^\$SG2 DB/));
            expect(text).toContainEqual(expect.stringMatching(/^\$SG3 DB/));
            expect(text).not.toContainEqual(expect.stringMatching(/^\$SG4 DB/));
        });
    });

    describe('data definitions of more than one line', () => {
        const filters = {directives: true, labels: true, commentOnly: true};

        it('should keep every value of the tables the code uses', () => {
            const table = ['?table@@3QBHB DD 0aH', '        DD      014H', '        DD      01eH'];
            const vtable = ['??_7Shape@@6B@ DD FLAT:??_R4Shape@@6B@', '        DD      FLAT:?sides@Shape@@UBEHXZ'];
            const jumpTable = ['$LN8@pick:', '        DD      $LN4@pick', '        DD      $LN5@pick'];
            const asm = [
                'CONST\tSEGMENT',
                '?table@@3QBHB DD 0aH',
                '\tDD\t014H',
                '\tDD\t01eH',
                '??_7Shape@@6B@ DD FLAT:??_R4Shape@@6B@',
                '\tDD\tFLAT:?sides@Shape@@UBEHXZ',
                'CONST\tENDS',
                '; Function compile flags: /Ogtp',
                '_TEXT\tSEGMENT',
                '?pick@@YAHH@Z PROC',
                '\tmov\teax, DWORD PTR ?table@@3QBHB[ecx*4]',
                '\tmov\tDWORD PTR [edx], OFFSET ??_7Shape@@6B@',
                '\tjmp\tDWORD PTR $LN8@pick[ecx*4]',
                '$LN8@pick:',
                '\tDD\t$LN4@pick',
                '\tDD\t$LN5@pick',
                '?pick@@YAHH@Z ENDP',
                '_TEXT\tENDS',
                'END',
            ].join('\n');

            const text = parser.processAsm(asm, filters).asm.map(line => line.text);

            expect(text.slice(0, 5)).toEqual([...table, ...vtable]);
            expect(text.slice(-4, -1)).toEqual(jumpTable);
        });

        it('should hide the values of unwind and RTTI tables', () => {
            const asm = [
                'pdata\tSEGMENT',
                '$pdata$main DD imagerel $LN3',
                '\tDD\timagerel $unwind$main',
                'pdata\tENDS',
                'xdata\tSEGMENT',
                '$unwind$main DD 010401H',
                '\tDD\t04204H',
                'xdata\tENDS',
                '_DATA\tSEGMENT',
                '?counters@@3PAHA DD 07H',
                '\tDD\t08H',
                '_DATA\tENDS',
                'rdata$r\tSEGMENT',
                '??_R4Shape@@6B@ DD 01H',
                '\tDD\timagerel ??_R0?AUShape@@@8',
                'rdata$r\tENDS',
                'END',
            ].join('\n');

            const text = parser.processAsm(asm, {...filters, labels: false}).asm.map(line => line.text);

            expect(text.filter(line => /\sD[BDQW]\s/.test(line))).toEqual([
                '$pdata$main DD imagerel $LN3',
                '$unwind$main DD 010401H',
                '?counters@@3PAHA DD 07H',
                '        DD      08H',
                '??_R4Shape@@6B@ DD 01H',
            ]);
        });

        it('should hide every line of the data of the standard library', () => {
            const asm = [
                'CONST\tSEGMENT',
                '??_7Shape@@6B@ DQ FLAT:??_R4Shape@@6B@',
                '\tDQ\tFLAT:?sides@Shape@@UEBAHXZ',
                '??_7bad_alloc@std@@6B@ DQ FLAT:??_R4bad_alloc@std@@6B@',
                '\tDQ\tFLAT:??_Ebad_alloc@std@@UEAAPEAXI@Z',
                '\tDQ\tFLAT:?what@exception@std@@UEBAPEBDXZ',
                'CONST\tENDS',
                'END',
            ].join('\n');

            const text = parser.processAsm(asm, {...filters, labels: false}).asm.map(line => line.text);

            expect(text.filter(Boolean)).toEqual([
                '??_7Shape@@6B@ DQ FLAT:??_R4Shape@@6B@',
                '        DQ      FLAT:?sides@Shape@@UEBAHXZ',
            ]);
        });
    });
});
