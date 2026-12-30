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

import {beforeAll, describe, expect, it} from 'vitest';

import {LLVMIRDemangler} from '../lib/demangler/llvm.js';
import {LlvmIrParser} from '../lib/llvm-ir.js';
import * as properties from '../lib/properties.js';
import type {ParsedAsmResultLine} from '../types/asmresult/asmresult.interfaces.js';
import type {LLVMIrBackendOptions} from '../types/compilation/ir.interfaces.js';

const languages = {
    'c++': {id: 'c++'},
};

describe('llvm-ir parseMetaNode', () => {
    let llvmIrParser: LlvmIrParser;
    let compilerProps;

    beforeAll(() => {
        const fakeProps = new properties.CompilerProps(languages, properties.fakeProps({}));
        compilerProps = (fakeProps.get as any).bind(fakeProps, 'c++');

        llvmIrParser = new LlvmIrParser(compilerProps, undefined as unknown as () => LLVMIRDemangler);
    });

    it('should parse DILocation node', () => {
        expect(llvmIrParser.parseMetaNode('!60 = !DILocation(line: 9, column: 15, scope: !58)')).toEqual({
            metaType: 'Location',
            metaId: '!60',
            line: '9',
            column: '15',
            scope: '!58',
        });
    });

    it('should parse distinct DILexicalBlock', () => {
        expect(
            llvmIrParser.parseMetaNode('!50 = distinct !DILexicalBlock(scope: !44, file: !1, line: 8, column: 5)'),
        ).toEqual({
            metaType: 'LexicalBlock',
            metaId: '!50',
            scope: '!44',
            file: '!1',
            line: '8',
            column: '5',
        });
    });

    it('should parse all value types', () => {
        expect(
            llvmIrParser.parseMetaNode(
                '!44 = distinct !DISubprogram(name: "func<int, int>", ' +
                    'scope: !1, line: 7, isLocal: false, isDefinition: true, flags: ' +
                    'DIFlagPrototyped, ceEmpty: "", ceTest: "a:b\\"c,d")',
            ),
        ).toEqual({
            metaType: 'Subprogram',
            metaId: '!44',
            name: 'func<int, int>',
            line: '7',
            scope: '!1',
            isLocal: 'false',
            isDefinition: 'true',
            flags: 'DIFlagPrototyped',
            ceTest: 'a:b\\"c,d',
            ceEmpty: '',
        });
    });

    it('should parse distinct DILexicalBlock', () => {
        expect(
            llvmIrParser.parseMetaNode(
                '!1 = !DIFile(filename: "/tmp/example.cpp", directory: "/home/compiler-explorer")',
            ),
        ).toEqual({
            metaType: 'File',
            metaId: '!1',
            filename: '/tmp/example.cpp',
            directory: '/home/compiler-explorer',
        });
    });

    it('should parse meta nodes without operands', () => {
        expect(llvmIrParser.parseMetaNode('!123 = distinct !DIAssignID()')).toEqual({
            metaType: 'AssignID',
            metaId: '!123',
        });
    });

    it('should parse a DISubprogram whose name contains parentheses', () => {
        expect(
            llvmIrParser.parseMetaNode(
                '!30 = distinct !DISubprogram(name: "operator()", scope: !31, file: !32, line: 187, unit: !0)',
            ),
        ).toEqual({
            metaType: 'Subprogram',
            metaId: '!30',
            name: 'operator()',
            scope: '!31',
            file: '!32',
            line: '187',
            unit: '!0',
        });
    });
});

describe('llvm-ir getSourceLineNumber', () => {
    let llvmIrParser: LlvmIrParser;
    let compilerProps;

    beforeAll(() => {
        const fakeProps = new properties.CompilerProps(languages, properties.fakeProps({}));
        compilerProps = (fakeProps.get as any).bind(fakeProps, 'c++');

        llvmIrParser = new LlvmIrParser(compilerProps, undefined as unknown as () => LLVMIRDemangler);
    });

    const debugInfo = {
        '!10': {line: 10, metaId: ''},
        '!20': {line: 20, scope: '!10', metaId: ''},
        '!11': {scope: '!10', metaId: ''},
        '!12': {line: 0, scope: '!10', metaId: ''},
        '!14': {metaId: ''},
        '!15': {scope: '!14', metaId: ''},
        '!16': {scope: '!42', metaId: ''},
    };

    it('should return a line number', () => {
        expect(llvmIrParser.getSourceLineNumber(debugInfo, '!10')).toBe(10);
        expect(llvmIrParser.getSourceLineNumber(debugInfo, '!20')).toBe(20);
    });

    it('should return the line number of its parent scope', () => {
        expect(llvmIrParser.getSourceLineNumber(debugInfo, '!11')).toBe(10);
        expect(llvmIrParser.getSourceLineNumber(debugInfo, '!12')).toBe(10);
    });

    it('should return null on non-existend node', () => {
        expect(llvmIrParser.getSourceLineNumber(debugInfo, '!16')).toBe(null);
    });

    it('should return null if no higher scope has a line', () => {
        expect(llvmIrParser.getSourceLineNumber(debugInfo, '!14')).toBe(null);
        expect(llvmIrParser.getSourceLineNumber(debugInfo, '!15')).toBe(null);
    });
});

describe('llvm-ir getSourceColumn', () => {
    let llvmIrParser: LlvmIrParser;
    let compilerProps;

    beforeAll(() => {
        const fakeProps = new properties.CompilerProps(languages, properties.fakeProps({}));
        compilerProps = (fakeProps.get as any).bind(fakeProps, 'c++');

        llvmIrParser = new LlvmIrParser(compilerProps, undefined as unknown as () => LLVMIRDemangler);
    });

    const debugInfo = {
        '!10': {column: 10, metaId: ''},
        '!20': {column: 20, scope: '!10', metaId: ''},
        '!11': {scope: '!10', metaId: ''},
        '!12': {column: 0, scope: '!10', metaId: ''},
        '!14': {metaId: ''},
        '!15': {scope: '!14', metaId: ''},
        '!16': {scope: '!42', metaId: ''},
    };

    it('should return a column number', () => {
        expect(llvmIrParser.getSourceColumn(debugInfo, '!10')).toBe(10);
        expect(llvmIrParser.getSourceColumn(debugInfo, '!20')).toBe(20);
    });

    it('should return the column number of its parent scope', () => {
        expect(llvmIrParser.getSourceColumn(debugInfo, '!11')).toBe(10);
        expect(llvmIrParser.getSourceColumn(debugInfo, '!12')).toBe(10);
    });

    it('should return undefined on non-existend node', () => {
        expect(llvmIrParser.getSourceColumn(debugInfo, '!16')).toBe(undefined);
        expect(llvmIrParser.getSourceColumn(debugInfo, '!30')).toBe(undefined);
    });

    it('should return undefined if no higher scope has a column', () => {
        expect(llvmIrParser.getSourceColumn(debugInfo, '!14')).toBe(undefined);
        expect(llvmIrParser.getSourceColumn(debugInfo, '!15')).toBe(undefined);
    });
});

describe('llvm-ir getFileName', () => {
    let llvmIrParser: LlvmIrParser;
    let compilerProps;

    beforeAll(() => {
        const fakeProps = new properties.CompilerProps(languages, properties.fakeProps({}));
        compilerProps = (fakeProps.get as any).bind(fakeProps, 'c++');

        llvmIrParser = new LlvmIrParser(compilerProps, undefined as unknown as () => LLVMIRDemangler);
    });
    const debugInfo = {
        '!10': {filename: '/test.cpp', metaId: ''},
        '!20': {filename: '/example.cpp', metaId: ''},
        '!11': {file: '!10', metaId: ''},
        '!21': {file: '!20', metaId: ''},
        '!12': {scope: '!11', metaId: ''},
        '!13': {scope: '!12', metaId: ''},
    };

    it('should return a filename', () => {
        expect(llvmIrParser.getFileName(debugInfo, '!10')).toBe('/test.cpp');
        expect(llvmIrParser.getFileName(debugInfo, '!11')).toBe('/test.cpp');
    });

    it('should return the filename of its parent scope', () => {
        expect(llvmIrParser.getFileName(debugInfo, '!12')).toBe('/test.cpp');
        expect(llvmIrParser.getFileName(debugInfo, '!13')).toBe('/test.cpp');
    });

    it('should return null on non-existend node', () => {
        expect(llvmIrParser.getFileName(debugInfo, '!42')).toBe(null);
    });

    it('should not return source filename', () => {
        expect(llvmIrParser.getFileName(debugInfo, '!20')).toBe(null);
        expect(llvmIrParser.getFileName(debugInfo, '!21')).toBe(null);
    });
});

describe('llvm-ir processIr filters', () => {
    let llvmIrParser: LlvmIrParser;
    let compilerProps;

    const noFilters: LLVMIrBackendOptions = {
        filterDebugInfo: false,
        filterIRMetadata: false,
        filterAttributes: false,
        filterComments: false,
        filterDeclarations: false,
        filterLibraryFunctions: false,
        demangle: false,
    };

    beforeAll(() => {
        const fakeProps = new properties.CompilerProps(languages, properties.fakeProps({}));
        compilerProps = (fakeProps.get as any).bind(fakeProps, 'c++');
        llvmIrParser = new LlvmIrParser(compilerProps, undefined as unknown as () => LLVMIRDemangler);
    });

    const irWithDeclarations = [
        'define i32 @foo() {',
        '  ret i32 0',
        '}',
        '',
        'declare i32 @external_func(i32)',
        'declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)',
    ].join('\n');

    describe('debug info source attribution', () => {
        it('should attribute lines of an operator() subprogram to its own file', async () => {
            const ir = [
                'define linkonce_odr i32 @_ZNKSt4plusIiEclERKiS2_(ptr %0, ptr %1, ptr %2) !dbg !30 {',
                '  %4 = add nsw i32 %0, %1, !dbg !35',
                '  ret i32 %4, !dbg !35',
                '}',
                '!30 = distinct !DISubprogram(name: "operator()", linkageName: "_ZNKSt4plusIiEclERKiS2_", scope: !31, file: !32, line: 187, unit: !0)',
                '!32 = !DIFile(filename: "/usr/include/c++/14/bits/stl_function.h", directory: "")',
                '!35 = !DILocation(line: 188, column: 16, scope: !30)',
            ].join('\n');
            const result = await llvmIrParser.processIr(ir, noFilters);
            expect(result.asm[1].source).toEqual({
                file: '/usr/include/c++/14/bits/stl_function.h',
                line: 188,
                column: 16,
            });
        });

        // Julia 1.12 output for the example in #6318: one module per method, each numbering its
        // metadata from !0, and `x * x` inlined from Base's int.jl.
        const juliaModules = [
            "; ModuleID = 'square_generic'",
            'source_filename = "square_generic"',
            'define swiftcc i32 @julia_square_generic_463(ptr nonnull swiftself %pgcstack_arg, i32 signext %"x::Int32") #0 !dbg !4 {',
            'top:',
            '  %0 = mul i32 %"x::Int32", %"x::Int32", !dbg !15',
            '  ret i32 %0, !dbg !20',
            '}',
            '!4 = distinct !DISubprogram(name: "square_generic", linkageName: "julia_square_generic_463", scope: null, file: !5, line: 1, scopeLine: 1, unit: !2)',
            '!5 = !DIFile(filename: "/app/example.jl", directory: ".")',
            '!15 = !DILocation(line: 88, scope: !16, inlinedAt: !19)',
            '!16 = distinct !DISubprogram(name: "*;", linkageName: "*", scope: !17, file: !17, type: !18, unit: !2)',
            '!17 = !DIFile(filename: "int.jl", directory: ".")',
            '!19 = !DILocation(line: 2, scope: !4)',
            '!20 = !DILocation(line: 3, scope: !4)',
            '',
            "; ModuleID = 'square_intrinsic'",
            'source_filename = "square_intrinsic"',
            'define swiftcc i32 @julia_square_intrinsic_471(ptr nonnull swiftself %pgcstack_arg, i32 signext %"x::Int32") #0 !dbg !4 {',
            'top:',
            '  %0 = mul i32 %"x::Int32", %"x::Int32", !dbg !15',
            '  ret i32 %0, !dbg !16',
            '}',
            '!4 = distinct !DISubprogram(name: "square_intrinsic", linkageName: "julia_square_intrinsic_471", scope: null, file: !5, line: 6, scopeLine: 6, unit: !2)',
            '!5 = !DIFile(filename: "/app/example.jl", directory: ".")',
            '!15 = !DILocation(line: 7, scope: !4)',
            '!16 = !DILocation(line: 8, scope: !4)',
        ].join('\n');

        function sourceLineOf(asm: ParsedAsmResultLine[], fragment: string, occurrence = 0) {
            return asm.filter(line => line.text.includes(fragment))[occurrence].source;
        }

        function userSourceLine(line: number) {
            return {file: null, line, column: undefined};
        }

        it('should resolve each !dbg reference in its own module', async () => {
            const result = await llvmIrParser.processIr(juliaModules, noFilters);
            expect(sourceLineOf(result.asm, 'define swiftcc i32 @julia_square_generic_463')).toEqual(userSourceLine(1));
            expect(sourceLineOf(result.asm, 'ret i32 %0, !dbg !20')).toEqual(userSourceLine(3));
            expect(sourceLineOf(result.asm, 'define swiftcc i32 @julia_square_intrinsic_471')).toEqual(
                userSourceLine(6),
            );
            expect(sourceLineOf(result.asm, '= mul i32', 1)).toEqual(userSourceLine(7));
            expect(sourceLineOf(result.asm, 'ret i32 %0, !dbg !16')).toEqual(userSourceLine(8));
        });

        it('should attribute code inlined from outside the source to its call site', async () => {
            const result = await llvmIrParser.processIr(juliaModules, noFilters);
            expect(sourceLineOf(result.asm, '= mul i32', 0)).toEqual(userSourceLine(2));
        });

        // clang 20 -O2 -g, `void push(std::vector<int>& v, int x) { v.push_back(x); }` with the
        // push_back on line 3: the store comes from __new_allocator::construct, inlined into
        // allocator_traits::construct, inlined into push_back, inlined into push.
        const pushBackChain = [
            '!17 = !DIFile(filename: "/usr/include/c++/14/bits/stl_vector.h", directory: "")',
            '!113 = !DIFile(filename: "/usr/include/c++/14/bits/alloc_traits.h", directory: "")',
            '!215 = distinct !DISubprogram(name: "push", linkageName: "_Z4pushRSt6vectorIiSaIiEEi", scope: !216, file: !216, line: 2, unit: !8)',
            '!216 = !DIFile(filename: "example.cpp", directory: "/app")',
            '!225 = distinct !DISubprogram(name: "push_back", linkageName: "_ZNSt6vectorIiSaIiEE9push_backERKi", scope: !19, file: !17, line: 1283, unit: !8)',
            '!237 = distinct !DILexicalBlock(scope: !225, file: !17, line: 1285, column: 6)',
            '!248 = distinct !DISubprogram(name: "construct<int, const int &>", scope: !112, file: !113, line: 529, unit: !8)',
            '!259 = distinct !DILexicalBlock(scope: !237, file: !17, line: 1286, column: 4)',
            '!261 = distinct !DISubprogram(name: "construct<int, const int &>", scope: !263, file: !262, line: 189, unit: !8)',
            '!262 = !DIFile(filename: "/usr/include/c++/14/bits/new_allocator.h", directory: "")',
            '!273 = distinct !DILocation(line: 534, column: 8, scope: !248, inlinedAt: !258)',
            '!274 = !DILocation(line: 191, column: 4, scope: !261, inlinedAt: !273)',
        ];

        it('should follow nested inlinedAt locations to the call site in the source', async () => {
            const ir = [
                'define dso_local void @_Z4pushRSt6vectorIiSaIiEEi(ptr %0, i32 noundef %1) !dbg !215 {',
                '  store i32 %1, ptr %4, align 4, !dbg !274',
                '}',
                ...pushBackChain,
                '!235 = distinct !DILocation(line: 3, column: 7, scope: !215)',
                '!258 = distinct !DILocation(line: 1288, column: 6, scope: !259, inlinedAt: !235)',
            ].join('\n');
            const result = await llvmIrParser.processIr(ir, noFilters);
            expect(result.asm[1].source).toEqual({file: null, line: 3, column: 7});
        });

        it('should keep the inlined location when no call site is in the source', async () => {
            // The same chain, in a push_back that was emitted out of line rather than inlined.
            const ir = [
                'define linkonce_odr void @_ZNSt6vectorIiSaIiEE9push_backERKi(ptr %0, ptr %1) !dbg !225 {',
                '  store i32 %1, ptr %4, align 4, !dbg !274',
                '}',
                ...pushBackChain,
                '!258 = distinct !DILocation(line: 1288, column: 6, scope: !259)',
            ].join('\n');
            const result = await llvmIrParser.processIr(ir, noFilters);
            expect(result.asm[1].source).toEqual({
                file: '/usr/include/c++/14/bits/new_allocator.h',
                line: 191,
                column: 4,
            });
        });

        it('should keep the callee location of a function inlined from the source itself', async () => {
            // clang 20 -O2 -g: `static int sq(int x) { return x * x; }` on line 2, inlined at line 4.
            const ir = [
                'define dso_local noundef i32 @_Z1fii(i32 noundef %0, i32 noundef %1) !dbg !227 {',
                '  %3 = mul nsw i32 %0, %0, !dbg !240',
                '}',
                '!227 = distinct !DISubprogram(name: "f", linkageName: "_Z1fii", scope: !228, file: !228, line: 3, unit: !0)',
                '!228 = !DIFile(filename: "example.cpp", directory: "/app")',
                '!236 = distinct !DISubprogram(name: "sq", linkageName: "_ZL2sqi", scope: !228, file: !228, line: 2, unit: !0)',
                '!239 = distinct !DILocation(line: 4, column: 21, scope: !227)',
                '!240 = !DILocation(line: 2, column: 33, scope: !236, inlinedAt: !239)',
            ].join('\n');
            const result = await llvmIrParser.processIr(ir, noFilters);
            expect(result.asm[1].source).toEqual({file: null, line: 2, column: 33});
        });

        it('should pass over an inlinedAt frame with no file information', async () => {
            const ir = [
                'define void @f() !dbg !4 {',
                '  ret void, !dbg !2',
                '}',
                '!1 = !DIFile(filename: "/usr/include/header.h", directory: "")',
                '!2 = !DILocation(line: 10, scope: !5, inlinedAt: !3)',
                '!3 = !DILocation(line: 20, scope: !6, inlinedAt: !7)',
                '!4 = distinct !DISubprogram(name: "f", scope: !8, file: !8, line: 1)',
                '!5 = distinct !DISubprogram(name: "g", scope: !1, file: !1, line: 9)',
                '!6 = distinct !DISubprogram(name: "h", line: 19)',
                '!7 = !DILocation(line: 2, column: 5, scope: !4)',
                '!8 = !DIFile(filename: "/app/example.cpp", directory: "/app")',
            ].join('\n');
            const result = await llvmIrParser.processIr(ir, noFilters);
            expect(result.asm[1].source).toEqual({file: null, line: 2, column: 5});
        });

        it('should stop on an inlinedAt cycle', async () => {
            const ir = [
                'define void @f() {',
                '  ret void, !dbg !2',
                '}',
                '!1 = !DIFile(filename: "/usr/include/header.h", directory: "")',
                '!2 = !DILocation(line: 10, scope: !4, inlinedAt: !3)',
                '!3 = !DILocation(line: 20, scope: !4, inlinedAt: !2)',
                '!4 = distinct !DISubprogram(name: "g", scope: !1, file: !1, line: 9)',
            ].join('\n');
            const result = await llvmIrParser.processIr(ir, noFilters);
            expect(result.asm[1].source).toEqual({file: '/usr/include/header.h', line: 10, column: undefined});
        });
    });

    describe('filterDeclarations', () => {
        it('should keep declare lines when filter is off', async () => {
            const result = await llvmIrParser.processIr(irWithDeclarations, {...noFilters});
            const texts = result.asm.map(l => l.text);
            expect(texts).toContain('declare i32 @external_func(i32)');
            expect(texts).toContain('declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)');
        });

        it('should remove declare lines when filter is on', async () => {
            const result = await llvmIrParser.processIr(irWithDeclarations, {
                ...noFilters,
                filterDeclarations: true,
            });
            const texts = result.asm.map(l => l.text);
            expect(texts).not.toContain('declare i32 @external_func(i32)');
            expect(texts).not.toContain('declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)');
        });

        it('should preserve non-declare lines when filter is on', async () => {
            const result = await llvmIrParser.processIr(irWithDeclarations, {
                ...noFilters,
                filterDeclarations: true,
            });
            const texts = result.asm.map(l => l.text);
            expect(texts).toContain('define i32 @foo() {');
            expect(texts).toContain('  ret i32 0');
        });
    });

    // Real-world Julia IR: the compiler emits @jfptr_<name>_<id> dispatch wrappers alongside
    // every function. These are foreign-pointer thunks used for dynamic dispatch and are not
    // user code. Example taken from the pattern described in #6320 (see godbolt.org/z/Prf3W87oP).
    const irWithLibraryFunctions = [
        'define nonnull {}* @julia_square_generic_2345({}** %0, i32 %1) {',
        'top:',
        '  ret {}* null',
        '}',
        '',
        'define nonnull {}* @jfptr_square_generic_2345({}** %0, i32 %1) {',
        'top:',
        '  %2 = call nonnull {}* @julia_square_generic_2345({}** %0, i32 %1)',
        '  ret {}* %2',
        '}',
        '',
        'define nonnull {}* @julia_square_intrinsic_2346({}** %0, i32 %1) {',
        'top:',
        '  ret {}* null',
        '}',
    ].join('\n');

    describe('filterLibraryFunctions', () => {
        it('should keep jfptr_ functions when filter is off', async () => {
            const result = await llvmIrParser.processIr(irWithLibraryFunctions, {...noFilters});
            const texts = result.asm.map(l => l.text);
            expect(texts).toContain('define nonnull {}* @jfptr_square_generic_2345({}** %0, i32 %1) {');
            expect(texts).toContain('  %2 = call nonnull {}* @julia_square_generic_2345({}** %0, i32 %1)');
        });

        it('should remove the entire jfptr_ function body when filter is on', async () => {
            const result = await llvmIrParser.processIr(irWithLibraryFunctions, {
                ...noFilters,
                filterLibraryFunctions: true,
            });
            const texts = result.asm.map(l => l.text);
            expect(texts).not.toContain('define nonnull {}* @jfptr_square_generic_2345({}** %0, i32 %1) {');
            expect(texts).not.toContain('  %2 = call nonnull {}* @julia_square_generic_2345({}** %0, i32 %1)');
        });

        it('should preserve user-defined functions when filter is on', async () => {
            const result = await llvmIrParser.processIr(irWithLibraryFunctions, {
                ...noFilters,
                filterLibraryFunctions: true,
            });
            const texts = result.asm.map(l => l.text);
            expect(texts).toContain('define nonnull {}* @julia_square_generic_2345({}** %0, i32 %1) {');
            expect(texts).toContain('define nonnull {}* @julia_square_intrinsic_2346({}** %0, i32 %1) {');
        });
    });
});

describe('llvm-ir isLlvmIr', () => {
    let llvmIrParser: LlvmIrParser;

    beforeAll(() => {
        const fakeProps = new properties.CompilerProps(languages, properties.fakeProps({}));
        const compilerProps = (fakeProps.get as any).bind(fakeProps, 'c++');
        llvmIrParser = new LlvmIrParser(compilerProps, undefined as unknown as () => LLVMIRDemangler);
    });

    it('should detect IR with debug info', () => {
        const ir = [
            'define dso_local void @_Z4skepi(i32 noundef %0) #0 !dbg !10 {',
            '  call void @llvm.dbg.declare(metadata ptr %2, metadata !16, metadata !DIExpression()), !dbg !17',
            '  ret void, !dbg !18',
            '}',
            '!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1)',
            '!1 = !DIFile(filename: "/app/example.cpp", directory: "/app")',
        ].join('\n');
        expect(llvmIrParser.isLlvmIr(ir)).toBe(true);
    });

    // Issue #9239: clang -fsycl embeds the device IR as a string in the host assembly
    it('should not detect assembly that embeds IR in an offloading section', () => {
        const asm = [
            '_Z4skepi:                               # @_Z4skepi',
            '\tretq',
            '\t.type\t.Lllvm.embedded.object,@object  # @llvm.embedded.object',
            '\t.section\t.llvm.offloading,"e",@llvm_offloading',
            '.Lllvm.embedded.object:',
            '\t.asciz\t"\\020\\377define spir_kernel void @_ZTS2KN(i32 noundef %0) !dbg !11 {\\n  ret void\\n}\\n' +
                '!0 = distinct !DICompileUnit(language: DW_LANG_C_plus_plus_14, file: !1)\\n"',
            '\t.size\t.Lllvm.embedded.object, 2280',
        ].join('\n');
        expect(llvmIrParser.isLlvmIr(asm)).toBe(false);
    });
});
