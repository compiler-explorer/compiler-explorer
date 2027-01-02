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

import {describe, expect, it} from 'vitest';

import {SourceHandlerContext, SourceLineHandler} from '../lib/parsers/source-line-handler.js';

describe('SourceLineHandler tests', () => {
    const handler = new SourceLineHandler();
    const context: SourceHandlerContext = {
        files: {
            1: '/path/to/source.cpp',
            2: '/path/to/header.h',
        },
        dontMaskFilenames: false,
    };

    describe('handleSourceTag', () => {
        it('should parse basic .loc directive', () => {
            const result = handler.handleSourceTag('\t.loc\t1 23 0', context);
            expect(result).toEqual({
                file: '/path/to/source.cpp',
                line: 23,
            });
        });

        it('should parse .loc directive with column', () => {
            const result = handler.handleSourceTag('\t.loc\t1 23 5', context);
            expect(result).toEqual({
                file: '/path/to/source.cpp',
                line: 23,
                column: 5,
            });
        });

        it('should return null for non-matching lines', () => {
            const result = handler.handleSourceTag('mov rax, rbx', context);
            expect(result).toBeNull();
        });

        it('should handle dontMaskFilenames flag', () => {
            const contextWithMasking: SourceHandlerContext = {
                ...context,
                dontMaskFilenames: true,
            };
            const result = handler.handleSourceTag('\t.loc\t1 23 0', contextWithMasking);
            expect(result).toEqual({
                file: '/path/to/source.cpp',
                line: 23,
                mainsource: false,
            });
        });
    });

    describe('handleSourceTag on inlined code', () => {
        const stlDir = '/opt/compiler-explorer/gcc-snapshot/include/c++/17.0.0/bits';
        const inlinedContext: SourceHandlerContext = {
            files: {
                1: '/tmp/compiler-explorer-compiler2026abc/example.cpp',
                2: `${stlDir}/stl_vector.h`,
                3: `${stlDir}/new_allocator.h`,
            },
            dontMaskFilenames: false,
        };
        // clang trunk on a multi-file program: the user's header is in the .file table without a directory
        const multiFileContext: SourceHandlerContext = {
            files: {0: '/app/example.cpp', 1: 'example.cpp', 2: `${stlDir}/stl_vector.h`, 6: 'helper.h'},
            dontMaskFilenames: true,
        };

        it('should attribute Julia code inlined from Base to the call site in the source', () => {
            const juliaContext: SourceHandlerContext = {
                files: {1: '/app/example.jl', 2: '/cefs/8a/8a63_julia-nightly/share/julia/base/int.jl'},
                dontMaskFilenames: false,
            };
            const result = handler.handleSourceTag(
                '\t.loc\t2 89 1 prologue_end # int.jl:89:1 @[ /app/example.jl:2 ]',
                juliaContext,
            );
            expect(result).toEqual({file: null, line: 2});
        });

        it('should follow a nested chain of headers to the call site in the source', () => {
            const result = handler.handleSourceTag(
                `\t.loc\t3 252 4 # ${stlDir}/new_allocator.h:252:4 @[ ${stlDir}/alloc_traits.h:725:8 ` +
                    `@[ ${stlDir}/stl_vector.h:1463:6 @[ example.cpp:2:43 ] ] ]`,
                inlinedContext,
            );
            expect(result).toEqual({file: null, line: 2, column: 43});
        });

        it('should keep the location in the source of code inlined from the source', () => {
            const result = handler.handleSourceTag(
                '\t.loc\t1 3 33 prologue_end # example.cpp:3:33 @[ example.cpp:4:23 ]',
                inlinedContext,
            );
            expect(result).toEqual({file: null, line: 3, column: 33});
        });

        it("should keep the location in the user's own header", () => {
            const result = handler.handleSourceTag(
                '\t.loc\t6 3 12 prologue_end # helper.h:3:12 @[ example.cpp:3:12 ]',
                multiFileContext,
            );
            expect(result).toEqual({file: 'helper.h', line: 3, column: 12, mainsource: false});
        });

        it("should attribute library code inlined into the user's header to the header", () => {
            const result = handler.handleSourceTag(
                `\t.loc\t2 1460 20 prologue_end # ${stlDir}/stl_vector.h:1460:20 @[ helper.h:3:7 @[ example.cpp:3:5 ] ]`,
                multiFileContext,
            );
            expect(result).toEqual({file: 'helper.h', line: 3, column: 7, mainsource: false});
        });

        it('should look up call sites in the .file table before taking them for the source', () => {
            const baseDir = '/cefs/94/9455_julia-nightly/share/julia/base';
            const juliaContext: SourceHandlerContext = {
                files: {
                    1: '/app/example.jl',
                    2: `${baseDir}/float.jl`,
                    3: `${baseDir}/promotion.jl`,
                    4: `${baseDir}/number.jl`,
                },
                dontMaskFilenames: false,
            };
            const result = handler.handleSourceTag(
                '\t.loc\t2 246 1 prologue_end # float.jl:246:1 @[ number.jl:7 @[ promotion.jl:410 ' +
                    '@[ promotion.jl:435 @[ promotion.jl:464 @[ /app/example.jl:2 ] ] ] ] ]',
                juliaContext,
            );
            expect(result).toEqual({file: null, line: 2});
        });

        it('should keep the location when no call site is in the source', () => {
            const result = handler.handleSourceTag(
                `\t.loc\t3 172 29 # ${stlDir}/new_allocator.h:172:29 @[ ${stlDir}/stl_vector.h:430:15 ]`,
                inlinedContext,
            );
            expect(result).toEqual({file: `${stlDir}/new_allocator.h`, line: 172, column: 29});
        });

        it('should mark the call site as the main source when filenames are not masked', () => {
            const result = handler.handleSourceTag(
                `\t.loc\t2 1460 20 # ${stlDir}/stl_vector.h:1460:20 @[ example.cpp:2:43 ]`,
                {
                    ...inlinedContext,
                    dontMaskFilenames: true,
                },
            );
            expect(result).toEqual({file: 'example.cpp', line: 2, column: 43, mainsource: true});
        });

        it('should read the chain after an ARM comment character', () => {
            const result = handler.handleSourceTag(
                `\t.loc\t2 1460 20 @ ${stlDir}/stl_vector.h:1460:20 @[ example.cpp:2:43 ]`,
                inlinedContext,
            );
            expect(result).toEqual({file: null, line: 2, column: 43});
        });

        it('should read a call site without a column, and one whose path has a drive letter', () => {
            expect(
                handler.handleSourceTag(
                    `\t.loc\t2 2274 0 # ${stlDir}/stl_vector.h:2274 @[ example.cpp:7 ]`,
                    inlinedContext,
                ),
            ).toEqual({file: null, line: 7});
            expect(
                handler.handleSourceTag(
                    `\t.loc\t2 2274 0 # ${stlDir}/stl_vector.h:2274 @[ C:\\Users\\me\\Temp\\example.cpp:7:3 ]`,
                    inlinedContext,
                ),
            ).toEqual({file: null, line: 7, column: 3});
        });
    });

    describe('handleD2Tag', () => {
        it('should parse .d2line directive', () => {
            const result = handler.handleD2Tag('\t.d2line 42');
            expect(result).toEqual({
                file: null,
                line: 42,
            });
        });

        it('should return null for non-matching lines', () => {
            const result = handler.handleD2Tag('mov rax, rbx');
            expect(result).toBeNull();
        });
    });

    describe('handleCVTag', () => {
        it('should parse .cv_loc directive', () => {
            const result = handler.handleCVTag('\t.cv_loc 1 2 42 5', context);
            expect(result).toEqual({
                file: '/path/to/header.h',
                line: 42,
                column: 5,
            });
        });

        it('should parse .cv_loc directive without column', () => {
            const result = handler.handleCVTag('\t.cv_loc 1 1 23 0', context);
            expect(result).toEqual({
                file: '/path/to/source.cpp',
                line: 23,
            });
        });

        it('should return null for non-matching lines', () => {
            const result = handler.handleCVTag('mov rax, rbx', context);
            expect(result).toBeNull();
        });
    });

    describe('handle6502Debug', () => {
        it('should parse .dbg line directive', () => {
            const result = handler.handle6502Debug('\t.dbg line, "test.asm", 42', context);
            expect(result).toEqual({
                file: 'test.asm',
                line: 42,
            });
        });

        it('should return null for .dbg line end directive', () => {
            const result = handler.handle6502Debug('\t.dbg line end', context);
            expect(result).toBeNull();
        });

        it('should return null for non-matching lines', () => {
            const result = handler.handle6502Debug('mov rax, rbx', context);
            expect(result).toBeNull();
        });
    });

    describe('handleStabs', () => {
        it('should handle stab type 68', () => {
            const result = handler.handleStabs('\t.stabn 68,0,42,.');
            expect(result).toEqual({
                file: null,
                line: 42,
            });
        });

        it('should handle stab type 132', () => {
            const result = handler.handleStabs('\t.stabn 132,0,42,.');
            expect(result).toBeNull();
        });

        it('should return undefined for non-matching lines', () => {
            const result = handler.handleStabs('mov rax, rbx');
            expect(result).toBeUndefined();
        });
    });

    describe('processSourceLine', () => {
        it('should process source tag', () => {
            const result = handler.processSourceLine('\t.loc\t1 23 0', context);
            expect(result.source).toEqual({
                file: '/path/to/source.cpp',
                line: 23,
            });
            expect(result.resetPrevLabel).toBe(false);
        });

        it('should clear the source at the end of 6502 debug info', () => {
            const result = handler.processSourceLine('\t.dbg line end', context);
            expect(result.source).toBeNull();
            expect(result.resetPrevLabel).toBe(false);
        });

        it('should return undefined for non-source lines', () => {
            const result = handler.processSourceLine('mov rax, rbx', context);
            expect(result.source).toBeUndefined();
            expect(result.resetPrevLabel).toBe(false);
        });
    });
});
