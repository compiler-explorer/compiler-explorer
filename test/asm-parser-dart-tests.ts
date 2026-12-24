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

import {DartAsmParser} from '../lib/parsers/asm-parser-dart.js';

// Trimmed objdump output for a Dart 3.5.4 AOT snapshot of a program with two files
const DART_OBJDUMP = `
0000000000093ff8 <total>:
total():
file:///tmp/compiler-explorer-compiler2026-abc/example.dart:7
   93ff8:	55                                              	push   %rbp
   94075:	e8 5a 00 00 00                                  	call   940d4 <cube>
dart:_internal/iterable.dart:348
   9407a:	48 8b 4d f0                                     	mov    -0x10(%rbp),%rcx
ListIterator.moveNext():
dart:_internal/iterable.dart:348
   9407e:	48 03 c8                                        	add    %rax,%rcx
total():
file:///tmp/compiler-explorer-compiler2026-abc/example.dart:3
   940b6:	cc                                              	int3

00000000000940d4 <cube>:
cube():
file:///tmp/compiler-explorer-compiler2026-abc/helper.dart:4
   940d4:	55                                              	push   %rbp

000000000008f48c <print>:
print():
   8f48c:	55                                              	push   %rbp
dart:core/print.dart:20
   8f4af:	48 89 78 07                                     	mov    %rdi,0x7(%rax)
`;

describe('Dart asm parser', () => {
    function sources(dontMaskFilenames: boolean) {
        const filters = {binary: true, libraryCode: true, dontMaskFilenames};
        const {asm} = new DartAsmParser().process(DART_OBJDUMP, filters);
        return asm.map(({text, source}) => [text.trim(), source && [source.file, source.line, source.mainsource]]);
    }

    it('names the source files when they are not masked', () => {
        expect(sources(true)).toEqual([
            ['total:', null],
            ['push   %rbp', ['example.dart', 7, true]],
            ['call   940d4 <cube>', ['example.dart', 7, true]],
            ['mov    -0x10(%rbp),%rcx', ['dart:_internal/iterable.dart', 348, false]],
            ['add    %rax,%rcx', ['dart:_internal/iterable.dart', 348, false]],
            ['int3', ['example.dart', 3, true]],
            ['cube:', null],
            ['push   %rbp', ['helper.dart', 4, false]],
        ]);
    });

    it('masks only the main source file', () => {
        const files = sources(false).map(([, source]) => source && source[0]);
        expect(files).toEqual([
            null,
            null,
            null,
            'dart:_internal/iterable.dart',
            'dart:_internal/iterable.dart',
            null,
            null,
            'helper.dart',
        ]);
    });

    it('links calls only to functions that are not hidden', () => {
        const callToPrint = '   9407a:	e8 0d b4 ff ff                                  	call   8f48c <print>\n';
        const objdump = DART_OBJDUMP.replace('dart:_internal', `${callToPrint}dart:_internal`);
        const {asm, labelDefinitions} = new DartAsmParser().process(objdump, {binary: true, libraryCode: true});

        expect(labelDefinitions).toEqual({'93ff8': 1, '940d4': 8});
        const calls = asm.filter(line => line.text.includes('call'));
        expect(calls.map(line => line.labels?.map(label => label.name))).toEqual([['cube'], []]);
    });

    it('tells functions with the same name apart', () => {
        // A user's `f`, another that calls it and jumps within itself, and a hidden library one that they both call
        const objdump = `
0000000000001000 <f>:
f():
file:///app/example.dart:1
    1000:	e8 fb 1f 00 00                                  	call   3000 <f>
    1005:	c3                                              	ret

0000000000002000 <f>:
f():
file:///app/example.dart:2
    2000:	e8 fb ef ff ff                                  	call   1000 <f>
    2005:	e8 f6 0f 00 00                                  	call   3000 <f>
    200a:	eb f9                                           	jmp    2005 <f+0x5>

0000000000003000 <f>:
f():
dart:core/print.dart:20
    3000:	c3                                              	ret
`;
        const {asm, labelDefinitions} = new DartAsmParser().process(objdump, {binary: true, libraryCode: true});
        const links = asm.map(({text, labels}) => [
            text.trim(),
            labels!.map(label => labelDefinitions![label.target!]),
        ]);
        expect(links).toEqual([
            ['f:', []],
            ['call   3000 <f>', []],
            ['ret', []],
            ['f:', []],
            ['call   1000 <f>', [1]],
            ['call   3000 <f>', []],
            ['jmp    2005 <f+0x5>', [4]],
        ]);
    });

    it('says so when it cuts a function that passed the limit before its first line in the program', () => {
        class ShortOutputParser extends DartAsmParser {
            protected override maxAsmLines = 3;
        }
        const objdump = `
0000000000001000 <f>:
f():
    1000:	55                                              	push   %rbp
    1001:	48 89 e5                                        	mov    %rsp,%rbp
    1004:	50                                              	push   %rax
    1005:	51                                              	push   %rcx
file:///app/example.dart:1
    1006:	c3                                              	ret

0000000000002000 <g>:
g():
file:///app/example.dart:2
    2000:	c3                                              	ret
`;
        const {asm} = new ShortOutputParser().process(objdump, {binary: true, libraryCode: true});
        const lines = asm.map(({text}) => text.trim());
        expect(lines).toEqual(['f:', 'push   %rbp', 'mov    %rsp,%rbp', '[truncated; too many lines]']);
    });
});
