// Copyright (c) 2017, Compiler Explorer Authors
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

import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

import {describe, expect, it} from 'vitest';
import winston from 'winston';

import {makeLogStream} from '../lib/logger.js';
import * as utils from '../lib/utils.js';
import {newTempDir} from './utils.js';

describe('Splits lines', () => {
    it('handles empty input', () => {
        expect(utils.splitLines('')).toEqual([]);
    });
    it('handles a single line with no newline', () => {
        expect(utils.splitLines('A line')).toEqual(['A line']);
    });
    it('handles a single line with a newline', () => {
        expect(utils.splitLines('A line\n')).toEqual(['A line']);
    });
    it('handles multiple lines', () => {
        expect(utils.splitLines('A line\nAnother line\n')).toEqual(['A line', 'Another line']);
    });
    it('handles multiple lines ending on a non-newline', () => {
        expect(utils.splitLines('A line\nAnother line\nLast line')).toEqual(['A line', 'Another line', 'Last line']);
    });
    it('handles empty lines', () => {
        expect(utils.splitLines('A line\n\nA line after an empty')).toEqual(['A line', '', 'A line after an empty']);
    });
    it('handles a single empty line', () => {
        expect(utils.splitLines('\n')).toEqual(['']);
    });
    it('handles multiple empty lines', () => {
        expect(utils.splitLines('\n\n\n')).toEqual(['', '', '']);
    });
    it('handles \\r\\n lines', () => {
        expect(utils.splitLines('Some\r\nLines\r\n')).toEqual(['Some', 'Lines']);
    });
});

describe('Expands tabs', () => {
    it('leaves non-tabs alone', () => {
        expect(utils.expandTabs('This has no tabs at all')).toEqual('This has no tabs at all');
    });
    it('at beginning of line', () => {
        expect(utils.expandTabs('\tOne tab')).toEqual('        One tab');
        expect(utils.expandTabs('\t\tTwo tabs')).toEqual('                Two tabs');
    });
    it('mid-line', () => {
        expect(utils.expandTabs('0\t1234567A')).toEqual('0       1234567A');
        expect(utils.expandTabs('01\t234567A')).toEqual('01      234567A');
        expect(utils.expandTabs('012\t34567A')).toEqual('012     34567A');
        expect(utils.expandTabs('0123\t4567A')).toEqual('0123    4567A');
        expect(utils.expandTabs('01234\t567A')).toEqual('01234   567A');
        expect(utils.expandTabs('012345\t67A')).toEqual('012345  67A');
        expect(utils.expandTabs('0123456\t7A')).toEqual('0123456 7A');
        expect(utils.expandTabs('01234567\tA')).toEqual('01234567        A');
    });
});

describe('Parses compiler output', () => {
    it('handles simple cases', () => {
        expect(utils.parseOutput('Line one\nLine two', 'bob.cpp')).toEqual([{text: 'Line one'}, {text: 'Line two'}]);
        expect(utils.parseOutput('Line one\nbob.cpp:1 Line two', 'bob.cpp')).toEqual([
            {text: 'Line one'},
            {
                tag: {column: 0, line: 1, text: 'Line two', severity: 3, file: 'bob.cpp'},
                text: '<source>:1 Line two',
            },
        ]);
        expect(utils.parseOutput('Line one\nbob.cpp:1:5: Line two', 'bob.cpp')).toEqual([
            {text: 'Line one'},
            {
                tag: {column: 5, line: 1, text: 'Line two', severity: 3, file: 'bob.cpp'},
                text: '<source>:1:5: Line two',
            },
        ]);
    });
    it('handles windows output', () => {
        expect(utils.parseOutput('bob.cpp(1) Oh noes', 'bob.cpp')).toEqual([
            {
                tag: {column: 0, line: 1, text: 'Oh noes', severity: 3, file: 'bob.cpp'},
                text: '<source>(1) Oh noes',
            },
        ]);
    });
    it('does not treat c2rust AST node lines as source locations', () => {
        expect(utils.parseOutput('CTypeId(42): Located {', 'example.c')).toEqual([{text: 'CTypeId(42): Located {'}]);
    });
    it('replaces all references to input source', () => {
        expect(utils.parseOutput('bob.cpp:1 error in bob.cpp', 'bob.cpp')).toEqual([
            {
                tag: {column: 0, line: 1, text: 'error in <source>', severity: 3, file: 'bob.cpp'},
                text: '<source>:1 error in <source>',
            },
        ]);
    });
    it('treats warnings and notes as the correct severity', () => {
        expect(utils.parseOutput('Line one\nbob.cpp:1:5: warning Line two', 'bob.cpp')).toEqual([
            {text: 'Line one'},
            {
                tag: {column: 5, line: 1, text: 'warning Line two', severity: 2, file: 'bob.cpp'},
                text: '<source>:1:5: warning Line two',
            },
        ]);
        expect(utils.parseOutput('Line one\nbob.cpp:1:5: note Line two', 'bob.cpp')).toEqual([
            {text: 'Line one'},
            {
                tag: {column: 5, line: 1, text: 'note Line two', severity: 1, file: 'bob.cpp'},
                text: '<source>:1:5: note Line two',
            },
        ]);
    });
    it('treats <stdin> as if it were the compiler source', () => {
        expect(
            utils.parseOutput("<stdin>:120:25: error: variable or field 'transform_data' declared void", 'bob.cpp'),
        ).toEqual([
            {
                tag: {
                    column: 25,
                    line: 120,
                    text: "error: variable or field 'transform_data' declared void",
                    severity: 3,
                    file: 'bob.cpp',
                },
                text: "<source>:120:25: error: variable or field 'transform_data' declared void",
            },
        ]);
    });

    it('parser error with full path', () => {
        expect(utils.parseOutput("/app/example.cl:5:30: error: use of undeclared identifier 'ad'")).toEqual([
            {
                tag: {
                    file: 'example.cl',
                    column: 30,
                    line: 5,
                    text: "error: use of undeclared identifier 'ad'",
                    severity: 3,
                },
                text: "example.cl:5:30: error: use of undeclared identifier 'ad'",
            },
        ]);
    });

    it.each([
        [
            'gcc',
            '\x1B[01m\x1B[K/app/foobar.cpp:5:7:\x1B[m\x1B[K \x1B[01;31m\x1B[Kerror: \x1B[m\x1B[Kexpected initializer',
        ],
        ['clang', '\x1B[1m/app/foobar.cpp:5:7: \x1B[0m\x1B[0;1;31merror: \x1B[0m\x1B[1mexpected initializer\x1B[0m'],
    ])('tags coloured %s diagnostics from a build step', (_compiler, line) => {
        expect(utils.parseOutput(line)).toEqual([
            {
                tag: {
                    file: 'foobar.cpp',
                    column: 7,
                    line: 5,
                    text: 'error: expected initializer',
                    severity: 3,
                },
                text: line,
            },
        ]);
    });

    it('handles hyphens in filenames', () => {
        expect(utils.parseOutput('/app/foo-bar.cpp:5:7: error: expected initializer')).toEqual([
            {
                tag: {
                    file: 'foo-bar.cpp',
                    column: 7,
                    line: 5,
                    text: 'error: expected initializer',
                    severity: 3,
                },
                text: 'foo-bar.cpp:5:7: error: expected initializer',
            },
        ]);
    });

    it('removes hyperlink escape sequences', () => {
        expect(
            utils.parseOutput(
                't.c:3:1: warning: control reaches end of non-void function [\x1B]8;;https://gcc.gnu.org/onlinedocs/gcc-14.2.0/gcc/Warning-Options.html#index-Wno-return-type\x1B\\-Wreturn-type\x1B]8;;\x1B\\]',
            ),
        ).toEqual([
            {
                tag: {
                    file: 't.c',
                    line: 3,
                    column: 1,
                    text: 'warning: control reaches end of non-void function [-Wreturn-type]',
                    severity: 2,
                },
                text: 't.c:3:1: warning: control reaches end of non-void function [\x1B]8;;https://gcc.gnu.org/onlinedocs/gcc-14.2.0/gcc/Warning-Options.html#index-Wno-return-type\x1B\\-Wreturn-type\x1B]8;;\x1B\\]',
            },
        ]);
    });
});

describe('Pascal compiler output', () => {
    it('recognize fpc identifier not found error', () => {
        expect(utils.parseOutput('output.pas(13,23) Error: Identifier not found "adsadasd"', 'output.pas')).toEqual([
            {
                tag: {
                    column: 23,
                    line: 13,
                    text: 'Error: Identifier not found "adsadasd"',
                    severity: 3,
                    file: 'output.pas',
                },
                text: '<source>(13,23) Error: Identifier not found "adsadasd"',
            },
        ]);
    });

    it('recognize fpc exiting error', () => {
        expect(
            utils.parseOutput('output.pas(17) Fatal: There were 1 errors compiling module, stopping', 'output.pas'),
        ).toEqual([
            {
                tag: {
                    column: 0,
                    line: 17,
                    text: 'Fatal: There were 1 errors compiling module, stopping',
                    severity: 3,
                    file: 'output.pas',
                },
                text: '<source>(17) Fatal: There were 1 errors compiling module, stopping',
            },
        ]);
    });

    it('removes the temp path', () => {
        expect(
            utils.parseOutput(
                'Compiling /tmp/path/prog.dpr\noutput.pas(17) Fatal: There were 1 errors compiling module, stopping',
                'output.pas',
                '/tmp/path/',
            ),
        ).toEqual([
            {
                text: 'Compiling prog.dpr',
            },
            {
                tag: {
                    column: 0,
                    line: 17,
                    text: 'Fatal: There were 1 errors compiling module, stopping',
                    severity: 3,
                    file: 'output.pas',
                },
                text: '<source>(17) Fatal: There were 1 errors compiling module, stopping',
            },
        ]);
    });
});

describe('Rust compiler output', () => {
    it('handles simple cases', () => {
        expect(utils.parseRustOutput('Line one\nLine two', 'bob.rs')).toEqual([{text: 'Line one'}, {text: 'Line two'}]);
        expect(utils.parseRustOutput('Unrelated\nLine one\n --> bob.rs:1:0\nUnrelated', 'bob.rs')).toEqual([
            {text: 'Unrelated'},
            {
                tag: {file: 'bob.rs', column: 0, line: 1, text: 'Line one', severity: 3},
                text: 'Line one',
            },
            {
                tag: {file: 'bob.rs', column: 0, line: 1, text: '', severity: 3},
                text: ' --> <source>:1:0',
            },
            {text: 'Unrelated'},
        ]);
        expect(utils.parseRustOutput('Line one\n --> bob.rs:1:5', 'bob.rs')).toEqual([
            {
                tag: {file: 'bob.rs', column: 5, line: 1, text: 'Line one', severity: 3},
                text: 'Line one',
            },
            {
                tag: {file: 'bob.rs', column: 5, line: 1, text: '', severity: 3},
                text: ' --> <source>:1:5',
            },
        ]);
        expect(utils.parseRustOutput('Multiple spaces\n   --> bob.rs:1:5', 'bob.rs')).toEqual([
            {
                tag: {file: 'bob.rs', column: 5, line: 1, text: 'Multiple spaces', severity: 3},
                text: 'Multiple spaces',
            },
            {
                tag: {file: 'bob.rs', column: 5, line: 1, text: '', severity: 3},
                text: '   --> <source>:1:5',
            },
        ]);
    });

    it('replaces all references to input source', () => {
        expect(utils.parseRustOutput('error: Error in bob.rs\n --> bob.rs:1:42', 'bob.rs')).toEqual([
            {
                tag: {file: 'bob.rs', column: 42, line: 1, text: 'error: Error in <source>', severity: 3},
                text: 'error: Error in <source>',
            },
            {
                tag: {file: 'bob.rs', column: 42, line: 1, text: '', severity: 3},
                text: ' --> <source>:1:42',
            },
        ]);
    });

    it('treats <stdin> as if it were the compiler source', () => {
        expect(utils.parseRustOutput('error: <stdin> is sad\n --> <stdin>:120:25', 'bob.rs')).toEqual([
            {
                tag: {file: 'bob.rs', column: 25, line: 120, text: 'error: <source> is sad', severity: 3},
                text: 'error: <source> is sad',
            },
            {
                tag: {file: 'bob.rs', column: 25, line: 120, text: '', severity: 3},
                text: ' --> <source>:120:25',
            },
        ]);
    });

    it('removes hyperlink escape sequences', () => {
        expect(
            utils.parseRustOutput(
                'error[\x1B]8;;https://doc.rust-lang.org/error_codes/E0425.html\x07E0425\x1B]8;;\x07]: cannot find value `x` in this scope\n --> <source>:42:27',
            ),
        ).toEqual([
            {
                tag: {
                    line: 42,
                    column: 27,
                    text: 'error[E0425]: cannot find value `x` in this scope',
                    severity: 3,
                },
                text: 'error[\x1B]8;;https://doc.rust-lang.org/error_codes/E0425.html\x07E0425\x1B]8;;\x07]: cannot find value `x` in this scope',
            },
            {
                tag: {
                    line: 42,
                    column: 27,
                    text: '',
                    severity: 3,
                },
                text: ' --> <source>:42:27',
            },
        ]);
    });

    it('emits quickfixes', () => {
        expect(utils.parseRustOutput('error\n --> <source>:42:27\n15  + use std::collections::HashMap;')).toEqual([
            {
                tag: {
                    line: 42,
                    column: 27,
                    text: 'error',
                    severity: 3,
                },
                text: 'error',
            },
            {
                tag: {
                    line: 42,
                    column: 27,
                    text: '',
                    severity: 3,
                },
                text: ' --> <source>:42:27',
            },
            {
                text: '15  + use std::collections::HashMap;',
                tag: {
                    line: 42,
                    column: 27,
                    text: 'error',
                    severity: 3,
                    fixes: [
                        {
                            title: 'Add import for `std::collections::HashMap`',
                            edits: [
                                {
                                    line: 15,
                                    column: 1,
                                    endline: 15,
                                    endcolumn: 1,
                                    text: 'use std::collections::HashMap;\n',
                                },
                            ],
                        },
                    ],
                },
            },
        ]);

        expect(
            utils.parseRustOutput(
                'error\n --> <source>:42:27\n   = help: add `#![feature(num_midpoint_signed)]` to the crate attributes to enable',
            ),
        ).toEqual([
            {
                tag: {
                    line: 42,
                    column: 27,
                    text: 'error',
                    severity: 3,
                },
                text: 'error',
            },
            {
                tag: {
                    line: 42,
                    column: 27,
                    text: '',
                    severity: 3,
                },
                text: ' --> <source>:42:27',
            },
            {
                text: '   = help: add `#![feature(num_midpoint_signed)]` to the crate attributes to enable',
                tag: {
                    line: 42,
                    column: 27,
                    text: 'error',
                    severity: 3,
                    fixes: [
                        {
                            title: 'Add feature flag `num_midpoint_signed`',
                            edits: [
                                {
                                    line: 1,
                                    column: 1,
                                    endline: 1,
                                    endcolumn: 1,
                                    text: '#![feature(num_midpoint_signed)]\n',
                                },
                            ],
                        },
                    ],
                },
            },
        ]);

        expect(
            utils.parseRustOutput(
                'error\n --> <source>:12:2\n12 | }\n   |  ^ consider adding a `main` function to `<source>`',
            ),
        ).toEqual([
            {
                tag: {
                    line: 12,
                    column: 2,
                    text: 'error',
                    severity: 3,
                },
                text: 'error',
            },
            {
                tag: {
                    line: 12,
                    column: 2,
                    text: '',
                    severity: 3,
                },
                text: ' --> <source>:12:2',
            },
            {text: '12 | }'},
            {
                text: '   |  ^ consider adding a `main` function to `<source>`',
                tag: {
                    line: 12,
                    column: 2,
                    text: 'error',
                    severity: 3,
                    fixes: [
                        {
                            title: 'Add a `main` function',
                            edits: [
                                {
                                    line: 12,
                                    column: 2,
                                    endline: 12,
                                    endcolumn: 2,
                                    text: '\n\npub fn main() {}',
                                },
                            ],
                        },
                    ],
                },
            },
        ]);
    });

    it('attaches filenames to errors from multiple files', () => {
        // https://godbolt.org/z/nWE3PTeGf
        // the compilation's files are written beside its main source, at /app, so that is what the names are relative to
        expect(
            utils.parseRustOutput(
                `warning: function \`f1\` is never used
 --> <source>:3:4

warning: function \`f2\` is never used
 --> /app/m.rs:1:4

warning: 2 warnings emitted`,
                '/app/example.rs',
            ),
        ).toEqual([
            {
                text: 'warning: function `f1` is never used',
                tag: {
                    line: 3,
                    column: 4,
                    file: 'example.rs',
                    severity: 2,
                    text: 'warning: function `f1` is never used',
                },
            },
            {
                text: ' --> <source>:3:4',
                tag: {
                    line: 3,
                    column: 4,
                    file: 'example.rs',
                    severity: 3,
                    text: '',
                },
            },
            {text: ''},
            {
                text: 'warning: function `f2` is never used',
                tag: {
                    line: 1,
                    column: 4,
                    file: 'm.rs',
                    severity: 2,
                    text: 'warning: function `f2` is never used',
                },
            },
            {
                text: ' --> /app/m.rs:1:4',
                tag: {
                    line: 1,
                    column: 4,
                    file: 'm.rs',
                    severity: 3,
                    text: '',
                },
            },
            {text: ''},
            {text: 'warning: 2 warnings emitted'},
        ]);
    });

    /**
     * Real rustc 1.96 output for small crates compiled as `/app/example.rs`, the path the sandbox gives the main
     * source. The captures sit in test/rust/diagnostics, and the toolchain's own path is rewritten to a godbolt-style one.
     */
    function rustMarks(capture: string) {
        const output = readFileSync(path.join(__dirname, 'rust', 'diagnostics', `${capture}.txt`), 'utf8');
        return utils
            .parseRustOutput(output, '/app/example.rs')
            .filter(line => line.tag?.text)
            .map(line => [line.tag?.file, line.tag?.line, line.tag?.severity, line.tag?.text]);
    }

    it('names each file of a crate by its path from the main source, so mod.rs files stay apart', () => {
        // `mod a; mod b; mod util;` with a/mod.rs, b/mod.rs and util/fmt.rs: by basename, both mod.rs were `mod.rs`
        expect(rustMarks('multi-file-crate')).toEqual([
            ['b/mod.rs', 2, 3, 'error[E0308]: mismatched types'],
            ['example.rs', 9, 3, 'error[E0308]: mismatched types'],
            ['a/mod.rs', 1, 1, 'note: function defined here'],
            ['example.rs', 10, 3, 'error[E0308]: mismatched types'],
            ['example.rs', 5, 1, 'note: function defined here'],
            ['example.rs', 14, 3, 'error[E0425]: cannot find function `missing_fn` in this scope'],
            ['util/fmt.rs', 2, 2, 'warning: unused variable: `z`'],
        ]);
    });

    it('names a standard library file by its distance from the main source, so it matches no file of the crate', () => {
        // by basename the note was `mod.rs`, which a crate's own mod.rs editor would have taken
        expect(rustMarks('std-note')).toEqual([
            ['example.rs', 3, 3, 'error[E0308]: mismatched types'],
            [
                '../opt/compiler-explorer/rust-1.96.0/lib/rustlib/src/rust/library/alloc/src/vec/mod.rs',
                1003,
                1,
                'note: method defined here',
            ],
        ]);
    });

    it('marks a help with its own location at help severity, not as an error', () => {
        // span_help renders `help:` over a `-->`; it was read as an error headline
        expect(rustMarks('span-help')).toEqual([
            ['example.rs', 2, 2, 'warning: unused import: `a::Speak`'],
            ['example.rs', 7, 3, 'error[E0277]: the trait bound `Dog: Speak` is not satisfied'],
            ['example.rs', 4, 1, 'help: the trait `Speak` is not implemented for `Dog`'],
            ['a/mod.rs', 3, 1, 'help: the trait `Speak` is implemented for `Cat`'],
            ['a/mod.rs', 4, 1, 'note: required by a bound in `talk`'],
            ['example.rs', 9, 3, 'error[E0054]: cannot cast `i32` as `bool`'],
        ]);
    });

    it('marks a location in another file inside a snippet with the label under it', () => {
        // `::: a/mod.rs:3:1` names the enum the variant was looked up in; it was not recognised at all
        expect(rustMarks('secondary-file')).toEqual([
            ['example.rs', 5, 3, 'error[E0616]: field `secret` of struct `Thing` is private'],
            [
                'example.rs',
                6,
                3,
                'error[E0599]: no variant, associated function, or constant named `Fast` found for enum `Mode` in the current scope',
            ],
            ['a/mod.rs', 3, 1, 'variant, associated function, or constant `Fast` not found for this enum'],
            ['example.rs', 7, 3, 'error[E0308]: mismatched types'],
            ['example.rs', 8, 3, 'error[E0061]: this function takes 1 argument but 2 arguments were supplied'],
            ['a/mod.rs', 6, 1, 'note: function defined here'],
        ]);
    });

    it('ends a secondary location that has no label at the next headline', () => {
        // the underline in the help's snippet belongs to the help, not to the unlabelled enum above it
        const output = [
            'error: first',
            ' --> /app/example.rs:1:1',
            '  |',
            ' ::: /app/a/mod.rs:3:1',
            '  |',
            '3 | pub enum Mode { Slow }',
            '  | -------------',
            'help: consider this',
            '  |',
            '1 | x',
            '  | - a label of the help',
        ].join('\n');
        expect(
            utils
                .parseRustOutput(output, '/app/example.rs')
                .filter(line => line.tag?.text)
                .map(line => [line.tag?.file, line.tag?.line, line.tag?.text]),
        ).toEqual([['example.rs', 1, 'error: first']]);
    });
});

describe('Tool output', () => {
    it('removes the relative path', () => {
        expect(
            utils.parseOutput(
                './example.cpp:1:1: Fatal: There were 1 errors compiling module, stopping',
                './example.cpp',
            ),
        ).toEqual([
            {
                tag: {
                    column: 1,
                    line: 1,
                    text: 'Fatal: There were 1 errors compiling module, stopping',
                    severity: 3,
                    file: 'example.cpp',
                },
                text: '<source>:1:1: Fatal: There were 1 errors compiling module, stopping',
            },
        ]);
    });

    it('removes fortran relative path', () => {
        expect(
            utils.parseOutput("./example.f90:5:22: error: No explicit type declared for 'y'", './example.f90'),
        ).toEqual([
            {
                tag: {
                    column: 22,
                    line: 5,
                    text: "error: No explicit type declared for 'y'",
                    severity: 3,
                    file: 'example.f90',
                },
                text: "<source>:5:22: error: No explicit type declared for 'y'",
            },
        ]);
    });

    it('removes the jailed path', () => {
        expect(
            utils.parseOutput(
                '/home/ubuntu/example.cpp:1:1: Fatal: There were 1 errors compiling module, stopping',
                './example.cpp',
            ),
        ).toEqual([
            {
                tag: {
                    column: 1,
                    line: 1,
                    text: 'Fatal: There were 1 errors compiling module, stopping',
                    severity: 3,
                    file: 'example.cpp',
                },
                text: '<source>:1:1: Fatal: There were 1 errors compiling module, stopping',
            },
        ]);
    });
});

describe('Anonymizes all kind of IPs', () => {
    it('Ignores localhost', () => {
        expect(utils.anonymizeIp('localhost')).toEqual('localhost');
        expect(utils.anonymizeIp('localhost:42')).toEqual('localhost:42');
    });
    it('Removes last octet from IPv4 addresses', () => {
        expect(utils.anonymizeIp('127.0.0.0')).toEqual('127.0.0.0');
        expect(utils.anonymizeIp('127.0.0.10')).toEqual('127.0.0.0');
        expect(utils.anonymizeIp('127.0.0.255')).toEqual('127.0.0.0');
    });
    it('Removes last 3 hextets from IPv6 addresses', () => {
        // Not necessarily valid addresses, we're interested in the format
        expect(utils.anonymizeIp('ffff:aaaa:dead:beef')).toEqual('ffff:0:0:0');
        expect(utils.anonymizeIp('bad:c0de::')).toEqual('bad:0:0:0');
        expect(utils.anonymizeIp(':1d7e::c0fe')).toEqual(':0:0:0');
    });
    it('Removes last octet from IPv4-mapped IPv6 addresses', () => {
        expect(utils.anonymizeIp('::ffff:203.0.113.42')).toEqual('::ffff:203.0.113.0');
        expect(utils.anonymizeIp('::FFFF:10.1.2.3')).toEqual('::FFFF:10.1.2.0');
    });
});

describe('Logger functionality', () => {
    it('correctly logs streams split over lines', () => {
        const logs: {level: string; msg: string}[] = [];
        const fakeLog = {log: (level: string, msg: string) => logs.push({level, msg})} as any as winston.Logger;
        const infoStream = makeLogStream('info', fakeLog);
        infoStream.write('first\n');
        infoStream.write('part');
        infoStream.write('ial\n');
        expect(logs).toEqual([
            {
                level: 'info',
                msg: 'first',
            },
            {
                level: 'info',
                msg: 'partial',
            },
        ]);
    });
    it('correctly logs streams to the right destination', () => {
        const logs: {level: string; msg: string}[] = [];
        const fakeLog = {log: (level: string, msg: string) => logs.push({level, msg})} as any as winston.Logger;
        const infoStream = makeLogStream('warn', fakeLog);
        infoStream.write('ooh\n');
        expect(logs).toEqual([
            {
                level: 'warn',
                msg: 'ooh',
            },
        ]);
    });
});

describe('Hash interface', () => {
    it('correctly hashes strings', () => {
        const version = 'Compiler Explorer Tests Version 0';
        expect(utils.getHash('cream cheese', version)).toEqual(
            'cfff2d1f7a213e314a67cce8399160ae884f794a3ee9d4a01cd37a8c22c67d94',
        );
        expect(utils.getHash('large eggs', version)).toEqual(
            '9144dec50b8df5bc5cc24ba008823cafd6616faf2f268af84daf49ac1d24feb0',
        );
        expect(utils.getHash('sugar', version)).toEqual(
            'afa3c89d0f6a61de6805314c9bd7c52d020425a3a3c7bbdfa7c0daec594e5ef1',
        );
    });
    it('correctly hashes objects', () => {
        expect(
            utils.getHash({
                toppings: [
                    {name: 'raspberries', optional: false},
                    {name: 'ground cinnamon', optional: true},
                ],
            }),
        ).toEqual('e205d63abd5db363086621fdc62c4c23a51b733bac5855985a8b56642d570491');
    });
});

describe('GoldenLayout utils', () => {
    it('finds every editor & compiler', async () => {
        const state = JSON.parse(await fs.readFile('test/example-states/default-state.json', 'utf-8'));
        const contents = utils.glGetMainContents(state.content);
        expect(contents).toEqual({
            editors: [
                {source: 'Editor 1', language: 'c++'},
                {source: 'Editor 2', language: 'c++'},
                {source: 'Editor 3', language: 'c++'},
                {source: 'Editor 4', language: 'c++'},
            ],
            compilers: [
                {compiler: 'clang_trunk'},
                {compiler: 'gsnapshot'},
                {compiler: 'clang_trunk'},
                {compiler: 'gsnapshot'},
                {compiler: 'rv32-clang'},
            ],
        });
    });
});

describe('squashes horizontal whitespace', () => {
    it('handles empty input', () => {
        expect(utils.squashHorizontalWhitespace('')).toEqual('');
        expect(utils.squashHorizontalWhitespace(' ')).toEqual('');
        expect(utils.squashHorizontalWhitespace('    ')).toEqual('');
    });
    it('handles leading spaces', () => {
        expect(utils.squashHorizontalWhitespace(' abc')).toEqual(' abc');
        expect(utils.squashHorizontalWhitespace('   abc')).toEqual('  abc');
        expect(utils.squashHorizontalWhitespace('       abc')).toEqual('  abc');
    });
    it('handles interline spaces', () => {
        expect(utils.squashHorizontalWhitespace('abc abc')).toEqual('abc abc');
        expect(utils.squashHorizontalWhitespace('abc   abc')).toEqual('abc abc');
        expect(utils.squashHorizontalWhitespace('abc     abc')).toEqual('abc abc');
    });
    it('handles leading and interline spaces', () => {
        expect(utils.squashHorizontalWhitespace(' abc  abc')).toEqual(' abc abc');
        expect(utils.squashHorizontalWhitespace('  abc abc')).toEqual('  abc abc');
        expect(utils.squashHorizontalWhitespace('  abc     abc')).toEqual('  abc abc');
        expect(utils.squashHorizontalWhitespace('    abc   abc')).toEqual('  abc abc');
    });
});

describe('encodes in our version of base32', () => {
    function doTest(original: string, expected: string) {
        expect(utils.base32Encode(Buffer.from(original))).toEqual(expected);
    }

    // Done by hand to check that they are valid

    it('works for empty strings', () => {
        doTest('', '');
    });

    it('works for lengths multiple of 5 bits', () => {
        doTest('aaaaa', '3Mn4ha7P');
    });

    it('works for lengths not multiple of 5 bits', () => {
        // 3
        doTest('a', '35');

        // 1
        doTest('aa', '3Mn1');

        // 4
        doTest('aaa', '3Mn48');

        // 2
        doTest('aaaa', '3Mn4ha3');
    });

    it('works for some random strings', () => {
        // I also calculated this ones so lets put them
        doTest('foo', '8rrx8');

        doTest('foobar', '8rrx8b7Pc5');
    });
});

const thisFilename = fileURLToPath(import.meta.url);

describe('fileExists', () => {
    it('Returns true for files that exists', async () => {
        await expect(utils.fileExists(thisFilename)).resolves.toBe(true);
    });
    it("Returns false for files that don't exist", async () => {
        await expect(utils.fileExists('./ABC-FileThatDoesNotExist.extension')).resolves.toBe(false);
    });
    it('Returns false for directories that exist', async () => {
        await expect(utils.fileExists(path.resolve(path.dirname(thisFilename)))).resolves.toBe(false);
    });
});

describe('isRegularFile', () => {
    it('returns true for a regular file', async () => {
        const file = path.join(newTempDir(), 'out.s');
        await fs.writeFile(file, 'mov eax, 1');
        await expect(utils.isRegularFile(file)).resolves.toBe(true);
    });
    it('returns false for a missing file', async () => {
        await expect(utils.isRegularFile(path.join(newTempDir(), 'missing.s'))).resolves.toBe(false);
    });
    it('returns false for a directory', async () => {
        const dir = path.join(newTempDir(), 'out.s');
        await fs.mkdir(dir);
        await expect(utils.isRegularFile(dir)).resolves.toBe(false);
    });
    it.skipIf(process.platform === 'win32')('returns false for a FIFO', async () => {
        const fifo = path.join(newTempDir(), 'out.s');
        execFileSync('mkfifo', [fifo]);
        await expect(utils.isRegularFile(fifo)).resolves.toBe(false);
    });
    it.skipIf(process.platform === 'win32')('does not follow a symlink to a regular file', async () => {
        const dir = newTempDir();
        const target = path.join(dir, 'target.s');
        await fs.writeFile(target, 'mov eax, 1');
        const link = path.join(dir, 'out.s');
        await fs.symlink(target, link);
        await expect(utils.isRegularFile(link)).resolves.toBe(false);
    });
});

describe('safe semver', () => {
    it('should understand most kinds of semvers', () => {
        expect(utils.asSafeVer('0')).toEqual('0.0.0');
        expect(utils.asSafeVer('1')).toEqual('1.0.0');

        expect(utils.asSafeVer('1.0')).toEqual('1.0.0');
        expect(utils.asSafeVer('1.1')).toEqual('1.1.0');

        expect(utils.asSafeVer('1.1.0')).toEqual('1.1.0');
        expect(utils.asSafeVer('1.1.1')).toEqual('1.1.1');

        expect(utils.asSafeVer('trunk')).toEqual(utils.magic_semver.trunk);
        expect(utils.asSafeVer('(trunk)')).toEqual(utils.magic_semver.trunk);
        expect(utils.asSafeVer('(123.456.789 test)')).toEqual(utils.magic_semver.non_trunk);

        expect(utils.asSafeVer('0..0')).toEqual(utils.magic_semver.non_trunk);
        expect(utils.asSafeVer('0.0.')).toEqual(utils.magic_semver.non_trunk);
        expect(utils.asSafeVer('0.')).toEqual(utils.magic_semver.non_trunk);
        expect(utils.asSafeVer('.0.0')).toEqual(utils.magic_semver.non_trunk);
        expect(utils.asSafeVer('.0..')).toEqual(utils.magic_semver.non_trunk);
        expect(utils.asSafeVer('0..')).toEqual(utils.magic_semver.non_trunk);

        expect(utils.asSafeVer('123 TEXT')).toEqual('123.0.0');
        expect(utils.asSafeVer('123.456 TEXT')).toEqual('123.456.0');
        expect(utils.asSafeVer('123.456.789 TEXT')).toEqual('123.456.789');
    });
});

describe('tries to load text file', () => {
    it('should load files that exist', async () => {
        const selfText = await utils.tryReadTextFile(thisFilename);
        expect(selfText).toContain('should load files that exist');
    });
    it('should be undefined for non-existent files', async () => {
        const selfText = await utils.tryReadTextFile(thisFilename + '.doesntexist');
        expect(selfText).to.be.undefined;
    });
});

describe('output files', async () => {
    const tmpDir = newTempDir();
    it('should work in simple cases', async () => {
        const filepath = path.join(tmpDir, 'file.txt');
        await utils.outputTextFile(filepath, 'hello');
        expect(await utils.tryReadTextFile(filepath)).toEqual('hello');
    });
    it('should create subddirectories ok', async () => {
        const filepath = path.join(tmpDir, 'a', 'b', 'file.txt');
        await utils.outputTextFile(filepath, 'hello');
        expect(await utils.tryReadTextFile(filepath)).toEqual('hello');
    });
    it('should ensure files exist', async () => {
        const filepath = path.join(tmpDir, 'moo', 'foo', 'file.txt');
        await utils.ensureFileExists(filepath);
        expect(await utils.tryReadTextFile(filepath)).toEqual('');
        await utils.outputTextFile(filepath, 'hello');
        expect(await utils.tryReadTextFile(filepath)).toEqual('hello');
        await utils.ensureFileExists(filepath);
        expect(await utils.tryReadTextFile(filepath)).toEqual('hello');
    });
});

describe('readOutputFile', () => {
    it('reads a file up to the limit', async () => {
        const filepath = path.join(newTempDir(), 'small.txt');
        await fs.writeFile(filepath, 'hello');
        expect(await utils.readOutputFile(filepath, 5, 'utf8')).toEqual('hello');
        expect(await utils.readOutputFile(filepath, 5)).toEqual(Buffer.from('hello'));
    });
    it('reads an empty file', async () => {
        const filepath = path.join(newTempDir(), 'empty.txt');
        await fs.writeFile(filepath, '');
        expect(await utils.readOutputFile(filepath, 0, 'utf8')).toEqual('');
    });
    it('refuses a file over the limit', async () => {
        const filepath = path.join(newTempDir(), 'big.txt');
        await fs.writeFile(filepath, 'hello!');
        const error = await utils.readOutputFile(filepath, 5).catch(e => e);
        expect(error).toBeInstanceOf(utils.OutputFileTooLargeError);
        expect(error).toMatchObject({size: 6, maxBytes: 5});
    });
    it('passes other errors through', async () => {
        await expect(utils.readOutputFile(path.join(newTempDir(), 'missing'), 5)).rejects.toMatchObject({
            code: 'ENOENT',
        });
    });
});

describe('maskRootdirKeepingAppPrefix', () => {
    it('keeps the /app/ prefix, which is the path the compiler is given', () => {
        expect(utils.maskRootdirKeepingAppPrefix('/tmp/compiler-explorer-compiler123-4-abc/example.cpp')).toEqual(
            '/app/example.cpp',
        );
    });

    it('masks an embedded temp path the same way maskRootdir does', () => {
        expect(utils.maskRootdirKeepingAppPrefix('-I/tmp/compiler-explorer-compiler123-4-abc/include')).toEqual(
            '-I/app/include',
        );
    });

    it.each([
        ['-o:/tmp/compiler-explorer-compiler123-4-abc/output.s', '-o:/app/output.s'],
        ['--nimcache:/tmp/compiler-explorer-compiler123-4-abc/output.s.cache', '--nimcache:/app/output.s.cache'],
    ])('keeps the letter before a colon-separated option value in %s', (input, expected) => {
        expect(utils.maskRootdirKeepingAppPrefix(input)).toEqual(expected);
    });

    it.each([
        ['C:/Users/ce/AppData/Local/Temp/compiler-explorer-compilerXYZ/example.cpp', '/app/example.cpp'],
        ['-o:C:/Temp/compiler-explorer-compilerXYZ/output.s', '-o:/app/output.s'],
        ['--out=C:/Temp/compiler-explorer-compilerXYZ/output.s', '--out=/app/output.s'],
        ['In file included from C:/Temp/compiler-explorer-compilerXYZ/a.h', 'In file included from /app/a.h'],
        ['-IC:/Temp/compiler-explorer-compilerXYZ/include', '-IC:/app/include'],
    ])('drops a Windows drive letter only where it starts a token: %s', (input, expected) => {
        expect(utils.maskRootdirKeepingAppPrefix(input)).toEqual(expected);
    });

    it('leaves non-temp paths untouched', () => {
        expect(utils.maskRootdirKeepingAppPrefix('/usr/include/stdio.h')).toEqual('/usr/include/stdio.h');
    });

    it('is idempotent, so masking an already-masked path is a no-op', () => {
        const once = utils.maskRootdirKeepingAppPrefix('/tmp/compiler-explorer-compiler123-4-abc/example.cpp');
        expect(utils.maskRootdirKeepingAppPrefix(once)).toEqual(once);
        const embedded = utils.maskRootdirKeepingAppPrefix('-I/tmp/compiler-explorer-compiler123-4-abc/include');
        expect(utils.maskRootdirKeepingAppPrefix(embedded)).toEqual(embedded);
    });
});

describe('maskRootdir', () => {
    it('masks a CE temp path down to the user-facing filename', () => {
        expect(utils.maskRootdir('/tmp/compiler-explorer-compiler123-4-abc/example.cpp')).toEqual('example.cpp');
    });

    it('keeps /app/ when the temp path is embedded (e.g. a -I include flag)', () => {
        expect(utils.maskRootdir('-I/tmp/compiler-explorer-compiler123-4-abc/include')).toEqual('-I/app/include');
    });

    // The recorded path's tmpdir root need not match this process's os.tmpdir(), so
    // masking keys off the ce_temp_prefix marker, not the root.
    it.each([
        ['/tmp', '/tmp/compiler-explorer-compilerXYZ/example.cpp'],
        ['/usr/tmp', '/usr/tmp/compiler-explorer-compilerXYZ/example.cpp'],
        ['macOS /private/var', '/private/var/folders/ab/xyz/T/compiler-explorer-compilerXYZ/example.cpp'],
        ['Windows', 'C:/Users/ce/AppData/Local/Temp/compiler-explorer-compilerXYZ/example.cpp'],
    ])('masks a temp path rooted at %s regardless of the local tmpdir', (_root, input) => {
        expect(utils.maskRootdir(input)).toEqual('example.cpp');
    });

    it('leaves non-temp paths untouched', () => {
        expect(utils.maskRootdir('/usr/include/stdio.h')).toEqual('/usr/include/stdio.h');
    });

    // Callers reach here through type holes that hand over an undefined, which is what the
    // falsy guard is for. Both entry points have to survive it, not just one.
    it.each([undefined, null, ''])('hands %p straight back', input => {
        expect(utils.maskRootdir(input as unknown as string)).toEqual(input);
        expect(utils.maskRootdirKeepingAppPrefix(input as unknown as string)).toEqual(input);
    });

    // The marker segment must be followed by `/`, so a bare dir with no trailing slash
    // is left alone. (Real inputs always name a file inside the dir.)
    it('leaves a bare temp dir with no trailing slash untouched', () => {
        expect(utils.maskRootdir('/tmp/compiler-explorer-compiler123-4-abc')).toEqual(
            '/tmp/compiler-explorer-compiler123-4-abc',
        );
    });

    it('masks a bare temp dir with a trailing slash to empty', () => {
        expect(utils.maskRootdir('/tmp/compiler-explorer-compiler123-4-abc/')).toEqual('');
    });

    it('leaves paths with invalid marker suffix chars untouched', () => {
        expect(utils.maskRootdir('/tmp/compiler-explorer-compiler+bad/example.cpp')).toEqual(
            '/tmp/compiler-explorer-compiler+bad/example.cpp',
        );
    });

    it('handles long non-matching path-like inputs without altering them', () => {
        const input = `-I/${'segment/'.repeat(4000)}not-temp/include`;
        expect(utils.maskRootdir(input)).toEqual(input);
    });

    // The regex stops at whitespace (so multi-token output lines aren't over-masked),
    // so a temp root containing a space is only masked from the last space onward.
    it('masks only from the last space in a spaced temp root (documented limitation)', () => {
        expect(utils.maskRootdir('/tmp/with space/compiler-explorer-compilerXXX/example.cpp')).toEqual(
            '/tmp/with space/app/example.cpp',
        );
    });

    it('passes empty input through unchanged', () => {
        expect(utils.maskRootdir('')).toEqual('');
    });
});

describe('resolveWithinDir', () => {
    it('joins a filename onto the directory', () => {
        if (process.platform === 'win32') {
            expect(utils.resolveWithinDir('c:/tmp/somefolder', 'test.h')).toEqual('c:\\tmp\\somefolder\\test.h');
            expect(utils.resolveWithinDir('c:/tmp/somefolder', 'test.txt')).toEqual('c:\\tmp\\somefolder\\test.txt');
        } else {
            expect(utils.resolveWithinDir('/tmp/somefolder', 'test.h')).toEqual('/tmp/somefolder/test.h');
            expect(utils.resolveWithinDir('/tmp/somefolder', 'test.txt')).toEqual('/tmp/somefolder/test.txt');
        }
    });

    it('allows a subdirectory of the directory', () => {
        expect(utils.resolveWithinDir('/tmp/somefolder', 'subfolder/hello.h')).toEqual(
            path.normalize('/tmp/somefolder/subfolder/hello.h'),
        );
    });

    it('rejects a filename that traverses out of the directory', () => {
        expect(() => utils.resolveWithinDir('/tmp/somefolder', '../test.h')).toThrow(Error);
        expect(() => utils.resolveWithinDir('/tmp/somefolder', './../test.h')).toThrow(Error);
        expect(() => utils.resolveWithinDir('/tmp/somefolder', 'test_hello/../../etc/passwd')).toThrow(Error);
    });

    it('rejects a sibling that shares the directory name as a prefix', () => {
        expect(() => utils.resolveWithinDir('/tmp/somefolder', '../somefolder-evil/test.h')).toThrow(Error);
        expect(() => utils.resolveWithinDir('/tmp/somefolder', '../somefolder.txt')).toThrow(Error);
    });

    it('rejects a filename that resolves to the directory itself', () => {
        expect(() => utils.resolveWithinDir('/tmp/somefolder', '')).toThrow(Error);
        expect(() => utils.resolveWithinDir('/tmp/somefolder', '.')).toThrow(Error);
    });

    it('reports containment without joining', () => {
        expect(utils.isPathInside('/tmp/somefolder', '/tmp/somefolder/test.h')).toBe(true);
        expect(utils.isPathInside('/tmp/somefolder', '/tmp/somefolder/sub/test.h')).toBe(true);
        expect(utils.isPathInside('/tmp/somefolder', '/tmp/somefolder')).toBe(false);
        expect(utils.isPathInside('/tmp/somefolder', '/tmp/somefolder-evil/test.h')).toBe(false);
        expect(utils.isPathInside('/tmp/somefolder', '/tmp/test.h')).toBe(false);
    });

    it('anchors an absolute filename inside the directory rather than honouring it', () => {
        expect(utils.resolveWithinDir('/tmp/somefolder', '/tmp/someotherfolder/test.h')).toEqual(
            path.normalize('/tmp/somefolder/tmp/someotherfolder/test.h'),
        );
        if (process.platform === 'win32') {
            expect(utils.resolveWithinDir('/tmp/somefolder', '\\test.h')).toEqual('\\tmp\\somefolder\\test.h');
        }
    });
});

describe('checkCustomOutputFilename', () => {
    it('accepts a filename that stays inside the compilation directory', () => {
        for (const filename of [undefined, null, '', 'output.s', 'sub/dir/out.o', 'a/../b.s', '/abs/but/contained']) {
            expect(utils.checkCustomOutputFilename(filename)).toBeNull();
        }
    });

    it('rejects a filename that escapes the compilation directory', () => {
        for (const filename of [
            '.',
            'a/..',
            '..',
            '../x',
            'a/../../x',
            '../../../../some/other/path',
            '/../x',
            '//..//x',
            '../ce-compilation-dir/x',
            '../../ce-compilation-dir/x',
        ]) {
            expect(utils.checkCustomOutputFilename(filename)).toBe('Invalid filename');
        }
    });

    it('lets a build system that names its artifact from a subdirectory reach the project root', () => {
        for (const filename of ['../output.s', '../src/main.o', 'out/../../output.s']) {
            expect(utils.checkCustomOutputFilename(filename, 'build')).toBeNull();
        }
        for (const filename of ['..', '../..', '../../x', '/../../x', '../../build/x']) {
            expect(utils.checkCustomOutputFilename(filename, 'build')).toBe('Invalid filename');
        }
    });

    it('rejects a filename that is not a string', () => {
        for (const filename of [0, 5, false, true, {}, ['out.s']]) {
            expect(utils.checkCustomOutputFilename(filename)).toBe('Invalid filename');
        }
    });
});

describe('allSettledOrThrow', () => {
    it('resolves to the values in order', async () => {
        expect(await utils.allSettledOrThrow([Promise.resolve(1), 'two', Promise.resolve(3)])).toEqual([1, 'two', 3]);
    });

    it('waits for every promise to settle before rejecting with the first rejection', async () => {
        let slowFinished = false;
        const slow = new Promise<void>(resolve =>
            setTimeout(() => {
                slowFinished = true;
                resolve();
            }, 20),
        );

        await expect(
            utils.allSettledOrThrow([Promise.reject(new Error('first')), slow, Promise.reject(new Error('second'))]),
        ).rejects.toThrow('first');
        expect(slowFinished).toBe(true);
    });
});
