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

import {beforeAll, describe, expect, it} from 'vitest';

import {CompilerArguments} from '../../lib/compiler-arguments.js';
import {
    BaseParser,
    ClangParser,
    GCCParser,
    GHCParser,
    GlslangParser,
    GnuCobolParser,
    ICCParser,
    PascalParser,
    RustParser,
    TableGenParser,
    VCParser,
} from '../../lib/compilers/argument-parsers.js';
import {FakeCompiler} from '../../lib/compilers/fake-for-test.js';

function makeCompiler(stdout?: string, stderr?: string, code?: number) {
    if (code === undefined) code = 0;
    const compiler = new FakeCompiler({lang: 'c++'}) as any;
    compiler.exec = () => Promise.resolve({code: code, stdout: stdout || '', stderr: stderr || ''});
    compiler.execCompilerCached = compiler.exec;
    compiler.possibleArguments = new CompilerArguments('g82');
    return compiler;
}

describe('option parser', () => {
    it('should do nothing for the base parser', async () => {
        const compiler = makeCompiler();
        const parser = new BaseParser(compiler);
        await expect(parser.parse()).resolves.toEqual(compiler);
    });
    it('should handle empty options', async () => {
        const compiler = makeCompiler();
        const parser = new BaseParser(compiler);
        await expect(parser.getOptions('')).resolves.toEqual({});
    });
    it('should parse single-dash options', async () => {
        const compiler = makeCompiler('-foo\n');
        const parser = new BaseParser(compiler);
        await expect(parser.getOptions('')).resolves.toEqual({
            '-foo': {
                description: '',
                timesused: 0,
            },
        });
    });
    it('should parse double-dash options', async () => {
        const compiler = makeCompiler('--foo\n');
        const parser = new BaseParser(compiler);
        await expect(parser.getOptions('')).resolves.toEqual({
            '--foo': {
                description: '',
                timesused: 0,
            },
        });
    });
    it('should parse stderr options', async () => {
        const compiler = makeCompiler('', '--bar=monkey\n');
        const parser = new BaseParser(compiler);
        await expect(parser.getOptions('')).resolves.toEqual({
            '--bar=monkey': {
                description: '',
                timesused: 0,
            },
        });
    });
    it('handles non-option text', async () => {
        const compiler = makeCompiler('-foo=123\nthis is a fish\n-badger=123');
        const parser = new BaseParser(compiler);
        await expect(parser.getOptions('')).resolves.toEqual({
            '-foo=123': {description: 'this is a fish', timesused: 0},
            '-badger=123': {description: '', timesused: 0},
        });
    });
    it('should ignore if errors occur', async () => {
        const compiler = makeCompiler('--foo\n', '--bar\n', 1);
        const parser = new BaseParser(compiler);
        await expect(parser.getOptions('')).resolves.toEqual({});
    });
    it('reads help from a compiler that prints it and then fails', async () => {
        const parser = new GlslangParser(makeCompiler('--foo\n', '--bar\n', 1));
        expect(Object.keys(await parser.getOptions(''))).toEqual(['--foo', '--bar']);
    });
    it('ignores stderr for a compiler whose help is only on stdout', async () => {
        const parser = new GHCParser(makeCompiler('    -foo\n', '    -bar\n'));
        expect(Object.keys(await parser.getOptions(''))).toEqual(['-foo']);
    });
});

describe('gcc parser', () => {
    it('should handle empty options', async () => {
        const compiler = makeCompiler();
        const parser = new GCCParser(compiler);
        const result = await parser.parse();
        expect(result.compiler).not.toHaveProperty('supportsGccDump');
        expect(result.compiler.options).toEqual('');
    });
    it('should handle options', async () => {
        const compiler = makeCompiler('-masm=intel\n-fdiagnostics-color=[blah]\n-fdump-tree-all');
        const parser = new GCCParser(compiler);
        const result = await parser.parse();
        expect(result.compiler.supportsGccDump).toBe(true);
        expect(result.compiler.supportsIntel).toBe(true);
        expect(result.compiler.intelAsm).toEqual('-masm=intel');
        expect(result.compiler.options).toEqual('-fdiagnostics-color=always');
    });
    it('should handle undefined options', async () => {
        const compiler = makeCompiler('-fdiagnostics-color=[blah]');
        const parser = new GCCParser(compiler);
        const result = await parser.parse();
        expect(result.compiler.options).toEqual('-fdiagnostics-color=always');
    });
    it('should detect supportsSarif from GCC help options', async () => {
        const compiler = makeCompiler('-fdiagnostics-format=[text|sarif-stderr|sarif-file]  Select output format.');
        const parser = new GCCParser(compiler);
        const result = await parser.parse();
        expect(result.compiler.supportsSarif).toBe(true);
    });
    it('should detect supportsSarif from -fdiagnostics-add-output=', async () => {
        const compiler = makeCompiler('-fdiagnostics-add-output=  Add output format.');
        const parser = new GCCParser(compiler);
        const result = await parser.parse();
        expect(result.compiler.supportsSarif).toBe(true);
    });
    it('should not set supportsSarif on older GCC without sarif', async () => {
        const compiler = makeCompiler('-fdiagnostics-format=[text|json]  Select output format.');
        const parser = new GCCParser(compiler);
        const result = await parser.parse();
        expect(result.compiler.supportsSarif).toBeUndefined();
    });
    it('should prefer general help descriptions regardless of completion order', async () => {
        const compiler = makeCompiler();
        compiler.execCompilerCached = async (_exe: string, args: string[]) => {
            const helpArg = args[args.length - 1];
            await new Promise(resolve => setTimeout(resolve, helpArg === '--help' ? 0 : 10));
            return {
                code: 0,
                stdout: `  -v  Description from ${helpArg}`,
                stderr: '',
            };
        };

        const parser = new GCCParser(compiler);
        await parser.parse();

        expect(compiler.possibleArguments.possibleArguments['-v'].description).toBe('Description from --help');
    });
});

describe('clang parser', () => {
    it('should handle empty options', async () => {
        const compiler = makeCompiler();
        const parser = new ClangParser(compiler);
        const result = await parser.parse();
        expect(result.compiler.options).toEqual('');
    });
    it('should handle options', async () => {
        const compiler = makeCompiler('  -fno-crash-diagnostics\n  -fsave-optimization-record\n  -fcolor-diagnostics');
        const parser = new ClangParser(compiler);
        const result = await parser.parse();
        expect(result.compiler.supportsOptOutput).toBe(true);
        expect(result.compiler.optArg).toEqual('-fsave-optimization-record');
        expect(result.compiler.options).toContain('-fcolor-diagnostics');
        expect(result.compiler.options).toContain('-fno-crash-diagnostics');
        expect(result.compiler.options).not.toContain('-fsave-optimization-record');
        expect(result.compiler.supportsSarif).toBeUndefined();
    });
    it('should detect supportsSarif when clang SARIF probe emits SARIF 2.1.0', async () => {
        const compiler = makeCompiler('  -fsyntax-only\n  -fcolor-diagnostics');
        const baseExec = compiler.execCompilerCached;
        compiler.execCompilerCached = (_exe: string, args: string[]) => {
            if (args.includes('-fdiagnostics-format=sarif')) {
                return Promise.resolve({
                    code: 0,
                    stdout: '',
                    stderr: '{"version":"2.1.0","runs":[]}',
                });
            }
            return baseExec();
        };
        const parser = new ClangParser(compiler);
        const result = await parser.parse();
        expect(result.compiler.supportsSarif).toBe(true);
    });
    it('should skip clang SARIF probe when -fsyntax-only is unsupported (non-C-family tools)', async () => {
        const compiler = makeCompiler('  -fcolor-diagnostics');
        let probed = false;
        const baseExec = compiler.execCompilerCached;
        compiler.execCompilerCached = (_exe: string, args: string[]) => {
            if (args.includes('-fdiagnostics-format=sarif')) {
                probed = true;
                return Promise.resolve({code: 0, stdout: '', stderr: '{"version":"2.1.0","runs":[]}'});
            }
            return baseExec();
        };
        const parser = new ClangParser(compiler);
        const result = await parser.parse();
        expect(probed).toBe(false);
        expect(result.compiler.supportsSarif).toBeUndefined();
    });
});

describe('pascal parser', () => {
    it('should handle empty options', async () => {
        const compiler = makeCompiler();
        const parser = new PascalParser(compiler);
        const result = await parser.parse();
        expect(result.compiler.options).toEqual('');
    });
});

describe('popular compiler arguments', () => {
    let compiler;

    beforeAll(() => {
        compiler = makeCompiler(
            '  -fsave-optimization-record\n  -x\n  -g\n  -fcolor-diagnostics\n  -O<number>  Optimization level\n  -std=<c++11,c++14,c++17z>',
        );
    });

    it('should return 5 arguments', async () => {
        const parser = new ClangParser(compiler);
        const result = await parser.parse();
        expect(result.possibleArguments.getPopularArguments()).toEqual({
            '-O<number>': {description: 'Optimization level', timesused: 0},
            '-fcolor-diagnostics': {description: '', timesused: 0},
            '-fsave-optimization-record': {description: '', timesused: 0},
            '-g': {description: '', timesused: 0},
            '-x': {description: '', timesused: 0},
        });
    });

    it('should return arguments except the ones excluded', async () => {
        const parser = new ClangParser(compiler);
        const result = await parser.parse();
        expect(result.possibleArguments.getPopularArguments(['-O3', '--hello'])).toEqual({
            '-fcolor-diagnostics': {description: '', timesused: 0},
            '-fsave-optimization-record': {description: '', timesused: 0},
            '-g': {description: '', timesused: 0},
            '-x': {description: '', timesused: 0},
            '-std=<c++11,c++14,c++17z>': {description: '', timesused: 0},
        });
    });

    it('should be able to exclude special params with assignments', async () => {
        const parser = new ClangParser(compiler);
        const result = await parser.parse();
        expect(result.possibleArguments.getPopularArguments(['-std=c++14', '-g', '--hello'])).toEqual({
            '-O<number>': {description: 'Optimization level', timesused: 0},
            '-fcolor-diagnostics': {description: '', timesused: 0},
            '-fsave-optimization-record': {description: '', timesused: 0},
            '-x': {description: '', timesused: 0},
        });
    });
});

describe('VC argument parser', () => {
    it('should suggest optimization options in the order the help lists them', async () => {
        const compiler = makeCompiler(
            [
                '                              -OPTIMIZATION-',
                '',
                '/O1 maximum optimizations (favor space) /O2 maximum optimizations (favor speed)',
                '/Ob<n> inline expansion (default n=0)   /Od disable optimizations (default)',
                '/Og enable global optimization          /Oi[-] enable intrinsic functions',
                '/Os favor code space                    /Ot favor code speed',
                '/Ox optimizations (favor speed)         /Oy[-] enable frame pointer omission',
                '/favor:<blend|ATOM> select processor to optimize for, one of:',
                '    blend - a combination of optimizations for several different x86 processors',
                '/std:<c++14|c++17|c++20|c++latest> C++ standard version',
                '/GL[-] enable whole program optimization',
            ].join('\n'),
        );
        const result = await new VCParser(compiler).parse();
        expect(Object.keys(result.possibleArguments.getPopularArguments())).toEqual([
            '/O1',
            '/O2',
            '/Od',
            '/Og',
            '/Ox',
        ]);
    });

    it('Should extract stdversions', () => {
        const lines = [
            '   /helloWorld',
            '   /std:<c++14|c++17|c++20|c++latest> C++ standard version',
            '         c++14 - ISO/IEC 14882:2014 (default)',
            '         c++17 - ISO/IEC 14882:2017',
            '         c++20 - ISO/IEC 14882:2020',
            '         c++latest - latest draft standard (feature set subject to change)',
            '   /something:<else> Something Else',
            '   /etc Etcetera',
        ];
        const compiler = makeCompiler();
        const parser = new VCParser(compiler);
        const stdvers = parser.extractPossibleStdvers(lines);
        expect(stdvers).toEqual([
            {
                name: 'c++14: ISO/IEC 14882:2014 (default)',
                value: 'c++14',
            },
            {
                name: 'c++17: ISO/IEC 14882:2017',
                value: 'c++17',
            },
            {
                name: 'c++20: ISO/IEC 14882:2020',
                value: 'c++20',
            },
            {
                name: 'c++latest: latest draft standard (feature set subject to change)',
                value: 'c++latest',
            },
        ]);
    });
});

describe('ICC argument parser', () => {
    it('Should extract stdversions', () => {
        const lines = [
            '-test',
            '-std=<std>',
            '          enable language support for <std>, as described below',
            '            c99   conforms to ISO/IEC 9899:1999 standard for C programs',
            '            c++11 enables C++11 support for C++ programs',
            '            gnu++98 conforms to 1998 ISO C++ standard plus GNU extensions',
            '-etc',
        ];
        const compiler = makeCompiler();
        const parser = new ICCParser(compiler);
        const stdvers = parser.extractPossibleStdvers(lines);
        expect(stdvers).toEqual([
            {
                name: 'c99: conforms to ISO/IEC 9899:1999 standard for C programs',
                value: 'c99',
            },
            {
                name: 'c++11: enables C++11 support for C++ programs',
                value: 'c++11',
            },
            {
                name: 'gnu++98: conforms to 1998 ISO C++ standard plus GNU extensions',
                value: 'gnu++98',
            },
        ]);
    });
});

describe('TableGen argument parser', () => {
    it('Should extract actions', () => {
        const lines = [
            'USAGE: llvm-tblgen [options] <input file>',
            '',
            'OPTIONS:',
            '',
            'General options:',
            '',
            '  -D <macro name>                     - Name of the macro...',
            '  Action to perform:',
            '      --gen-attrs                        - Generate attributes',
            '      --print-detailed-records           - Print full details...',
            '      --gen-x86-mnemonic-tables          - Generate X86...',
            '  --no-warn-on-unused-template-args   - Disable...',
        ];
        const compiler = makeCompiler();
        const parser = new TableGenParser(compiler);
        const actions = parser.extractPossibleActions(lines);
        expect(actions).toEqual([
            {name: 'gen-attrs: Generate attributes', value: '--gen-attrs'},
            {name: 'print-detailed-records: Print full details...', value: '--print-detailed-records'},
            {name: 'gen-x86-mnemonic-tables: Generate X86...', value: '--gen-x86-mnemonic-tables'},
        ]);
    });
});

describe('Rust editions parser', () => {
    it('Should extract new format editions', async () => {
        // From Rust nightly-2025-05-05 output
        const lines = [
            'USAGE: rustc [OPTIONS]',
            '',
            'OPTIONS:',
            '',
            '        --edition <2015|2018|2021|2024|future>',
            '                        Specify which edition of the compiler to use when',
            '                        compiling code. The default is 2015 and the latest',
            '                        stable edition is 2024.',
        ];
        const compiler = makeCompiler(lines.join('\n'));
        const parser = new RustParser(compiler);
        const editions = await parser.getPossibleEditions();
        expect(editions).toEqual(['2015', '2018', '2021', '2024', 'future']);
    });

    it('Should extract old format editions', async () => {
        // From Rust 1.31 with verbose output
        const lines = [
            'USAGE: rustc [OPTIONS]',
            '',
            'OPTIONS:',
            '',
            '        --edition 2015|2018',
            '                        Specify which edition of the compiler to use when',
            '                        compiling code.',
        ];
        const compiler = makeCompiler(lines.join('\n'));
        const parser = new RustParser(compiler);
        const editions = await parser.getPossibleEditions();
        expect(editions).toEqual(['2015', '2018']);
    });
});

describe('Rust help message parser', () => {
    it('Should parse <= 1.87 help message', async () => {
        const lines = [
            'Usage: rustc [OPTIONS] INPUT',
            '',
            'Options:',
            '    -l [KIND[:MODIFIERS]=]NAME[:RENAME]',
            '                        Link the generated crate(s) to the specified native',
            '                        library NAME. The optional KIND can be one of',
            '        --target TARGET Target triple for which the code is compiled',
            '    -W, --warn OPT      Set lint warnings',
        ];
        const compiler = makeCompiler(lines.join('\n'));
        const parser = new RustParser(compiler);
        await parser.parse();
        expect(compiler.compiler.supportsTarget).toBe(true);
        await expect(parser.getOptions('--help')).resolves.toEqual({
            '-l [KIND[:MODIFIERS]=]NAME[:RENAME]': {
                description:
                    'Link the generated crate(s) to the specified native library NAME. The optional KIND can be one of',
                timesused: 0,
            },
            '--target TARGET': {
                description: 'Target triple for which the code is compiled',
                timesused: 0,
            },
            '-W, --warn OPT': {
                description: 'Set lint warnings',
                timesused: 0,
            },
        });
    });

    it('Should parse >= 1.88 help message', async () => {
        const lines = [
            'Usage: rustc [OPTIONS] INPUT',
            '',
            'Options:',
            '    -l [<KIND>[:<MODIFIERS>]=]<NAME>[:<RENAME>]',
            '                        Link the generated crate(s) to the specified native',
            '                        library NAME. The optional KIND can be one of',
            '        --target <TARGET>',
            '                        Target triple for which the code is compiled',
            '    -W, --warn <LINT>   Set lint warnings',
        ];
        const compiler = makeCompiler(lines.join('\n'));
        const parser = new RustParser(compiler);
        await parser.parse();
        expect(compiler.compiler.supportsTarget).toBe(true);
        await expect(parser.getOptions('--help')).resolves.toEqual({
            '-l [<KIND>[:<MODIFIERS>]=]<NAME>[:<RENAME>]': {
                description:
                    'Link the generated crate(s) to the specified native library NAME. The optional KIND can be one of',
                timesused: 0,
            },
            '--target <TARGET>': {
                description: 'Target triple for which the code is compiled',
                timesused: 0,
            },
            '-W, --warn <LINT>': {
                description: 'Set lint warnings',
                timesused: 0,
            },
        });
    });
});

describe('GnuCOBOL argument parser', () => {
    function dialectOptions(dialects: string[]) {
        return dialects.map(dialect => ({name: dialect, value: dialect}));
    }

    it('should list GnuCOBOL 1.1 dialects from one-per-line help', async () => {
        const help = [
            '  -m                    Build a dynamically loadable module (default)',
            '  -std=<dialect>        Warnings/features for a specific dialect :',
            '                          cobol2002   Cobol 2002',
            '                          cobol85     Cobol 85',
            '                          ibm         IBM Compatible',
            '                          mvs         MVS Compatible',
            '                          bs2000      BS2000 Compatible',
            '                          mf          Micro Focus Compatible',
            '                          default     When not specified',
            '                        See config/default.conf and config/*.conf',
            '  -free                 Use free source format',
            '  -fixed                Use fixed source format (default)',
        ].join('\n');
        const compiler = makeCompiler(help);
        const parser = new GnuCobolParser(compiler);
        const stdvers = await parser.getPossibleStdvers();
        expect(stdvers).toEqual(dialectOptions(['cobol2002', 'cobol85', 'ibm', 'mvs', 'bs2000', 'mf', 'default']));
    });

    it('should list GnuCOBOL 3.x dialects from comma-separated help', async () => {
        const help = [
            '  -m                    build a dynamically loadable module (default)',
            '  -std=<dialect>        warnings/features for a specific dialect',
            '                        <dialect> can be one of:',
            '                        default, cobol2014, cobol2002, cobol85, xopen,',
            '                        ibm-strict, ibm, mvs-strict, mvs,',
            '                        mf-strict, mf, bs2000-strict, bs2000,',
            '                        acu-strict, acu, rm-strict, rm, gcos-strict,',
            '                        gcos;',
            '                        see configuration files in directory config',
            '  -F, --free            use free source format (alias for -fformat=free)',
        ].join('\n');
        const compiler = makeCompiler(help);
        const parser = new GnuCobolParser(compiler);
        const stdvers = await parser.getPossibleStdvers();
        expect(stdvers).toEqual(
            dialectOptions([
                'default',
                'cobol2014',
                'cobol2002',
                'cobol85',
                'xopen',
                'ibm-strict',
                'ibm',
                'mvs-strict',
                'mvs',
                'mf-strict',
                'mf',
                'bs2000-strict',
                'bs2000',
                'acu-strict',
                'acu',
                'rm-strict',
                'rm',
                'gcos-strict',
                'gcos',
            ]),
        );
    });
});
