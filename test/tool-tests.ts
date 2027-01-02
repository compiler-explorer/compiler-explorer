// Copyright (c) 2019, Compiler Explorer Authors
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

import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {
    getToolchainFlagFromOptions,
    getToolchainPathWithOptionsArr,
    hasToolchainArg,
    removeToolchainArg,
    replaceToolchainArg,
} from '../lib/toolchain-utils.js';
import {ToolEnv} from '../lib/tooling/base-tool.interface.js';
import {BaseTool} from '../lib/tooling/base-tool.js';
import {BinaryTool} from '../lib/tooling/binary-tool.js';
import {BrontoRefactorTool} from '../lib/tooling/bronto-refactor-tool.js';
import {ClangFormatTool} from '../lib/tooling/clang-format-tool.js';
import {ClangQueryTool} from '../lib/tooling/clang-query-tool.js';
import {ClangTidyTool} from '../lib/tooling/clang-tidy-tool.js';
import {ClippyTool} from '../lib/tooling/clippy-tool.js';
import {CompilerDropinTool} from '../lib/tooling/compiler-dropin-tool.js';
import {LLVMCovTool} from '../lib/tooling/llvm-cov-tool.js';
import {PvsStudioTool} from '../lib/tooling/pvs-studio-tool.js';
import {SonarTool} from '../lib/tooling/sonar-tool.js';
import {CompilationInfo} from '../types/compilation/compilation.interfaces.js';
import {ToolInfo} from '../types/tool.interfaces.js';

describe('CompilerDropInTool', () => {
    it('Should support llvm based compilers', () => {
        const tool = new CompilerDropinTool({} as ToolInfo, {} as ToolEnv);

        const compilationInfo = {
            compiler: {
                exe: '/opt/compiler-explorer/clang-8.0.0/bin/clang++',
                options: '--gcc-toolchain=/opt/compiler-explorer/gcc-7.2.0',
            },
            options: [],
        } as unknown as CompilationInfo;
        const includeflags: string[] = [];
        const args: string[] = [];
        const sourcefile = 'example.cpp';

        const orderedArgs = tool.getOrderedArguments(compilationInfo, includeflags, [], args, sourcefile);
        expect(orderedArgs).toEqual([
            '--gcc-toolchain=/opt/compiler-explorer/gcc-7.2.0',
            '--gcc-toolchain=/opt/compiler-explorer/gcc-7.2.0',
        ]);
    });

    it('Should support gcc based compilers', () => {
        const tool = new CompilerDropinTool({} as ToolInfo, {} as ToolEnv);

        const compilationInfo = {
            compiler: {
                exe: '/opt/compiler-explorer/gcc-8.0/bin/g++',
                options: '',
            },
            options: [],
        } as unknown as CompilationInfo;
        const includeflags: string[] = [];
        const args: string[] = [];
        const sourcefile = 'example.cpp';

        const orderedArgs = tool.getOrderedArguments(compilationInfo, includeflags, [], args, sourcefile);
        expect(orderedArgs).toEqual([
            '--gcc-toolchain=' + path.resolve('/opt/compiler-explorer/gcc-8.0'),
            '--gcc-toolchain=' + path.resolve('/opt/compiler-explorer/gcc-8.0'),
        ]);
    });

    it('Should maybe support riscv gcc compilers', () => {
        const tool = new CompilerDropinTool({} as ToolInfo, {} as ToolEnv);

        const compilationInfo = {
            compiler: {
                exe: '/opt/compiler-explorer/riscv64/gcc-8.2.0/riscv64-unknown-linux-gnu/bin/riscv64-unknown-linux-gnu-g++',
                options: '',
            },
            options: [],
        } as unknown as CompilationInfo;
        const includeflags: string[] = [];
        const args: string[] = [];
        const sourcefile = 'example.cpp';

        const orderedArgs = tool.getOrderedArguments(compilationInfo, includeflags, [], args, sourcefile);
        // note: toolchain twice because reasons, see CompilerDropinTool getOrderedArguments()
        expect(orderedArgs).toEqual([
            '--gcc-toolchain=' + path.resolve('/opt/compiler-explorer/riscv64/gcc-8.2.0/riscv64-unknown-linux-gnu'),
            '--gcc-toolchain=' + path.resolve('/opt/compiler-explorer/riscv64/gcc-8.2.0/riscv64-unknown-linux-gnu'),
        ]);
    });

    it('Should support ICC compilers', () => {
        const tool = new CompilerDropinTool({} as ToolInfo, {} as ToolEnv);

        const compilationInfo = {
            compiler: {
                exe: '/opt/compiler-explorer/intel-2019.1/bin/icc',
                options: '--gxx-name=/opt/compiler-explorer/gcc-8.2.0/bin/g++',
            },
            options: [],
        } as unknown as CompilationInfo;
        const includeflags: string[] = [];
        const args: string[] = [];
        const sourcefile = 'example.cpp';

        const orderedArgs = tool.getOrderedArguments(compilationInfo, includeflags, [], args, sourcefile);
        expect(orderedArgs).toEqual([
            '--gcc-toolchain=' + path.resolve('/opt/compiler-explorer/gcc-8.2.0'),
            '--gcc-toolchain=' + path.resolve('/opt/compiler-explorer/gcc-8.2.0'),
        ]);
    });

    it('Should not support WINE MSVC compilers', () => {
        const tool = new CompilerDropinTool({} as ToolInfo, {} as ToolEnv);

        const compilationInfo = {
            compiler: {
                exe: '/opt/compiler-explorer/windows/19.14.26423/bin/cl.exe',
                options:
                    '/I/opt/compiler-explorer/windows/10.0.10240.0/ucrt/ ' +
                    '/I/opt/compiler-explorer/windows/19.14.26423/include/',
                internalIncludePaths: ['/opt/compiler-explorer/windows/19.14.26423/include'],
            },
            options: [],
        } as unknown as CompilationInfo;
        const includeflags: string[] = [];
        const args = ['/MD', '/STD:c++latest', '/Ox'];
        const sourcefile = 'example.cpp';

        const orderedArgs = tool.getOrderedArguments(compilationInfo, includeflags, [], args, sourcefile);
        expect(orderedArgs).toEqual(false);
    });

    it('Should not support using libc++', () => {
        const tool = new CompilerDropinTool({} as ToolInfo, {} as ToolEnv);

        const compilationInfo = {
            compiler: {
                exe: '/opt/compiler-explorer/clang-concepts-trunk/bin/clang++',
                options: '-stdlib=libc++',
                internalIncludePaths: ['/opt/compiler-explorer/clang-concepts-trunk/something/etc/include'],
            },
            options: [],
        } as unknown as CompilationInfo;
        const includeflags: string[] = [];
        const args: string[] = [];
        const sourcefile = 'example.cpp';

        const orderedArgs = tool.getOrderedArguments(compilationInfo, includeflags, [], args, sourcefile);
        expect(orderedArgs).toEqual(false);
    });

    it('Should support library options', () => {
        const tool = new CompilerDropinTool({} as ToolInfo, {} as ToolEnv);

        const compilationInfo = {
            compiler: {
                exe: '/opt/compiler-explorer/clang-concepts-trunk/bin/clang++',
                options: '--gcc-toolchain=/opt/compiler-explorer/gcc-8.2.0',
                internalIncludePaths: ['/opt/compiler-explorer/clang-concepts-trunk/something/etc/include'],
            },
            options: [],
        } as unknown as CompilationInfo;
        const includeflags: string[] = [];
        const args: string[] = [];
        const sourcefile = 'example.cpp';
        const libOptions = ['-DMYLIBDEF', '-pthread'];

        const orderedArgs = tool.getOrderedArguments(compilationInfo, includeflags, libOptions, args, sourcefile);
        expect(orderedArgs).toEqual([
            '--gcc-toolchain=/opt/compiler-explorer/gcc-8.2.0',
            '--gcc-toolchain=/opt/compiler-explorer/gcc-8.2.0',
            '-DMYLIBDEF',
            '-pthread',
        ]);
    });

    it('More toolchain magic', () => {
        const options = [
            '-g',
            '-o',
            'output.s',
            '-mllvm',
            '--x86-asm-syntax=intel',
            '-S',
            '--gcc-toolchain=/opt/compiler-explorer/gcc-12.2.0',
            '-fcolor-diagnostics',
            '-fno-crash-diagnostics',
            '/app/example.cpp',
        ];

        expect(hasToolchainArg(options)).toBe(true);

        expect(getToolchainFlagFromOptions(options)).toEqual('--gcc-toolchain=');

        const newOptions = removeToolchainArg(options);
        expect(hasToolchainArg(newOptions)).toBe(false);
    });

    it('Should be able to swap toolchain', () => {
        const exe = '/opt/compiler-explorer/clang-16.0.0/bin/clang++';
        const options = [
            '-g',
            '-o',
            'output.s',
            '-mllvm',
            '--x86-asm-syntax=intel',
            '-S',
            '--gcc-toolchain=/opt/compiler-explorer/gcc-12.2.0',
            '-fcolor-diagnostics',
            '-fno-crash-diagnostics',
            '/app/example.cpp',
        ];

        const toolchain = getToolchainPathWithOptionsArr(exe, options);
        expect(toolchain).toEqual('/opt/compiler-explorer/gcc-12.2.0');

        const replacedOptions = replaceToolchainArg(options, '/opt/compiler-explorer/gcc-11.1.0');
        expect(replacedOptions).toEqual([
            '-g',
            '-o',
            'output.s',
            '-mllvm',
            '--x86-asm-syntax=intel',
            '-S',
            '--gcc-toolchain=' + path.normalize('/opt/compiler-explorer/gcc-11.1.0'),
            '-fcolor-diagnostics',
            '-fno-crash-diagnostics',
            '/app/example.cpp',
        ]);
    });
});

describe('ClangTidyTool', () => {
    const configuredToolExe = '/opt/compiler-explorer/clang-trunk/bin/clang-tidy';
    const tool = new ClangTidyTool({exe: configuredToolExe} as ToolInfo, {} as ToolEnv);

    it('Should use clang-tidy from the selected Clang CUDA toolchain', () => {
        const compilationInfo = {
            compiler: {
                compilerType: 'clang-cuda',
                exe: '/opt/compiler-explorer/clang-20.1.0/bin/clang++',
            },
        } as unknown as CompilationInfo;

        expect(tool.getToolExe(compilationInfo)).toBe(
            path.join('/opt/compiler-explorer/clang-20.1.0/bin', 'clang-tidy'),
        );
    });

    it('Should preserve a version suffix when selecting clang-tidy', () => {
        const compilationInfo = {
            compiler: {
                compilerType: 'clang-cuda',
                exe: '/usr/bin/clang++-18',
            },
        } as unknown as CompilationInfo;

        expect(tool.getToolExe(compilationInfo)).toBe(path.join('/usr/bin', 'clang-tidy-18'));
    });

    it('Should use the configured executable for other compiler types', () => {
        const compilationInfo = {
            compiler: {
                compilerType: 'clang',
                exe: '/opt/compiler-explorer/clang-20.1.0/bin/clang++',
            },
        } as unknown as CompilationInfo;

        expect(tool.getToolExe(compilationInfo)).toBe(configuredToolExe);
    });

    describe('files written for clang-tidy', () => {
        let dir: string;

        beforeEach(async () => {
            dir = await fs.mkdtemp(path.join(os.tmpdir(), 'clang-tidy-'));
            vi.spyOn(BaseTool.prototype, 'runTool').mockResolvedValue({stdout: [], stderr: []} as any);
        });

        afterEach(async () => {
            vi.restoreAllMocks();
            await fs.rm(dir, {recursive: true, force: true});
        });

        async function runTidy(toolOptions: string[], compilerOptions: string, userOptions: string[]) {
            const source = path.join(dir, 'example.cpp');
            await fs.writeFile(source, 'int main() {}');

            const tidy = new ClangTidyTool(
                {id: 'clangtidytrunk', exe: configuredToolExe, options: toolOptions} as unknown as ToolInfo,
                {} as ToolEnv,
            );
            const compilationInfo = {
                compiler: {exe: '/opt/compiler-explorer/clang-trunk/bin/clang++', options: compilerOptions},
                options: [...userOptions, source],
                libraries: [],
            } as unknown as CompilationInfo;
            await tidy.runTool(compilationInfo, source, ['-checks=modernize-*']);
        }

        async function writtenFlags(toolOptions: string[], compilerOptions: string, userOptions: string[]) {
            await runTidy(toolOptions, compilerOptions, userOptions);
            return (await fs.readFile(path.join(dir, 'compile_flags.txt'), 'utf8')).split('\n');
        }

        const writtenConfig = () => fs.readFile(path.join(dir, '.clang-tidy'), 'utf8');

        it('Should enable the checks clang-tidy enabled by default before LLVM 22', async () => {
            await runTidy([], '', []);

            expect(await writtenConfig()).toBe("Checks: 'clang-analyzer-*'\n");
        });

        it('Should keep a .clang-tidy from the user', async () => {
            const usersConfig = "Checks: '-*,bugprone-*'\n";
            await fs.writeFile(path.join(dir, '.clang-tidy'), usersConfig);

            await runTidy([], '', []);

            expect(await writtenConfig()).toBe(usersConfig);
        });

        it("Should let the compiler's toolchain override the tool's", async () => {
            const armToolchain = '--gcc-toolchain=/opt/compiler-explorer/arm64/gcc-15.2.0/aarch64-unknown-linux-gnu';
            const flags = await writtenFlags(
                ['--gcc-toolchain=/opt/compiler-explorer/gcc-snapshot'],
                `-target aarch64-linux-gnu ${armToolchain}`,
                ['-O2'],
            );

            expect(flags).toEqual([
                '--gcc-toolchain=/opt/compiler-explorer/gcc-snapshot',
                '-target',
                'aarch64-linux-gnu',
                armToolchain,
                '-O2',
            ]);
        });

        it("Should let the user's options override the compiler's and the tool's", async () => {
            const flags = await writtenFlags(
                ['--gcc-toolchain=/opt/compiler-explorer/gcc-snapshot'],
                '--gcc-toolchain=/opt/compiler-explorer/gcc-15.2.0',
                ['--gcc-toolchain=/opt/compiler-explorer/gcc-13.4.0'],
            );

            expect(flags.at(-1)).toBe('--gcc-toolchain=/opt/compiler-explorer/gcc-13.4.0');
        });
    });
});

describe('BinaryTool', () => {
    let dir: string;

    beforeEach(async () => {
        dir = await fs.mkdtemp(path.join(os.tmpdir(), 'binary-tool-'));
    });

    afterEach(async () => {
        await fs.rm(dir, {recursive: true, force: true});
    });

    async function run(filters: object) {
        const tool = new BinaryTool(
            {id: 'nm', name: 'nm', exe: '/usr/bin/nm', options: []} as unknown as ToolInfo,
            {
                ceProps: () => undefined,
                compilerProps: () => undefined,
            } as unknown as ToolEnv,
        );
        const exec = vi
            .spyOn(tool, 'exec')
            .mockResolvedValue({code: 0, stdout: '', stderr: '', filenameTransform: (f: string) => f} as any);
        const compilationInfo = {
            compiler: {lang: 'c++'},
            filters,
            executableFilename: path.join(dir, 'output.s'),
            outputFilename: path.join(dir, 'output.o'),
        } as unknown as CompilationInfo;
        const result = await tool.runTool(compilationInfo, path.join(dir, 'example.cpp'), ['-C']);
        return {result, args: exec.mock.calls[0]?.[1]};
    }

    it('Should run on the executable when there is one', async () => {
        await fs.writeFile(path.join(dir, 'output.s'), '');
        expect((await run({binary: true})).args).toEqual(['-C', path.join(dir, 'output.s')]);
    });

    it('Should run on the output file when there is no executable', async () => {
        expect((await run({binaryObject: true})).args).toEqual(['-C', path.join(dir, 'output.o')]);
    });

    it('Should refuse to run without a binary', async () => {
        const {result, args} = await run({});
        expect(result.stderr[0].text).toBe('nm requires an executable or binary object');
        expect(args).toBeUndefined();
    });
});

describe('BrontoRefactorTool', () => {
    function runTool(stdout: string, stderr: string) {
        const tool = new BrontoRefactorTool({} as ToolInfo, {} as ToolEnv);
        return tool.convertResult(
            {
                code: 0,
                okToCache: true,
                timedOut: false,
                truncated: false,
                stdout,
                stderr,
                filenameTransform: f => f,
                execTime: 0,
            },
            'example.cpp',
        );
    }

    // Output is refactored source code, not diagnostics. The default FileWithLine matcher
    // would tag e.g. `r.fetch_add(2, ...)` as a `filename:line:` reference and surface it
    // as an error in the editor.
    it('Should not tag refactored source as diagnostics', () => {
        const refactoredSource = [
            '#include <atomic>',
            'void foo(std::atomic<int>& r) {',
            '  r.fetch_add(2, std::memory_order_relaxed);',
            '  r.fetch_add(4, std::memory_order_relaxed);',
            '}',
        ].join('\n');

        const result = runTool(refactoredSource, '');

        const tagged = result.stdout.filter(line => line.tag);
        expect(tagged).toEqual([]);
    });

    // Make sure dropping FileWithLineMessage didn't blunt the parser too much: real
    // `<source>:N:M:` diagnostics on stderr should still be tagged via SourceWithLineMessage.
    it('Should still tag real diagnostics from stderr', () => {
        const result = runTool('', 'example.cpp:10:5: error: something went wrong\n');

        expect(result.stderr).toHaveLength(1);
        expect(result.stderr[0].tag).toEqual({
            file: 'example.cpp',
            line: 10,
            column: 5,
            text: 'error: something went wrong',
            severity: 3,
        });
    });
});

describe('ClangQueryTool', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('Should write the tool options to compile_flags.txt for non-clang++ compilers', async () => {
        const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'clang-query-'));
        try {
            const source = path.join(dir, 'example.c');
            await fs.writeFile(source, 'int main() {}');
            vi.spyOn(BaseTool.prototype, 'runTool').mockResolvedValue({stdout: [], stderr: []} as any);

            const tool = new ClangQueryTool(
                {id: 'clangquerytrunk', options: ['-xc', '-std=c11']} as unknown as ToolInfo,
                {} as ToolEnv,
            );
            const compilationInfo = {
                compiler: {exe: '/opt/compiler-explorer/gcc-14.1.0/bin/gcc'},
                options: ['-O2', source],
                libraries: [],
            } as unknown as CompilationInfo;
            await tool.runTool(compilationInfo, source, [], 'match functionDecl()');

            const flags = (await fs.readFile(path.join(dir, 'compile_flags.txt'), 'utf8')).split('\n');
            expect(flags).toEqual(['-O2', '-xc', '-std=c11']);
        } finally {
            await fs.rm(dir, {recursive: true, force: true});
        }
    });
});

describe('PvsStudioTool', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    async function analyzeArgs(userArgs: string[]): Promise<string[]> {
        const tool = new PvsStudioTool(
            {exe: '/opt/pvs/bin/pvs-studio-analyzer', compilerLanguage: 'c++'} as ToolInfo,
            {
                compilerProps: (_key: string, defaultValue: string) => defaultValue,
            } as unknown as ToolEnv,
        );
        const runTool = vi.spyOn(BaseTool.prototype, 'runTool').mockResolvedValue({code: 1} as never);
        const compilationInfo = {
            code: 0,
            compiler: {exe: '/opt/compiler-explorer/gcc-14/bin/g++', options: '', group: 'gcc', lang: 'c++'},
            libraries: [],
            options: [],
        } as unknown as CompilationInfo;
        await tool.runTool(compilationInfo, '/tmp/ce/example.cpp', userArgs);
        return runTool.mock.calls[0][2] as string[];
    }

    it('should pass the user supplied arguments to the analyzer', async () => {
        const args = await analyzeArgs(['--exclude-path', '/some/dir', '']);
        expect(args.slice(0, 4)).toEqual(['analyze', '--exclude-path', '/some/dir', '--source-file']);
        expect(args).not.toContain('');
    });

    it('should keep the options it controls after the user arguments', async () => {
        const args = await analyzeArgs(['--dangling-option']);
        expect(args).toContain('--dangling-option');
        expect(args.indexOf('--dangling-option')).toBeLessThan(args.indexOf('--cl-params'));
        expect(args.indexOf('--source-file')).toBeGreaterThan(args.indexOf('--dangling-option'));
    });

    it('should exclude the library directories from the analysis', async () => {
        const args = await analyzeArgs([]);
        const excluded = args.flatMap((arg, i) => (args[i - 1] === '-e' ? [arg] : []));
        expect(excluded).toEqual(['/opt', '/usr', '/cefs']);
    });

    it('should look the selected libraries up in the supported libraries', async () => {
        const tool = new PvsStudioTool(
            {exe: '/opt/pvs/bin/pvs-studio-analyzer', compilerLanguage: 'c++'} as ToolInfo,
            {compilerProps: (_key: string, defaultValue: string) => defaultValue} as unknown as ToolEnv,
        );
        vi.spyOn(BaseTool.prototype, 'runTool').mockResolvedValue({code: 1} as never);
        const includes = vi.spyOn(BaseTool.prototype, 'getIncludeArguments');
        const libraryOptions = vi.spyOn(BaseTool.prototype, 'getLibraryOptions');
        const supportedLibraries = {fmt: {versions: {}}} as any;
        const compilationInfo = {
            code: 0,
            compiler: {exe: '/opt/compiler-explorer/gcc-14/bin/g++', options: '', group: 'gcc', lang: 'c++'},
            libraries: [{id: 'fmt', version: '10'}],
            options: [],
        } as unknown as CompilationInfo;

        await tool.runTool(compilationInfo, '/tmp/ce/example.cpp', [], '', supportedLibraries);

        expect(includes.mock.calls[0][1]).toBe(supportedLibraries);
        expect(libraryOptions.mock.calls[0][1]).toBe(supportedLibraries);
    });
});

// The args a tool is given are the request's own array, which the compilation cache key holds too: a tool that adds
// to it changes the key the result is stored under.
describe('Tools leave the arguments they are given alone', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    const execResult = {code: 0, stdout: '', stderr: '', filenameTransform: (f: string) => f} as any;

    it.each([true, false])('BaseTool, adding its own options: %s', async addOptionsToToolArgs => {
        const tool = new BaseTool(
            {id: 'tool', exe: '/bin/true', options: ['--opt']} as unknown as ToolInfo,
            {
                ceProps: () => undefined,
                compilerProps: () => undefined,
            } as unknown as ToolEnv,
        );
        (tool as any).addOptionsToToolArgs = addOptionsToToolArgs;
        const exec = vi.spyOn(tool, 'exec').mockResolvedValue(execResult);
        const args = ['--user'];

        await tool.runTool({compiler: {lang: 'c++'}} as unknown as CompilationInfo, '/tmp/ce/example.cpp', args);

        expect(args).toEqual(['--user']);
        expect(exec.mock.calls[0][1]).toContain('/tmp/ce/example.cpp');
    });

    async function withSourceDir(run: (source: string) => Promise<void>) {
        const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'tool-args-'));
        try {
            const source = path.join(dir, 'example.cpp');
            await fs.writeFile(source, 'int main() {}');
            await run(source);
        } finally {
            await fs.rm(dir, {recursive: true, force: true});
        }
    }

    function compilationInfoFor(source: string) {
        return {
            compiler: {exe: '/opt/compiler-explorer/clang-trunk/bin/clang++', lang: 'c++'},
            options: ['-O2', source],
            libraries: [],
        } as unknown as CompilationInfo;
    }

    it('ClangQueryTool', async () => {
        await withSourceDir(async source => {
            const runTool = vi.spyOn(BaseTool.prototype, 'runTool').mockResolvedValue({stdout: [], stderr: []} as any);
            const tool = new ClangQueryTool({id: 'clangquerytrunk', options: []} as unknown as ToolInfo, {} as ToolEnv);
            const args = ['--user'];

            await tool.runTool(compilationInfoFor(source), source, args, 'match functionDecl()');

            expect(args).toEqual(['--user']);
            expect(runTool.mock.calls[0][2]).toContain('-f');
        });
    });

    it('ClangFormatTool', async () => {
        await withSourceDir(async source => {
            const runTool = vi.spyOn(BaseTool.prototype, 'runTool').mockResolvedValue({stdout: [], stderr: []} as any);
            const tool = new ClangFormatTool(
                {id: 'clangformattrunk', options: []} as unknown as ToolInfo,
                {} as ToolEnv,
            );
            const args = ['--user'];

            await tool.runTool(compilationInfoFor(source), source, args, 'BasedOnStyle: LLVM');

            expect(args).toEqual(['--user']);
            expect((runTool.mock.calls[0][2] as string[]).some(arg => arg.startsWith('-style=file:'))).toBe(true);
        });
    });
});

describe('SonarTool keeps overlapping requests apart', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    function sonarOutput(reproducer: string) {
        return JSON.stringify({
            issues: [{text: 'An issue', ruleKey: 'S100', line: 1, column: 1, fixes: [], parts: []}],
            reproducer: {content: reproducer},
        });
    }

    it('returns each request its own reproducer and language', async () => {
        const tool = new SonarTool(
            {id: 'sonar', exe: '/bin/sonar', options: []} as unknown as ToolInfo,
            {ceProps: () => undefined, compilerProps: () => undefined} as unknown as ToolEnv,
        );
        // Both runs are in flight together and finish in the same tick, so each one's output is parsed before
        // either has assembled its result.
        const finishers: ((value: any) => void)[] = [];
        vi.spyOn(tool, 'exec').mockImplementation(
            () =>
                new Promise(resolve => {
                    finishers.push(resolve);
                }) as any,
        );
        const execResult = (reproducer: string) => ({
            code: 0,
            stdout: sonarOutput(reproducer),
            stderr: '',
            filenameTransform: (f: string) => f,
        });

        const first = tool.runTool(
            {
                compiler: {lang: 'c', exe: '/bin/cc', options: ''},
                options: [],
                libraries: [],
            } as unknown as CompilationInfo,
            '/tmp/first/example.c',
        );
        const secondRun = tool.runTool(
            {
                compiler: {lang: 'c++', exe: '/bin/c++', options: ''},
                options: [],
                libraries: [],
            } as unknown as CompilationInfo,
            '/tmp/second/example.cpp',
        );
        await vi.waitFor(() => expect(finishers).toHaveLength(2));
        finishers[0](execResult('first'));
        finishers[1](execResult('second'));
        const [firstResult, second] = await Promise.all([first, secondRun]);

        expect(firstResult.artifact?.content).toEqual('first');
        expect(second.artifact?.content).toEqual('second');
        expect(firstResult.stdout.some(l => l.text.includes('(c:S100)'))).toBe(true);
        expect(second.stdout.some(l => l.text.includes('(cpp:S100)'))).toBe(true);
    });

    it('does not carry a reproducer over to a later request', async () => {
        const tool = new SonarTool(
            {id: 'sonar', exe: '/bin/sonar', options: []} as unknown as ToolInfo,
            {ceProps: () => undefined, compilerProps: () => undefined} as unknown as ToolEnv,
        );
        const info = {compiler: {lang: 'c++', exe: '/bin/c++', options: ''}, options: [], libraries: []};
        vi.spyOn(tool, 'exec')
            .mockResolvedValueOnce({
                code: 0,
                stdout: sonarOutput('first'),
                stderr: '',
                filenameTransform: (f: string) => f,
            } as any)
            .mockResolvedValueOnce({code: 0, stdout: '{}', stderr: '', filenameTransform: (f: string) => f} as any);

        await tool.runTool(info as unknown as CompilationInfo, '/tmp/a/example.cpp');
        const later = await tool.runTool(info as unknown as CompilationInfo, '/tmp/b/example.cpp');

        expect(later.artifact).toBeUndefined();
    });
});

describe('Single-file tools return an error result when run without inputFilepath', () => {
    const env = {
        ceProps: () => undefined,
        compilerProps: (_key: string, defaultValue: unknown) => defaultValue,
    } as unknown as ToolEnv;
    const compilationInfo = {
        code: 0,
        compiler: {exe: '/opt/compiler-explorer/clang-trunk/bin/clang++', options: '', group: 'clang', lang: 'c++'},
        libraries: [],
        options: [],
    } as unknown as CompilationInfo;

    it('ClippyTool returns an error ToolResult instead of throwing', async () => {
        const tool = new ClippyTool(
            {id: 'clippy', name: 'Clippy', exe: '/bin/clippy', options: []} as unknown as ToolInfo,
            env,
        );
        const result = await tool.runTool(compilationInfo, undefined, []);

        expect(result.code).toBe(-1);
        expect(result.stderr[0].text).toContain('cannot be used on a project');
    });

    it('PvsStudioTool returns an error ToolResult instead of throwing', async () => {
        const tool = new PvsStudioTool(
            {
                id: 'pvsstudio',
                name: 'PVS-Studio',
                exe: '/opt/pvs/bin/pvs-studio-analyzer',
                compilerLanguage: 'c++',
                options: [],
            } as unknown as ToolInfo,
            env,
        );
        const result = await tool.runTool(compilationInfo, undefined, []);

        expect(result.code).toBe(-1);
        expect(result.stderr[0].text).toContain('cannot be used on a project');
    });

    it('LLVMCovTool returns an error ToolResult instead of throwing', async () => {
        const tool = new LLVMCovTool(
            {id: 'llvm-cov', name: 'llvm-cov', exe: '/bin/llvm-cov', options: []} as unknown as ToolInfo,
            env,
        );
        const result = await tool.runTool(compilationInfo, undefined, []);

        expect(result.code).toBe(-1);
        expect(result.stderr[0].text).toContain('cannot be used on a project');
    });
});
