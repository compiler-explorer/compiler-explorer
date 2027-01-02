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

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

import {afterEach, beforeAll, describe, expect, it, vi} from 'vitest';

import {BaseCompiler} from '../lib/base-compiler.js';
import {CompilationEnvironment} from '../lib/compilation-env.js';
import {JavaCompiler} from '../lib/compilers/index.js';
import * as utils from '../lib/utils.js';
import {ParsedAsmResultLine} from '../types/asmresult/asmresult.interfaces.js';
import type {BuildResult} from '../types/compilation/compilation.interfaces.js';
import {CompilerInfo} from '../types/compiler.interfaces.js';
import type {BasicExecutionResult, UnprocessedExecResult} from '../types/execution/execution.interfaces.js';
import {makeCompilationEnvironment, newTempDir} from './utils.js';

const languages = {
    java: {id: 'java'},
};

const info = {
    exe: null,
    remote: true,
    lang: languages.java.id,
} as unknown as CompilerInfo;

describe('Basic compiler setup', () => {
    let env: CompilationEnvironment;

    beforeAll(() => {
        env = makeCompilationEnvironment({languages});
    });

    it('Should not crash on instantiation', () => {
        new JavaCompiler(info, env);
    });

    it('should give programs a big enough thread stack for JDK 8', () => {
        // JDK 8 refuses to start with less than 228K
        expect(new JavaCompiler(info, env).getExecutionThreadStackSize()).toBe('256K');
    });

    it('should ignore second param for getOutputFilename', () => {
        // Because javac produces a class files based on user provided class names,
        // it's not possible to determine the main class file before compilation/parsing
        const compiler = new JavaCompiler(info, env);
        if (process.platform === 'win32') {
            expect(compiler.getOutputFilename('/tmp/')).toEqual('\\tmp\\example.class');
        } else {
            expect(compiler.getOutputFilename('/tmp/')).toEqual('/tmp/example.class');
        }
    });

    describe('Forbidden compiler arguments', () => {
        it('JavaCompiler should not allow -d parameter', () => {
            const compiler = new JavaCompiler(info, env);
            expect(compiler.filterUserOptions(['hello', '-d', '--something', '--something-else'])).toEqual([
                'hello',
                '--something-else',
            ]);
            expect(compiler.filterUserOptions(['hello', '-d'])).toEqual(['hello']);
            expect(compiler.filterUserOptions(['-d', 'something', 'something-else'])).toEqual(['something-else']);
        });

        it('JavaCompiler should not allow -s parameter', () => {
            const compiler = new JavaCompiler(info, env);
            expect(compiler.filterUserOptions(['hello', '-s', '--something', '--something-else'])).toEqual([
                'hello',
                '--something-else',
            ]);
            expect(compiler.filterUserOptions(['hello', '-s'])).toEqual(['hello']);
            expect(compiler.filterUserOptions(['-s', 'something', 'something-else'])).toEqual(['something-else']);
        });

        it('JavaCompiler should not allow --source-path parameter', () => {
            const compiler = new JavaCompiler(info, env);
            expect(compiler.filterUserOptions(['hello', '--source-path', '--something', '--something-else'])).toEqual([
                'hello',
                '--something-else',
            ]);
            expect(compiler.filterUserOptions(['hello', '--source-path'])).toEqual(['hello']);
            expect(compiler.filterUserOptions(['--source-path', 'something', 'something-else'])).toEqual([
                'something-else',
            ]);
        });

        it('JavaCompiler should not allow -sourcepath parameter', () => {
            const compiler = new JavaCompiler(info, env);
            expect(compiler.filterUserOptions(['hello', '-sourcepath', '--something', '--something-else'])).toEqual([
                'hello',
                '--something-else',
            ]);
            expect(compiler.filterUserOptions(['hello', '-sourcepath'])).toEqual(['hello']);
            expect(compiler.filterUserOptions(['-sourcepath', 'something', 'something-else'])).toEqual([
                'something-else',
            ]);
        });
    });
});

describe('javap parsing', () => {
    let compiler: JavaCompiler;
    let env: CompilationEnvironment;
    beforeAll(() => {
        env = makeCompilationEnvironment({languages});
        compiler = new JavaCompiler(info, env);
    });

    async function testJava(baseFolder: string, ...classNames: string[]) {
        const compiler = new JavaCompiler(info, env);

        const asm = classNames.map(className => {
            return {text: fs.readFileSync(`${baseFolder}/${className}.asm`).toString()};
        });

        const output = utils.splitLines(fs.readFileSync(`${baseFolder}/output.asm`).toString());
        const expectedSegments = output.map(line => {
            const match = line.match(/^line (\d+):(.*)$/);
            if (match) {
                return {
                    text: match[2],
                    source: {
                        line: Number.parseInt(match[1], 10),
                        file: null,
                    },
                };
            }
            return {
                text: line,
                source: null,
            };
        });

        const result = {
            asm,
        };

        const processed = await compiler.processAsm(result);
        expect(processed).toHaveProperty('asm');
        const asmSegments = (processed as {asm: ParsedAsmResultLine[]}).asm;
        expect(asmSegments).toEqual(expectedSegments);
    }

    it('should handle errors', async () => {
        const result = {
            asm: '<Compilation failed>',
        };

        await expect(compiler.processAsm(result)).resolves.toEqual({
            asm: [{text: '<Compilation failed>', source: null}],
        });
    });

    it('Parses simple class with one method', () => {
        return Promise.all([testJava('test/java/square', 'javap-square')]);
    });

    it('Preserves ordering of multiple classes', () => {
        return Promise.all([
            testJava('test/java/two-classes', 'ZFirstClass', 'ASecondClass'),
            testJava('test/java/two-classes', 'ASecondClass', 'ZFirstClass'),
        ]);
    });

    it('Properly parses lookupswitch blocks', () => {
        return testJava('test/java/lookupswitch-bug-2995', 'Main');
    });

    it('Shows method descriptors as comments', () => {
        return testJava('test/java/descriptors', 'Main', 'MainRunnable', 'MyEnum');
    });

    it('Shows every method with its own code when some have no line numbers', () => {
        return testJava('test/scala/companion-object', 'Counter');
    });

    it('Shows exception tables', () => {
        return testJava('test/java/exception-table', 'Main');
    });

    it('Does not mistake text in the code for line numbers', () => {
        return testJava('test/java/line-number-in-string', 'Main');
    });
});

describe('javap invocation', () => {
    const javapInfo = {...info, objdumper: 'javap', objdumperArgs: []} as unknown as CompilerInfo;
    let env: CompilationEnvironment;
    beforeAll(() => {
        env = makeCompilationEnvironment({languages});
    });

    afterEach(() => {
        vi.restoreAllMocks();
    });

    function makeClassDir(...classFiles: string[]) {
        const dirPath = newTempDir();
        for (const classFile of classFiles) {
            fs.mkdirSync(path.dirname(path.join(dirPath, classFile)), {recursive: true});
            fs.writeFileSync(path.join(dirPath, classFile), '');
        }
        return dirPath;
    }

    function javapResult(stdout: string, code = 0): UnprocessedExecResult {
        return {
            code,
            stdout,
            stderr: '',
            execTime: 0,
            okToCache: true,
            timedOut: false,
            truncated: false,
            filenameTransform: (f: string) => f,
        };
    }

    const firstClass = fs.readFileSync('test/java/two-classes/ZFirstClass.asm').toString();
    const secondClass = fs.readFileSync('test/java/two-classes/ASecondClass.asm').toString();

    it('disassembles every class file with a single javap', async () => {
        const compiler = new JavaCompiler(javapInfo, env);
        const classFiles = ['ZFirstClass.class', path.join('pkg', 'ASecondClass.class')];
        const dirPath = makeClassDir(...classFiles);
        const exec = vi.spyOn(compiler, 'exec').mockResolvedValue(javapResult(firstClass + secondClass));

        const result = await compiler.objdump(path.join(dirPath, 'example.class'), {}, 1024);

        expect(exec).toHaveBeenCalledTimes(1);
        expect(exec.mock.calls[0][1]).toEqual(expect.arrayContaining(classFiles));
        expect(result.asm).toEqual([{text: firstClass}, {text: secondClass}]);
    });

    it('keeps the classes javap could disassemble when it fails', async () => {
        const compiler = new JavaCompiler(javapInfo, env);
        const dirPath = makeClassDir('ZFirstClass.class', 'Broken.class');
        vi.spyOn(compiler, 'exec').mockResolvedValue(javapResult(firstClass, 1));

        const result = await compiler.objdump(path.join(dirPath, 'example.class'), {}, 1024);

        expect(result.asm).toEqual([{text: firstClass}, {text: '<No output: javap returned 1>'}]);
    });

    it('adds the annotations of a class after it', async () => {
        const compiler = new JavaCompiler(javapInfo, env);
        const dirPath = makeClassDir('ZFirstClass.class', 'Hello.class');
        fs.writeFileSync(path.join(dirPath, 'Hello.class'), '\xca\xfe RuntimeVisibleAnnotations', 'latin1');
        const folder = 'test/java/class-annotations';
        const hello = fs.readFileSync(`${folder}/Hello.asm`).toString();
        const exec = vi
            .spyOn(compiler, 'exec')
            .mockResolvedValueOnce(javapResult(firstClass + hello))
            .mockResolvedValueOnce(javapResult(fs.readFileSync(`${folder}/Hello.verbose.asm`).toString()));

        const result = await compiler.objdump(path.join(dirPath, 'example.class'), {}, 1024);

        expect(exec.mock.calls[1][1]).toEqual(['-v', '-p', 'Hello.class']);
        const annotations = fs.readFileSync(`${folder}/annotations.asm`).toString();
        expect(result.asm).toEqual([{text: firstClass}, {text: hello + annotations}]);

        const parsed = await compiler.processAsm(result);
        const text = parsed.asm.map(line => line.text).join('\n');
        expect(text.endsWith(`}\n${annotations.trimEnd()}`)).toBe(true);
    });

    it('does not run javap without class files', async () => {
        const compiler = new JavaCompiler(javapInfo, env);
        const dirPath = makeClassDir();
        const exec = vi.spyOn(compiler, 'exec');

        const result = await compiler.objdump(path.join(dirPath, 'example.class'), {}, 1024);

        expect(exec).not.toHaveBeenCalled();
        expect(result.asm).toEqual([]);
    });

    it('finds the main class with a single javap', async () => {
        const compiler = new JavaCompiler(javapInfo, env);
        const dirPath = makeClassDir('Helper.class', 'Program.class');
        const exec = vi
            .spyOn(compiler, 'exec')
            .mockResolvedValue(
                javapResult(
                    'Compiled from "example.java"\nclass Helper {\n  Helper();\n}\n' +
                        'Compiled from "example.java"\npublic final class Program {\n  Program();\n' +
                        '  public static void main(java.lang.String[]);\n}\n',
                ),
            );

        await expect(compiler.getMainClassName(dirPath)).resolves.toEqual('Program');
        expect(exec).toHaveBeenCalledTimes(1);
    });

    it('falls back to Main without a main method', async () => {
        const compiler = new JavaCompiler(javapInfo, env);
        const dirPath = makeClassDir('Helper.class');
        vi.spyOn(compiler, 'exec').mockResolvedValue(
            javapResult('Compiled from "example.java"\nclass Helper {\n  Helper();\n}\n'),
        );

        await expect(compiler.getMainClassName(dirPath)).resolves.toEqual('Main');
    });

    describe('main methods without the traditional signature', () => {
        async function mainClassOf(...javapClasses: string[]) {
            const compiler = new JavaCompiler(javapInfo, env);
            const stdout = javapClasses.map(javapClass => `Compiled from "example.java"\n${javapClass}\n`).join('');
            vi.spyOn(compiler, 'exec').mockResolvedValue(javapResult(stdout));
            return compiler.getMainClassName(makeClassDir('example.class'));
        }

        const compactSource = 'final class example {\n  example();\n  void main();\n}';

        it.each([
            ['a compact source file', compactSource, 'example'],
            ['an instance main', 'class NotMain {\n  NotMain();\n  void main();\n}', 'NotMain'],
            [
                'an instance main with arguments',
                'public class a.b.NotMain {\n  public a.b.NotMain();\n' +
                    '  protected void main(java.lang.String[]) throws java.lang.Exception;\n}',
                'a.b.NotMain',
            ],
            ['a static main without arguments', 'class NotMain {\n  static void main();\n}', 'NotMain'],
            [
                'a varargs main',
                'class NotMain {\n  NotMain();\n  public static void main(java.lang.String...);\n}',
                'NotMain',
            ],
        ])('finds %s', async (_description, javapClass, expected) => {
            await expect(mainClassOf(javapClass)).resolves.toEqual(expected);
        });

        it.each([
            ['is abstract', 'abstract class Other {\n  Other();\n  void main();\n}'],
            ['is an interface', 'interface Other {\n  public default void main();\n}'],
            ['needs constructor arguments', 'class Other {\n  Other(int);\n  void main();\n}'],
            ['has a private constructor', 'class Other {\n  void main();\n}'],
            ['has a main that returns a value', 'class Other {\n  Other();\n  int main();\n}'],
        ])('skips a class that %s', async (_description, javapClass) => {
            await expect(mainClassOf(javapClass, compactSource)).resolves.toEqual('example');
        });

        it('prefers a class with a traditional main', async () => {
            const traditional = 'class Program {\n  Program();\n  public static void main(java.lang.String[]);\n}';
            await expect(mainClassOf(compactSource, traditional)).resolves.toEqual('Program');
        });
    });

    it('passes programs only their own arguments', async () => {
        const compiler = new JavaCompiler(javapInfo, env);
        vi.spyOn(compiler, 'getMainClassName').mockResolvedValue('Program');

        await expect(compiler.getExecutionArguments('/some/dir', ['a', 'b'])).resolves.toEqual(['Program', 'a', 'b']);
    });
});

describe('JVM execution flags', () => {
    const jvmLanguages = {java: {id: 'java'}, scala: {id: 'scala'}};
    const env = makeCompilationEnvironment({languages: jvmLanguages});

    afterEach(() => {
        vi.restoreAllMocks();
    });

    async function runWithVersion(
        semver: string,
        arch: ReturnType<typeof os.arch>,
        langId = 'java',
    ): Promise<string[]> {
        vi.spyOn(os, 'arch').mockReturnValue(arch);
        const compiler = new JavaCompiler({...info, lang: langId, semver} as unknown as CompilerInfo, env);
        const dirPath = newTempDir();
        vi.spyOn(compiler, 'getOrBuildExecutable').mockResolvedValue({code: 0, dirPath} as BuildResult);
        vi.spyOn(compiler, 'getMainClassName').mockResolvedValue('Main');
        const runExecutable = vi.spyOn(compiler, 'runExecutable').mockResolvedValue({code: 0} as BasicExecutionResult);

        const key = compiler.getCacheKey('class Main {}', [], {}, {}, [], [], []);
        await compiler.handleInterpreting(key, {args: ['arg1'], stdin: '', ldPath: [], env: {}});

        return runExecutable.mock.calls[0][1].args as string[];
    }

    it('passes -XX:UseAVX=2 for JDK 10 on x86-64', async () => {
        const args = await runWithVersion('10.0.2', 'x64');
        expect(args).toContain('-XX:UseAVX=2');
        expect(args).not.toContain('-XX:-UseDynamicNumberOfCompilerThreads');
        expect(args.slice(-2)).toEqual(['Main', 'arg1']);
    });

    it.each(['8.402.6', '9.0.4', '11.0.2', '21.0.2'])('does not pass -XX:UseAVX=2 for JDK %s on x86-64', async ver => {
        const args = await runWithVersion(ver, 'x64');
        expect(args).not.toContain('-XX:UseAVX=2');
    });

    it('does not pass -XX:UseAVX=2 on non-x86 architectures', async () => {
        const args = await runWithVersion('10.0.2', 'arm64');
        expect(args).not.toContain('-XX:UseAVX=2');
    });

    it.each([
        ['javac', '10.0.2', ['-J-XX:UseAVX=2', 'x']],
        ['javap', '10.0.2', ['-J-XX:UseAVX=2', 'x']],
        ['mvn', '10.0.2', ['x']],
        ['javac', '11.0.2', ['x']],
    ])('runs %s of JDK %s with %j', async (tool, semver, expected) => {
        vi.spyOn(os, 'arch').mockReturnValue('x64');
        const exec = vi.spyOn(BaseCompiler.prototype, 'exec').mockResolvedValue({code: 0} as UnprocessedExecResult);
        const compiler = new JavaCompiler(
            {...info, lang: 'java', semver, exe: 'javac', objdumper: 'javap'} as unknown as CompilerInfo,
            env,
        );
        await compiler.exec(tool, ['x'], {});
        expect(exec).toHaveBeenCalledWith(tool, expected, {});
    });

    it('does not treat a non-Java language semver 10.x as JDK 10', async () => {
        const args = await runWithVersion('10.0.0', 'x64', 'scala');
        expect(args).not.toContain('-XX:UseAVX=2');
    });
});
