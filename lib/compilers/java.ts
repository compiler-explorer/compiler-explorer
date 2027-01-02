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
import path from 'node:path';

import Semver from 'semver';
import _ from 'underscore';

import type {ParsedAsmResult, ParsedAsmResultLine} from '../../types/asmresult/asmresult.interfaces.js';
import {
    BypassCache,
    CacheKey,
    CompilationResult,
    ExecutionOptions,
    ExecutionOptionsWithEnv,
} from '../../types/compilation/compilation.interfaces.js';
import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import {ExecutableExecutionOptions} from '../../types/execution/execution.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import type {SelectedLibraryVersion} from '../../types/libraries/libraries.interfaces.js';
import {assert} from '../assert.js';
import {BaseCompiler, SimpleOutputFilenameCompiler} from '../base-compiler.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {logger} from '../logger.js';
import * as utils from '../utils.js';
import {JavaParser} from './argument-parsers.js';

// Matches the line javap starts a class with, such as `public final class Hello<T> {`
const classHeaderRegex = /^(?:[\w-]+ )*(?:class|interface) ([^\s<{]+)/m;

export class JavaCompiler extends BaseCompiler implements SimpleOutputFilenameCompiler {
    static get key() {
        return 'java';
    }

    javaRuntime: string;
    mainRegex: RegExp;

    constructor(compilerInfo: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(
            {
                // Default is to disable all "cosmetic" filters
                disabledFilters: ['labels', 'directives', 'commentOnly', 'trim', 'debugCalls'],
                ...compilerInfo,
            },
            env,
        );
        this.javaRuntime = this.compilerProps<string>(`compiler.${this.compiler.id}.runtime`);
        this.mainRegex = /public static ?(.*?) void main\(java\.lang\.String(?:\[]|\.\.\.)\)/;
    }

    override getSharedLibraryPathsAsArguments() {
        return [];
    }

    override async exec(filepath: string, args: string[], execOptions: ExecutionOptions) {
        // javac and javap are Java programs themselves, and pass what follows a -J to the JVM they run on
        if (filepath === this.compiler.exe || filepath === this.compiler.objdumper) {
            const jvmFlags = utils.jdk10RuntimeWorkaroundFlags(this.lang.id, this.compiler.semver);
            args = [...jvmFlags.map(flag => `-J${flag}`), ...args];
        }
        return super.exec(filepath, args, execOptions);
    }

    override async runCompiler(
        compiler: string,
        options: string[],
        inputFilename: string,
        execOptions: ExecutionOptionsWithEnv,
        filters?: ParseFiltersAndOutputOptions,
    ): Promise<CompilationResult> {
        // The items in 'options' before the source file are user inputs (and, from orderArguments, the classpath).
        const sourceFileOptionIndex = this.sourceFileIndex(options, inputFilename);
        const userOptions = options.slice(0, sourceFileOptionIndex);
        const javaOptions = _.compact([...userOptions, inputFilename]);
        return super.runCompiler(compiler, javaOptions, inputFilename, execOptions, filters);
    }

    async readdir(dirPath: string): Promise<string[]> {
        // Recursive because anything with a package puts its class files in a matching directory tree, which a build
        // system does by default. For a flat directory this returns exactly what a shallow read would.
        return fs.readdir(dirPath, {recursive: true});
    }

    // javap closes each class it disassembles with a `}` on a line of its own; anything nested is indented
    splitJavapClasses(javapOut: string): string[] {
        const classes: string[] = [];
        let lines: string[] = [];
        for (const line of utils.splitLines(javapOut)) {
            lines.push(line);
            if (line.trimEnd() === '}') {
                classes.push(lines.join('\n') + '\n');
                lines = [];
            }
        }
        if (lines.some(line => line.trim())) classes.push(lines.join('\n') + '\n');
        return classes;
    }

    // javap only prints a class's annotations with `-v`, after the closing `}` of the class. As `-v` prints a lot more
    // that we don't show, use it only for the class files that have annotations, and pick those out.
    // Returns the annotation tables by class name.
    async getClassAnnotations(dirPath: string, classFiles: string[], maxSize: number): Promise<Map<string, string>> {
        const annotations = new Map<string, string>();
        // Other JVM languages keep compiler metadata in annotations, which would only be noise
        if (this.lang.id !== 'java') return annotations;

        const annotatedFiles: string[] = [];
        for (const classFile of classFiles) {
            // The names of the attributes a class file uses are in its constant pool as plain text
            const contents = await fs.readFile(path.join(dirPath, classFile));
            if (/Runtime(?:Inv|V)isibleAnnotations/.test(contents.toString('latin1'))) annotatedFiles.push(classFile);
        }
        if (annotatedFiles.length === 0) return annotations;

        const objResult = await this.exec(
            this.compiler.objdumper,
            [...this.compiler.objdumperArgs, '-v', '-p', ...annotatedFiles],
            {maxOutput: maxSize, customCwd: dirPath},
        );
        let className = '';
        let inClassBody = false;
        let inAnnotations = false;
        let previousLine = '';
        for (const line of utils.splitLines(objResult.stdout)) {
            if (/^\s+minor version: /.test(line)) {
                className = previousLine.match(classHeaderRegex)?.[1] ?? '';
            } else if (line.startsWith('{')) {
                inClassBody = true;
            } else if (line.startsWith('}')) {
                inClassBody = false;
            } else if (!inClassBody) {
                if (/^\S/.test(line)) inAnnotations = /^Runtime(?:Inv|V)isibleAnnotations:/.test(line);
                if (inAnnotations) annotations.set(className, `${annotations.get(className) ?? ''}${line.trimEnd()}\n`);
            }
            previousLine = line;
        }
        return annotations;
    }

    override async objdump(outputFilename: string, result: any, maxSize: number) {
        const dirPath = path.dirname(outputFilename);
        const files = await this.readdir(dirPath);
        logger.verbose('Class files: ', files);
        const classFiles = files.filter(f => f.endsWith('.class'));
        if (classFiles.length === 0) {
            result.asm = [];
            return result;
        }

        // A single javap for all the classes: one JVM per class file can exhaust the host's memory
        const args = [
            ...this.compiler.objdumperArgs,
            // Prints out disassembled code, i.e., the instructions that comprise the Java bytecodes,
            // for each of the methods in the class.
            '-c',
            // Prints out line and local variable tables.
            '-l',
            // Private things
            '-p',
            // Method descriptors: they include parameters added by the compiler, which signatures leave out
            '-s',
            // Final constants
            '-constants',
            // Verbose - ideally we'd enable this and then we get constant pools too. Needs work to parse.
            //'-v',
            ...classFiles,
        ];
        const objResult = await this.exec(this.compiler.objdumper, args, {
            maxOutput: maxSize,
            customCwd: dirPath,
        });

        const annotations = await this.getClassAnnotations(dirPath, classFiles, maxSize);
        result.asm = this.splitJavapClasses(objResult.stdout).map(text => {
            const className = text.match(classHeaderRegex)?.[1] ?? '';
            return {text: text + (annotations.get(className) ?? '')};
        });
        if (objResult.code === 0) {
            result.objdumpTime = objResult.execTime;
        } else {
            result.asm.push({text: `<No output: javap returned ${objResult.code}>`});
        }
        return result;
    }

    override optionsForFilter(filters: ParseFiltersAndOutputOptions) {
        // Forcibly enable javap
        filters.binary = true;

        return ['-Xlint:all', '-encoding', 'utf8'];
    }

    override async handleInterpreting(
        key: CacheKey,
        executeParameters: ExecutableExecutionOptions,
    ): Promise<CompilationResult> {
        const executionPackageHash = this.getExecutablePackageHash(key);
        return await this.withBuiltExecutable(key, BypassCache.None, executionPackageHash, async compileResult => {
            if (compileResult.code === 0) {
                const extraXXFlags: string[] = [
                    ...utils.jdk10RuntimeWorkaroundFlags(this.lang.id, this.compiler.semver),
                ];
                if (Semver.gte(utils.asSafeVer(this.compiler.semver), '11.0.0', true)) {
                    extraXXFlags.push('-XX:-UseDynamicNumberOfCompilerThreads');
                }
                assert(compileResult.dirPath !== undefined);
                executeParameters.args = [
                    `-Xss${this.getExecutionThreadStackSize()}`, // Reduce thread stack size
                    '-XX:CICompilerCount=2', // Reduce JIT compilation threads. 2 is minimum
                    '-XX:-UseDynamicNumberOfGCThreads',
                    '-XX:+UseSerialGC', // Disable parallell/concurrent garbage collector
                    ...extraXXFlags,
                    ...(await this.getExecutionArguments(compileResult.dirPath, executeParameters.args as string[])),
                ];
                const result = await this.runExecutable(this.javaRuntime, executeParameters, compileResult.dirPath);
                return {
                    ...result,
                    didExecute: true,
                    buildResult: compileResult,
                };
            }
            return {
                stdout: compileResult.stdout,
                stderr: compileResult.stderr,
                code: compileResult.code,
                didExecute: false,
                buildResult: compileResult,
                timedOut: false,
            };
        });
    }

    getExecutionThreadStackSize(): string {
        // Small, but JDK 8 refuses to start with less than 228K
        return '256K';
    }

    async getExecutionArguments(dirPath: string, programArgs: string[]): Promise<string[]> {
        // No -cp: the program runs in dirPath, and java looks in the working directory by default
        return [await this.getMainClassName(dirPath), ...programArgs];
    }

    // Since JDK 25 a main method needs neither `public`, `static` nor a parameter (JEP 512). For one that isn't static,
    // java creates an instance of the class first. javap leaves out private methods and constructors, which don't count.
    private hasRelaxedMain(javapClass: string, classHeader: string, className: string): boolean {
        const main = javapClass.match(/^ +((?:\w+ )*)void main\((?:java\.lang\.String(?:\[]|\.\.\.))?\)/m);
        if (!main) return false;
        if (main[1].includes('static ')) return true;
        return !/\babstract\b/.test(classHeader) && javapClass.includes(` ${className}()`);
    }

    async findMainClass(dirPath: string): Promise<string | undefined> {
        const maxSize = this.env.ceProps('max-asm-size', 64 * 1024 * 1024);
        const classFiles = (await this.readdir(dirPath)).filter(f => f.endsWith('.class'));
        if (classFiles.length > 0) {
            const objResult = await this.exec(this.compiler.objdumper, classFiles, {
                maxOutput: maxSize,
                customCwd: dirPath,
            });
            // In case of multiple candidates, we'll just take the first one, preferring those every JDK can run.
            let relaxedMainClass: string | undefined;
            for (const javapClass of this.splitJavapClasses(objResult.stdout)) {
                const header = javapClass.match(classHeaderRegex);
                if (!header) continue;
                const [classHeader, className] = header;
                if (this.mainRegex.test(javapClass)) return className;
                if (!relaxedMainClass && this.hasRelaxedMain(javapClass, classHeader, className)) {
                    relaxedMainClass = className;
                }
            }
            return relaxedMainClass;
        }
        return undefined;
    }

    async getMainClassName(dirPath: string) {
        // If we're unable to find a main method, let's error out assuming "Main"
        return (await this.findMainClass(dirPath)) ?? 'Main';
    }

    override getArgumentParserClass() {
        return JavaParser;
    }

    override getOutputFilename(dirPath: string) {
        return path.join(dirPath, `${path.basename(this.compileFilename, this.lang.extensions[0])}.class`);
    }

    filterUserOptionsWithArg(userOptions: string[], oneArgForbiddenList: Set<string>) {
        const filteredOptions: string[] = [];
        let toSkip = 0;

        for (const userOption of userOptions) {
            if (toSkip > 0) {
                toSkip--;
                continue;
            }
            if (oneArgForbiddenList.has(userOption)) {
                toSkip = 1;
                continue;
            }

            filteredOptions.push(userOption);
        }

        return filteredOptions;
    }

    override filterUserOptions(userOptions: string[]) {
        const oneArgForbiddenList = new Set([
            // -d directory
            // Sets the destination directory for class files.
            '-d',
            // -s directory
            // Specifies the directory used to place the generated source files.
            '-s',
            // --source-path path or -sourcepath path
            // Specifies where to find input source files.
            '--source-path',
            '-sourcepath',
        ]);

        return this.filterUserOptionsWithArg(userOptions, oneArgForbiddenList);
    }

    override async processAsm(result): Promise<ParsedAsmResult> {
        // Handle "error" documents.
        if (!result.asm.includes('\n') && result.asm[0] === '<') {
            return {asm: [{text: result.asm, source: null}]};
        }

        // result.asm is an array of javap stdouts
        const parseds = result.asm.map(asm => this.parseAsmForClass(asm.text));
        // Sort class file outputs according to first source line they reference
        parseds.sort((o1, o2) => o1.firstSourceLine - o2.firstSourceLine);

        const segments: ParsedAsmResultLine[] = [];
        for (const [classNumber, parsed] of parseds.entries()) {
            if (classNumber > 0) {
                // Separate classes with two line breaks
                segments.push({text: '', source: null}, {text: '', source: null});
            }
            for (let i = 0; i < parsed.textsBeforeMethod.length; i++) {
                // Line-based highlighting doesn't work if some segments span multiple lines,
                // even if they don't have a source line number
                // -> split the lines and create segment for each separately
                for (const line of utils.splitLines(parsed.textsBeforeMethod[i])) {
                    // javap output always starts with "Compiled from" on first line, discard these lines.
                    if (line.startsWith('Compiled from')) {
                        continue;
                    }
                    // Show descriptors as comments, and only for methods: a field's just repeats its type
                    const descriptor = line.match(/^(\s+)(descriptor: (.).*)$/);
                    if (descriptor && descriptor[3] !== '(') {
                        continue;
                    }
                    segments.push({
                        text: descriptor ? `${descriptor[1]}// ${descriptor[2]}` : line,
                        source: null,
                    });
                }

                // textsBeforeMethod[last] is actually *after* the last method.
                // Check whether there is a method following the text block
                if (i < parsed.methods.length) {
                    for (const {text, sourceLine} of parsed.methods[i].instructions) {
                        segments.push({text: text, source: sourceLine ? {file: null, line: sourceLine} : null});
                    }
                }
            }
        }
        return {asm: segments};
    }

    parseAsmForClass(javapOut: string) {
        const textsBeforeMethod: string[] = [];
        const methods: {instructions: any[]; startLine?: number}[] = [];
        // javap output puts `    Code:` after every signature. (Line will not be shown to user)
        // We use this to find the individual methods.
        // Before the first `Code:` occurrence, there is the method signature as well as the name of the class.
        // Subsequent matches are always followed by lists of assembly instructions. Line info mappings are optional.

        // Regex idea: make sure `Code:` is the only thing on the line. Also consume trailing line ending!
        const [classNameAndFirstMethodSignature, ...codeAndLineNumberTables] = javapOut.split(/^\s+Code:\s*$\r?\n/m);
        textsBeforeMethod.push(classNameAndFirstMethodSignature.trimEnd()); // possible trailing \r on windows

        for (const codeAndLineNumberTable of codeAndLineNumberTables) {
            const method = {
                instructions: [],
            } as (typeof methods)[0];
            methods.push(method);

            const lines = utils.splitLines(codeAndLineNumberTable);
            for (const codeLineCandidate of lines) {
                // Match
                //       1: invokespecial #1                  // Method java/lang/Object."<init>":()V
                // Or match lines inside inside a lookupswitch instruction like:
                //         8: <code>
                //        -1: <code>
                //   default: <code>
                const match = codeLineCandidate.match(/\s+([\d-]+|default): (.*)/);
                if (match) {
                    const instrOffset = Number.parseInt(match[1], 10);
                    method.instructions.push({
                        instrOffset: instrOffset,
                        // Should an instruction ever not be followed by a line number table,
                        // it might contain a trailing \r on Windows -> trim it, otherwise this would not be necessary
                        text: codeLineCandidate.trimEnd(),
                    });
                } else {
                    // Attempt to match the closing } of a lookupswitch. If we don't include the closing bracket, then
                    // the brackets will be misaligned, and it may be confusing to read.
                    const isClosingCurlyBrace = codeLineCandidate.match(/\s+}/);
                    if (isClosingCurlyBrace) {
                        // Put closing curly brace in asm output
                        method.instructions.push({
                            text: codeLineCandidate.trimEnd(),
                        });
                        continue;
                    }
                    break;
                }
            }

            // After the code javap prints the exception table, the line number table and the local variable table, each
            // only if the method has one, and then the header of the next method/tail of file. The line numbers become
            // the source of the instructions, all the rest is shown below an empty line.
            const linesAfterCode = [''];
            let currentInstr = 0;
            let currentSourceLine = -1;
            for (const line of lines.slice(method.instructions.length)) {
                const m = line.match(/line\s*(\d+):\s*(\d+)/);
                if (m) {
                    const [, sourceLineS, instructionS] = m;
                    logger.verbose('Found source mapping: ', sourceLineS, 'to instruction', instructionS);
                    const instrOffset = Number.parseInt(instructionS, 10);

                    // Some instructions don't receive an explicit line number.
                    // They are all assigned to the previous explicit line number,
                    // because the line consists of multiple instructions.
                    while (
                        currentInstr < method.instructions.length &&
                        method.instructions[currentInstr].instrOffset !== instrOffset
                    ) {
                        // Instructions without explicit line number get assigned the last explicit/same line number.
                        // When currentSourceLine is -1 (no mapping yet), skip the instruction - this is legitimate
                        // for compiler-generated bytecode that doesn't correspond to source lines.
                        if (currentSourceLine !== -1) {
                            method.instructions[currentInstr].sourceLine = currentSourceLine;
                        }
                        currentInstr++;
                    }

                    const sourceLine = Number.parseInt(sourceLineS, 10);
                    currentSourceLine = sourceLine;
                    if (method.instructions[currentInstr]) {
                        method.instructions[currentInstr].sourceLine = currentSourceLine;
                    }

                    if (method.startLine === undefined) {
                        method.startLine = sourceLine;
                    }
                    // method.instructions.push({sourceLine: instrOffset});
                } else if (line.trim() !== 'LineNumberTable:') {
                    linesAfterCode.push(line);
                }
            }
            textsBeforeMethod.push(linesAfterCode.join('\n').trimEnd());

            if (currentSourceLine !== -1) {
                // Assign remaining instructions to the same source line
                while (currentInstr + 1 < method.instructions.length) {
                    currentInstr++;
                    method.instructions[currentInstr].sourceLine = currentSourceLine;
                }
            }
        }
        return {
            // Used for sorting
            firstSourceLine: methods.reduce((prev, method) => {
                if (method.startLine) {
                    return prev === -1 ? method.startLine : Math.min(prev, method.startLine);
                }
                return prev;
            }, -1),
            methods: methods,
            textsBeforeMethod,
        };
    }

    static getClasspathArgument(libPaths: string[]): string[] {
        const libString = libPaths.join(':');
        return libString ? ['-cp', libString] : [];
    }

    override getIncludeArguments(libraries: SelectedLibraryVersion[], dirPath: string): string[] {
        return libraries.flatMap(selectedLib => {
            const foundVersion = this.findLibVersion(selectedLib);
            if (!foundVersion) return [];
            return foundVersion.path;
        });
    }

    // Whether runCompiler uses the library paths as its classpath. Subclasses that build their own classpath, or use
    // none, keep the base argument order.
    protected librariesOnClasspath(): boolean {
        return true;
    }

    // Put the library paths on the classpath, before the source file, so runCompiler passes them through with the
    // user's options. They travel in the arguments rather than on the compiler, which handles many requests at once.
    override orderArguments(
        options: string[],
        inputFilename: string,
        libIncludes: string[],
        libOptions: string[],
        libPaths: string[],
        libLinks: string[],
        userOptions: string[],
        staticLibLinks: string[],
    ) {
        if (!this.librariesOnClasspath()) {
            return super.orderArguments(
                options,
                inputFilename,
                libIncludes,
                libOptions,
                libPaths,
                libLinks,
                userOptions,
                staticLibLinks,
            );
        }
        return JavaCompiler.getClasspathArgument(libIncludes).concat(
            options,
            userOptions,
            [this.filename(inputFilename)],
            libOptions,
            libPaths,
            libLinks,
            staticLibLinks,
        );
    }
}
