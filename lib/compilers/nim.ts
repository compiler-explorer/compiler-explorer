// Copyright (c) 2019, Bastien Penavayre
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

import _ from 'underscore';

import {CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {unwrap} from '../assert.js';
import {BaseCompiler} from '../base-compiler.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {AsmParserCpp} from '../parsers/asm-parser-cpp.js';
import * as utils from '../utils.js';
import {NimParser} from './argument-parsers.js';

const NimCommands = ['compile', 'compileToC', 'c', 'compileToCpp', 'cpp', 'cc', 'compileToOC', 'objc', 'js', 'check'];

export class NimCompiler extends BaseCompiler {
    static get key() {
        return 'nim';
    }

    constructor(info: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super(info, env);
        this.compiler.supportsIntel = true;
    }

    cacheDir(outputFilename: string) {
        return outputFilename + '.cache';
    }

    override optionsForFilter(filters: ParseFiltersAndOutputOptions, outputFilename: string) {
        const options = [
            '--debugger:native', // debugging info
            '-o:' + outputFilename, // output file: the js file, or the linked executable when executing
        ];
        // Without execution, postProcess picks up the object file nim leaves in the nimcache instead
        if (!filters.execute) options.push('--nolinking');
        options.push('--nimcache:' + this.cacheDir(outputFilename));
        return options;
    }

    override filterUserOptions(userOptions: string[]) {
        //If none of the allowed commands is present in userOptions add 'compile' command
        if (_.intersection(userOptions, NimCommands).length === 0) {
            userOptions.unshift('compile');
        }

        return userOptions.filter(option => !['--run', '-r'].includes(option));
    }

    expectedExtensionFromCommand(command: string) {
        const isC = ['compile', 'compileToC', 'c'];
        const isCpp = ['compileToCpp', 'cpp', 'cc'];
        const isObjC = ['compileToOC', 'objc'];

        if (isC.includes(command)) return '.c.o';
        if (isCpp.includes(command)) return '.cpp.o';
        if (isObjC.includes(command)) return '.m.o';
        return null;
    }

    getCacheFile(options: string[], inputFilename: string, cacheDir: string) {
        const commandsInOptions = _.intersection(options, NimCommands);
        if (commandsInOptions.length === 0) return null;
        const command = commandsInOptions[0];
        const extension = this.expectedExtensionFromCommand(command);
        if (!extension) return null;
        const moduleName = path.basename(inputFilename);
        const resultName = '@m' + moduleName + extension;
        return path.join(cacheDir, resultName);
    }

    override async postProcess(
        result: CompilationResult,
        outputFilename: string,
        filters: ParseFiltersAndOutputOptions,
    ) {
        const options = result.compilationOptions;
        const cacheDir = this.cacheDir(outputFilename);
        // The cache stays, for a hand-off of its C files: the compilation's directory goes with it.
        if (_.intersection(options!, ['js', 'check', '-c']).length > 0) filters.binary = false;
        else {
            filters.binary = true;
            const objFile = unwrap(this.getCacheFile(options!, result.inputFilename!, cacheDir));
            if (await utils.fileExists(objFile)) {
                await fs.rename(objFile, outputFilename);
            } else {
                result.code = 1;
                result.stderr.push({text: 'Compiler did not generate a file'});
            }
        }
        return super.postProcess(result, outputFilename, filters);
    }

    // nim writes a C file for each module, the standard library's included, and they're compiled and linked apart.
    protected override async getHandoffOutputs(result: CompilationResult, outputFilename: string) {
        const cacheDir = this.cacheDir(outputFilename);
        const objFile = this.getCacheFile(result.compilationOptions ?? [], unwrap(result.inputFilename), cacheDir);
        if (!objFile?.endsWith('.c.o')) return {error: 'Only C output can be handed on'};
        const main = objFile.slice(0, -'.o'.length);
        // Not there when the user's own --nimcache won.
        if (!(await utils.fileExists(main))) return {error: 'The compiler wrote no output file'};
        const extraUnits = (await fs.readdir(cacheDir))
            .filter(file => file.endsWith('.c') && file !== path.basename(main))
            .sort()
            .map(file => path.join(cacheDir, file));
        return {main, extraUnits};
    }

    // nim's #line directives name their file by a macro, defined at the top of the file.
    protected override getHandoffLineSources(text: string) {
        const files = new Map<string, string>();
        for (const [, macro, file] of text.matchAll(/^#define (FX_\d+) (".*")$/gm)) files.set(macro, file);
        const expanded = text.replace(/^(#line \d+ )(FX_\d+)$/gm, (line, directive, macro) =>
            files.has(macro) ? directive + files.get(macro) : line,
        );
        const lines = new AsmParserCpp()
            .process(expanded, {})
            .asm.map(line =>
                line.source?.file && path.basename(line.source.file) === this.compileFilename ? line.source.line : null,
            );
        return lines.some(line => line !== null) ? {file: this.compileFilename, lines} : undefined;
    }

    override getSharedLibraryPathsAsArguments(/*libraries*/) {
        return [];
    }

    override getArgumentParserClass() {
        return NimParser;
    }

    override isCfgCompiler() {
        return true;
    }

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
        return options.concat(
            libIncludes,
            libOptions,
            libPaths,
            libLinks,
            userOptions,
            [this.filename(inputFilename)],
            staticLibLinks,
        );
    }
}
