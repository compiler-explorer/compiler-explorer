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

import fs from 'node:fs';
import path from 'node:path';

import {beforeAll, describe, expect, it, vi} from 'vitest';

import {CompilationEnvironment} from '../lib/compilation-env.js';
import {ScalaCompiler} from '../lib/compilers/index.js';
import {CompilerInfo} from '../types/compiler.interfaces.js';
import {makeCompilationEnvironment, newTempDir} from './utils.js';

const languages = {
    scala: {id: 'scala'},
};

describe('Scala execution', () => {
    let env: CompilationEnvironment;

    beforeAll(() => {
        env = makeCompilationEnvironment({languages});
    });

    function makeDistribution(...files: string[]) {
        const rootDir = newTempDir();
        for (const file of files) {
            const filePath = path.join(rootDir, file);
            fs.mkdirSync(path.dirname(filePath), {recursive: true});
            fs.writeFileSync(filePath, '');
        }
        const info = {
            exe: path.join(rootDir, 'bin', 'scalac'),
            remote: true,
            lang: languages.scala.id,
        } as unknown as CompilerInfo;
        return {rootDir, compiler: new ScalaCompiler(info, env)};
    }

    function inRoot(rootDir: string, ...files: string[]) {
        return files.map(file => path.join(rootDir, file));
    }

    it('finds the runtime library of a Scala 2.13 distribution', async () => {
        const {rootDir, compiler} = makeDistribution(
            'lib/scala-library.jar',
            'lib/scala-compiler.jar',
            'lib/scala-reflect.jar',
        );

        await expect(compiler.getRuntimeLibraryJars()).resolves.toEqual(inRoot(rootDir, 'lib/scala-library.jar'));
    });

    it('finds the runtime libraries in lib of a Scala 3.3 distribution', async () => {
        const {rootDir, compiler} = makeDistribution(
            'lib/scala-library-2.13.16.jar',
            'lib/scala3-library_3-3.3.6.jar',
            'lib/scala3-compiler_3-3.3.6.jar',
            'lib/scala3-interfaces-3.3.6.jar',
        );

        await expect(compiler.getRuntimeLibraryJars()).resolves.toEqual(
            inRoot(rootDir, 'lib/scala-library-2.13.16.jar', 'lib/scala3-library_3-3.3.6.jar'),
        );
    });

    it('finds the runtime libraries in maven2 of a Scala 3.5+ distribution', async () => {
        const scala2Library = 'maven2/org/scala-lang/scala-library/2.13.14/scala-library-2.13.14.jar';
        const scala3Library = 'maven2/org/scala-lang/scala3-library_3/3.5.2/scala3-library_3-3.5.2.jar';
        const {rootDir, compiler} = makeDistribution(
            scala2Library,
            scala3Library,
            'maven2/org/scala-lang/scala3-compiler_3/3.5.2/scala3-compiler_3-3.5.2.jar',
            'lib/scala.jar',
            'lib/with_compiler.jar',
            'lib/scala-compiler.jar',
        );

        await expect(compiler.getRuntimeLibraryJars()).resolves.toEqual(inRoot(rootDir, scala2Library, scala3Library));
    });

    it('finds the runtime libraries of a release candidate', async () => {
        const scala2Library = 'maven2/org/scala-lang/scala-library/2.13.16/scala-library-2.13.16.jar';
        const scala3Library = 'maven2/org/scala-lang/scala3-library_3/3.3.6-RC1/scala3-library_3-3.3.6-RC1.jar';
        const {rootDir, compiler} = makeDistribution(scala2Library, scala3Library);

        await expect(compiler.getRuntimeLibraryJars()).resolves.toEqual(inRoot(rootDir, scala2Library, scala3Library));
    });

    it('passes the classpath before the main class and the program arguments after it', async () => {
        const {rootDir, compiler} = makeDistribution('lib/scala-library.jar');
        const dirPath = newTempDir();
        const getMainClassName = vi.spyOn(compiler, 'getMainClassName').mockResolvedValue('hello');

        await expect(compiler.getExecutionArguments(dirPath, ['a', '-cp', 'b'])).resolves.toEqual([
            '-cp',
            [...inRoot(rootDir, 'lib/scala-library.jar'), '.'].join(path.delimiter),
            'hello',
            'a',
            '-cp',
            'b',
        ]);
        expect(getMainClassName).toHaveBeenCalledWith(dirPath);
    });

    it('gives the program a thread stack the Scala library can load in', () => {
        // 136K, Java's own, overflows while the Scala library loads; 192K was the least that ran 3.x here
        const {compiler} = makeDistribution();
        expect(compiler.getExecutionThreadStackSize()).toBe('512K');
    });
});
