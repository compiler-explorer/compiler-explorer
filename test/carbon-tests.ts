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

import fs from 'node:fs/promises';
import path from 'node:path';

import {afterEach, describe, expect, it, vi} from 'vitest';

import {CarbonCompiler} from '../lib/compilers/carbon.js';
import type {UnprocessedExecResult} from '../types/execution/execution.interfaces.js';
import {
    makeCompilationEnvironment,
    makeFakeCompilerInfo,
    makeFakeParseFiltersAndOutputOptions,
    newTempDir,
} from './utils.js';

const languages = {carbon: {id: 'carbon'}};

const colourOptions = ['--color=always', '--terminal-unicode=always'];

const execResult: UnprocessedExecResult = {
    code: 0,
    okToCache: true,
    filenameTransform: filename => filename,
    stdout: '',
    stderr: '',
    execTime: 0,
    timedOut: false,
    truncated: false,
};

function makeCompiler() {
    return new CarbonCompiler(
        makeFakeCompilerInfo({
            exe: '/opt/carbon/bin/carbon',
            lang: 'carbon',
            options: '--prebuilt-runtimes=/opt/carbon-runtimes',
            libPath: [],
        }),
        makeCompilationEnvironment({languages}),
    );
}

async function runCompiler(darkBackgroundColours: boolean, binary: boolean) {
    const compiler = makeCompiler();
    const exec = vi.spyOn(compiler, 'exec').mockResolvedValue(execResult);
    const dir = newTempDir();
    const inputFilename = path.join(dir, 'example.carbon');
    const outputFilename = path.join(dir, 'output.s');
    await fs.writeFile(outputFilename, '');
    const filters = makeFakeParseFiltersAndOutputOptions({binary});
    const options = compiler.prepareArguments(
        [],
        filters,
        {darkBackgroundColours},
        inputFilename,
        outputFilename,
        [],
        [],
    );
    const execOptions = {...compiler.getDefaultExecOptions(), customCwd: dir};

    await compiler.runCompiler(compiler.compiler.exe, options, inputFilename, execOptions, filters);
    return {exec, exe: compiler.compiler.exe, inputFilename, outputFilename, execOptions};
}

describe('CarbonCompiler', () => {
    afterEach(() => vi.restoreAllMocks());

    it('opts in to being told about dark backgrounds', () => {
        expect(makeCompiler().compiler.supportsDarkBackgroundColours).toBe(true);
    });

    it('asks the driver for 24-bit colour', () => {
        expect(makeCompiler().getDefaultExecOptions().env.COLORTERM).toEqual('truecolor');
    });

    describe.each([
        [false, 'light'],
        [true, 'dark'],
    ])('asked for dark background colours: %s', (darkBackgroundColours, background) => {
        const driverOptions = [...colourOptions, `--terminal-background=${background}`];

        it(`asks the driver for coloured, Unicode diagnostics for a ${background} background when compiling`, async () => {
            const {exec, exe, inputFilename, outputFilename, execOptions} = await runCompiler(
                darkBackgroundColours,
                false,
            );

            expect(exec).toHaveBeenCalledTimes(1);
            expect(exec).toHaveBeenCalledWith(
                exe,
                [...driverOptions, 'compile', `--output=${outputFilename}`, '--asm-output', inputFilename],
                execOptions,
            );
        });

        it(`asks the driver for coloured, Unicode diagnostics for a ${background} background when linking`, async () => {
            const {exec, exe, outputFilename, execOptions} = await runCompiler(darkBackgroundColours, true);

            expect(exec).toHaveBeenCalledTimes(2);
            expect(exec).toHaveBeenLastCalledWith(
                exe,
                [
                    '--prebuilt-runtimes=/opt/carbon-runtimes',
                    ...driverOptions,
                    'link',
                    `--output=${outputFilename}`,
                    `${outputFilename}.tmp`,
                ],
                execOptions,
            );
        });
    });
});
