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

import {afterAll, beforeAll, describe, expect, it, vi} from 'vitest';

import {LDCCompiler} from '../lib/compilers/ldc.js';
import {RustCompiler} from '../lib/compilers/rust.js';
import * as props from '../lib/properties.js';
import {BypassCache} from '../types/compilation/compilation.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from './utils.js';

const languages = {rust: {id: 'rust'}, d: {id: 'd'}};
const ir = ['define i32 @main() {', '  ret i32 0', '}'];
const compilers = {
    rust: {Compiler: RustCompiler, lang: 'rust', irFlag: 'llvm-ir', outputFlag: '-o'},
    ldc: {Compiler: LDCCompiler, lang: 'd', irFlag: '-output-ll', outputFlag: '-of'},
} as const;

// The executable and the IR come from two runs of the compiler at the same time, and both runs write to exactly the
// file they are given.
async function compileWithIr(name: keyof typeof compilers, userOptions: string[], filters: object) {
    const {Compiler, lang, irFlag, outputFlag} = compilers[name];
    const compiler = new Compiler(
        makeFakeCompilerInfo({
            exe: name,
            lang,
            semver: '1.92.0',
            ldPath: [],
            libPath: [],
            supportsBinary: true,
            supportsBinaryObject: true,
        }),
        makeCompilationEnvironment({languages, doCache: false}),
    );
    const runs = {} as Record<'main' | 'ir', {args: string[]; output: string}>;
    const bothWritten = Promise.withResolvers<void>();
    vi.spyOn(compiler, 'exec').mockImplementation(async (_exe, args) => {
        runs[args.includes(irFlag) ? 'ir' : 'main'] = {args, output: args[args.lastIndexOf(outputFlag) + 1]};
        if (runs.main && runs.ir) {
            await fs.writeFile(runs.ir.output, ir.join('\n'));
            await fs.writeFile(runs.main.output, '\x7fELF');
            bothWritten.resolve();
        }
        await bothWritten.promise;
        return {
            code: 0,
            okToCache: true,
            filenameTransform: x => x,
            stdout: '',
            stderr: '',
            execTime: 0,
            timedOut: false,
            truncated: false,
        };
    });
    const produceIr = {
        filterDebugInfo: false,
        filterIRMetadata: false,
        filterAttributes: false,
        filterComments: false,
        demangle: false,
    };
    const result = await compiler.compile('code', userOptions, {produceIr}, filters, BypassCache.None, [], {}, [], []);
    return {runs, irText: result.irOutput?.asm.map(line => line.text)};
}

describe('LLVM IR from a second run of the compiler', () => {
    beforeAll(() => props.initialize('./test/test-properties/rust', ['local']));
    afterAll(() => props.reset());

    describe.each(['rust', 'ldc'] as const)('%s IR in binary modes', name => {
        it.each([
            ['an executable', {binary: true}],
            ['an object file', {binaryObject: true}],
        ])('has a file of its own next to %s', async (_what, filters) => {
            const {runs, irText} = await compileWithIr(name, [], filters);
            expect(runs.ir.output).not.toEqual(runs.main.output);
            expect(irText).toEqual(ir);
        });
    });

    // With these options LDC writes a program or library to the -of path, whatever else it writes.
    it.each(['-output-o', '--output-o', '-output-o=true', '-lib', '--lib'])(
        'is the only output of the LDC run when %s is typed',
        async option => {
            const {runs} = await compileWithIr('ldc', ['-O3', option], {});
            expect(runs.main.args).toEqual(expect.arrayContaining(['-output-s', '-O3', option]));
            expect(runs.ir.args).toContain('-O3');
            expect(runs.ir.args).not.toContain(option);
            expect(runs.ir.args).not.toContain('-output-s');
        },
    );
});
