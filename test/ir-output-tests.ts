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

import {describe, expect, it, vi} from 'vitest';

import {SalamCompiler} from '../lib/compilers/salam.js';
import {SnowballCompiler} from '../lib/compilers/snowball.js';
import {SwiftCompiler} from '../lib/compilers/swift.js';
import {BypassCache} from '../types/compilation/compilation.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../types/features/filters.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from './utils.js';

type Run = 'asm' | 'ir';

const languages = {swift: {id: 'swift'}, salam: {id: 'salam'}, snowball: {id: 'snowball'}};
const contents = {
    asm: ['        .globl  main', 'main:', '        ret'],
    ir: ['define i32 @main() {', '  ret i32 0', '}'],
};
const compilers = {
    swift: {
        Compiler: SwiftCompiler,
        irFlag: '-emit-ir',
        outputOf: (args: string[]) => args[args.lastIndexOf('-o') + 1],
    },
    salam: {
        Compiler: SalamCompiler,
        irFlag: '--emit-llvm',
        outputOf: (args: string[]) => args.findLast(arg => arg.startsWith('--output='))!.replace('--output=', ''),
    },
    snowball: {
        Compiler: SnowballCompiler,
        irFlag: 'llvm-ir',
        outputOf: (args: string[]) => args[args.lastIndexOf('--output') + 1],
    },
};

// The assembly and the IR come from two runs of the compiler at the same time, and these compilers write whichever
// they are asked for to the output file they are given.
describe.each(['swift', 'salam', 'snowball'] as const)('%s IR output', lang => {
    const {Compiler, irFlag, outputOf} = compilers[lang];

    async function compileWithIr(writeOrder: Run[], filters: ParseFiltersAndOutputOptions = {}) {
        const compiler = new Compiler(
            makeFakeCompilerInfo({exe: lang, lang, ldPath: [], libPath: [], supportsBinary: true}),
            makeCompilationEnvironment({languages, doCache: false}),
        );
        const outputs = {} as Record<Run, string>;
        const bothWritten = Promise.withResolvers<void>();
        vi.spyOn(compiler, 'exec').mockImplementation(async (_exe, args) => {
            outputs[args.includes(irFlag) ? 'ir' : 'asm'] = outputOf(args);
            if (outputs.asm && outputs.ir) {
                for (const run of writeOrder) await fs.writeFile(outputs[run], contents[run].join('\n'));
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
        const result = await compiler.compile('code', [], {produceIr}, filters, BypassCache.None, [], {}, [], []);
        return {result, outputs};
    }

    it.each<Run[]>([
        ['asm', 'ir'],
        ['ir', 'asm'],
    ])('shows each in its own pane when the %s is written before the %s', async (...writeOrder) => {
        const {result} = await compileWithIr(writeOrder);
        // The directive is filtered out
        expect(result.asm.map(line => line.text)).toEqual(contents.asm.slice(1));
        expect(result.irOutput?.asm.map(line => line.text)).toEqual(contents.ir);
    });

    it('shows the IR rather than the executable when linking to a binary', async () => {
        const {result} = await compileWithIr(['ir', 'asm'], {binary: true});
        expect(result.irOutput?.asm.map(line => line.text)).toEqual(contents.ir);
    });

    it('leaves the output file of the main run alone', async () => {
        const {outputs} = await compileWithIr(['asm', 'ir']);
        expect(path.basename(outputs.asm)).toEqual('output.s');
        // swiftc names the module after the output file, so another name would change the symbols in the IR
        if (lang === 'swift') expect(path.basename(outputs.ir)).toEqual('output.ll');
    });
});
