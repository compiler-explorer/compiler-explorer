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

import {describe, expect, it} from 'vitest';

import {ClangDxcCompiler} from '../lib/compilers/clang.js';
import {GLSLCompiler} from '../lib/compilers/glsl.js';
import {HLSLCompiler} from '../lib/compilers/hlsl.js';
import {SlangCompiler} from '../lib/compilers/slang.js';
import {canHandOn} from '../types/compiler.interfaces.js';
import type {LanguageKey} from '../types/languages.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, newTempDir} from './utils.js';

function makeCompiler(
    Compiler: typeof HLSLCompiler | typeof ClangDxcCompiler | typeof GLSLCompiler | typeof SlangCompiler,
    lang: LanguageKey,
) {
    const languages = {[lang]: {id: lang, extensions: [`.${lang}`]}};
    return new Compiler(makeFakeCompilerInfo({exe: 'compiler', lang}), makeCompilationEnvironment({languages}));
}

describe('SPIR-V hand-off', () => {
    const compilers = [
        {name: 'DXC', compiler: makeCompiler(HLSLCompiler, 'hlsl'), options: ['-T', 'ps_6_6', '-spirv'], ext: 'hlsl'},
        {name: 'Clang', compiler: makeCompiler(ClangDxcCompiler, 'hlsl'), options: ['-spirv'], ext: 'hlsl'},
        {name: 'glslang', compiler: makeCompiler(GLSLCompiler, 'glsl'), options: ['-S', 'comp'], ext: 'glsl'},
        {name: 'Slang', compiler: makeCompiler(SlangCompiler, 'slang'), options: [], ext: 'slang'},
    ];

    it.each(compilers)("hands on $name's SPIR-V, with the lines from the shader", async ({compiler, options, ext}) => {
        const dir = newTempDir();
        const output = path.join(dir, 'output.spvasm');
        const lines = (source: string) => [
            '; SPIR-V',
            `%4 = OpString "${source}"`,
            '%5 = OpString "/usr/include/other.h"',
            'OpLine %4 2 1',
            '%12 = OpLoad %v4float %in_var_COLOR0',
            'OpLine %5 7 1',
            'OpReturn',
            'OpFunctionEnd',
            '',
        ];
        await fs.writeFile(output, lines(path.join(dir, `example.${ext}`)).join('\n'));

        expect(canHandOn(compiler.getInfo())).toBe(true);
        const result = {code: 0, dirPath: dir, compilationOptions: options};
        expect(await (compiler as any).getHandoff(result, output, {})).toEqual({
            lang: 'spirv',
            mainFile: 'output.spvasm',
            files: [{filename: 'output.spvasm', contents: lines(`example.${ext}`).join('\n')}],
            lineSources: {file: `example.${ext}`, lines: [null, null, null, 2, 2, null, null, null]},
        });
    });

    it('maps no lines when the SPIR-V has no debug info', async () => {
        const dir = newTempDir();
        const output = path.join(dir, 'output.s');
        await fs.writeFile(output, 'OpCapability Shader\nOpReturn\n');
        const result = {code: 0, dirPath: dir, compilationOptions: ['-spirv']};
        const handoff = await (compilers[1].compiler as any).getHandoff(result, output, {});
        expect(handoff.lang).toEqual('spirv');
        expect(handoff.lineSources).toBeUndefined();
    });

    it("explains that a shader compiler's other outputs can't be handed on", () => {
        const [dxc, clang, , slang] = compilers.map(({compiler}) => compiler);
        expect(dxc.getHandoffLanguage(['-T', 'ps_6_6'])).toEqual({error: 'Only SPIR-V (-spirv) can be handed on'});
        expect(clang.getHandoffLanguage(['-E', 'main'])).toEqual({error: 'Only SPIR-V (-spirv) can be handed on'});
        expect(slang.getHandoffLanguage(['-target', 'hlsl'])).toEqual({
            error: 'Only SPIR-V (-target spirv) can be handed on',
        });
        expect(slang.getHandoffLanguage(['-target', 'spirv-asm'])).toEqual('spirv');
    });
});
