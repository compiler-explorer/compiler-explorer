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

import {ClangCompiler, LLVMMOSCompiler} from '../../lib/compilers/index.js';
import type {CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import type {ParseFiltersAndOutputOptions} from '../../types/features/filters.interfaces.js';
import {makeCompilationEnvironment} from '../utils.js';

const languages = {c: {id: 'c'}};

function makeCompiler(extra: Record<string, unknown> = {}) {
    const info = {exe: '/opt/llvm-mos/bin/mos-nes-nrom-clang', remote: true, lang: 'c', ldPath: [], ...extra};
    return new LLVMMOSCompiler(info as any, makeCompilationEnvironment({languages}));
}

describe('llvm-mos filter fixup', () => {
    it('always turns binary off', () => {
        const filters: ParseFiltersAndOutputOptions = {binary: true, intel: true};
        makeCompiler({supportsBinary: true}).fixFiltersForCompiler(filters, [], [], {});
        expect(filters.binary).toBe(false);
        expect(filters.intel).toBe(true);
    });

    it('drops binaryObject when the compiler does not support it', () => {
        const filters: ParseFiltersAndOutputOptions = {binaryObject: true};
        makeCompiler({supportsBinaryObject: false}).fixFiltersForCompiler(filters, [], [], {});
        expect(filters.binaryObject).toBeUndefined();
    });

    it('keeps binaryObject when the compiler supports it', () => {
        const filters: ParseFiltersAndOutputOptions = {binaryObject: true};
        makeCompiler({supportsBinaryObject: true}).fixFiltersForCompiler(filters, [], [], {});
        expect(filters.binaryObject).toBe(true);
    });

    it('turns every filter off for -E, like other C compilers', () => {
        const filters: ParseFiltersAndOutputOptions = {directives: true, labels: true};
        makeCompiler().fixFiltersForCompiler(filters, ['-E'], [], {});
        expect(filters).toEqual({binary: false, directives: false, labels: false});
    });
});

describe('llvm-mos objdump artifacts', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    async function objdumpWith(contents: Buffer, filters: ParseFiltersAndOutputOptions = {}) {
        const compiler = makeCompiler();
        const dirPath = await compiler.newTempDir();
        const outputFilename = path.join(dirPath, 'output.s');
        await fs.writeFile(outputFilename, contents);
        vi.spyOn(ClangCompiler.prototype, 'objdump').mockResolvedValue({
            code: 0,
            stdout: [],
            stderr: [],
            timedOut: false,
            asm: [],
        } as CompilationResult);
        const result = {code: 0, stdout: [], stderr: [], timedOut: false} as CompilationResult;
        return compiler.objdump(outputFilename, result, 1024, false, false, false, false, filters);
    }

    it('attaches a raw ROM image as a NES ROM', async () => {
        // iNES header magic.
        const res = await objdumpWith(Buffer.from('NES\x1a\x02\x01', 'latin1'), {binary: true});
        expect(res.artifacts?.map(a => a.type)).toEqual(['nesrom']);
    });

    it('does not pass an ELF object file off as a NES ROM', async () => {
        const res = await objdumpWith(Buffer.from('\x7fELF\x01\x01\x01', 'latin1'), {binaryObject: true});
        expect(res.artifacts ?? []).toEqual([]);
    });

    it('keeps the ROM for project builds, whatever binaryObject the request carried', async () => {
        // Project builds pass the request's filters through unfixed, but always link.
        const res = await objdumpWith(Buffer.from('NES\x1a\x02\x01', 'latin1'), {binaryObject: true});
        expect(res.artifacts?.map(a => a.type)).toEqual(['nesrom']);
    });
});
