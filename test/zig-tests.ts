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

import {ZigCompiler} from '../lib/compilers/zig.js';
import {CompilerBackendOptions} from '../types/compilation/compilation.interfaces.js';
import {LanguageKey} from '../types/languages.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, newTempDir} from './utils.js';

describe('Zig target', () => {
    const ce = makeCompilationEnvironment({languages: {zig: {id: 'zig' as LanguageKey}}});
    const zig = new ZigCompiler(makeFakeCompilerInfo({exe: '/dev/null', lang: 'zig', semver: '0.15.2'}), ce);

    it('builds for x86-64 Linux unless the user names a target', () => {
        const target = (userOptions: string[]) => {
            const options = zig.optionsForFilter({}, '/tmp/x/output.s', userOptions);
            const index = options.indexOf('-target');
            return index === -1 ? undefined : options[index + 1];
        };
        expect(target([])).toBe('x86_64-linux-gnu');
        expect(target(['-mcpu', 'native'])).toBe('x86_64-linux-gnu');
        expect(target(['-target', 'aarch64-linux'])).toBeUndefined();
    });
});

describe('Zig debug info', () => {
    const ce = makeCompilationEnvironment({languages: {zig: {id: 'zig' as LanguageKey}}});
    const options = (semver: string) =>
        new ZigCompiler(makeFakeCompilerInfo({exe: '/dev/null', lang: 'zig', semver}), ce).optionsForFilter(
            {},
            '/tmp/x/output.s',
            [],
        );

    it('passes -fno-strip only to versions that know it', () => {
        // Before 0.10.0 there is only --strip, and debug info is kept unless it's given.
        for (const semver of ['0.2.0', '0.3.0', '0.4.0', '0.5.0', '0.6.0', '0.7.0', '0.8.0', '0.9.0']) {
            expect(options(semver), semver).not.toContain('-fno-strip');
        }
        for (const semver of ['0.10.0', '0.15.2', 'trunk']) {
            expect(options(semver), semver).toContain('-fno-strip');
        }
    });
});

describe('Zig 0.2.0 output', () => {
    const ce = makeCompilationEnvironment({languages: {zig: {id: 'zig' as LanguageKey}}});
    const zig = new ZigCompiler(makeFakeCompilerInfo({exe: '/dev/null', lang: 'zig', semver: '0.2.0'}), ce);

    it('names assembly output instead of giving its path, which crashes it', () => {
        expect(zig.optionsForFilter({}, '/tmp/x/output.s', [])).toEqual([
            'build-obj',
            '--cache-dir',
            '/tmp/x',
            '--name',
            'output',
            '--emit',
            'asm',
        ]);
        expect(zig.optionsForFilter({binary: true, execute: true}, '/tmp/x/output.s', [])).toContain('--output');
    });
});

describe('Zig C output', () => {
    const ce = makeCompilationEnvironment({languages: {zig: {id: 'zig' as LanguageKey}}});
    const makeZig = (semver: string) =>
        new ZigCompiler(makeFakeCompilerInfo({exe: '/dev/null', lang: 'zig', semver, handoffLanguage: 'c'}), ce);

    it('writes C with libc and a panic handler that needs nothing linked in, from 0.11', () => {
        for (const semver of ['0.11.0', 'trunk']) {
            const zig = makeZig(semver);
            const c = zig.optionsForFilter({}, '/tmp/x/output.s', ['-ofmt=c']);
            expect(c).toEqual(expect.arrayContaining(['-lc', '-femit-bin=output.s']));
            expect(c).not.toContain('-fllvm');
            expect(zig.preProcess('', {}, ['-ofmt=c'])).not.toContain('zig_panic');
            expect(zig.optionsForFilter({}, '/tmp/x/output.s', ['-ofmt=c', '-ofmt=elf'])).toContain(
                '-femit-asm=output.s',
            );
        }
        expect(makeZig('0.10.0').preProcess('', {}, ['-ofmt=c'])).toContain('zig_panic');
    });

    it('shows C, but builds machine code to run', () => {
        const zig = makeZig('0.15.2');
        const filters = {binary: true, binaryObject: true};
        const backendOptions: CompilerBackendOptions = {produceCfg: {asm: true, ir: false}};
        zig.fixFiltersForCompiler(filters, ['-ofmt=c'], [], backendOptions);
        expect(filters).toEqual({binary: false, binaryObject: false});
        expect(backendOptions).toEqual({});
        const build = zig.prepareArguments(['-ofmt=c'], {binary: true, execute: true}, {}, 'a.zig', 'output', [], []);
        expect(build).not.toContain('-ofmt=c');
    });

    it('hands on only C output', async () => {
        const zig = makeZig('0.15.2');
        const dir = newTempDir();
        const output = path.join(dir, 'output.s');
        await fs.writeFile(output, '#include "zig.h"\n');
        const getHandoff = (compilationOptions: string[]) =>
            (zig as any).getHandoff({code: 0, dirPath: dir, compilationOptions}, output, {});
        expect(await getHandoff(['build-obj', '-ofmt=c'])).toEqual({
            lang: 'c',
            mainFile: 'output.s',
            files: [{filename: 'output.s', contents: '#include "zig.h"\n'}],
        });
        expect(await getHandoff(['build-obj'])).toEqual({error: 'Only C output (-ofmt=c) can be handed on'});
    });
});
