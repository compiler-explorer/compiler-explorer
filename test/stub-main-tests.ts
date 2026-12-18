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

import {describe, expect, it} from 'vitest';

import {BaseCompiler} from '../lib/base-compiler.js';
import {parseProperties} from '../lib/properties.js';

function stubRegexFrom(file: string, key: string): RegExp {
    const contents = fs.readFileSync(path.resolve('etc/config', file), 'utf8');
    const stubRe = parseProperties(contents, file)[key];
    expect(typeof stubRe).toBe('string');
    return new RegExp(stubRe as string);
}

// When no main is found, a binary-mode compile gets a stub main appended, which clashes with a main
// that comes from a macro in the user's source.
describe('Stub main detection for languages with Google Benchmark', () => {
    const regexes = [
        ['c++.defaults.properties', 'stubRe'],
        ['c++.amazon.properties', 'group.nvcxx_x86_cxx.stubRe'],
        ['circle.defaults.properties', 'stubRe'],
        ['objc++.defaults.properties', 'stubRe'],
    ] as const;

    for (const [file, key] of regexes) {
        describe(`${key} in ${file}`, () => {
            const stubRe = stubRegexFrom(file, key);

            it('finds a written main', () => {
                expect(stubRe.test('int main(int argc, char** argv) { return 0; }')).toBe(true);
            });

            it('finds the main made by BENCHMARK_MAIN', () => {
                expect(stubRe.test('#include <benchmark/benchmark.h>\nBENCHMARK_MAIN();')).toBe(true);
            });

            it('asks for a stub when there is no main', () => {
                expect(stubRe.test('int square(int x) { return x * x; }')).toBe(false);
            });

            it('does not mistake other identifiers for a main', () => {
                expect(stubRe.test('int BENCHMARK_MAIN_COUNT = 3; int domain_main_x;')).toBe(false);
            });
        });
    }
});

describe('Stub main', () => {
    const compiler = Object.create(BaseCompiler.prototype) as BaseCompiler;
    Object.assign(compiler, {stubRe: /\bmain\b/, stubText: 'int main(){}'});

    it('is not added when main is split across lines with a backslash', () => {
        for (const source of ['int ma\\\nin() {}', 'int ma\\\r\nin() {}']) {
            expect(compiler.preProcess(source, {binary: true})).toBe(source);
        }
    });

    it('is added when there is no main', () => {
        expect(compiler.preProcess('int square(int x) { return x * x; }', {binary: true})).toContain('int main(){}');
    });
});
