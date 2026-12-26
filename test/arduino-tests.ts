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

import {beforeAll, describe, expect, it} from 'vitest';

import {ArduinoCompiler} from '../lib/compilers/arduino.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from './utils.js';

const languages = {'c++': {id: 'c++'}} as const;
const stub = 'int main(void){return 0;}';

describe('Arduino compiler', () => {
    let compiler: ArduinoCompiler;

    beforeAll(() => {
        const env = makeCompilationEnvironment({
            languages,
            props: {stubRe: '\\bmain\\b', stubText: stub},
        });
        const info = makeFakeCompilerInfo({
            exe: '/arduino/bin/avr-g++',
            lang: 'c++',
            options: '-L/arduino/ce-core/uno',
            libPath: [],
        });
        compiler = new ArduinoCompiler(info, env);
    });

    const argsFor = (filters: Record<string, boolean>) =>
        compiler.prepareArguments([], filters, {}, '/tmp/example.cpp', '/tmp/output.s', [], []);

    it('links the core after the source', () => {
        const args = argsFor({binary: true});
        expect(args.at(-1)).toBe('-lcore');
        expect(args.indexOf('/tmp/example.cpp')).toBeGreaterThan(-1);
        expect(args.indexOf('/tmp/example.cpp')).toBeLessThan(args.indexOf('-lcore'));
    });

    it('does not link the core when only compiling', () => {
        expect(argsFor({})).not.toContain('-lcore');
        expect(argsFor({binaryObject: true})).not.toContain('-lcore');
    });

    it('leaves main to the core for a sketch', () => {
        const sketch = '#include <Arduino.h>\nvoid setup() {}\nvoid loop() {}';
        expect(compiler.preProcess(sketch, {binary: true})).toBe(sketch);
    });

    it('adds the stub main to code that is not a whole sketch', () => {
        expect(compiler.preProcess('int square(int x) { return x * x; }', {binary: true})).toContain(stub);
        expect(compiler.preProcess('void setup() {}', {binary: true})).toContain(stub);
    });

    it('does not add the stub main when the source has its own', () => {
        const source = 'int main() {}';
        expect(compiler.preProcess(source, {binary: true})).toBe(source);
    });
});
