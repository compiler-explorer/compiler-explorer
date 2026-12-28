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

import {describe, expect, it} from 'vitest';

import {BloodCompiler, findBloodEntry} from '../lib/compilers/blood.js';
import {BloodDemangler, demangleBloodSymbol} from '../lib/demangler/blood.js';
import type {UnprocessedExecResult} from '../types/execution/execution.interfaces.js';
import type {LanguageKey} from '../types/languages.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, makeFakeParseFiltersAndOutputOptions} from './utils.js';

const hash = '97eaf095688f23edab659b3d91c70548';

function makeCompiler() {
    const lang = 'blood' as LanguageKey;
    const env = makeCompilationEnvironment({languages: {blood: {id: lang}}});
    return new BloodCompiler(makeFakeCompilerInfo({exe: '/dev/null', lang}), env);
}

function argumentsFor(userOptions: string[]) {
    return makeCompiler().prepareArguments(
        userOptions,
        makeFakeParseFiltersAndOutputOptions({}),
        {},
        '/tmp/x/example.blood',
        '/tmp/x/output',
        [],
        [],
    );
}

describe('Blood entry point', () => {
    it.each([
        ['pub fn main() { }', 'main'],
        ['namespace demo\n\npub fn main() { }', 'demo.main'],
        ['namespace a.b\nfn f() { }\nnamespace c\n@inline(never) pub fn main() { }\nnamespace d', 'c.main'],
        ['namespace a\n// fn main() { }\nnamespace b\nfn main() { }', 'b.main'],
        ['namespace a\nfn mainly() { }', 'main'],
        ['namespace a\n@doc("//") pub fn main() { }', 'a.main'],
        ['namespace a\nlet s = """\n  namespace b\n  fn main() { }\n  """\nnamespace c\nfn main() { }', 'c.main'],
        ['namespace a\nlet s = """\n"""\nfn main() { }', 'a.main'],
        ['namespace a\nlet s = r#"\nnamespace b\n" fn main()\n"#\nfn main() { }', 'a.main'],
        ["namespace a\nlet q = '\"'\nnamespace b\nfn main() { }", 'b.main'],
    ])('finds the entry of %j', (source, entry) => {
        expect(findBloodEntry(source)).toEqual(entry);
    });

    it('copes with a large source full of strings left open', () => {
        const start = performance.now();
        for (const opening of ['r#"', '"""\n', '"', "'", 'r#']) findBloodEntry(opening.repeat(200_000));
        expect(performance.now() - start).toBeLessThan(2000);
    });
});

describe('Blood arguments', () => {
    it('makes a development build by default', () => {
        expect(argumentsFor([])).toEqual(['build', '--symbols', '-o', '/tmp/x/output', '--dev']);
    });

    it.each([[['--release']], [['--opt', '3']], [['--opt=s']], [['--dev']]])('leaves the mode to %j', options => {
        expect(argumentsFor(options)).toEqual(['build', '--symbols', '-o', '/tmp/x/output', ...options]);
    });

    it('refuses options that change what is written', () => {
        const compiler = makeCompiler();
        for (const option of [
            '-o',
            '-o=x',
            '--emit',
            '--emit=ir',
            '--emit-ir',
            '--dylib',
            '--cdylib',
            '--staticlib',
            '--target=wasm32-wasi',
            '--export-rt',
        ])
            expect(compiler.checkOptions([option])).toContain('not supported');
        expect(compiler.checkOptions(['--opt', '3', '--asan', '--emit-header=x.h'])).toBeNull();
    });
});

describe('Blood diagnostics', () => {
    it('tags the message with its location', () => {
        const stderr = [
            '[load] rejected unbound_name: y (example.blood) at example.blood:4:5',
            ' --> example.blood:4:5',
            '  |',
            '4 |     y * x',
        ].join('\n');
        const result = makeCompiler().processExecutionResult(
            {stdout: '', stderr} as UnprocessedExecResult,
            '/tmp/x/example.blood',
        );
        expect(result.stderr[0].tag).toMatchObject({file: 'example.blood', line: 4, column: 5, severity: 3});
        expect(result.stderr[0].tag?.text).toContain('unbound_name');
    });
});

describe('Blood output', () => {
    it('leaves out the report of success and nothing else', () => {
        const result = makeCompiler().processExecutionResult(
            {stdout: 'ok: built main -> /app/output\nother\n', stderr: ''} as UnprocessedExecResult,
            '/tmp/x/example.blood',
        );
        expect(result.stdout.map(line => line.text)).toEqual(['other']);
    });
});

describe('Blood demangler', () => {
    it('renames calls to functions that were filtered out', async () => {
        const result = await new BloodDemangler('', makeCompiler()).process({
            asm: [{text: ` call   9a40 <blood$std.rt.push$${hash}+0x4>`, source: null, labels: []}],
        });
        expect(result.asm[0].text).toEqual(' call   9a40 <std.rt.push+0x4>');
    });

    it.each([
        [`blood$example_square$${hash}`, 'square'],
        [`blood$example_app.core.Pt.sum$${hash}`, 'app.core.Pt.sum'],
        [`blood$example_pick_8c23ea078c9c9ad69be353cc376e06a855ac110f24$${hash}`, 'pick_8c23ea07'],
        [`blood$std.rt.str_push_slow_place$${hash}`, 'std.rt.str_push_slow_place'],
        ['__blood_rt_init', '__blood_rt_init'],
        ['main', 'main'],
    ])('demangles %s', (symbol, expected) => {
        expect(demangleBloodSymbol(symbol)).toEqual(expected);
    });

    it('renames labels along with the text', async () => {
        const symbol = `blood$example_square$${hash}`;
        const text = ` call   5f60 <${symbol}>`;
        const startCol = text.indexOf(symbol) + 1;
        const result = await new BloodDemangler('', makeCompiler()).process({
            asm: [
                {text: `${symbol}:`, source: null, labels: []},
                {
                    text,
                    source: null,
                    labels: [{name: symbol, range: {startCol, endCol: startCol + symbol.length}}],
                },
            ],
            labelDefinitions: {[symbol]: 1},
        });
        expect(result.asm.map(line => line.text)).toEqual(['square:', ' call   5f60 <square>']);
        expect(result.asm[1].labels).toEqual([{name: 'square', range: {startCol, endCol: startCol + 6}}]);
        expect(result.labelDefinitions).toEqual({square: 1});
    });
});
