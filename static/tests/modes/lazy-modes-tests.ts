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

import * as monaco from 'monaco-editor';
import {describe, expect, it, vi} from 'vitest';

import {modeIdFromFilename, resolveSubdomainModeId} from '../../modes/_all.js';
import {defineMonarchMode} from '../../modes/mode-trait.js';

describe('static/modes lazy auto-discovery invariants', () => {
    it('derives the exact Monaco language ID registered by every *-mode.ts file on disk', () => {
        const modesDir = path.resolve(import.meta.dirname, '../../modes');
        const files = fs
            .readdirSync(modesDir)
            .filter(name => name.endsWith('-mode.ts'))
            .sort();

        expect(files.length).toBeGreaterThan(60);

        for (const file of files) {
            const expectedId = modeIdFromFilename(`./${file}`);
            const source = fs.readFileSync(path.join(modesDir, file), 'utf8');
            const match = source.match(/monaco\.languages\.register\(\{\s*id:\s*['"]([^'"]+)['"]/);
            const traitMatch = source.match(/defineMonarchMode\(\{[\s\S]*?id:\s*['"]([^'"]+)['"]/);
            const actualId = match?.[1] ?? traitMatch?.[1];
            expect(actualId, `${file} should register id '${expectedId}'`).toBe(expectedId);
        }
    });
});

describe('resolveSubdomainModeId', () => {
    const known = new Set(['haskell', 'zig', 'd', 'rustp', 'rubyp', 'swiftp', 'nc', 'llvm-ir', 'cpp2-cppfront']);

    it.each([
        ['haskell.godbolt.org', 'haskell'],
        ['zig.godbolt.org', 'zig'],
        ['d.godbolt.org', 'd'],
        ['rust.godbolt.org', 'rustp'],
        ['rs.godbolt.org', 'rustp'],
        ['c.godbolt.org', 'nc'],
        ['ruby.godbolt.org', 'rubyp'],
        ['swift.godbolt.org', 'swiftp'],
        ['llvm.godbolt.org', 'llvm-ir'],
        ['HASKELL.GODBOLT.ORG', 'haskell'],
        ['godbolt.org', undefined],
        ['www.godbolt.org', undefined],
        ['localhost', undefined],
        ['127.0.0.1', undefined],
    ])('maps %s -> %s', (hostname, expected) => {
        expect(resolveSubdomainModeId(hostname, known)).toBe(expected);
    });
});

describe('defineMonarchMode', () => {
    it('registers language, tokens, configuration and optional extra callback', () => {
        const regSpy = vi.spyOn(monaco.languages, 'register');
        const tokSpy = vi.spyOn(monaco.languages, 'setMonarchTokensProvider');
        const cfgSpy = vi.spyOn(monaco.languages, 'setLanguageConfiguration');
        const extra = vi.fn();

        const tokens: monaco.languages.IMonarchLanguage = {tokenizer: {root: []}};
        const configuration: monaco.languages.LanguageConfiguration = {comments: {lineComment: '//'}};
        defineMonarchMode({id: 'test-trait-lang', tokens, configuration, registerExtra: extra});

        expect(regSpy).toHaveBeenCalledWith({id: 'test-trait-lang'});
        expect(tokSpy).toHaveBeenCalledWith('test-trait-lang', tokens);
        expect(cfgSpy).toHaveBeenCalledWith('test-trait-lang', configuration);
        expect(extra).toHaveBeenCalledTimes(1);

        regSpy.mockRestore();
        tokSpy.mockRestore();
        cfgSpy.mockRestore();
    });
});
