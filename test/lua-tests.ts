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

import {beforeAll, describe, expect, it, vi} from 'vitest';

import {CompilationEnvironment} from '../lib/compilation-env.js';
import {LuaCompiler} from '../lib/compilers/lua.js';
import {languages} from '../lib/languages.js';
import {LanguageKey} from '../types/languages.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from './utils.js';

// Subclass that exposes the protected disassembly hook so tests can validate
// the extension point alternative Lua implementations would use.
class TestLuaCompiler extends LuaCompiler {
    public callGetDisassemblyArgs(options: string[], inputFilename: string): string[] {
        return this.getDisassemblyArgs(options, inputFilename);
    }
}

const testLanguages = {
    lua: {id: 'lua' as LanguageKey},
};

// Obviously-fake paths so nobody mistakes these for real install locations.
const fakeLuacExe = '/fake/test/lua/bin/luac';
const fakeLuaExe = '/fake/test/lua/bin/lua';

describe('Lua language definition', () => {
    it('is registered with the expected metadata', () => {
        expect(languages.lua).toBeDefined();
        expect(languages.lua.id).toBe('lua');
        expect(languages.lua.name).toBe('Lua');
        expect(languages.lua.monaco).toBe('lua');
        expect(languages.lua.extensions[0]).toBe('.lua');
    });

    it('has a default example', () => {
        expect(languages.lua.example).not.toMatch(/something went wrong/i);
        expect(languages.lua.example.length).toBeGreaterThan(0);
    });
});

describe('LuaCompiler', () => {
    let ce: CompilationEnvironment;
    const info = {
        exe: fakeLuacExe,
        remote: {
            target: 'foo',
            path: 'bar',
            cmakePath: 'cmake',
            basePath: '/',
        },
        lang: testLanguages.lua.id,
    };

    beforeAll(() => {
        ce = makeCompilationEnvironment({languages: testLanguages});
    });

    it('uses BaseParser for argument parsing', () => {
        const compiler = new TestLuaCompiler(makeFakeCompilerInfo(info), ce);
        const parser = compiler.getArgumentParserClass();
        expect(parser.name).toBe('BaseParser');
    });

    it('emits no framework options for the lua filter', () => {
        const compiler = new TestLuaCompiler(makeFakeCompilerInfo(info), ce);
        expect(compiler.optionsForFilter({} as any, '/fake/test/output')).toEqual([]);
    });

    it('builds a luac listing command line for disassembly', () => {
        const compiler = new TestLuaCompiler(makeFakeCompilerInfo(info), ce);
        expect(compiler.callGetDisassemblyArgs([], '/fake/test/input.lua')).toEqual([
            '-l',
            '-l',
            '-p',
            '/fake/test/input.lua',
        ]);
    });

    it('runs scripts with the interpreter without changing the exe that compiles use', async () => {
        const env = makeCompilationEnvironment({languages: testLanguages, props: {interpreter: fakeLuaExe}});
        const compiler = new TestLuaCompiler(makeFakeCompilerInfo(info), env);
        const exesDuringRun: string[] = [];
        const runExecutable = vi.spyOn(compiler, 'runExecutable').mockImplementation(async () => {
            exesDuringRun.push(compiler.getInfo().exe);
            return {code: 0, okToCache: true, stdout: [], stderr: [], timedOut: false, execTime: 0} as any;
        });

        const key = compiler.getCacheKey('print(1)', [], {}, {}, [], [], []);
        await compiler.handleInterpreting(key, {args: [], stdin: '', ldPath: [], env: {}});

        expect(runExecutable.mock.calls[0][0]).toBe(fakeLuaExe);
        expect(exesDuringRun).toEqual([fakeLuacExe]);
    });

    it('processAsm parses source line numbers from luac listing format', async () => {
        const compiler = new TestLuaCompiler(makeFakeCompilerInfo(info), ce);
        const sample = [
            'main <example.lua:0,0> (5 instructions at 0x1000)',
            '0+ params, 2 slots, 1 upvalue, 0 locals, 1 constant, 1 function',
            '\t1\t[3]\tVARARGPREP\t0',
            '\t2\t[1]\tCLOSURE  \t0 0\t; 0x1100',
            '\t3\t[3]\tSETTABUP \t0 0 0\t; _ENV "square"',
            '\t4\t[3]\tRETURN   \t0 1 1\t; 0 out',
            '',
            'function <example.lua:1,3> (3 instructions at 0x1100)',
            '\t1\t[2]\tMUL      \t1 0 0',
            '\t2\t[2]\tRETURN1  \t1',
        ].join('\n');

        const {asm} = await compiler.processAsm({asm: sample});

        const sourceLines = asm.map(line => (line.source ? line.source.line : null));
        // The instruction lines must report the source line in their `[N]` token.
        expect(sourceLines).toContain(3);
        expect(sourceLines).toContain(1);
        expect(sourceLines).toContain(2);

        // Each input line is preserved as text in order.
        expect(asm.length).toBe(sample.split('\n').length);
        expect(asm[0].text).toBe(sample.split('\n')[0]);
    });
});
