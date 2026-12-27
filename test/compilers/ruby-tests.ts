// Copyright (c) 2026, Compiler Explorer Authors
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     Redistributions of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//     Redistributions in binary form must reproduce the above copyright
//     notice, this list of conditions and the following disclaimer in the
//     documentation and/or other materials provided with the distribution.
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

import {spawnSync} from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

import {afterEach, beforeEach, describe, expect, it} from 'vitest';

import {RubyCompiler} from '../../lib/compilers/index.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from '../utils.js';

const hasRuby = spawnSync('ruby', ['--version']).status === 0;

describe.skipIf(!hasRuby)('Ruby disassembly', () => {
    let dir: string;

    beforeEach(async () => {
        dir = await fs.mkdtemp(path.join(os.tmpdir(), 'ce-ruby-test-'));
        await fs.writeFile(path.join(dir, 'example.rb'), 'hello\n');
    });

    afterEach(async () => {
        await fs.rm(dir, {recursive: true, force: true});
    });

    async function disassemble(userOptions: string[]) {
        const compiler = new RubyCompiler(
            makeFakeCompilerInfo({exe: 'ruby', lang: 'ruby', ldPath: [], libPath: []}),
            makeCompilationEnvironment({languages: {ruby: {id: 'ruby'}}}),
        );
        const output = path.join(dir, 'output.s');
        const args = compiler.prepareArguments(userOptions, {}, {}, path.join(dir, 'example.rb'), output, [], []);
        const {stderr} = spawnSync('ruby', args, {encoding: 'utf8'});
        expect(stderr).toEqual('');
        return await fs.readFile(output, 'utf8');
    }

    it('optimises by default', async () => {
        expect(await disassemble([])).toContain('opt_send_without_block');
    });

    it('leaves the optimisations out for --dump=-optimize, as ruby does', async () => {
        const asm = await disassemble(['--dump=-optimize']);
        expect(asm).toMatch(/ send /);
        expect(asm).not.toContain('opt_send_without_block');
    });
});
