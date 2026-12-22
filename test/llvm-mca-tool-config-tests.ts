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

import {describe, expect, it} from 'vitest';

import {parseProperties} from '../lib/properties.js';
import {ToolEnv} from '../lib/tooling/base-tool.interface.js';
import {BaseTool} from '../lib/tooling/base-tool.js';
import {splitIntoArray} from '../lib/utils.js';
import {ToolInfo} from '../types/tool.interfaces.js';

describe('llvm-mca tool configuration for C', () => {
    const props = parseProperties(fs.readFileSync('etc/config/c.amazon.properties', 'utf8'), 'c.amazon.properties');
    const tool = new BaseTool(
        {
            id: 'llvm-mcatrunk',
            exclude: splitIntoArray(props['tools.llvm-mcatrunk.exclude'] as string),
        } as ToolInfo,
        {} as ToolEnv,
    );
    const compilerProps = (() => undefined) as unknown as ToolEnv['compilerProps'];

    it.each(['carm64g1620', 'carm64gtrunk', 'carm64gm101a1'])('is available for Arm64 GCC compiler %s', id => {
        expect(tool.isCompilerExcluded(id, compilerProps)).toBe(false);
    });

    it.each(['carmg1620', 'carmug1620', 'carmhfg54', 'carm1130', 'carm541', 'carmce820', 'nccarm-trunk', 'caarchg54'])(
        'stays excluded for compiler %s',
        id => {
            expect(tool.isCompilerExcluded(id, compilerProps)).toBe(true);
        },
    );
});
