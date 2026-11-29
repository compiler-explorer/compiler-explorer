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
import os from 'node:os';
import path from 'node:path';

import {describe, expect, it} from 'vitest';

import {MirDumpTooLargeError, parseMirPassDump} from '../lib/parsers/rust-mir-pass-dump-parser.js';
import {resolvePathFromTestRoot} from './utils.js';

describe('rust mir opt view snapshot tests', async () => {
    const testCasesPath = resolvePathFromTestRoot('rust-mir-pass-dump-cases');

    for await (const mirDumpDir of fs.glob(path.join(testCasesPath, '*.mir_dump'))) {
        const testCaseName = path.basename(mirDumpDir);
        it(`parses ${path.basename(mirDumpDir)}`, async () => {
            await expect(parseMirPassDump(mirDumpDir)).resolves.toMatchFileSnapshot(
                path.join(testCasesPath, `${testCaseName}.snapshot`),
            );
        });
    }

    it('rejects MIR dumps exceeding maxBytes before parsing', async () => {
        const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'ce-mir-limit-'));
        try {
            const payload = '// mir pass\n'.repeat(16);
            await fs.writeFile(path.join(tmpDir, 'fn_a.0001.SimplifyCfg.before.mir'), payload);
            await fs.writeFile(path.join(tmpDir, 'fn_a.0001.SimplifyCfg.after.mir'), payload);

            await expect(parseMirPassDump(tmpDir, payload.length * 2)).resolves.toHaveProperty('fn_a');
            await expect(parseMirPassDump(tmpDir, payload.length * 2 - 1)).rejects.toThrow(MirDumpTooLargeError);
        } finally {
            await fs.rm(tmpDir, {recursive: true, force: true});
        }
    });
});
