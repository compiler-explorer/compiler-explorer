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

    it('gives identical text for a pass that changes nothing', async () => {
        const results = await parseMirPassDump(path.join(testCasesPath, 'simple.mir_dump'));
        const pass = results['module.function'].find(({name}) => name === 'Second (1-1-002)')!;
        expect(pass.irChanged).toBe(false);
        expect(pass.before).toEqual(pass.after);
    });

    it.each([
        ['// MIR for `main` before SimplifyCfg-initial', '// MIR for `main`'],
        [
            '// MIR for `<impl at /app/example.rs:3:1: 3:20>::total::{closure#0}` after Inline',
            '// MIR for `<impl at /app/example.rs:3:1: 3:20>::total::{closure#0}`',
        ],
        ['// MIR for `main::promoted[0]` after GVN', '// MIR for `main::promoted[0]`'],
        ['// skipped before GVN', '// skipped before GVN'],
    ])('shows the first line %j as %j', async (header, expected) => {
        const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'ce-mir-header-'));
        try {
            const body = ['', header, 'fn main() -> () {', '}'];
            const payload = [header, ...body].join('\n');
            await fs.writeFile(path.join(tmpDir, 'main.1-1-001.Pass.before.mir'), payload);
            await fs.writeFile(path.join(tmpDir, 'main.1-1-001.Pass.after.mir'), payload);

            // The size limit is for what was read, not for what is left of it.
            await expect(parseMirPassDump(tmpDir, payload.length * 2 - 1)).rejects.toThrow(MirDumpTooLargeError);
            const [pass] = (await parseMirPassDump(tmpDir, payload.length * 2)).main;
            expect(pass.before.map(({text}) => text)).toEqual([expected, ...body]);
        } finally {
            await fs.rm(tmpDir, {recursive: true, force: true});
        }
    });

    it('rejects MIR dumps exceeding maxBytes', async () => {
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
