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
import os from 'node:os';
import path from 'node:path';

import {afterEach, beforeEach, describe, expect, it} from 'vitest';

import {assignShards, findSpecs, specWeight} from '../etc/scripts/cypress-shard.js';

describe('cypress shard selection', () => {
    it('weighs a spec by its number of tests, and never as zero', () => {
        expect(specWeight("describe('x', () => {\n it('a', () => {});\n  it('b', () => {});\n});")).toBe(2);
        expect(specWeight('// no tests here')).toBe(1);
        expect(specWeight("cy.visit('/'); // submit(")).toBe(1);
    });

    it('puts every spec in exactly one shard', () => {
        const specs = ['a', 'b', 'c', 'd', 'e', 'f', 'g'].map((name, i) => ({name, weight: i + 1}));
        for (const count of [1, 2, 3, 5]) {
            const shards = assignShards(specs, count);
            expect(shards).toHaveLength(count);
            expect(shards.flat().sort()).toEqual(specs.map(spec => spec.name));
        }
    });

    it('balances weight across shards', () => {
        const specs = [7, 6, 5, 4, 3, 2].map(weight => ({name: `spec${weight}`, weight}));
        const weightOf = (names: string[]) =>
            names.reduce((sum, name) => sum + (specs.find(spec => spec.name === name)?.weight ?? 0), 0);
        const weights = assignShards(specs, 3).map(weightOf);
        expect(weights).toEqual([9, 9, 9]);
    });

    it('gives the same answer however the specs are ordered', () => {
        const specs = ['a', 'b', 'c', 'd'].map(name => ({name, weight: 2}));
        expect(assignShards([...specs].reverse(), 2)).toEqual(assignShards(specs, 2));
    });

    describe('finding specs', () => {
        let dir: string;
        let originalCwd: string;

        beforeEach(() => {
            originalCwd = process.cwd();
            dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cypress-shard-'));
            process.chdir(dir);
            fs.mkdirSync('e2e/nested', {recursive: true});
            for (const file of [
                'a.cy.ts',
                'b.cy.js',
                'c.cy.tsx',
                'd.cy.jsx',
                'nested/e.cy.ts',
                'f.cy.ts.bak',
                'g.ts',
                'h.cy.tsx~',
            ]) {
                fs.writeFileSync(path.join('e2e', file), '');
            }
        });

        afterEach(() => {
            process.chdir(originalCwd);
            fs.rmSync(dir, {recursive: true, force: true});
        });

        it('finds the files Cypress would run, including nested ones, and nothing else', () => {
            expect(findSpecs('e2e')).toEqual([
                'e2e/a.cy.ts',
                'e2e/b.cy.js',
                'e2e/c.cy.tsx',
                'e2e/d.cy.jsx',
                'e2e/nested/e.cy.ts',
            ]);
        });
    });
});
