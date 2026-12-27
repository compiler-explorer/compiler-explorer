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

import * as fs from 'node:fs/promises';
import path from 'node:path';

import {beforeAll, describe, expect, it, vi} from 'vitest';

import type {CompilationEnvironment} from '../lib/compilation-env.js';
import {SolidityCompiler} from '../lib/compilers/index.js';
import type {LanguageKey} from '../types/languages.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, newTempDir} from './utils.js';

const languages = {
    solidity: {id: 'solidity' as LanguageKey},
};

describe('Solidity', () => {
    let env: CompilationEnvironment;

    beforeAll(() => {
        env = makeCompilationEnvironment({languages});
    });

    async function compileWithOutput(stdout: string, stderr: string) {
        const compiler = new SolidityCompiler(
            makeFakeCompilerInfo({exe: '/opt/solc', lang: languages.solidity.id, semver: '0.8.30'}),
            env,
        );
        vi.spyOn(compiler, 'exec').mockResolvedValue({
            code: 0,
            okToCache: true,
            filenameTransform: (fn: string) => fn,
            stdout,
            stderr,
            execTime: 0,
            timedOut: false,
            truncated: false,
        });
        return compiler.runCompiler('/opt/solc', [], '/tmp/example.sol', compiler.getDefaultExecOptions());
    }

    it('should drop the successful compilation message from stdout', async () => {
        const result = await compileWithOutput(
            'Compiler run successful. Artifact(s) can be found in directory "contracts".\n',
            '',
        );
        expect(result.stdout).toEqual([]);
        expect(result.stderr).toEqual([]);
    });

    it('should drop the successful compilation message from stderr', async () => {
        const result = await compileWithOutput('', 'Compiler run successful, no output requested.\n');
        expect(result.stderr).toEqual([]);
    });

    it('should keep warnings', async () => {
        const result = await compileWithOutput(
            'Compiler run successful. Artifact(s) can be found in directory "contracts".\n',
            'Warning: SPDX license identifier not provided in source file.\n',
        );
        expect(result.stdout).toEqual([]);
        expect(result.stderr.map(line => line.text)).toEqual([
            'Warning: SPDX license identifier not provided in source file.',
        ]);
    });

    describe('asm line mapping with an imported file', () => {
        // The import's absolute path sorts first, so solc numbers it source 0 and the edited file source 1.
        // Offset 20 is on line 2 of the edited file, inside each contract's function sq.
        const libFile = '/opt/compiler-explorer/libs/Lib.sol';
        const opcodes = (source?: number) => [
            {name: 'tag', value: '1', begin: 20, end: 21, source},
            {name: 'STOP', begin: 20, end: 21, source},
        ];

        async function asmFor(semver: string, sources: boolean) {
            const inputFilename = path.join(newTempDir(), 'example.sol');
            await fs.writeFile(inputFilename, 'contract Square {\n    function sq() public {}\n}\n');
            const editor = 'example.sol';
            const sq = {src: '0:40', parameters: {parameters: []}, children: [{children: []}]};
            const ast = (contractName: string) =>
                semver < '0.8.0'
                    ? {
                          children: [
                              {
                                  name: 'ContractDefinition',
                                  attributes: {name: contractName},
                                  children: [{...sq, name: 'FunctionDefinition', attributes: {name: 'sq'}}],
                              },
                          ],
                      }
                    : {
                          nodes: [
                              {
                                  nodeType: 'ContractDefinition',
                                  name: contractName,
                                  nodes: [{...sq, nodeType: 'FunctionDefinition', name: 'sq'}],
                              },
                          ],
                      };
            const contract = (source: number) => ({
                asm: {'.code': opcodes(sources ? source : undefined), '.data': {}},
                'generated-sources': [],
                'generated-sources-runtime': [],
            });
            const compiler = new SolidityCompiler(
                makeFakeCompilerInfo({exe: '/opt/solc', lang: languages.solidity.id, semver}),
                env,
            );
            const result = await compiler.processAsm({
                inputFilename,
                asm: JSON.stringify({
                    sourceList: [libFile, editor],
                    sources: {[libFile]: {AST: ast('Lib')}, [editor]: {AST: ast('Square')}},
                    contracts: {[`${libFile}:Lib`]: contract(0), [`${editor}:Square`]: contract(1)},
                }),
            });
            return result.asm
                .filter(line => line.text.includes('STOP') || line.text.startsWith('tag'))
                .map(line => `${line.text.trim()} ${line.source?.line}`);
        }

        const expected = ['tag sq_0 undefined', 'STOP undefined', 'tag sq_0 2', 'STOP 2'];

        it('passes solc the edited file by its bare name', () => {
            const compiler = new SolidityCompiler(
                makeFakeCompilerInfo({exe: '/opt/solc', lang: languages.solidity.id, semver: '0.8.30'}),
                env,
            );
            expect(
                compiler.orderArguments(['-o', 'contracts'], '/tmp/dir/example.sol', [], [], [], [], [], []),
            ).toEqual(['-o', 'contracts', 'example.sol']);
        });

        it('adds extra units after the bare-named edited file', async () => {
            const compiler = new SolidityCompiler(
                makeFakeCompilerInfo({exe: '/opt/solc', lang: languages.solidity.id, semver: '0.8.30'}),
                env,
            );
            const args = (compiler as any).withExtraUnits(
                ['example.sol'],
                '/tmp/dir/example.sol',
                {extraUnits: ['b.sol']},
                {
                    binary: true,
                },
            );
            expect(args).toEqual(['example.sol', path.join('/tmp/dir', 'b.sol')]);
        });

        it('maps only the edited file', async () => {
            expect(await asmFor('0.8.30', true)).toEqual(expected);
        });

        it('maps only the edited file with the old AST layout', async () => {
            expect(await asmFor('0.6.12', true)).toEqual(expected);
        });

        it('maps only the edited file when solc gives no source indices', async () => {
            expect(await asmFor('0.5.17', false)).toEqual(expected);
        });
    });

    it('handles a contract whose source is a Windows absolute path', async () => {
        const inputFilename = path.join(newTempDir(), 'example.sol');
        await fs.writeFile(inputFilename, 'contract Square {}\n');
        const libFile = 'C:\\libs\\Lib.sol';
        const compiler = new SolidityCompiler(
            makeFakeCompilerInfo({exe: '/opt/solc', lang: languages.solidity.id, semver: '0.8.30'}),
            env,
        );
        const result = await compiler.processAsm({
            inputFilename,
            asm: JSON.stringify({
                sourceList: [libFile, 'example.sol'],
                sources: {[libFile]: {AST: {nodes: [{nodeType: 'ContractDefinition', name: 'Lib', nodes: []}]}}},
                contracts: {
                    [`${libFile}:Lib`]: {
                        asm: {'.code': [{name: 'STOP', begin: 0, end: 1, source: 1}], '.data': {}},
                        'generated-sources': [],
                        'generated-sources-runtime': [],
                    },
                },
            }),
        });
        expect(result.asm[0]).toEqual({text: '// Lib'});
    });
});
