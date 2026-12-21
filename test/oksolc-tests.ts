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
import path from 'node:path';

import {describe, expect, it, vi} from 'vitest';

import {OksolcCompiler} from '../lib/compilers/oksolc.js';
import type {ExecutionOptionsWithEnv} from '../types/compilation/compilation.interfaces.js';
import type {LanguageKey} from '../types/languages.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, newTempDir} from './utils.js';

const languages = {solidity: {id: 'solidity' as LanguageKey}};

async function compile(output: object | undefined, options: string[] = []) {
    const compiler = new OksolcCompiler(
        makeFakeCompilerInfo({exe: 'oksolc', lang: languages.solidity.id}),
        makeCompilationEnvironment({languages}),
    );
    const dir = newTempDir();
    const inputFilename = path.join(dir, 'example.sol');
    await fs.writeFile(inputFilename, 'contract C {}');
    const exec = vi.spyOn(compiler, 'exec').mockImplementation(async () => {
        if (output) await fs.writeFile(path.join(dir, 'output.json'), JSON.stringify(output));
        return {
            code: output ? 0 : 1,
            okToCache: true,
            filenameTransform: filename => filename,
            stdout: '',
            stderr: output ? '' : 'Invalid argument',
            execTime: 0,
            timedOut: false,
            truncated: false,
        };
    });
    const result = await compiler.runCompiler(
        'oksolc',
        compiler.orderArguments(compiler.optionsForFilter(), inputFilename, [], [], [], [], options, []),
        inputFilename,
        {} as ExecutionOptionsWithEnv,
    );
    return {compiler, dir, exec, result};
}

describe('OksolcCompiler', () => {
    it('sends the source as a Standard JSON request, with remappings in its settings', async () => {
        const {dir, exec} = await compile({}, ['--allow-paths', 'example.sol', '@lib/=/opt/lib/']);

        const requestFilename = path.join(dir, 'request.json');
        expect(exec.mock.calls[0][1]).toEqual([
            'standard-json',
            '--no-cache',
            '-o',
            'output.json',
            '--allow-paths',
            'example.sol',
            requestFilename,
        ]);
        const request = JSON.parse(await fs.readFile(requestFilename, 'utf8'));
        expect(request.sources).toEqual({'example.sol': {content: 'contract C {}'}});
        expect(request.settings.remappings).toEqual(['@lib/=/opt/lib/']);
    });

    it('writes the output in the combined JSON layout and reports diagnostics on stderr', async () => {
        const output = {
            errors: [{severity: 'warning', formattedMessage: 'Warning: careful\n --> example.sol:1:1:\n'}],
            contracts: {
                'example.sol': {C: {evm: {legacyAssembly: {'.code': []}, bytecode: {}, deployedBytecode: {}}}},
            },
            // oksolc numbers sources by sorted name, so an imported library can come before the edited file.
            sources: {
                'example.sol': {id: 1, ast: {nodeType: 'SourceUnit'}},
                '/opt/lib/L.sol': {id: 0, ast: {nodeType: 'SourceUnit'}},
            },
        };
        const {compiler, dir, result} = await compile(output);

        expect(result.code).toBe(0);
        expect(result.stdout).toEqual([]);
        expect(result.stderr.map(line => line.text)).toEqual(['Warning: careful', ' --> example.sol:1:1:']);
        expect(JSON.parse(await fs.readFile(compiler.getOutputFilename(dir), 'utf8'))).toEqual({
            contracts: {
                'example.sol:C': {asm: {'.code': []}, 'generated-sources': [], 'generated-sources-runtime': []},
            },
            sources: {
                'example.sol': {id: 1, AST: {nodeType: 'SourceUnit'}},
                '/opt/lib/L.sol': {id: 0, AST: {nodeType: 'SourceUnit'}},
            },
            sourceList: ['/opt/lib/L.sol', 'example.sol'],
        });
    });

    it('fails the compilation when Standard JSON reports an error', async () => {
        const output = {errors: [{severity: 'error', formattedMessage: 'ParserError: oops\n'}]};
        const {result} = await compile(output);

        expect(result.code).toBe(1);
        expect(result.stderr.map(line => line.text)).toEqual(['ParserError: oops']);
    });

    it("shows oksolc's own messages when it writes no output", async () => {
        const {result} = await compile(undefined);

        expect(result.code).toBe(1);
        expect(result.stderr.map(line => line.text)).toEqual(['Invalid argument']);
    });
});
