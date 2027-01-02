// Copyright (c) 2027, Compiler Explorer Authors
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

import {expect, it, vi} from 'vitest';

import {SwayCompiler} from '../../lib/compilers/sway.js';
import {BypassCache} from '../../types/compilation/compilation.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo, makeFakeParseFiltersAndOutputOptions} from '../utils.js';

function setup() {
    const env = makeCompilationEnvironment({languages: {sway: {id: 'sway'}}});
    const compiler = new SwayCompiler(makeFakeCompilerInfo({exe: 'forc', lang: 'sway', remote: {} as any}), env);
    const cache = vi.spyOn(env, 'cachePut').mockResolvedValue();
    const success = {
        code: 0,
        okToCache: true,
        timedOut: false,
        truncated: false,
        execTime: 5,
        filenameTransform: (file: string) => file,
        stdout: '',
        stderr: '',
    };
    const exec = vi.spyOn(compiler, 'exec').mockResolvedValue(success);
    return {compiler, cache, success, exec};
}

it.each([
    {stage: 'success', intel: false, code: 0, okToCache: true},
    {stage: 'parse-bytecode', intel: false, code: 1, okToCache: true},
    {stage: 'asm', intel: true, code: 0, okToCache: false},
    {stage: 'ir', intel: false, code: -1, okToCache: false},
])('checks Sway cache eligibility after $stage', async ({stage, intel, code, okToCache}) => {
    const {compiler, cache, success, exec} = setup();
    const failed = {...success, code, okToCache, timedOut: code === -1};
    const parsed = {...success, stdout: 'opcode'};
    exec.mockResolvedValueOnce(success)
        .mockResolvedValueOnce(stage === 'ir' || stage === 'success' ? parsed : failed)
        .mockResolvedValueOnce(stage === 'ir' ? failed : success);
    const filters = makeFakeParseFiltersAndOutputOptions({intel});
    const output = await compiler.runCompiler(
        'forc',
        [],
        import.meta.filename,
        compiler.getDefaultExecOptions(),
        filters,
    );
    const key = {
        compiler: {id: 'sway'},
        source: '',
        options: [],
        backendOptions: {},
        tools: [],
        libraries: [],
        files: [],
    };
    const {result} = await compiler.afterCompilation(
        output,
        false,
        key,
        key,
        {} as any,
        [],
        {skipPopArgs: true},
        filters,
        [],
        undefined,
        undefined,
        BypassCache.None,
    );
    expect(cache).toHaveBeenCalledTimes(stage === 'success' ? 1 : 0);
    expect(result.okToCache).toBe(stage === 'success');
    if (stage === 'ir') expect(result.asm).toEqual([{text: 'opcode'}]);
});

it('preserves a non-cacheable build when generating Sway IR', async () => {
    const {compiler, success, exec} = setup();
    exec.mockResolvedValueOnce({...success, okToCache: false});
    const result = await compiler.generateIR(
        import.meta.filename,
        [],
        {
            filterDebugInfo: false,
            filterIRMetadata: false,
            filterAttributes: false,
            filterComments: false,
            demangle: false,
        },
        false,
        makeFakeParseFiltersAndOutputOptions({}),
    );
    expect(result.okToCache).toBe(false);
});
