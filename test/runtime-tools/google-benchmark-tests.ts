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
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
import {execSync} from 'node:child_process';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

import {afterEach, beforeEach, describe, expect, it} from 'vitest';

import {
    addGoogleBenchmarkResults,
    BenchmarkOutputFilename,
    getCpuModel,
    googleBenchmarkArgs,
    parseBenchmarkOutput,
    readUserFile,
} from '../../lib/runtime-tools/google-benchmark.js';
import {CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import {ArtifactType} from '../../types/tool.interfaces.js';

const RESULT = JSON.stringify({context: {num_cpus: 4}, benchmarks: [{name: 'A', cpu_time: 1, real_time: 1}]});

describe('Google Benchmark runtime tool', () => {
    let dir: string;
    beforeEach(() => {
        dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ce-gb-test-'));
    });
    afterEach(() => {
        fs.rmSync(dir, {recursive: true, force: true});
    });

    it('writes JSON to the working directory, which is the home directory', () => {
        expect(googleBenchmarkArgs()).toEqual(['--benchmark_out=benchmark.json', '--benchmark_out_format=json']);
    });

    it('reads a regular file', async () => {
        const file = path.join(dir, 'f');
        fs.writeFileSync(file, 'hello');
        expect(await readUserFile(file, 100)).toEqual('hello');
    });

    it('refuses a file over the limit', async () => {
        const file = path.join(dir, 'f');
        fs.writeFileSync(file, 'x'.repeat(101));
        expect(await readUserFile(file, 100)).toBeUndefined();
    });

    it('reads a file exactly at the limit', async () => {
        const file = path.join(dir, 'f');
        fs.writeFileSync(file, 'x'.repeat(100));
        expect(await readUserFile(file, 100)).toEqual('x'.repeat(100));
    });

    it('refuses a symlink', async () => {
        const target = path.join(dir, 'secret');
        fs.writeFileSync(target, 'secret');
        const link = path.join(dir, 'link');
        fs.symlinkSync(target, link);
        expect(await readUserFile(link, 100)).toBeUndefined();
    });

    it('refuses a FIFO without blocking', async () => {
        const fifo = path.join(dir, 'fifo');
        execSync(`mkfifo ${fifo}`);
        expect(await readUserFile(fifo, 100)).toBeUndefined();
    });

    it('returns undefined for a missing file', async () => {
        expect(await readUserFile(path.join(dir, 'nope'), 100)).toBeUndefined();
    });

    it('adds the CPU model to the context', () => {
        const out = JSON.parse(parseBenchmarkOutput(RESULT, 'Some CPU')!);
        expect(out.context.ce_cpu_model).toEqual('Some CPU');
        expect(out.context.num_cpus).toEqual(4);
    });

    it('rejects output that is not a benchmark result', () => {
        expect(parseBenchmarkOutput('not json', undefined)).toBeUndefined();
        expect(parseBenchmarkOutput('[]', undefined)).toBeUndefined();
        expect(parseBenchmarkOutput('{"benchmarks": 3}', undefined)).toBeUndefined();
        expect(parseBenchmarkOutput('null', undefined)).toBeUndefined();
    });

    it('tolerates a missing or odd context', () => {
        const out = JSON.parse(parseBenchmarkOutput('{"context": 5, "benchmarks": []}', 'CPU')!);
        expect(out.context).toEqual({ce_cpu_model: 'CPU'});
    });

    it('reads the model name from cpuinfo', async () => {
        const cpuinfo = path.join(dir, 'cpuinfo');
        fs.writeFileSync(cpuinfo, 'processor\t: 0\nmodel name\t: AMD EPYC 7R13 Processor\nflags\t: fpu\n');
        expect(await getCpuModel(cpuinfo)).toEqual('AMD EPYC 7R13 Processor');
        expect(await getCpuModel(path.join(dir, 'missing'))).toBeUndefined();
    });

    it('attaches the result as an artifact', async () => {
        fs.writeFileSync(path.join(dir, BenchmarkOutputFilename), RESULT);
        const result: CompilationResult = {code: 0, timedOut: false, stdout: [], stderr: []};
        await addGoogleBenchmarkResults(result, dir);
        expect(result.artifacts).toHaveLength(1);
        expect(result.artifacts![0].type).toEqual(ArtifactType.googlebenchmarkjson);
        const json = JSON.parse(Buffer.from(result.artifacts![0].content, 'base64').toString('utf8'));
        expect(json.benchmarks[0].name).toEqual('A');
    });

    it('attaches nothing when the program wrote no result', async () => {
        const result: CompilationResult = {code: 0, timedOut: false, stdout: [], stderr: []};
        await addGoogleBenchmarkResults(result, dir);
        expect(result.artifacts).toBeUndefined();
    });
});
