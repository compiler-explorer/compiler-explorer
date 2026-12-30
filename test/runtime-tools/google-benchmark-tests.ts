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
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

import PromClient from '@prometheus-io/client';
import {afterEach, beforeEach, describe, expect, it} from 'vitest';

import {
    addGoogleBenchmarkResults,
    BenchmarkOutputFilename,
    getCpuModel,
    noteBenchmarkRun,
    parseBenchmarkOutput,
} from '../../lib/runtime-tools/google-benchmark.js';
import {CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import {RuntimeToolType} from '../../types/execution/execution.interfaces.js';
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

    it('adds the CPU model to the context', () => {
        const out = JSON.parse(parseBenchmarkOutput(RESULT, 'Some CPU')!);
        expect(out.context.ce_cpu_model).toEqual('Some CPU');
        expect(out.context.num_cpus).toEqual(4);
    });

    it('drops a ce_perf_counters block that the program wrote itself', () => {
        const forged = JSON.stringify({...JSON.parse(RESULT), ce_perf_counters: {benchmarks: {}}});
        expect(JSON.parse(parseBenchmarkOutput(forged, undefined)!)).not.toHaveProperty('ce_perf_counters');
    });

    it('rejects output that is not a benchmark result', () => {
        expect(parseBenchmarkOutput('not json', undefined)).toBeUndefined();
        expect(parseBenchmarkOutput('[]', undefined)).toBeUndefined();
        expect(parseBenchmarkOutput('{"benchmarks": 3}', undefined)).toBeUndefined();
        expect(parseBenchmarkOutput('null', undefined)).toBeUndefined();
    });

    it('reads bare NaN and Infinity values as null', () => {
        const text = '{"benchmarks": [{"name": "A", "zero_cv": NaN, "big": -Infinity}]}';
        const out = JSON.parse(parseBenchmarkOutput(text, undefined)!);
        expect(out.benchmarks[0]).toEqual({name: 'A', zero_cv: null, big: null});
    });

    it('keeps the complete entries of a run that was killed part way through', () => {
        // Google Benchmark's layout is JSON.stringify's with two-space indentation.
        const full = JSON.stringify(
            {
                context: {num_cpus: 4, caches: [{type: 'Data', level: 1}]},
                benchmarks: [
                    {name: 'A', cpu_time: 1},
                    {name: 'B', cpu_time: 2},
                ],
            },
            null,
            2,
        );
        const cutInB = full.slice(0, full.indexOf('"cpu_time": 2'));
        const out = JSON.parse(parseBenchmarkOutput(cutInB, undefined)!);
        expect(out.benchmarks).toEqual([{name: 'A', cpu_time: 1}]);
        expect(out.context.num_cpus).toEqual(4);

        // Nothing finished: a cache entry in the context closes at a different depth, so isn't mistaken for one.
        const cutBeforeA = full.slice(0, full.indexOf('"name": "A"'));
        expect(parseBenchmarkOutput(cutBeforeA, undefined)).toBeUndefined();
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

    it('attaches nothing when the result is too big', async () => {
        fs.writeFileSync(path.join(dir, 'benchmark.json'), ' '.repeat(2 * 1024 * 1024 + 1));
        const result: CompilationResult = {code: 0, timedOut: false, stdout: [], stderr: []};
        await addGoogleBenchmarkResults(result, dir);
        expect(result.artifacts).toBeUndefined();
    });
});

describe('noteBenchmarkRun', () => {
    async function runs(language: string): Promise<number> {
        const counter = PromClient.register.getSingleMetric(
            'ce_benchmark_runs_total',
        ) as PromClient.Counter<'language'>;
        const metric = await counter.get();
        return metric.values.find(v => v.labels.language === language)?.value ?? 0;
    }

    it('counts a run under Google Benchmark', async () => {
        const before = await runs('c++');
        noteBenchmarkRun(
            [
                {name: RuntimeToolType.env, options: []},
                {name: RuntimeToolType.googlebenchmark, options: []},
            ],
            'c++',
        );
        expect(await runs('c++')).toEqual(before + 1);
    });

    it('ignores runs without it', async () => {
        const before = await runs('rust');
        noteBenchmarkRun([{name: RuntimeToolType.heaptrack, options: []}], 'rust');
        noteBenchmarkRun([], 'rust');
        noteBenchmarkRun(undefined, 'rust');
        expect(await runs('rust')).toEqual(before);
    });
});
