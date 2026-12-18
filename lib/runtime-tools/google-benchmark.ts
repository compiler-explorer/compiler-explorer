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

import fs from 'node:fs/promises';
import path from 'node:path';

import {Counter} from '@prometheus-io/client';

import {CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import {ConfiguredRuntimeTools, RuntimeToolType} from '../../types/execution/execution.interfaces.js';
import {ArtifactType} from '../../types/tool.interfaces.js';
import {logger} from '../logger.js';
import {OutputFileTooLargeError, readOutputFile} from '../utils.js';

// A file rather than stdout, so the program's own output is left alone.
export const BenchmarkOutputFilename = 'benchmark.json';

export const MAX_BENCHMARK_OUTPUT = 2 * 1024 * 1024;

const BenchmarkRunCounter = new Counter({
    name: 'ce_benchmark_runs_total',
    help: 'Programs run under Google Benchmark, not counting results answered from the execution cache',
    labelNames: ['language'],
});

export function noteBenchmarkRun(runtimeTools: ConfiguredRuntimeTools | undefined, language: string): void {
    if (runtimeTools?.some(tool => tool.name === RuntimeToolType.googlebenchmark)) BenchmarkRunCounter.inc({language});
}

// Relative: the program's working directory is the home directory.
export const googleBenchmarkArgs = [`--benchmark_out=${BenchmarkOutputFilename}`, '--benchmark_out_format=json'];

// Google Benchmark's context has no CPU model.
export async function getCpuModel(cpuinfoPath = '/proc/cpuinfo'): Promise<string | undefined> {
    try {
        const cpuinfo = await fs.readFile(cpuinfoPath, 'utf8');
        const match = cpuinfo.match(/^model name\s*:\s*(.*)$/m);
        return match ? match[1].trim() : undefined;
    } catch {
        return undefined;
    }
}

// A program killed part way through, usually at the time limit, leaves the file without its closing brackets. Google
// Benchmark flushes the file after each benchmark, so everything up to the last complete entry (the only objects closed
// at this indentation) is good.
export function closeTruncatedOutput(text: string): string | undefined {
    const lastEntryEnd = text.lastIndexOf('\n    }');
    return lastEntryEnd < 0 ? undefined : text.slice(0, lastEntryEnd + 6) + '\n  ]\n}\n';
}

export function parseJson(text: string): unknown {
    try {
        // Google Benchmark writes non-finite values (e.g. the cv of a counter that is always 0) as bare NaN or Infinity.
        return JSON.parse(text.replace(/:\s*-?(?:NaN|Infinity)\b/g, ': null'));
    } catch {
        return undefined;
    }
}

export function parseBenchmarkOutput(text: string, cpuModel: string | undefined): string | undefined {
    let parsed = parseJson(text);
    if (parsed === undefined) {
        const closed = closeTruncatedOutput(text);
        if (closed !== undefined) parsed = parseJson(closed);
    }
    if (typeof parsed !== 'object' || parsed === null || !Array.isArray((parsed as any).benchmarks)) return undefined;
    const output = parsed as {context?: Record<string, unknown>; benchmarks: unknown[]};
    if (typeof output.context !== 'object' || output.context === null) output.context = {};
    if (cpuModel) output.context.ce_cpu_model = cpuModel;
    // The server's counts are added under this name later, so a program must not be able to write its own.
    delete (output as Record<string, unknown>).ce_perf_counters;
    return JSON.stringify(output);
}

export async function addGoogleBenchmarkResults(result: CompilationResult, homeDir: string): Promise<void> {
    let text: string;
    try {
        text = await readOutputFile(path.join(homeDir, BenchmarkOutputFilename), MAX_BENCHMARK_OUTPUT, 'utf8');
    } catch (e) {
        // No file means the program didn't write any results.
        if (e instanceof OutputFileTooLargeError) logger.debug(`Ignoring Google Benchmark output: ${e.message}`);
        return;
    }
    const json = parseBenchmarkOutput(text, await getCpuModel());
    if (json === undefined) {
        logger.debug('Ignoring Google Benchmark output that is not a benchmark result');
        return;
    }
    if (!result.artifacts) result.artifacts = [];
    result.artifacts.push({
        content: Buffer.from(json).toString('base64'),
        type: ArtifactType.googlebenchmarkjson,
        name: BenchmarkOutputFilename,
        title: 'Google Benchmark results',
    });
}
