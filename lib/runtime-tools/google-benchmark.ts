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

import {CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import {ArtifactType} from '../../types/tool.interfaces.js';
import {logger} from '../logger.js';
import {OutputFileTooLargeError, readOutputFile} from '../utils.js';

// Google Benchmark writes its JSON to a file rather than stdout, so the program's own output and the console table are
// left alone and the JSON can't be confused with anything the program printed.
export const BenchmarkOutputFilename = 'benchmark.json';

// A few hundred benchmarks with repetitions come to well under this.
const MAX_BENCHMARK_OUTPUT = 2 * 1024 * 1024;

// The program runs with the home directory as its working directory (nsjail mounts it at /app), so a relative path
// lands in the directory addGoogleBenchmarkResults reads from whatever the sandbox.
export function googleBenchmarkArgs(): string[] {
    // Last, so that they win over anything the user passed.
    return [`--benchmark_out=${BenchmarkOutputFilename}`, '--benchmark_out_format=json'];
}

// Google Benchmark's context has no CPU model, and the view shows it on every result. This runs on the machine that ran
// the benchmark, so it reads the right CPU under remote execution too.
export async function getCpuModel(cpuinfoPath = '/proc/cpuinfo'): Promise<string | undefined> {
    try {
        const cpuinfo = await fs.readFile(cpuinfoPath, 'utf8');
        const match = cpuinfo.match(/^model name\s*:\s*(.*)$/m);
        return match ? match[1].trim() : undefined;
    } catch {
        return undefined;
    }
}

export function parseBenchmarkOutput(text: string, cpuModel: string | undefined): string | undefined {
    let parsed: unknown;
    try {
        parsed = JSON.parse(text);
    } catch {
        return undefined;
    }
    if (typeof parsed !== 'object' || parsed === null || !Array.isArray((parsed as any).benchmarks)) return undefined;
    const output = parsed as {context?: Record<string, unknown>; benchmarks: unknown[]};
    if (typeof output.context !== 'object' || output.context === null) output.context = {};
    if (cpuModel) output.context.ce_cpu_model = cpuModel;
    return JSON.stringify(output);
}

export async function addGoogleBenchmarkResults(result: CompilationResult, homeDir: string): Promise<void> {
    let text: string;
    try {
        text = await readOutputFile(path.join(homeDir, BenchmarkOutputFilename), MAX_BENCHMARK_OUTPUT, 'utf8');
    } catch (e) {
        // No file just means the program wasn't a Google Benchmark one, or it didn't get as far as writing results.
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
