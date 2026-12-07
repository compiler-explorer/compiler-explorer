// Copyright (c) 2024, Compiler Explorer Authors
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

import {BuildResult} from '../../types/compilation/compilation.interfaces.js';
import {ExecutableExecutionOptions, RuntimeToolType} from '../../types/execution/execution.interfaces.js';
import {BinaryInfoLinux, OSType} from '../binaries/binary-utils.js';
import {logger} from '../logger.js';
import {PropertyGetter} from '../properties.interfaces.js';
import {BaseExecutionTriple, ExecutionSpecialty} from './base-execution-triple.js';
import {parseSpecialtyProperty} from './execution-triple.js';

async function retrieveAllRemoteExecutionArchs(ceProps: PropertyGetter, envs: string[]): Promise<string[]> {
    let url: string = ceProps<string>('execqueue.remote_archs_url', '');
    try {
        if (!url) return [];

        if (envs.find(env => env.includes('staging') || env === 'dev')) url += '?env=staging';

        const response = await fetch(url);

        if (response.status !== 200) {
            throw new Error(`Status ${response.status} on GET ${url}`);
        }

        return await response.json();
    } catch (e) {
        logger.error('Error retrieving remote execution architectures');
        logger.error(e);
        process.exit(1);
    }
}

let _available_remote_execution_archs: Promise<BaseExecutionTriple[]>;

export function isPositiveNumber(value: unknown): value is number {
    return typeof value === 'number' && Number.isFinite(value) && value > 0;
}

export class RemoteExecutionQuery {
    static initRemoteExecutionArchs(ceProps: PropertyGetter, envs: string[]) {
        // A misspelt value would otherwise only show up as a 500 on every benchmark.
        RemoteExecutionQuery.configuredBenchmarkSpecialty(ceProps);
        RemoteExecutionQuery.benchmarkExecTimeoutMs(ceProps);
        _available_remote_execution_archs = new Promise(resolve => {
            retrieveAllRemoteExecutionArchs(ceProps, envs).then(archs => {
                const triples: BaseExecutionTriple[] = [];
                for (const arch of archs) {
                    const triple = new BaseExecutionTriple();
                    triple.parse(arch);
                    triples.push(triple);
                }
                resolve(triples);
            });
        });
    }

    static async isPossible(triple: BaseExecutionTriple): Promise<boolean> {
        const triples = await _available_remote_execution_archs;
        return !!triples.find(remote => remote.toString() === triple.toString());
    }

    static configuredBenchmarkSpecialty(ceProps: PropertyGetter): ExecutionSpecialty | undefined {
        return parseSpecialtyProperty(
            'execqueue.benchmark_specialty',
            ceProps<string>('execqueue.benchmark_specialty', ''),
        );
    }

    /**
     * How long a benchmark sent to the benchmark hosts may run: benchmarkExecTimeoutMs, which can be longer than an
     * ordinary run's binaryExecTimeoutMs since nothing else runs there, and is binaryExecTimeoutMs if unset.
     */
    static benchmarkExecTimeoutMs(ceProps: PropertyGetter): number {
        const timeoutMs = ceProps<number>('benchmarkExecTimeoutMs', ceProps<number>('binaryExecTimeoutMs', 10000));
        if (!isPositiveNumber(timeoutMs))
            throw new Error(`benchmarkExecTimeoutMs must be a positive number of milliseconds, not ${timeoutMs}`);
        return timeoutMs;
    }

    /**
     * Where a benchmark must run, if this environment sends them somewhere: execqueue.benchmark_specialty names
     * the host (profile), and a benchmark then runs there or not at all. Unset, benchmarks run like anything else.
     */
    static benchmarkSpecialty(
        ceProps: PropertyGetter,
        options: ExecutableExecutionOptions,
    ): ExecutionSpecialty | undefined {
        const isBenchmark = options.runtimeTools?.some(tool => tool.name === RuntimeToolType.googlebenchmark);
        if (!isBenchmark) return undefined;
        return RemoteExecutionQuery.configuredBenchmarkSpecialty(ceProps);
    }

    /**
     * Sends a Linux benchmark built for amd64 or x86 to the benchmark hosts, which are amd64 Linux and so run 32-bit
     * code too. Anything else keeps its triple: an aarch64 benchmark still goes to the aarch64 hosts, a GPU one to the
     * GPU hosts and a Windows one wherever Windows executables run, since the benchmark hosts could run none of them.
     */
    static routeBenchmark(triple: BaseExecutionTriple, specialty: ExecutionSpecialty | undefined) {
        if (!specialty || triple.specialty !== ExecutionSpecialty.cpu || triple.os !== OSType.linux) return;
        if (triple.instructionSet !== 'amd64' && triple.instructionSet !== 'x86') return;
        triple.instructionSet = 'amd64';
        triple.specialty = specialty;
    }

    static async guessExecutionTripleForBuildresult(result: BuildResult): Promise<BaseExecutionTriple> {
        const triple = new BaseExecutionTriple();

        if (result.executableFilename) {
            const info = await BinaryInfoLinux.readFile(result.executableFilename, result.instructionSet);
            if (info) {
                triple.instructionSet = info.instructionSet;
                triple.os = info.os;
            }
        } else {
            if (result.instructionSet) triple.instructionSet = result.instructionSet;
        }

        if (result.devices && Object.keys(result.devices).length > 0) {
            triple.specialty = ExecutionSpecialty.nvgpu;
        }

        return triple;
    }
}
