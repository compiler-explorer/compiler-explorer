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

import path from 'node:path';

import {CompilationResult, ExecutionOptions} from '../../types/compilation/compilation.interfaces.js';
import {PerfEventOptionName, UnprocessedExecResult} from '../../types/execution/execution.interfaces.js';
import {ArtifactType} from '../../types/tool.interfaces.js';
import * as exec from '../exec.js';
import {logger} from '../logger.js';
import {PropertyGetter} from '../properties.interfaces.js';
import {countersWrapperArgs, getPerfCounters, PerfCounter} from './perf-counters.js';

// In the program's home directory, so that the annotation, which runs jailed like the program, can read it.
export const PerfDataFilename = 'perf.data';

const MAX_ANNOTATION_OUTPUT = 2 * 1024 * 1024;

export type PerfSettings = {
    // The perf that records. It needs CAP_PERFMON (or a low perf_event_paranoid) to sample the jailed program.
    recordPath: string;
    // The perf that annotates. Reading the recording needs no privileges, and this one runs in a jail.
    annotatePath: string;
    // Finds the source lines of the samples, and what is inlined there. It runs in the same jail.
    addr2linePath: string;
    // Demangles the names of what is inlined, as perf does the others.
    cxxfiltPath: string;
    // How to record each sample's call stack, as perf record's --call-graph takes it; empty for no stacks.
    callGraph: string;
    annotateTimeoutMs: number;
    // Hardware events to count per benchmark; none leaves the run as it was.
    counters: PerfCounter[];
    countersPeriodNs: number;
    countersTimeoutMs: number;
    // The event the samples are taken on, as perf names it: `cycles`, or a timer such as `cpu-clock`.
    sampledEvent: string;
    // The events a request may ask for in its place. sampledEvent is always one of them.
    sampledEvents: string[];
};

/** How to record benchmarks with perf on this host, or nothing if it doesn't. */
export function getPerfSettings(ceProps: PropertyGetter): PerfSettings | undefined {
    const recordPath = ceProps<string>('perfPath', '');
    if (!recordPath) return undefined;
    const sampledEvent = ceProps('perfSampledEvent', 'cycles');
    const offered = ceProps<string>('perfSampledEvents', '').split(':');
    return {
        recordPath,
        annotatePath: ceProps<string>('perfAnnotatePath', '/usr/bin/perf'),
        addr2linePath: ceProps<string>('perfAddr2linePath', '/usr/bin/addr2line'),
        cxxfiltPath: ceProps<string>('perfCxxfiltPath', '/usr/bin/c++filt'),
        callGraph: ceProps<string>('perfCallGraph', ''),
        annotateTimeoutMs: ceProps<number>('perfAnnotateTimeoutMs', 2000),
        counters: getPerfCounters(ceProps),
        countersPeriodNs: ceProps<number>('perfCountersPeriodNs', 1000000),
        countersTimeoutMs: ceProps<number>('perfCountersTimeoutMs', 2000),
        sampledEvent,
        sampledEvents: [...new Set([sampledEvent, ...offered.filter(event => event !== '')])],
    };
}

/**
 * The settings for one run, whose request may name the event to sample on in the benchmark tool's options. A request
 * that names none gets the host's own event. The event used is always one from the host's list, so nothing from the
 * request reaches perf's command line. Returns nothing if the request names an event this host doesn't offer, or
 * names more than one.
 */
export function perfSettingsForRun(perf: PerfSettings, toolOptions: unknown): PerfSettings | undefined {
    const asked = Array.isArray(toolOptions) ? toolOptions.filter(option => option?.name === PerfEventOptionName) : [];
    if (asked.length === 0) return perf;
    const sampledEvent = asked.length === 1 ? perf.sampledEvents.find(event => event === asked[0].value) : undefined;
    return sampledEvent === undefined ? undefined : {...perf, sampledEvent};
}

/**
 * Wraps the run in `perf record`. perf runs outside the jail and follows the program into it, so nothing inside the
 * jail needs to be able to open a counter. The annotation's time comes out of the program's, so that a run that uses
 * all of its time still answers within the limit its requester is waiting on. Returns the annotation's time limit:
 * at most half of the time there is, so that neither limit can come to zero, which would mean no limit at all.
 */
export function recordWithPerf(execOptions: ExecutionOptions, perf: PerfSettings, homeDir: string): number {
    execOptions.wrapper = perf.recordPath;
    // User space only: the program's own code is what the annotation is for. perf can't see the program's files from
    // outside the jail, so there are no build ids to collect; the annotation finds the binary by the path the program
    // ran it from, which it can see because it runs jailed the same way.
    execOptions.wrapperArgs = [
        // The perf that counts the hardware events, if any, runs this perf.
        ...countersWrapperArgs(perf, homeDir),
        'record',
        '-q',
        '-e',
        `${perf.sampledEvent}:u`,
        ...(perf.callGraph ? ['--call-graph', perf.callGraph] : []),
        // The clock the counting perf stamps its samples with, so that these samples can be told apart by benchmark.
        '-k',
        'CLOCK_MONOTONIC',
        '--no-buildid',
        '--no-buildid-cache',
        '-o',
        path.join(homeDir, PerfDataFilename),
        '--',
    ];
    const totalMs = execOptions.timeoutMs;
    if (!totalMs) return perf.annotateTimeoutMs;
    const annotateMs = Math.max(1, Math.floor(Math.min(perf.annotateTimeoutMs, totalMs / 2)));
    execOptions.timeoutMs = Math.max(1, totalMs - annotateMs);
    return annotateMs;
}

/**
 * Adds perf's annotation of the hottest functions in the program's own binary (each with at least 1% of the samples),
 * as `perf annotate --stdio` prints them. Each function's header names the event that was sampled: the host can ask
 * for one other than cycles, and perf counts task-clock instead of cycles where the machine has no hardware counters.
 * Returns the annotation, if there is one.
 */
export async function addPerfAnnotation(
    result: CompilationResult,
    executable: string,
    homeDir: string,
    perf: PerfSettings,
    timeoutMs: number,
): Promise<string | undefined> {
    const args = [
        'annotate',
        '-i',
        path.join(homeDir, PerfDataFilename),
        '--stdio',
        '--no-source',
        '--dsos',
        path.basename(executable),
        '--percent-limit',
        '1',
        '-M',
        'intel',
    ];
    let annotated: UnprocessedExecResult;
    try {
        annotated = await exec.execute(perf.annotatePath, args, {
            customCwd: homeDir,
            appHome: homeDir,
            timeoutMs,
            maxOutput: MAX_ANNOTATION_OUTPUT,
            // The program could have left a .perfconfig in its home directory, which is perf's HOME here too, to
            // choose what perf runs as objdump.
            env: {PERF_CONFIG_NOGLOBAL: '1', PERF_CONFIG_NOSYSTEM: '1'},
        });
    } catch (e) {
        // The benchmark's own results are still good, so they go back without the annotation.
        logger.error('Could not run perf annotate:', e);
        result.okToCache = false;
        return undefined;
    }
    if (annotated.code !== 0) {
        logger.warn(`perf annotate failed with code ${annotated.code}: ${annotated.stderr.trim()}`);
        // A rerun might well annotate, so don't let the cache keep this result without one.
        result.okToCache = false;
        return undefined;
    }
    // Nothing in the program's own binary took 1% of the samples, e.g. because it stopped before it got going.
    if (!annotated.stdout.trim()) return undefined;
    if (!result.artifacts) result.artifacts = [];
    result.artifacts.push({
        content: Buffer.from(annotated.stdout).toString('base64'),
        type: ArtifactType.perfannotation,
        name: 'perf-annotate.txt',
        title: 'perf annotation',
    });
    return annotated.stdout;
}
