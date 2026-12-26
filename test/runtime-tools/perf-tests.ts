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

import {afterEach, describe, expect, it, vi} from 'vitest';

import * as exec from '../../lib/exec.js';
import {
    addPerfAnnotation,
    getPerfSettings,
    PerfSettings,
    perfSettingsForRun,
    recordWithPerf,
} from '../../lib/runtime-tools/perf.js';
import {CompilationResult, ExecutionOptions} from '../../types/compilation/compilation.interfaces.js';
import {UnprocessedExecResult} from '../../types/execution/execution.interfaces.js';
import {ArtifactType} from '../../types/tool.interfaces.js';

const settings: PerfSettings = {
    recordPath: '/var/lib/ce-perf/perf',
    annotatePath: '/usr/bin/perf',
    addr2linePath: '/usr/bin/addr2line',
    cxxfiltPath: '/usr/bin/c++filt',
    callGraph: '',
    annotateTimeoutMs: 2000,
    counters: [],
    countersPeriodNs: 1000000,
    countersTimeoutMs: 2000,
    sampledEvent: 'cycles',
    sampledEvents: ['cycles'],
};

const ran: UnprocessedExecResult = {
    code: 0,
    okToCache: true,
    timedOut: false,
    filenameTransform: x => x,
    stdout: '',
    stderr: '',
    truncated: false,
    execTime: 1,
};

const ANNOTATION = ' Percent | Source code & Disassembly of bench for cycles:u (10 samples, percent: local period)\n';

function props(values: Record<string, unknown>) {
    return ((key: string, defaultValue?: unknown) => values[key] ?? defaultValue) as any;
}

describe('perf runtime tool', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('is off unless perfPath is set', () => {
        expect(getPerfSettings(props({}))).toBeUndefined();
        expect(getPerfSettings(props({perfPath: '/var/lib/ce-perf/perf'}))).toEqual(settings);
    });

    it('wraps the run in perf record, writing to the home directory, and takes the annotation time from the run', () => {
        const options: ExecutionOptions = {timeoutMs: 30000};
        expect(recordWithPerf(options, settings, '/tmp/home')).toEqual(2000);
        expect(options.wrapper).toEqual('/var/lib/ce-perf/perf');
        expect(options.wrapperArgs?.[0]).toEqual('record');
        expect(options.wrapperArgs?.slice(-3)).toEqual(['-o', path.join('/tmp/home', 'perf.data'), '--']);
        expect(options.timeoutMs).toEqual(28000);
    });

    it('never leaves the run or the annotation with no time, which would mean no limit', () => {
        for (const timeoutMs of [1, 2, 1999, 2000, 3000]) {
            const options: ExecutionOptions = {timeoutMs};
            const annotateMs = recordWithPerf(options, settings, '/tmp/home');
            expect(annotateMs).toBeGreaterThan(0);
            expect(options.timeoutMs).toBeGreaterThan(0);
            expect(options.timeoutMs! + annotateMs).toBeLessThanOrEqual(Math.max(timeoutMs, 2));
        }
        const unlimited: ExecutionOptions = {};
        expect(recordWithPerf(unlimited, settings, '/tmp/home')).toEqual(2000);
        expect(unlimited.timeoutMs).toBeUndefined();
    });

    it('samples cycles in user space, unless the host names another event', () => {
        const sampled = (values: Record<string, unknown>) => {
            const options: ExecutionOptions = {};
            recordWithPerf(
                options,
                getPerfSettings(props({perfPath: '/var/lib/ce-perf/perf', ...values}))!,
                '/tmp/home',
            );
            return options.wrapperArgs?.[options.wrapperArgs.indexOf('-e') + 1];
        };
        expect(sampled({})).toEqual('cycles:u');
        expect(sampled({perfSampledEvent: 'cpu-clock'})).toEqual('cpu-clock:u');
    });

    it("lets a request choose among the host's events, of which its own is always one", () => {
        const sampledEvents = (values: Record<string, unknown>) =>
            getPerfSettings(props({perfPath: '/var/lib/ce-perf/perf', ...values}))!.sampledEvents;
        expect(sampledEvents({})).toEqual(['cycles']);
        expect(sampledEvents({perfSampledEvents: 'cycles:cpu-clock'})).toEqual(['cycles', 'cpu-clock']);
        expect(sampledEvents({perfSampledEvent: 'cpu-clock', perfSampledEvents: 'cycles'})).toEqual([
            'cpu-clock',
            'cycles',
        ]);
        expect(sampledEvents({perfSampledEvents: ':cpu-clock:'})).toEqual(['cycles', 'cpu-clock']);
    });

    it('samples on the event a request asks for, and on its own when the request names none', () => {
        const host: PerfSettings = {...settings, sampledEvents: ['cycles', 'cpu-clock']};
        const event = (value: unknown) => ({name: 'perfEvent', value});
        expect(perfSettingsForRun(host, [])).toBe(host);
        // An API client can leave the options out, or send some for another purpose.
        expect(perfSettingsForRun(host, undefined)).toBe(host);
        expect(perfSettingsForRun(host, [null, {name: 'other', value: 'instructions'}])).toBe(host);
        expect(perfSettingsForRun(host, [event('cycles')])).toEqual(host);

        const chosen = perfSettingsForRun(host, [event('cpu-clock')])!;
        expect(chosen).toEqual({...host, sampledEvent: 'cpu-clock'});
        const options: ExecutionOptions = {};
        recordWithPerf(options, chosen, '/tmp/home');
        expect(options.wrapperArgs).toEqual(expect.arrayContaining(['-e', 'cpu-clock:u']));
    });

    it("refuses an event the host doesn't offer, rather than sampling another", () => {
        const host: PerfSettings = {...settings, sampledEvents: ['cycles', 'cpu-clock']};
        const event = (value: unknown) => ({name: 'perfEvent', value});
        expect(perfSettingsForRun(host, [event('instructions')])).toBeUndefined();
        expect(perfSettingsForRun(host, [event('cpu-clock -o /tmp/x')])).toBeUndefined();
        expect(perfSettingsForRun(host, [event(['cpu-clock'])])).toBeUndefined();
        expect(perfSettingsForRun(host, [event(undefined)])).toBeUndefined();
        expect(perfSettingsForRun(host, [event('cycles'), event('cpu-clock')])).toBeUndefined();
        expect(perfSettingsForRun(settings, [event('cpu-clock')])).toBeUndefined();
    });

    it.skipIf(process.platform === 'win32')('puts the wrapper and its arguments before the command', async () => {
        const result = await exec.executeDirect('second', ['third'], {wrapper: 'echo', wrapperArgs: ['first']});
        expect(result.stdout).toEqual('first second third\n');
    });

    it("annotates the program's own binary, jailed in its home directory", async () => {
        const execute = vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: ANNOTATION});
        const result = {okToCache: true} as CompilationResult;
        await addPerfAnnotation(result, '/tmp/home/bench', '/tmp/home', settings, 1500);

        const [command, args, options] = execute.mock.calls[0];
        expect(command).toEqual('/usr/bin/perf');
        expect(args).toEqual(expect.arrayContaining(['annotate', path.join('/tmp/home', 'perf.data'), 'bench']));
        expect(options).toMatchObject({customCwd: '/tmp/home', appHome: '/tmp/home', timeoutMs: 1500});
        // The program could have written a .perfconfig into perf's HOME.
        expect(options?.env).toMatchObject({PERF_CONFIG_NOGLOBAL: '1', PERF_CONFIG_NOSYSTEM: '1'});
        expect(result.artifacts?.map(a => a.type)).toEqual([ArtifactType.perfannotation]);
        expect(result.okToCache).toBe(true);
    });

    it('adds nothing, and still caches, when nothing took enough samples to annotate', async () => {
        vi.spyOn(exec, 'execute').mockResolvedValue(ran);
        const result = {okToCache: true} as CompilationResult;
        await addPerfAnnotation(result, '/tmp/home/bench', '/tmp/home', settings, 2000);
        expect(result.artifacts).toBeUndefined();
        expect(result.okToCache).toBe(true);
    });

    it("keeps the run's results, uncached, when perf annotate fails or can't start", async () => {
        vi.spyOn(exec, 'execute')
            .mockResolvedValueOnce({...ran, code: 255, stderr: 'The perf.data data has no samples!'})
            .mockRejectedValueOnce(new Error('spawn ENOENT'));
        for (let i = 0; i < 2; i++) {
            const result = {okToCache: true} as CompilationResult;
            await addPerfAnnotation(result, '/tmp/home/bench', '/tmp/home', settings, 2000);
            expect(result.artifacts).toBeUndefined();
            expect(result.okToCache).toBe(false);
        }
    });
});
