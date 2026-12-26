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

import * as fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import * as exec from '../../lib/exec.js';
import {PerfSettings, recordWithPerf} from '../../lib/runtime-tools/perf.js';
import {TimedSpan, TimedSpans} from '../../lib/runtime-tools/perf-counters.js';
import {
    addPerfFunctions,
    FunctionSample,
    MAX_BENCHMARK_ROWS,
    MAX_FUNCTION_ROWS,
    MIN_BENCHMARK_SAMPLES,
    MIN_FUNCTION_SHARE,
    parseFunctionSamples,
    parsePerfReports,
    splitByBenchmark,
} from '../../lib/runtime-tools/perf-functions.js';
import {parsePerfFunctions} from '../../shared/benchmark-perf-functions.js';
import {CompilationResult, ExecutionOptions} from '../../types/compilation/compilation.interfaces.js';
import {UnprocessedExecResult} from '../../types/execution/execution.interfaces.js';
import {PerfFunctionsBlock} from '../../types/execution/perf-functions.interfaces.js';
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

// As perf 7.0 prints `report --stdio --sort dso -F sample,dso -t <tab>`: padded columns, and comments around them.
function byObject(rows: [number, string][], event = 'cycles:u'): string {
    return [
        '# To display the perf.data header info, please use --header/--header-only options.',
        '#',
        '# Total Lost Samples: 0',
        '#',
        `# Samples: 10K of event '${event}'`,
        '# Event count (approx.): 9507602040',
        '#',
        '#      Samples\tShared Object       ',
        '#',
        ...rows.map(([samples, dso]) => ` ${String(samples).padEnd(11)}\t${dso.padEnd(20)}`),
        '',
        '',
    ].join('\n');
}

// And `report --stdio --sort dso,sym -F sample,dso,sym -t <tab> --hide-unresolved`.
function byFunction(rows: [number, string, string][]): string {
    return [
        "# Samples: 3K of event 'cycles:u'",
        '#',
        '#      Samples\tShared Object       \tSymbol   ',
        '#',
        ...rows.map(([samples, dso, symbol]) => ` ${String(samples).padEnd(11)}\t${dso.padEnd(20)}\t[.] ${symbol}`),
        '',
    ].join('\n');
}

const SORT_LOOP =
    'void std::__introsort_loop<__gnu_cxx::__normal_iterator<unsigned int*, std::vector<unsigned int, ' +
    'std::allocator<unsigned int> > >, long, __gnu_cxx::__ops::_Iter_less_iter>(long) [clone .isra.0]';

// A run that spends most of its time in libc's memcpy and libm's sin, neither of which has a name in the recording.
const OBJECTS = byObject([
    [3069, 'bench'],
    [11, 'ld-linux-x86-64.so.2'],
    [4621, 'libc.so.6'],
    [2399, 'libm.so.6'],
    [438, 'libstdc++.so.6.0.35'],
    [11, '[unknown]'],
]);
const FUNCTIONS = byFunction([
    [1642, 'bench', SORT_LOOP],
    [616, 'bench', 'BM_Sort(benchmark::State&)'],
    [452, 'bench', 'BM_Map(benchmark::State&)'],
    [30, 'bench', 'main'],
    [189, 'libc.so.6', 'cfree'],
    [158, 'libc.so.6', 'malloc'],
    [171, 'libstdc++.so.6.0.35', 'std::_Rb_tree_insert_and_rebalance(bool, std::_Rb_tree_node_base*)'],
]);

describe('where perf took its samples, by function', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it("gives a library's unnamed code one row, and counts every sample", () => {
        const block = parsePerfReports(OBJECTS, FUNCTIONS, 'bench')!;
        expect(block.event).toEqual('cycles:u');
        expect(block.samples).toEqual(3069 + 11 + 4621 + 2399 + 438 + 11);
        expect(block.functions.slice(0, 4)).toEqual([
            {dso: 'libc.so.6', name: '', samples: 4621 - 189 - 158, own: false},
            {dso: 'libm.so.6', name: '', samples: 2399, own: false},
            {dso: 'bench', name: SORT_LOOP, samples: 1642, own: true},
            {dso: 'bench', name: 'BM_Sort(benchmark::State&)', samples: 616, own: true},
        ]);
        // The program's own unnamed code is a row like any other.
        expect(block.functions).toContainEqual({
            dso: 'bench',
            name: '',
            samples: 3069 - 1642 - 616 - 452 - 30,
            own: true,
        });
    });

    it('leaves out rows with too few samples to matter, biggest first', () => {
        const block = parsePerfReports(OBJECTS, FUNCTIONS, 'bench')!;
        const least = block.samples * MIN_FUNCTION_SHARE;
        expect(block.functions.every(row => row.samples >= least)).toBe(true);
        expect(block.functions.map(row => row.name)).not.toContain('main');
        expect(block.functions.map(row => row.dso)).not.toContain('[unknown]');
        const counts = block.functions.map(row => row.samples);
        expect(counts).toEqual([...counts].sort((a, b) => b - a));
    });

    it('lists no more rows than the pane can show', () => {
        const many = Array.from({length: 150}, (_, i): [number, string, string] => [100, 'bench', `f${i}()`]);
        const block = parsePerfReports(byObject([[15000, 'bench']]), byFunction(many), 'bench')!;
        expect(block.functions).toHaveLength(MAX_FUNCTION_ROWS);
        expect(block.samples).toEqual(15000);
    });

    it('names the event perf sampled, which may not be the one it was asked for', () => {
        const block = parsePerfReports(byObject([[394, 'bench']], 'task-clock:u'), byFunction([]), 'bench')!;
        expect(block.event).toEqual('task-clock:u');
        expect(block.functions).toEqual([{dso: 'bench', name: '', samples: 394, own: true}]);
    });

    it('has nothing to say about a recording with no samples, or output that is not a report', () => {
        expect(parsePerfReports(byObject([]), byFunction([]), 'bench')).toBeUndefined();
        expect(parsePerfReports('', '', 'bench')).toBeUndefined();
        expect(parsePerfReports('perf: command not found\n', '', 'bench')).toBeUndefined();
        // A function with more samples than its object has is not from the same recording.
        const mismatched = byFunction([[500, 'bench', 'f()']]);
        expect(parsePerfReports(byObject([[100, 'bench']]), mismatched, 'bench')).toBeUndefined();
        expect(
            parsePerfReports(byObject([[100, 'bench']]), byFunction([[5, 'other.so', 'f()']]), 'bench'),
        ).toBeUndefined();
    });

    it('asks perf for both reports, jailed in the home directory like the annotation', async () => {
        const execute = vi.spyOn(exec, 'execute').mockImplementation(async (_command, args) => ({
            ...ran,
            stdout: args.includes('dso,sym') ? FUNCTIONS : OBJECTS,
        }));
        const result = {okToCache: true} as CompilationResult;
        await addPerfFunctions(result, '/tmp/home/bench', '/tmp/home', settings, 1500);

        expect(execute).toHaveBeenCalledTimes(2);
        for (const [command, args, options] of execute.mock.calls) {
            expect(command).toEqual('/usr/bin/perf');
            expect(args).toEqual(expect.arrayContaining(['report', path.join('/tmp/home', 'perf.data'), '--stdio']));
            expect(options).toMatchObject({customCwd: '/tmp/home', appHome: '/tmp/home', timeoutMs: 1500});
            // The program could have written a .perfconfig into perf's HOME.
            expect(options?.env).toMatchObject({PERF_CONFIG_NOGLOBAL: '1', PERF_CONFIG_NOSYSTEM: '1'});
        }
        // Only the report of named functions leaves the unnamed code out, or the totals would lose it.
        expect(execute.mock.calls.map(([, args]) => args.includes('--hide-unresolved'))).toEqual([false, true]);
        expect(result.artifacts?.map(a => a.type)).toEqual([ArtifactType.perffunctions]);
        const block: PerfFunctionsBlock = JSON.parse(Buffer.from(result.artifacts![0].content, 'base64').toString());
        expect(block.functions[0]).toEqual({dso: 'libc.so.6', name: '', samples: 4274, own: false});
        expect(result.okToCache).toBe(true);
    });

    it('adds nothing, and still caches, when the recording has no samples', async () => {
        vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: byObject([])});
        const result = {okToCache: true} as CompilationResult;
        await addPerfFunctions(result, '/tmp/home/bench', '/tmp/home', settings, 2000);
        expect(result.artifacts).toBeUndefined();
        expect(result.okToCache).toBe(true);
    });

    it('still caches a run whose report is too big, as it would be the next time', async () => {
        vi.spyOn(exec, 'execute').mockResolvedValue({...ran, stdout: OBJECTS, truncated: true});
        const result = {okToCache: true} as CompilationResult;
        await addPerfFunctions(result, '/tmp/home/bench', '/tmp/home', settings, 2000);
        expect(result.artifacts).toBeUndefined();
        expect(result.okToCache).toBe(true);
    });

    it("keeps the run's results, uncached, when a report fails, runs out of time or can't start", async () => {
        const failures = [
            () => vi.spyOn(exec, 'execute').mockResolvedValue({...ran, code: 255, stderr: 'incompatible file format'}),
            () => vi.spyOn(exec, 'execute').mockResolvedValue({...ran, code: -1, truncated: true, timedOut: true}),
            () => vi.spyOn(exec, 'execute').mockRejectedValue(new Error('spawn ENOENT')),
        ];
        for (const fail of failures) {
            fail();
            const result = {okToCache: true} as CompilationResult;
            await addPerfFunctions(result, '/tmp/home/bench', '/tmp/home', settings, 2000);
            expect(result.artifacts).toBeUndefined();
            expect(result.okToCache).toBe(false);
            vi.restoreAllMocks();
        }
    });
});

// As perf 7.0 prints `script --ns -F tid,time,ip,sym,dso`.
function scriptLine(tid: number, seconds: string, symbol: string, object: string): string {
    return `${String(tid).padStart(7)} ${seconds}:      7360a6997de5 ${symbol} (${object})`;
}

const SECOND = 1e9;
const span = (thread: number, startS: number, endS: number): TimedSpan => ({
    thread,
    startNs: startS * 1e9,
    endNs: endS * 1e9,
});
// Of a run whose benchmark thread is the one with the id 7.
const spansOf = (...benchmarks: [string, TimedSpan[]][]): TimedSpans => ({
    threads: new Map([['7', 0]]),
    benchmarks: new Map(benchmarks),
});
// `count` samples of one function on one thread, spread evenly from just after `startS` to `endS`.
function samplesIn(
    tid: string,
    startS: number,
    endS: number,
    count: number,
    dso: string,
    name: string,
): FunctionSample[] {
    const stepNs = ((endS - startS) * SECOND) / count;
    return Array.from({length: count}, (_, i) => ({
        tid,
        timeNs: startS * SECOND + stepNs * (i + 1),
        dso,
        name,
    }));
}

describe("the samples taken inside each benchmark's timing loops", () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('records with the clock the counting perf stamps its samples with', () => {
        const options: ExecutionOptions = {timeoutMs: 10000};
        recordWithPerf(options, settings, '/tmp/home');
        const args = options.wrapperArgs!;
        expect(args.slice(args.indexOf('-k'), args.indexOf('-k') + 2)).toEqual(['-k', 'CLOCK_MONOTONIC']);
    });

    it('reads the thread, the time, the function and the object of each sample', () => {
        const text = [
            scriptLine(4321, '4018452.613080724', '[unknown]', '/usr/lib/x86_64-linux-gnu/libc.so.6'),
            scriptLine(4321, '4018452.613330001', 'mix(double)', '/tmp/home/bench'),
            scriptLine(4322, '4018452.613580000', `${SORT_LOOP}`, '/tmp/home/bench'),
            scriptLine(4321, '4018452.613830000', '[unknown]', '[unknown]'),
            // A path with brackets, and what a JIT compiler made, in a file that is gone.
            scriptLine(4321, '4018452.613835000', 'f(int)', '/tmp/home/lib (1).so+0x10'),
            scriptLine(4321, '4018452.613840000', '[unknown]', '/memfd:jit (deleted)+0x7'),
            '',
        ].join('\n');
        expect(parseFunctionSamples(text)).toEqual([
            {tid: '4321', timeNs: 4018452613080724, dso: 'libc.so.6', name: ''},
            {tid: '4321', timeNs: 4018452613330001, dso: 'bench', name: 'mix(double)'},
            {tid: '4322', timeNs: 4018452613580000, dso: 'bench', name: SORT_LOOP},
            {tid: '4321', timeNs: 4018452613830000, dso: '[unknown]', name: ''},
            {tid: '4321', timeNs: 4018452613835000, dso: 'lib (1).so', name: 'f(int)', offset: 16},
            {tid: '4321', timeNs: 4018452613840000, dso: 'memfd:jit (deleted)', name: '', offset: 7},
        ]);
        expect(parseFunctionSamples('')).toEqual([]);
        expect(parseFunctionSamples('not a sample\n')).toBeUndefined();
    });

    it('counts a sample for the benchmark whose timed span its thread was in, and leaves out the rest', () => {
        const spans = spansOf(['BM_A', [span(0, 10, 11)]], ['BM_B', [span(0, 20, 21), span(0, 22, 23)]]);
        const samples = [
            // Set-up before the first loop, and the gap between the second benchmark's two loops.
            ...samplesIn('7', 9, 10, 400, 'bench', 'setup()'),
            ...samplesIn('7', 10, 11, 300, 'bench', 'one()'),
            ...samplesIn('7', 10, 11, 100, 'libc.so.6', ''),
            ...samplesIn('7', 20, 21, 200, 'bench', 'two()'),
            ...samplesIn('7', 21, 22, 400, 'bench', 'setup()'),
            ...samplesIn('7', 22, 23, 200, 'bench', 'two()'),
            // Another thread, which no span is for.
            ...samplesIn('2', 10, 11, 50, 'bench', 'other()'),
        ];
        expect(splitByBenchmark(samples, spans, 'bench')).toEqual([
            {
                name: 'BM_A',
                samples: 400,
                functions: [
                    {dso: 'bench', name: 'one()', samples: 300, own: true},
                    {dso: 'libc.so.6', name: '', samples: 100, own: false},
                ],
            },
            {name: 'BM_B', samples: 400, functions: [{dso: 'bench', name: 'two()', samples: 400, own: true}]},
        ]);
    });

    it("tells apart the threads that had the same index, by when each benchmark's ran", () => {
        // Both benchmarks started a thread of their own for index 1.
        const spans = {
            threads: new Map([
                ['7', 0],
                ['8', 1],
                ['9', 1],
            ]),
            benchmarks: new Map([
                ['BM_A', [span(0, 10, 11), span(1, 10, 11)]],
                ['BM_B', [span(0, 20, 21), span(1, 20, 21)]],
            ]),
        };
        const samples = [
            ...samplesIn('7', 10, 11, 60, 'bench', 'a()'),
            ...samplesIn('8', 10, 11, 60, 'bench', 'a()'),
            ...samplesIn('7', 20, 21, 60, 'bench', 'b()'),
            // Mostly blocked, but what it did still counts.
            ...samplesIn('9', 20, 21, 2, 'bench', 'b()'),
        ];
        expect(splitByBenchmark(samples, spans, 'bench').map(({name, samples}) => [name, samples])).toEqual([
            ['BM_A', 120],
            ['BM_B', 62],
        ]);
    });

    it('lists the biggest function of a run that is spread over too many to list', () => {
        const spread = Array.from({length: 250}, (_, i) => samplesIn('7', 10, 11, 1, 'bench', `f${i}()`)).flat();
        const split = splitByBenchmark(spread, spansOf(['BM_One', [span(0, 10, 11)]]), 'bench');
        expect(split[0]).toMatchObject({samples: 250, functions: [{samples: 1}]});
        const rows = Array.from({length: 250}, (_, i): [number, string, string] => [1, 'bench', `f${i}()`]);
        const block = parsePerfReports(byObject([[250, 'bench']]), byFunction(rows), 'bench')!;
        expect(block.functions).toHaveLength(1);
        expect(parsePerfFunctions(JSON.stringify(block))?.samples).toBe(250);
    });

    it('has no table for a benchmark with too few samples, and lists no more rows than fit', () => {
        const spans = spansOf(['BM_Few', [span(0, 10, 11)]], ['BM_Many', [span(0, 20, 21)]]);
        const many = Array.from({length: 40}, (_, i) => samplesIn('7', 20, 21, 20, 'bench', `f${i}()`)).flat();
        const split = splitByBenchmark(
            [...samplesIn('7', 10, 11, MIN_BENCHMARK_SAMPLES - 1, 'bench', 'few()'), ...many],
            spans,
            'bench',
        );
        expect(split.map(entry => entry.name)).toEqual(['BM_Many']);
        expect(split[0].samples).toEqual(800);
        expect(split[0].functions).toHaveLength(MAX_BENCHMARK_ROWS);
    });

    const SCRIPT = [
        ...Array.from({length: 60}, (_, i) =>
            scriptLine(7, `10.${String(i + 1).padStart(9, '0')}`, 'one()', '/tmp/home/bench'),
        ),
        ...Array.from({length: 40}, (_, i) =>
            scriptLine(7, `10.5${String(i).padStart(8, '0')}`, '[unknown]', '/usr/lib/libc.so.6'),
        ),
        scriptLine(7, '12.000000000', 'teardown()', '/tmp/home/bench'),
        '',
    ].join('\n');
    const reply = (args: string[], script: Partial<UnprocessedExecResult> = {}): UnprocessedExecResult =>
        args[0] === 'script'
            ? {...ran, stdout: SCRIPT, ...script}
            : {...ran, stdout: args.includes('dso,sym') ? FUNCTIONS : OBJECTS};

    it('adds each benchmark that the counters found the timing loops of', async () => {
        const execute = vi.spyOn(exec, 'execute').mockImplementation(async (_command, args) => reply(args));
        const result = {okToCache: true} as CompilationResult;
        const spans = Promise.resolve(spansOf(['BM_One', [span(0, 10, 11)]]));
        await addPerfFunctions(result, '/tmp/home/bench', '/tmp/home', settings, 1500, spans);

        const script = execute.mock.calls.find(([, args]) => args[0] === 'script')!;
        expect(script[1]).toEqual([
            'script',
            '-i',
            path.join('/tmp/home', 'perf.data'),
            '--ns',
            '-F',
            'tid,time,ip,sym,dso,dsoff',
        ]);
        expect(script[2]).toMatchObject({customCwd: '/tmp/home', appHome: '/tmp/home', timeoutMs: 1500});
        expect(script[2]?.env).toMatchObject({PERF_CONFIG_NOGLOBAL: '1', PERF_CONFIG_NOSYSTEM: '1'});
        const block: PerfFunctionsBlock = JSON.parse(Buffer.from(result.artifacts![0].content, 'base64').toString());
        expect(block.benchmarks).toEqual([
            {
                name: 'BM_One',
                samples: 100,
                functions: [
                    {dso: 'bench', name: 'one()', samples: 60, own: true},
                    {dso: 'libc.so.6', name: '', samples: 40, own: false},
                ],
            },
        ]);
        expect(block.samples).toEqual(3069 + 11 + 4621 + 2399 + 438 + 11);
        expect(result.okToCache).toBe(true);
    });

    it('does not ask for the samples, or split them, without the counters', async () => {
        const execute = vi.spyOn(exec, 'execute').mockImplementation(async (_command, args) => reply(args));
        for (const spans of [undefined, Promise.resolve(undefined), Promise.resolve(spansOf())]) {
            const result = {okToCache: true} as CompilationResult;
            await addPerfFunctions(result, '/tmp/home/bench', '/tmp/home', settings, 1500, spans);
            const block: PerfFunctionsBlock = JSON.parse(
                Buffer.from(result.artifacts![0].content, 'base64').toString(),
            );
            expect(block.benchmarks).toBeUndefined();
            expect(block.splitMissing).toBeUndefined();
            expect(block.functions.length).toBeGreaterThan(0);
            expect(result.okToCache).toBe(true);
        }
        // Only where there may be spans is the list of samples asked for at all.
        expect(execute.mock.calls.filter(([, args]) => args[0] === 'script')).toHaveLength(2);
    });

    it('keeps the table of the whole run when the samples cannot be listed', async () => {
        const spans = () => Promise.resolve(spansOf(['BM_One', [span(0, 10, 11)]]));
        const cases: [Partial<UnprocessedExecResult> | Error, boolean][] = [
            // Too big to read is as big the next time, so that result is still worth caching.
            [{truncated: true}, true],
            [{timedOut: true, code: -1}, false],
            [{code: 255, stderr: 'incompatible file format'}, false],
            [{stdout: 'not what perf script prints\n'}, true],
            [new Error('spawn ENOENT'), false],
        ];
        for (const [script, cacheable] of cases) {
            vi.spyOn(exec, 'execute').mockImplementation(async (_command, args) => {
                if (args[0] === 'script' && script instanceof Error) throw script;
                return reply(args, script instanceof Error ? {} : script);
            });
            const result = {okToCache: true} as CompilationResult;
            await addPerfFunctions(result, '/tmp/home/bench', '/tmp/home', settings, 1500, spans());
            const block: PerfFunctionsBlock = JSON.parse(
                Buffer.from(result.artifacts![0].content, 'base64').toString(),
            );
            expect(block.benchmarks).toBeUndefined();
            expect(block.splitMissing).toBe(true);
            expect(block.functions[0]).toEqual({dso: 'libc.so.6', name: '', samples: 4274, own: false});
            expect(result.okToCache).toBe(cacheable);
            vi.restoreAllMocks();
        }
    });

    describe('with call stacks', () => {
        // The file's contents are loaded where they are in it.
        const program = Buffer.alloc(64 + 56);
        Buffer.from([0x7f, 0x45, 0x4c, 0x46, 2, 1]).copy(program);
        program.writeBigUInt64LE(64n, 32);
        program.writeUInt16LE(56, 54);
        program.writeUInt16LE(1, 56);
        program.writeUInt32LE(1, 64);
        program.writeBigUInt64LE(0x10000n, 64 + 32);
        let home: string;
        beforeEach(async () => {
            home = await fs.mkdtemp(path.join(os.tmpdir(), 'perf-functions-'));
            await fs.writeFile(path.join(home, 'bench'), program);
        });
        afterEach(() => fs.rm(home, {recursive: true}));

        const HARNESS = 'benchmark::internal::BenchmarkInstance::Run(long, int) const';
        const stackOf = (i: number) =>
            [
                `      7 10.${String(i + 1).padStart(9, '0')}: `,
                `\t            1100 inner() (/app/bench+0x1100)`,
                `\t            1205 BM_One(benchmark::State&) (/app/bench+0x1205)`,
                `\t            1305 ${HARNESS} (/app/bench+0x1305)`,
                `\t            1405 main (/app/bench+0x1405)`,
                '',
            ].join('\n');
        // Where the call in BM_One is, and in what: the next line is what runs once it has returned.
        const LINES: Record<string, string[]> = {
            '0x1100': ['_Z5innerv', '/app/example.cpp:5'],
            '0x1204': ['_ZN3lib4callEv', '/usr/include/lib.h:7', '_Z6BM_OneRN9benchmark5StateE', '/app/example.cpp:12'],
            '0x1205': ['_Z6BM_OneRN9benchmark5StateE', '/app/example.cpp:13'],
        };
        let lastResult: CompilationResult;
        const run = async (
            callGraph: string,
            cxxfilt: Partial<UnprocessedExecResult> = {},
            name = 'inner()',
            annotation: string | undefined = 'an annotation',
            file = 'bench',
        ) => {
            vi.spyOn(exec, 'execute').mockImplementation(async (command, args, options) => {
                const input = String(options.input ?? '').trim();
                if (command === settings.addr2linePath) {
                    const rows = input.split('\n').flatMap(at => [at, ...(LINES[at] ?? ['??', '??:0'])]);
                    return {...ran, stdout: rows.join('\n')};
                }
                if (command === settings.cxxfiltPath) {
                    const names: Record<string, string> = {_Z5innerv: 'inner()', _ZN3lib4callEv: 'lib::call()'};
                    return {
                        ...ran,
                        stdout: input.replace(/^_Z.*$/gm, mangled => names[mangled] ?? mangled),
                        ...cxxfilt,
                    };
                }
                if (args[0] === 'report') return reply(args);
                const stacks = Array.from({length: 60}, (_, i) => stackOf(i)).join('\n');
                const flat = Array.from({length: 60}, (_, i) =>
                    scriptLine(7, `10.${String(i + 1).padStart(9, '0')}`, 'inner()', '/app/bench+0x1100'),
                ).join('\n');
                return {...ran, stdout: (args.includes('-G') ? flat : stacks).replaceAll('inner()', name)};
            });
            const result = {okToCache: true} as CompilationResult;
            lastResult = result;
            await addPerfFunctions(
                result,
                `${home}/${file}`,
                home,
                {...settings, callGraph},
                1500,
                Promise.resolve(spansOf(['BM_One', [span(0, 10, 11)]])),
                Promise.resolve(annotation || undefined),
            );
            return JSON.parse(Buffer.from(result.artifacts![0].content, 'base64').toString()) as PerfFunctionsBlock;
        };
        // The path to the biggest leaf of a benchmark, with the line that each function is at.
        const pathOf = (block: PerfFunctionsBlock) =>
            block.benchmarks![0].stacks!.map(([, fn, line]) => [block.stackFunctions![fn].name, line]);

        it("follows a benchmark's calls by function, inlined ones included, and by line", async () => {
            const block = await run('fp');
            expect(pathOf(block)).toEqual([
                ['BM_One(benchmark::State&)', 12],
                ['lib::call()', 0],
                ['inner()', 5],
            ]);
            expect(block.benchmarks![0].lines).toEqual([
                {line: 5, samples: 60, total: 60},
                {line: 12, samples: 0, total: 60},
            ]);
            const total = (name: string) => block.benchmarks![0].functions.find(row => row.name === name)?.total;
            expect([total('inner()'), total('BM_One(benchmark::State&)')]).toEqual([60, 60]);
        });

        it("looks for the lines where a project's build put the program", async () => {
            await fs.mkdir(`${home}/build`);
            await fs.rename(`${home}/bench`, `${home}/build/bench`);
            await run('fp', {}, 'inner()', 'an annotation', 'build/bench');
            const lookup = vi.mocked(exec.execute).mock.calls.find(([command]) => command === settings.addr2linePath)!;
            expect(lookup[1].at(-1)).toBe(`${home}/build/bench`);
        });

        it("tells the samples at each of the annotation's instructions, and the line each is for", async () => {
            const annotation = [
                ' Percent | Source code & Disassembly of bench for cycles:u (60 samples, percent: local period)',
                '    0.00 :   1100:   div    ecx',
                '  100.00 :   1104:   mov    eax,ecx',
                '    0.00 :   1204:   call   1100 <inner()>',
                '    0.00 :   1205:   ret',
            ].join('\n');
            const block = await run('fp', {}, 'inner()', annotation);
            expect(block.instructionLines).toEqual([
                [0x1100, 5],
                [0x1104, 0],
                [0x1204, 12],
                [0x1205, 13],
            ]);
            // Where perf saw them, not moved back to what ran before.
            expect(block.benchmarks![0].instructions).toEqual([[0x1100, 60]]);
            expect(parsePerfFunctions(JSON.stringify(block))).toMatchObject({
                instructionLines: block.instructionLines,
                benchmarks: [{instructions: [[0x1100, 60]]}],
            });
            // One past the most that are looked up isn't on the line of the one before it.
            const filler = Array.from({length: 20_000}, (_, i) => `    0.00 :   ${(0x2000 + i).toString(16)}:   nop`);
            LINES['0x6e1f'] = ['main', '/app/example.cpp:20'];
            const last = await run('fp', {}, 'inner()', [...filler, '    0.00 :   6e20:   ret'].join('\n'));
            expect(last.instructionLines).toEqual([
                [0x6e1f, 20],
                [0x6e20, 0],
            ]);
            delete LINES['0x6e1f'];
            // Without an annotation there is nothing to put them beside.
            const without = await run('fp');
            expect(without.instructionLines).toBeUndefined();
            expect(without.benchmarks![0].instructions).toBeUndefined();
        });

        it('takes the address of a call as it is, unless it is where the call returns to', async () => {
            // Unwound with the debug information, the address is in the call already.
            expect(pathOf(await run('dwarf,1024'))).toEqual([
                ['BM_One(benchmark::State&)', 13],
                ['inner()', 5],
            ]);
        });

        it('knows the lines without an annotation, as of a run that spent its time in libraries', async () => {
            expect(pathOf(await run('fp', {}, 'inner()', ''))).toEqual(pathOf(await run('fp')));
        });

        it('leaves what comes after the reports only the time that is left', async () => {
            let now = 1000;
            vi.spyOn(Date, 'now').mockImplementation(() => (now += 100));
            await run('fp');
            const limits = vi
                .mocked(exec.execute)
                .mock.calls.filter(([command]) => [settings.addr2linePath, settings.cxxfiltPath].includes(command))
                .map(([, , options]) => options.timeoutMs!);
            expect(limits).toHaveLength(2);
            expect(limits[0]).toBeLessThan(1500);
            expect(limits[1]).toBeLessThan(limits[0]);
        });

        it('does not have the cache keep a result that there was too little time for', async () => {
            const caches = async (cxxfilt: Partial<UnprocessedExecResult>) => {
                await run('fp', cxxfilt);
                return lastResult.okToCache;
            };
            expect(await caches({})).toBe(true);
            // Failing in another way, it would the next time too.
            expect(await caches({code: 1})).toBe(true);
            expect(await caches({code: -1, timedOut: true})).toBe(false);

            // One that couldn't be started may well start the next time, unless it isn't there.
            const whole = vi.mocked(exec.execute).getMockImplementation()!;
            for (const tool of [settings.addr2linePath, settings.cxxfiltPath]) {
                for (const [code, cached] of [
                    ['EAGAIN', false],
                    ['ENOENT', true],
                ] as const) {
                    vi.mocked(exec.execute).mockImplementation(async (command, args, options) => {
                        if (command === tool) throw Object.assign(new Error('spawn'), {code});
                        return whole(command, args, options);
                    });
                    const result = {okToCache: true} as CompilationResult;
                    await addPerfFunctions(result, `${home}/bench`, home, {...settings, callGraph: 'fp'}, 1500);
                    expect(result.okToCache).toBe(cached);
                }
            }

            // Once the time is up, nothing more is started.
            let now = 1000;
            vi.spyOn(Date, 'now').mockImplementation(() => (now += 5000));
            vi.mocked(exec.execute).mockClear();
            expect(await caches({})).toBe(false);
            const commands = vi.mocked(exec.execute).mock.calls.map(([command]) => command);
            expect(commands).not.toContain(settings.addr2linePath);
        });

        it('keeps the stacks when the names cannot be demangled', async () => {
            expect(pathOf(await run('fp', {code: 1}))[1]).toEqual(['_ZN3lib4callEv', 0]);
        });

        it('says so when the stacks are too big to read', async () => {
            await run('fp');
            const whole = vi.mocked(exec.execute).getMockImplementation()!;
            vi.mocked(exec.execute).mockImplementation(async (command, args, options) => ({
                ...(await whole(command, args, options)),
                ...(args.includes('--no-inline') && args[0] === 'script' && {truncated: true}),
            }));
            const result = {okToCache: true} as CompilationResult;
            await addPerfFunctions(
                result,
                '/tmp/home/bench',
                '/tmp/home',
                {...settings, callGraph: 'fp'},
                1500,
                Promise.resolve(spansOf(['BM_One', [span(0, 10, 11)]])),
            );
            const block: PerfFunctionsBlock = JSON.parse(
                Buffer.from(result.artifacts![0].content, 'base64').toString(),
            );
            expect(block.stacksMissing).toBe(true);
            expect(block.stackFunctions).toBeUndefined();
            expect(block.splitMissing).toBeUndefined();
        });

        it('sends very long names without their middle', async () => {
            const block = await run('fp', {}, `f<${'x'.repeat(100000)}>()`);
            const names = [...block.stackFunctions!, ...block.functions, ...block.benchmarks![0].functions].map(
                ({name}) => name,
            );
            expect(names.filter(name => name.startsWith('f<x') && name.endsWith('x>()')).length).toBeGreaterThan(1);
            expect(Math.max(...names.map(name => name.length))).toBeLessThanOrEqual(1000);
        });
    });
});
