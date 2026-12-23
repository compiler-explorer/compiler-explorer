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

/** One row of where a run's samples were taken. */
export type PerfFunctionRow = {
    // The object the code is in, as perf names it: the program's own file, or a library such as libc.so.6.
    dso: string;
    // The function's demangled name. Empty for all the code in that object that perf has no name for, in one row.
    name: string;
    samples: number;
    // Whether the code is in the program's own binary, which is all that the annotation covers.
    own: boolean;
};

/** The samples taken in code from one line of the editor's source, including library code inlined into it. */
export type LineSamples = {line: number; samples: number};

/** Where a benchmark run's samples were taken, by function: the content of a perffunctions artifact. */
export type PerfFunctionsBlock = {
    // The event perf sampled, as it names it, e.g. cycles:u.
    event: string;
    // Every sample of the run, including those in rows too small to list.
    samples: number;
    // The biggest rows first.
    functions: PerfFunctionRow[];
    // By line of the source, where that is known. Code called from a line is not counted on it, so these add up to less
    // than all the samples.
    lines?: LineSamples[];
    // The same for each benchmark the samples could be told apart for, in the order they ran; absent if none could.
    benchmarks?: BenchmarkFunctions[];
};

/** Where the samples taken inside one benchmark's timing loops were, which leaves out its set-up. */
export type BenchmarkFunctions = {
    // Google Benchmark's run_name.
    name: string;
    samples: number;
    functions: PerfFunctionRow[];
    lines?: LineSamples[];
};
