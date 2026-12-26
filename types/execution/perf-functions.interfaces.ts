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
    // With what it called, where the stacks are known. A function that only calls others has no samples of its own.
    total?: number;
};

/** The samples taken in code from one line of the editor's source, including library code inlined into it. */
export type LineSamples = {
    line: number;
    samples: number;
    // With the functions called from the line, where the stacks are known.
    total?: number;
};

/** A function in the call stacks. With neither a name nor an object it stands for callers that aren't known. */
export type StackFunction = {
    dso: string;
    name: string;
    own: boolean;
    // Inlined into its caller, so it is not a function of its own in the binary.
    inlined?: boolean;
};

/**
 * One node of a tree of call stacks, whose nodes are listed with each caller before what it calls: the index of the
 * caller's node (-1 for none), the index of the function, the line of the editor's source its code is on (0 if on none),
 * the samples with this node in their stack, and those of them in its own code. Nodes with few samples are left out, so
 * a node can have more samples than it and those under it account for.
 */
export type StackNode = [caller: number, fn: number, line: number, samples: number, self: number];

/** What the stacks add to a run or a benchmark. */
type FromStacks = {
    // Samples with a line of the source somewhere in their stack.
    covered?: number;
    // Samples that the user's filter keeps, if there is one, and those it can't look into.
    kept?: number;
    unclear?: number;
};

/** Where a benchmark run's samples were taken, by function: the content of a perffunctions artifact. */
export type PerfFunctionsBlock = FromStacks & {
    // The event perf sampled, as it names it, e.g. cycles:u.
    event: string;
    // Every sample of the run, including those in rows too small to list.
    samples: number;
    // The biggest rows first.
    functions: PerfFunctionRow[];
    // By line of the source, where that is known. Code called from a line is not counted on it, so these add up to less
    // than all the samples.
    lines?: LineSamples[];
    // The line of each instruction in perf's annotation, or 0, only where it is another than that of the one before.
    instructionLines?: [address: number, line: number][];
    // The same for each benchmark the samples could be told apart for, in the order they ran; absent if none could.
    benchmarks?: BenchmarkFunctions[];
    // The call stacks, where the host records them, and the functions in them and in the benchmarks' stacks.
    stacks?: StackNode[];
    stackFunctions?: StackFunction[];
    // The host records them, but this run's could not be read, most likely because it took too many samples.
    stacksMissing?: boolean;
    // The same for the samples one by one, without which there are no benchmarks and no lines.
    splitMissing?: boolean;
};

/** Where the samples taken inside one benchmark's timing loops were, which leaves out its set-up. */
export type BenchmarkFunctions = FromStacks & {
    // Google Benchmark's run_name.
    name: string;
    samples: number;
    functions: PerfFunctionRow[];
    lines?: LineSamples[];
    // The samples at each instruction that is in perf's annotation, if there aren't too many of them.
    instructions?: [address: number, samples: number][];
    stacks?: StackNode[];
};
