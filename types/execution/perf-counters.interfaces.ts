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

// What the server adds to the Google Benchmark JSON (as `ce_perf_counters`) when it counted hardware events during a run.

export type PerfCounterInfo = {
    id: string;
    name: string;
    description: string;
};

// Why a run, or one benchmark in it, has no counts. The client shows these as given, so the names are part of the data.
export type RunUnavailableReason = 'not-counted' | 'unmatched' | 'interleaved' | 'failed';
export type BenchmarkUnavailableReason = 'too-short' | 'timing-unclear';

export type BenchmarkCounts = {
    // CPU time, in ns, that the counts were taken over.
    cpuNs: number;
    // Counted CPU time as a fraction of the wall time of the same slices: below 1 when the counters were multiplexed.
    activeFraction: number;
    approximate: boolean;
    // Event counts by counter id, over all of the benchmark's timed loops.
    counts: Record<string, number>;
};

export type PerfCountersBlock = {
    counters: PerfCounterInfo[];
    // Keyed by Google Benchmark's run_name. Absent when the whole run is unavailable.
    benchmarks?: Record<string, BenchmarkCounts | {unavailable: BenchmarkUnavailableReason}>;
    unavailable?: RunUnavailableReason;
};
