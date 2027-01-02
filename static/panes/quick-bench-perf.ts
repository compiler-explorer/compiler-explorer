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

// Quick Bench recorded each run with `perf record` and kept `perf annotate --stdio` output for every benchmark function,
// one after another, each under a `----------- <name>` line. Compiler Explorer's own runs return perf's output as it
// is, where each function starts at its `Percent |` header and is named by its label. This reads either for the
// benchmark pane's read-only view of the annotation.

import {cappedName} from '../../shared/benchmark-call-stacks.js';

export type PerfLine = {
    text: string;
    // Instruction lines only: the address as perf printed it (hex, no 0x) and the share of the function's samples.
    address?: string;
    percent?: number;
};

export type PerfFunction = {
    name: string;
    samples?: number;
    event?: string;
    lines: PerfLine[];
    // Index into lines of the instruction with the most samples, if any has some.
    hottest?: number;
};

const SECTION = /^-{11} (.+)$/;
const HEADER = /^\s*Percent\s*\|.* for (\S+) \((\d+) samples/;
const INSTRUCTION = /^\s*(\d+(?:\.\d+)?)\s*:\s*([0-9a-f]+):\s*(.*)$/;
const OTHER = /^\s*:\s?(.*)$/;
// The function's label in the disassembly: `0000000000013840 <BM_LocalStatic(benchmark::State&)>:` from objdump, or
// `0x409370 <StrCat(benchmark::State&)>:` from the disassembler built into newer perfs.
const LABEL = /^(?:0x)?[0-9a-f]+ <(.+)>:$/;
// perf prefixes some of its own lines with a short line number, which means nothing to a reader. A label starts with a
// 16-digit address, which this mustn't take for one.
const NUMBERED = /^\d{1,6}\s+(?=\S)/;

function otherLine(text: string): string | undefined {
    const trimmed = text.trim().replace(NUMBERED, '');
    if (trimmed === '' || /^Disassembly of section /.test(trimmed)) return undefined;
    // The name objdump prints again under the function's label, e.g. `_ZL5nexusRN9benchmark5StateE():` or
    // `BM_LocalStatic(benchmark::State&):`. The label itself, `0000000000013840 <BM_LocalStatic(...)>:`, stays.
    if (/\):$/.test(trimmed)) return undefined;
    return trimmed;
}

/** Splits a perf annotation into its functions. Functions with no lines are left out. */
export function parsePerfAnnotation(text: string): PerfFunction[] {
    const functions: PerfFunction[] = [];
    let current: PerfFunction | undefined;
    for (const raw of text.split(/\r?\n/)) {
        const section = SECTION.exec(raw);
        if (section) {
            current = {name: cappedName(section[1].trim()), lines: []};
            functions.push(current);
            continue;
        }
        const header = HEADER.exec(raw);
        if (header) {
            // Quick Bench's header follows its own section line; any other header starts a function of its own.
            if (!current || current.samples !== undefined || current.lines.length > 0) {
                current = {name: '', lines: []};
                functions.push(current);
            }
            current.event = header[1];
            current.samples = Number(header[2]);
            continue;
        }
        if (!current) continue;
        const instruction = INSTRUCTION.exec(raw);
        if (instruction) {
            const percent = Number(instruction[1]);
            const index = current.lines.length;
            current.lines.push({address: instruction[2], percent, text: instruction[3].replace(/\s+$/, '')});
            const best = current.hottest === undefined ? 0 : (current.lines[current.hottest].percent ?? 0);
            if (percent > best) current.hottest = index;
            continue;
        }
        const other = OTHER.exec(raw);
        if (other) {
            const kept = otherLine(other[1]);
            if (kept === undefined) continue;
            if (!current.name) current.name = cappedName(LABEL.exec(kept)?.[1] ?? '');
            current.lines.push({text: kept});
        }
        // Anything else is the header's rule of dashes, or something perf added that isn't worth showing.
    }
    return functions.filter(f => f.lines.some(line => line.address !== undefined));
}

/** How hot a line is, from 0 (no samples) to 5, for colouring it. */
export function heatLevel(percent: number | undefined): number {
    if (!percent || percent <= 0) return 0;
    if (percent < 1) return 1;
    if (percent < 5) return 2;
    if (percent < 10) return 3;
    if (percent < 20) return 4;
    return 5;
}

/** The percentage as Quick Bench showed it, padded to a fixed width; blank for a line with no samples. */
export function formatPercent(percent: number | undefined, width = 7): string {
    const text = percent && percent > 0 ? `${percent.toFixed(2)}%` : '';
    return text.padStart(width);
}

/** The label for a function in the picker: its name and how many samples perf took in it. */
export function describePerfFunction(fn: PerfFunction, label = fn.name, of = ''): string {
    return fn.samples === undefined ? label : `${label} (${fn.samples.toLocaleString('en-US')} samples${of})`;
}

/**
 * The functions with only the samples that one benchmark took at their instructions, by address, and shares of those.
 * They stay where they were in the list, and one without any has 0 samples.
 */
export function inBenchmark(
    functions: PerfFunction[],
    instructions: [address: number, samples: number][],
): PerfFunction[] {
    const samplesAt = new Map(instructions);
    return functions.map(fn => {
        const counts = fn.lines.map(({address}) =>
            address === undefined ? 0 : (samplesAt.get(Number.parseInt(address, 16)) ?? 0),
        );
        const samples = counts.reduce((sum, count) => sum + count, 0);
        const most = Math.max(...counts);
        return {
            ...fn,
            samples,
            lines: fn.lines.map((line, i) =>
                line.address === undefined ? line : {...line, percent: samples && (100 * counts[i]) / samples},
            ),
            hottest: most > 0 ? counts.indexOf(most) : undefined,
        };
    });
}

/** The line of the source that an instruction is for, by the server's list of where that changes. */
export function lineOfInstruction(lines: [address: number, line: number][], address: string): number | undefined {
    const at = Number.parseInt(address, 16);
    let [low, high] = [0, lines.length];
    while (low < high) {
        const middle = (low + high) >> 1;
        if (lines[middle][0] <= at) low = middle + 1;
        else high = middle;
    }
    return lines[low - 1]?.[1] || undefined;
}

/**
 * Which function to show: the one that was picked, if it has samples, or else the one with the most. Two functions can
 * have the same name, so the one at the index it had stays if that is what it is called. One that was picked among these
 * very functions needs no samples: what another benchmark calls can be why this one is faster.
 */
export function functionOnShow(
    functions: PerfFunction[],
    index: number,
    picked: string | undefined,
    pickedHere = false,
): number {
    const isCalled = (fn?: PerfFunction) => picked !== undefined && fn?.name === picked;
    const isPicked = (fn?: PerfFunction) => isCalled(fn) && fn?.samples !== 0;
    if (isPicked(functions[index]) || (pickedHere && isCalled(functions[index]))) return index;
    const at = functions.findIndex(isPicked);
    if (at >= 0) return at;
    const unsampled = pickedHere ? functions.findIndex(isCalled) : -1;
    if (unsampled >= 0) return unsampled;
    const samplesOf = (i: number) => functions[i].samples ?? 0;
    return functions.reduce((best, _, i) => (samplesOf(i) > samplesOf(best) ? i : best), 0);
}
