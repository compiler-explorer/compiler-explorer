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
            current = {name: section[1].trim(), lines: []};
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
            if (!current.name) current.name = LABEL.exec(kept)?.[1] ?? '';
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
export function describePerfFunction(fn: PerfFunction): string {
    return fn.samples === undefined ? fn.name : `${fn.name} (${fn.samples.toLocaleString('en-US')} samples)`;
}

/**
 * Which function to show: the one that was picked, if it has samples, or else the one with the most. Two functions can
 * have the same name, so the one at the index it had stays if that is what it is called.
 */
export function functionOnShow(functions: PerfFunction[], index: number, picked: string | undefined): number {
    const isPicked = (fn?: PerfFunction) => picked !== undefined && fn?.name === picked && fn.samples !== 0;
    if (isPicked(functions[index])) return index;
    const at = functions.findIndex(isPicked);
    if (at >= 0) return at;
    const samplesOf = (i: number) => functions[i].samples ?? 0;
    return functions.reduce((best, _, i) => (samplesOf(i) > samplesOf(best) ? i : best), 0);
}
