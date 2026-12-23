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

import {constants} from 'node:fs';
import * as fs from 'node:fs/promises';
import path from 'node:path';

import type {LineSamples} from '../../types/execution/perf-functions.interfaces.js';
import * as exec from '../exec.js';
import {logger} from '../logger.js';
import type {PerfSettings} from './perf.js';

// Finds the source line each sample in the program's own binary belongs to, from the binary's debug information.

const MAX_LINES_OUTPUT = 8 * 1024 * 1024;

// The name Compiler Explorer gives the editor's source when it compiles it.
const MAIN_SOURCE = /(?:^|\/)example\.[^/]+$/;

type Segment = {offset: number; address: number; size: number};

const ELF64_LE = Buffer.from([0x7f, 0x45, 0x4c, 0x46, 2, 1]);
const PT_LOAD = 1;

/**
 * Where a 64-bit little-endian ELF file's contents are loaded, from its first bytes. perf gives a sample's offset in
 * the file, and addr2line wants its address, which differ where the linker lays the two out differently, as lld does.
 */
export function parseSegments(head: Buffer): Segment[] | undefined {
    if (head.length < 64 || !head.subarray(0, ELF64_LE.length).equals(ELF64_LE)) return undefined;
    const table = Number(head.readBigUInt64LE(32));
    const entrySize = head.readUInt16LE(54);
    const entries = head.readUInt16LE(56);
    if (entrySize < 56 || table + entrySize * entries > head.length) return undefined;
    const segments: Segment[] = [];
    for (let i = 0; i < entries; i++) {
        const entry = head.subarray(table + i * entrySize);
        if (entry.readUInt32LE(0) !== PT_LOAD) continue;
        segments.push({
            offset: Number(entry.readBigUInt64LE(8)),
            address: Number(entry.readBigUInt64LE(16)),
            size: Number(entry.readBigUInt64LE(32)),
        });
    }
    return segments;
}

async function readSegments(executable: string): Promise<Segment[] | undefined> {
    // The program has run since the file was made, and could have put a link in its place.
    const file = await fs.open(executable, constants.O_RDONLY | constants.O_NOFOLLOW);
    try {
        const {buffer, bytesRead} = await file.read(Buffer.alloc(16 * 1024), 0, 16 * 1024, 0);
        return parseSegments(buffer.subarray(0, bytesRead));
    } finally {
        await file.close();
    }
}

/**
 * Reads the output of `addr2line -a -i`: each address, then the line it is on, then the lines it was inlined into,
 * outwards. The line of an address is the first of those in the editor's source, so that the time spent in a library
 * template inlined into the program is the time of the line that used it.
 */
export function parseSourceLines(text: string): Map<number, number> {
    const lines = new Map<number, number>();
    let address: number | undefined;
    for (const row of text.split(/\r?\n/)) {
        if (/^0x[0-9a-f]+$/.test(row)) {
            address = Number(row);
            continue;
        }
        // `/app/example.cpp:29 (discriminator 3)`, with ? for a line that isn't known and 0 for code of no line.
        const match = /^(.*):(\d+)(?: \(discriminator \d+\))?$/.exec(row);
        if (address === undefined || !match || !MAIN_SOURCE.test(match[1]) || match[2] === '0') continue;
        lines.set(address, Number(match[2]));
        address = undefined;
    }
    return lines;
}

// `   71.20 :   caa0:   add    rsi,0x4`, and the address a jump goes to: `jne    ca80 <f()+0x120>`.
const INSTRUCTION = /^\s*(\d+\.\d+)\s+:\s+([0-9a-f]+):\s+(\S.*)$/;
const JUMP = /^(j\w+)\s+(?:0x)?([0-9a-f]+)\b/;
// Nothing runs on from these into the next instruction.
const NO_FALL_THROUGH = /^(?:jmp|ret|ud2|hlt)\b/;
// Between two pieces of code, to have the second start at a round address.
const PADDING = /^(?:(?:data16|cs)\s+)*(?:nop\w*|int3)\b|^xchg\s+ax,ax$/;
// How far back to look for samples, to tell whether an instruction is in code that is run a lot.
const HEAT_WINDOW = 8;

/**
 * For each instruction in perf's annotation, the one that most likely ran before it. A sample names the instruction
 * the program would go on with, but the time went on the one before, which it had to wait for: the add after a square
 * root gets the square root's samples. That is the instruction above, or a jump to this one, such as the one at the
 * end of a loop for the loop's first instruction. With several, it is the one whose own code has the most samples.
 */
export function precedingInstructions(annotation: string): Map<number, number> {
    const preceding = new Map<number, number>();
    type Instruction = {address: number; percent: number; text: string};
    const resolve = (code: Instruction[]) => {
        const indexOf = new Map(code.map((instruction, i) => [instruction.address, i]));
        const before = code.map((_, i): number[] => (i > 0 && !NO_FALL_THROUGH.test(code[i - 1].text) ? [i - 1] : []));
        code.forEach(({text}, i) => {
            const target = indexOf.get(Number.parseInt(JUMP.exec(text)?.[2] ?? '', 16));
            if (target !== undefined) before[target].push(i);
        });
        // Padding that nothing runs into runs into nothing.
        code.forEach(({text}, i) => {
            if (before[i].length === 0 && PADDING.test(text) && before[i + 1]?.[0] === i) before[i + 1].shift();
        });
        const heatOf = (i: number) =>
            Math.max(...code.slice(Math.max(0, i - HEAT_WINDOW + 1), i + 1).map(instruction => instruction.percent));
        before.forEach((candidates, i) => {
            if (candidates.length === 0) return;
            const hottest = candidates.reduce((best, candidate) =>
                heatOf(candidate) > heatOf(best) ? candidate : best,
            );
            preceding.set(code[i].address, code[hottest].address);
        });
    };
    let code: Instruction[] = [];
    for (const row of annotation.split(/\r?\n/)) {
        // Each function starts with a header.
        if (/^\s*Percent\s*\|/.test(row)) {
            resolve(code);
            code = [];
            continue;
        }
        const match = INSTRUCTION.exec(row);
        if (match) code.push({percent: Number(match[1]), address: Number.parseInt(match[2], 16), text: match[3]});
    }
    resolve(code);
    return preceding;
}

/** The line of the editor's source for each of these offsets in the program's binary that has one. */
export async function sourceLinesOf(
    offsets: Iterable<number>,
    annotation: string,
    executable: string,
    homeDir: string,
    perf: PerfSettings,
    timeoutMs: number,
): Promise<Map<number, number> | undefined> {
    try {
        const segments = await readSegments(executable);
        if (!segments) return undefined;
        const preceding = precedingInstructions(annotation);
        const addresses = new Map<number, number>();
        for (const offset of new Set(offsets)) {
            const segment = segments.find(s => offset >= s.offset && offset < s.offset + s.size);
            if (!segment) continue;
            const address = segment.address + offset - segment.offset;
            addresses.set(offset, preceding.get(address) ?? address);
        }
        if (addresses.size === 0) return undefined;
        const found = await exec.execute(
            perf.addr2linePath,
            ['-a', '-i', '-e', path.join(homeDir, path.basename(executable))],
            {
                customCwd: homeDir,
                appHome: homeDir,
                timeoutMs,
                maxOutput: MAX_LINES_OUTPUT,
                input: [...addresses.values()].map(address => `0x${address.toString(16)}\n`).join(''),
            },
        );
        if (found.code !== 0 || found.timedOut || found.truncated) {
            logger.warn(`addr2line failed with code ${found.code}: ${found.stderr.trim()}`);
            return undefined;
        }
        const lines = parseSourceLines(found.stdout);
        const byOffset = new Map<number, number>();
        for (const [offset, address] of addresses) {
            const line = lines.get(address);
            if (line !== undefined) byOffset.set(offset, line);
        }
        return byOffset;
    } catch (e) {
        // The functions are still good, so they go back without the lines.
        logger.warn('Could not find the source lines of the samples:', e);
        return undefined;
    }
}

/** Samples by line, in line order. */
export function lineSamples(counts: ReadonlyMap<number, number>): LineSamples[] {
    return [...counts].map(([line, samples]) => ({line, samples})).sort((a, b) => a.line - b.line);
}
