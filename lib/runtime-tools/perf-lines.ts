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

const MAX_LINES_OUTPUT = 32 * 1024 * 1024;
// The instructions whose lines are looked up, those of the biggest functions first.
const MAX_LISTED = 20_000;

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

/** A function inlined at an address, or the one the address is in, and its line if that is in the editor's source. */
export type InlinedFrame = {name: string; line?: number};

/**
 * Reads the output of `addr2line -a -i -f`: each address, then a pair of rows, the function and the line, for each
 * function inlined there, from the innermost out to the one the address is in.
 */
export function parseInlinedFrames(text: string): Map<number, InlinedFrame[]> {
    const found = new Map<number, InlinedFrame[]>();
    let frames: InlinedFrame[] = [];
    let name: string | undefined;
    for (const row of text.split(/\r?\n/)) {
        if (/^0x[0-9a-f]+$/.test(row)) {
            frames = [];
            name = undefined;
            found.set(Number(row), frames);
        } else if (name === undefined) {
            name = row;
        } else {
            // `/app/example.cpp:29 (discriminator 3)`, with ? for a line that isn't known and 0 for code of no line.
            const match = /^(.*):(\d+)(?: \(discriminator \d+\))?$/.exec(row);
            const known = match && MAIN_SOURCE.test(match[1]) && match[2] !== '0';
            frames.push({name, ...(known && {line: Number(match[2])})});
            name = undefined;
        }
    }
    return found;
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

function listedAddresses(annotation: string): number[] {
    return annotation.split(/\r?\n/).flatMap(row => {
        const match = INSTRUCTION.exec(row);
        return match ? [Number.parseInt(match[2], 16)] : [];
    });
}

/** The line of the editor's source that the code at an address is for: the innermost, so library code counts for its user. */
export function sourceLineOf(frames: InlinedFrame[] | undefined): number | undefined {
    return frames?.find(frame => frame.line !== undefined)?.line;
}

export type CodeAtOffsets = {
    // For offsets that samples were taken at, which are moved back to the instruction that ran before.
    running: Map<number, InlinedFrame[]>;
    // For offsets of calls.
    calls: Map<number, InlinedFrame[]>;
    // The addresses of the offsets that samples were taken at, of instructions in perf's annotation.
    listed: Map<number, number>;
    // The line of each instruction there, by address, only where it is another than that of the one before.
    instructionLines: [address: number, line: number][];
};

/** When the time for all of it runs out, as Date.now() tells it, and what to do if it does. */
export type TimeLimit = {endsAt: number; onTimeout: () => void};

/** Demangles the frames' names. They stay as they are if that fails. */
async function demangle(
    frames: Iterable<InlinedFrame[]>,
    homeDir: string,
    perf: PerfSettings,
    limit: TimeLimit,
): Promise<void> {
    const named = [...frames].flat();
    const mangled = [...new Set(named.map(({name}) => name))].filter(name => name.startsWith('_Z'));
    if (mangled.length === 0) return;
    const timeoutMs = limit.endsAt - Date.now();
    if (timeoutMs <= 0) return limit.onTimeout();
    try {
        const found = await exec.execute(perf.cxxfiltPath, [], {
            customCwd: homeDir,
            appHome: homeDir,
            timeoutMs,
            maxOutput: MAX_LINES_OUTPUT,
            input: mangled.map(name => `${name}\n`).join(''),
        });
        const names = found.stdout.split(/\r?\n/);
        if (found.code !== 0 || found.timedOut || found.truncated || names.length < mangled.length) {
            logger.warn(`c++filt failed with code ${found.code}: ${found.stderr.trim()}`);
            if (found.timedOut) limit.onTimeout();
            return;
        }
        const nameOf = new Map(mangled.map((name, i) => [name, names[i]]));
        for (const frame of named) frame.name = nameOf.get(frame.name) ?? frame.name;
    } catch (e) {
        logger.warn('Could not demangle the names of inlined functions:', e);
        if (couldStartLater(e)) limit.onTimeout();
    }
}

// A tool that can't be started may well start the next time, unless it isn't there.
function couldStartLater(error: unknown): boolean {
    return (error as NodeJS.ErrnoException | undefined)?.code !== 'ENOENT';
}

/** What the debug information says about offsets in the program's own binary, or undefined if that can't be read. */
export async function codeAtOffsets(
    offsets: {running: Iterable<number>; calls: Iterable<number>},
    annotation: string,
    executable: string,
    homeDir: string,
    perf: PerfSettings,
    limit: TimeLimit,
): Promise<CodeAtOffsets | undefined> {
    try {
        const segments = await readSegments(executable);
        if (!segments) return undefined;
        const preceding = precedingInstructions(annotation);
        const addressesOf = (from: Iterable<number>, addressFor: (address: number) => number) => {
            const addresses = new Map<number, number>();
            for (const offset of new Set(from)) {
                const segment = segments.find(s => offset >= s.offset && offset < s.offset + s.size);
                if (segment) addresses.set(offset, addressFor(segment.address + offset - segment.offset));
            }
            return addresses;
        };
        const running = addressesOf(offsets.running, address => preceding.get(address) ?? address);
        const listing = new Set(listedAddresses(annotation));
        const listed = new Map(
            [...addressesOf(offsets.running, address => address)].filter(([, address]) => listing.has(address)),
        );
        // Unwinding with the debug information, perf gives an address inside the call. From frame pointers it gives where
        // the call returns to, which can be on another line or in other inlined code.
        const returns = perf.callGraph.startsWith('fp');
        const calls = addressesOf(offsets.calls, address => (returns ? address - 1 : address));
        const wanted = new Set([...running.values(), ...calls.values()]);
        if (wanted.size === 0) return undefined;
        for (const address of [...listing].slice(0, MAX_LISTED)) wanted.add(address);
        // The instructions can be told apart by address without any of what follows.
        const withoutLines = {running: new Map(), calls: new Map(), listed, instructionLines: []};
        const timeoutMs = limit.endsAt - Date.now();
        if (timeoutMs <= 0) {
            limit.onTimeout();
            return withoutLines;
        }
        const looksUp = exec.execute(
            perf.addr2linePath,
            ['-a', '-i', '-f', '-e', path.join(homeDir, path.basename(executable))],
            {
                customCwd: homeDir,
                appHome: homeDir,
                timeoutMs,
                maxOutput: MAX_LINES_OUTPUT,
                input: [...wanted].map(address => `0x${address.toString(16)}\n`).join(''),
            },
        );
        const found = await looksUp.catch(e => {
            logger.warn('Could not run addr2line:', e);
            if (couldStartLater(e)) limit.onTimeout();
        });
        if (!found) return withoutLines;
        if (found.code !== 0 || found.timedOut || found.truncated) {
            logger.warn(`addr2line failed with code ${found.code}: ${found.stderr.trim()}`);
            if (found.timedOut) limit.onTimeout();
            return withoutLines;
        }
        const frames = parseInlinedFrames(found.stdout);
        // Not by addr2line itself: LLVM's can't demangle all of GCC's names, and spells the rest unlike perf.
        await demangle(frames.values(), homeDir, perf, limit);
        const byOffset = (addresses: Map<number, number>) =>
            new Map(
                [...addresses].flatMap(([offset, address]) => {
                    const at = frames.get(address);
                    return at ? [[offset, at] as const] : [];
                }),
            );
        const instructionLines: CodeAtOffsets['instructionLines'] = [];
        // All that are listed, as one that wasn't looked up isn't on the line of the one before.
        for (const address of [...listing].sort((a, b) => a - b)) {
            const line = sourceLineOf(frames.get(address)) ?? 0;
            if (line !== (instructionLines.at(-1)?.[1] ?? 0)) instructionLines.push([address, line]);
        }
        return {running: byOffset(running), calls: byOffset(calls), listed, instructionLines};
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
