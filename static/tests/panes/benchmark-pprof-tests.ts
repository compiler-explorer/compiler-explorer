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

import {gunzipSync} from 'node:zlib';

import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {pprofFile} from '../../../shared/benchmark-pprof.js';
import type {PerfFunctionsBlock} from '../../../types/execution/perf-functions.interfaces.js';
import {openInPerfetto} from '../../perfetto.js';
import {gzipped} from '../../utils.js';

const NONE = {focus: '', ignore: ''};
const MANY = 1_000_000;
const BLOCK: PerfFunctionsBlock = {
    event: 'cycles:u',
    samples: MANY + 100,
    functions: [],
    stackFunctions: [
        {dso: 'bench', name: 'BM_Größe', own: true},
        {dso: 'bench', name: 'std::sort', own: true, inlined: true},
        {dso: 'libc.so.6', name: '', own: false},
        {dso: '', name: '', own: false},
    ],
    // BM_Größe calls the sort from two lines, and a few functions too rare to be listed.
    stacks: [
        [-1, 0, 0, 80, 10],
        [0, 1, 40, 20, 20],
        [0, 1, 41, 30, 30],
        [0, 2, 0, 15, 15],
        [-1, 3, 0, MANY, MANY],
    ],
    benchmarks: [{name: 'BM_Größe', samples: 50, functions: [], stacks: [[-1, 0, 0, 50, 50]]}],
};

type Fields = Record<number, (number | Uint8Array)[]>;

function numbersIn(bytes: Uint8Array): number[] {
    const numbers: number[] = [];
    let value = 0;
    let scale = 1;
    for (const byte of bytes) {
        value += (byte & 127) * scale;
        scale *= 128;
        if (byte < 128) {
            numbers.push(value);
            value = 0;
            scale = 1;
        }
    }
    expect(scale).toBe(1);
    return numbers;
}

// The fields of a message, each of which is a number or bytes.
function fieldsOf(bytes: Uint8Array): Fields {
    const fields: Fields = {};
    let at = 0;
    const next = (): number => {
        const start = at;
        while (bytes[at] > 127) at++;
        return numbersIn(bytes.subarray(start, ++at))[0];
    };
    while (at < bytes.length) {
        const tag = next();
        expect([0, 2]).toContain(tag % 8);
        let value: number | Uint8Array = next();
        if (tag % 8 === 2) {
            const start = at;
            at += value;
            value = bytes.subarray(start, at);
        }
        (fields[Math.floor(tag / 8)] ??= []).push(value);
    }
    expect(at).toBe(bytes.length);
    return fields;
}

// The stacks as a reader of the format has them, with the samples and the file of the function each is in.
function read(file: Uint8Array | undefined): {type: string[]; stacks: Record<string, [number, string?]>} {
    const profile = fieldsOf(file!);
    const all = (field: number) => (profile[field] ?? []).map(entry => fieldsOf(entry as Uint8Array));
    const texts = profile[6].map(text => new TextDecoder().decode(text as Uint8Array));
    expect(texts[0]).toBe('');
    const byId = (field: number) => new Map(all(field).map(entry => [entry[1][0], entry]));
    const [mappings, locations, functions] = [byId(3), byId(4), byId(5)];
    for (const ids of [mappings, locations, functions]) expect(ids.has(0)).toBe(false);
    const stacks: Record<string, [number, string?]> = {};
    for (const sample of all(2)) {
        const ids = numbersIn(sample[1][0] as Uint8Array);
        const names = ids.map(id => {
            const line = fieldsOf(locations.get(id)![4][0] as Uint8Array);
            return texts[functions.get(line[1][0])![2][0] as number];
        });
        const mapping = locations.get(ids[0])![2]?.[0];
        const stack = names.reverse().join(' > ');
        expect(stacks[stack]).toBeUndefined();
        const [count, ...others] = numbersIn(sample[2][0] as Uint8Array);
        expect(others).toEqual([]);
        stacks[stack] = [count, mapping === undefined ? undefined : texts[mappings.get(mapping)![5][0] as number]];
    }
    expect(all(1)).toHaveLength(1);
    return {type: [1, 2].map(field => texts[all(1)[0][field][0] as number]), stacks};
}

describe('Call stacks as a pprof file', () => {
    it('keeps the samples of every stack, and names those that are not known', () => {
        expect(read(pprofFile(BLOCK, undefined, NONE))).toEqual({
            type: ['samples', 'count'],
            stacks: {
                BM_Größe: [10, 'This program'],
                'BM_Größe > std::sort (inlined)': [50, 'This program'],
                'BM_Größe > libc.so.6 (code with no symbol names)': [15, 'libc.so.6'],
                'BM_Größe > (rare calls, or filtered out)': [5, undefined],
                '(callers unknown)': [MANY, undefined],
                '(rare calls, or filtered out)': [20, undefined],
            },
        });
    });

    it('has the program as its first file, and no source files, which are not known', () => {
        const library: PerfFunctionsBlock = {
            ...BLOCK,
            stacks: [
                [-1, 2, 0, 60, 60],
                [-1, 0, 0, 40, 40],
            ],
        };
        const profile = fieldsOf(pprofFile(library, undefined, NONE)!);
        const texts = profile[6].map(text => new TextDecoder().decode(text as Uint8Array));
        const mappings = profile[3].map(entry => fieldsOf(entry as Uint8Array));
        expect(mappings.map(entry => [entry[1][0], texts[entry[5][0] as number]])).toEqual([
            [1, 'This program'],
            [2, 'libc.so.6'],
        ]);
        for (const made of profile[5]) expect(fieldsOf(made as Uint8Array)[4]).toBeUndefined();
    });

    it('has only the benchmark that is shown', () => {
        expect(read(pprofFile(BLOCK, 'BM_Größe', NONE)).stacks).toEqual({BM_Größe: [50, 'This program']});
    });

    it('applies the filter, and keeps the shares of all the samples', () => {
        expect(read(pprofFile(BLOCK, undefined, {focus: 'std::sort', ignore: ''})).stacks).toEqual({
            'BM_Größe > std::sort (inlined)': [50, 'This program'],
            '(rare calls, or filtered out)': [MANY + 50, undefined],
        });
    });

    it('is compressed for saving, as the format asks', async () => {
        const content = pprofFile(BLOCK, undefined, NONE)!;
        const saved = Buffer.from(await (await gzipped(content)).arrayBuffer());
        expect(new Uint8Array(gunzipSync(saved))).toEqual(content);
    });

    it('is not made without stacks', () => {
        const {stacks, stackFunctions, benchmarks, ...plain} = BLOCK;
        expect(pprofFile(plain, undefined, NONE)).toBeUndefined();
    });
});

describe('Opening a file in Perfetto', () => {
    const PERFETTO = 'https://ui.perfetto.dev';
    let listeners: ((event: object) => void)[];
    let tab: {closed: boolean; postMessage: ReturnType<typeof vi.fn>};
    const open = vi.fn();
    const answer = (event: object) => {
        for (const listener of [...listeners]) listener({source: tab, origin: PERFETTO, data: 'PONG', ...event});
    };

    beforeEach(() => {
        vi.useFakeTimers();
        listeners = [];
        tab = {closed: false, postMessage: vi.fn()};
        open.mockReset().mockReturnValue(tab);
        vi.stubGlobal('window', {
            open,
            addEventListener: (_: string, listener: (event: object) => void) => listeners.push(listener),
            removeEventListener: (_: string, listener: (event: object) => void) => {
                listeners = listeners.filter(entry => entry !== listener);
            },
        });
    });

    afterEach(() => {
        vi.unstubAllGlobals();
        vi.useRealTimers();
    });

    it('sends the file once, when the tab answers', () => {
        // Only the file is sent, not all of the memory it is in.
        expect(openInPerfetto('a.pb', new Uint8Array([0, 1, 2, 3, 4]).subarray(1, 4))).toBe(true);
        vi.advanceTimersByTime(1000);
        expect(new Set(tab.postMessage.mock.calls.map(call => call.join(' ')))).toEqual(new Set([`PING ${PERFETTO}`]));
        tab.postMessage.mockClear();
        answer({origin: 'https://example.com'});
        answer({source: {}});
        expect(tab.postMessage).not.toHaveBeenCalled();
        answer({});
        answer({});
        vi.advanceTimersByTime(1000);
        expect(tab.postMessage.mock.calls).toEqual([
            [{perfetto: {buffer: new Uint8Array([1, 2, 3]).buffer, title: 'a.pb', fileName: 'a.pb'}}, PERFETTO],
        ]);
        expect(vi.getTimerCount()).toBe(0);
    });

    it('stops asking when the tab is closed, or never answers', () => {
        openInPerfetto('a.pb', new Uint8Array(1));
        tab.closed = true;
        vi.advanceTimersByTime(1000);
        expect(tab.postMessage).not.toHaveBeenCalled();
        expect([vi.getTimerCount(), listeners.length]).toEqual([0, 0]);
        tab.closed = false;
        openInPerfetto('a.pb', new Uint8Array(1));
        vi.advanceTimersByTime(120_000);
        expect([vi.getTimerCount(), listeners.length]).toEqual([0, 0]);
    });

    it('says so when the tab is blocked', () => {
        open.mockReturnValue(null);
        expect(openInPerfetto('a.pb', new Uint8Array(1))).toBe(false);
        expect([vi.getTimerCount(), listeners.length]).toEqual([0, 0]);
    });
});
