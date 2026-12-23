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

import type {PerfFunctionsBlock} from '../types/execution/perf-functions.interfaces.js';
import {type CallNode, mergeCalls, type StackFilter, stacksOf} from './benchmark-call-stacks.js';
import {frameOf, LEFT_OUT_LABEL, OWN_FILE, type StackFrame} from './benchmark-speedscope.js';

// A protocol buffers message. The fields' numbers are those of pprof's profile.proto:
// https://github.com/google/pprof/blob/main/proto/profile.proto
class Message {
    private readonly bytes: number[] = [];

    private varint(value: number): void {
        let rest = value;
        while (rest > 127) {
            this.bytes.push((rest % 128) + 128);
            rest = Math.floor(rest / 128);
        }
        this.bytes.push(rest);
    }

    private data(field: number, data: ArrayLike<number>): this {
        this.varint(field * 8 + 2);
        this.varint(data.length);
        for (let i = 0; i < data.length; i++) this.bytes.push(data[i]);
        return this;
    }

    number(field: number, value: number): this {
        this.varint(field * 8);
        this.varint(value);
        return this;
    }

    numbers(field: number, values: number[]): this {
        const packed = new Message();
        for (const value of values) packed.varint(value);
        return this.data(field, packed.bytes);
    }

    text(field: number, text: string): this {
        return this.data(field, new TextEncoder().encode(text));
    }

    message(field: number, message: Message): this {
        return this.data(field, message.bytes);
    }

    finish(): Uint8Array<ArrayBuffer> {
        return new Uint8Array(this.bytes);
    }
}

// Numbers what it is given, in the order it first sees it.
class Numbering {
    readonly keys: string[] = [];
    private readonly numbers = new Map<string, number>();

    constructor(private readonly first: number) {}

    of(key: string): number {
        let number = this.numbers.get(key);
        if (number === undefined) {
            number = this.first + this.keys.push(key) - 1;
            this.numbers.set(key, number);
        }
        return number;
    }
}

/**
 * The stacks of a benchmark, or of the whole run if undefined, with the filter, as a pprof profile of the samples. It
 * holds one set of stacks, so unlike a file for Speedscope it can't have those of the run and of each benchmark.
 */
export function pprofFile(
    block: PerfFunctionsBlock,
    shown: string | undefined,
    filter: StackFilter,
): Uint8Array<ArrayBuffer> | undefined {
    const stacks = stacksOf(block, shown, filter);
    if (!stacks || stacks.samples === 0) return undefined;
    const profile = new Message();
    const strings = new Numbering(0);
    // The format has the empty string first.
    strings.of('');
    const files = new Numbering(1);
    // As it has the program itself.
    files.of(OWN_FILE);
    // A function is its only location, as where in it the samples were isn't known.
    const functions = new Map<string, number>();
    const idOf = (frame: StackFrame): number => {
        const key = JSON.stringify([frame.name, frame.file]);
        let id = functions.get(key);
        if (id === undefined) {
            id = functions.size + 1;
            functions.set(key, id);
            const name = strings.of(frame.name);
            const made = new Message().number(1, id).number(2, name).number(3, name);
            const location = new Message().number(1, id);
            if (frame.file) location.number(2, files.of(frame.file));
            profile.message(5, made).message(4, location.message(4, new Message().number(1, id)));
        }
        return id;
    };
    // Where a stack ends is written first.
    const add = (stack: number[], samples: number) => {
        if (samples > 0) profile.message(2, new Message().numbers(1, stack).numbers(2, [samples]));
    };
    // Writes the calls from a stack, of which there are `samples` with the ones left out.
    const write = (calls: CallNode[], callers: number[], samples: number) => {
        let rest = samples;
        for (const {fn, samples: inCall, self, children} of mergeCalls(calls)) {
            const stack = [idOf(frameOf(stacks.functions[fn])), ...callers];
            add(stack, self);
            write(children, stack, inCall - self);
            rest -= inCall;
        }
        if (rest > 0) add([idOf({name: LEFT_OUT_LABEL}), ...callers], rest);
    };
    profile.message(1, new Message().number(1, strings.of('samples')).number(2, strings.of('count')));
    write(stacks.roots, [], stacks.samples);
    for (const file of files.keys) {
        // Marked as having its functions' names, so that pprof doesn't look for the file to get them from.
        profile.message(3, new Message().number(1, files.of(file)).number(5, strings.of(file)).number(7, 1));
    }
    for (const text of strings.keys) profile.text(6, text);
    return profile.finish();
}
