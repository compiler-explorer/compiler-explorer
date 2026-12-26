// Copyright (c) 2025, Compiler Explorer Authors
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
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

import type {Pass} from '../../types/compilation/opt-pipeline-output.interfaces.js';
import type {ResultLine} from '../../types/resultline/resultline.interfaces.js';
import {assert} from '../assert.js';

/** The IR a compiler printed just before or just after it ran a pass. */
export type PassDump = {
    passName: string;
    when: 'before' | 'after';
    lines: ResultLine[];
    /** Whether this is LLVM's machine IR. */
    machine?: boolean;
};

function isBlank(line: ResultLine) {
    return line.text.trim() === '';
}

/** Adds a line to a dump, unless it's a blank line at the start or straight after another blank line. */
export function addDumpLine(lines: ResultLine[], line: ResultLine) {
    const previous = lines.at(-1);
    if (isBlank(line) && (!previous || isBlank(previous))) return;
    lines.push(line);
}

/** Reads LLVM's and MLIR's `IR Dump Before SomePass` headers. */
export function parseIrDumpHeader(header: string): Pick<PassDump, 'passName' | 'when'> {
    const match = header.match(/^IR Dump (Before|After) (.*)$/);
    assert(match, 'Unexpected pass header', header);
    return {passName: match[2], when: match[1] === 'Before' ? 'before' : 'after'};
}

/** LLVM and MLIR may add ` (invalidated)` to the name of the pass in the dump after it. */
export function withoutInvalidated(passName: string): string {
    return passName.replace(/ \(invalidated\)$/, '');
}

export function makePass(name: string, before: ResultLine[], after: ResultLine[], machine = false): Pass {
    const irChanged = before.length !== after.length || before.some((line, i) => line.text !== after[i].text);
    return {name, machine, before, after, irChanged};
}

/**
 * Pairs the dump before each pass with the dump after it, which must directly follow. A pass may have only one of the
 * two: LLVM's "Delete dead loops" sometimes has no dump after it.
 */
export function pairPassDumps(dumps: PassDump[]): Pass[] {
    const passes: Pass[] = [];
    for (let i = 0; i < dumps.length; i++) {
        const dump = dumps[i];
        const {passName, machine = false} = dump;
        let before: ResultLine[] = [];
        let after: ResultLine[] = [];
        if (dump.when === 'after') {
            after = dump.lines;
        } else {
            before = dump.lines;
            const nextDump = dumps[i + 1];
            if (nextDump?.when === 'after') {
                assert(
                    passName === withoutInvalidated(nextDump.passName),
                    'Dumps of different passes',
                    passName,
                    nextDump.passName,
                );
                assert(dump.machine === nextDump.machine);
                after = nextDump.lines;
                i++;
            }
        }

        // The first machine pass outputs the same MIR before and after,
        // making it seem like it did nothing.
        // Assuming we ran some IR pass before this, grab its output as
        // the before text, ensuring the first MIR pass appears when
        // inconsequential passes are filtered away.
        const previousPass = passes.at(-1);
        if (previousPass && previousPass.machine !== machine) before = previousPass.after;

        passes.push(makePass(passName, before, after, machine));
    }
    return passes;
}
