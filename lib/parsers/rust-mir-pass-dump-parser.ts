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
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

import fs from 'node:fs/promises';
import path from 'node:path';

import {OptPipelineResults, Pass} from '../../types/compilation/opt-pipeline-output.interfaces.js';
import * as utils from '../utils.js';

const beforeMir = '.before.mir';
// The first line of a dump is "// MIR for `<function>` before <pass>", or the same with "after".
const headerRe = /^(\/\/ MIR for `.*`) (?:before|after) .*/;

export class MirDumpTooLargeError extends Error {
    constructor(totalBytes: number, maxBytes: number) {
        super(`Exceeded max output limit (${totalBytes} > ${maxBytes} bytes)`);
        this.name = 'MirDumpTooLargeError';
    }
}

export async function parseMirPassDump(
    mirDumpDir: string,
    maxBytes = Number.POSITIVE_INFINITY,
): Promise<OptPipelineResults> {
    const beforeFiles: string[] = [];
    for await (const filename of fs.glob(path.join(mirDumpDir, `*${beforeMir}`))) beforeFiles.push(filename);

    // One budget for all the dumps, since there is a pair of them for every pass over every function.
    let used = 0;
    const read = async (filename: string) => {
        try {
            const contents = await utils.readOutputFile(filename, maxBytes - used);
            used += contents.length;
            // Keep only what both sides share, so that the diff doesn't mark the header as changed in every pass.
            return utils.splitLines(contents.toString('utf8').replace(headerRe, '$1'));
        } catch (e) {
            if (e instanceof utils.OutputFileTooLargeError) throw new MirDumpTooLargeError(used + e.size, maxBytes);
            throw e;
        }
    };

    const results: Record<string, (Pass & {passId: string})[]> = {};
    for (const filename of beforeFiles) {
        // `filename` is of the format `<functionName>.<passId>.<passName>.before.mir`
        const fullName = path.basename(filename, beforeMir);
        const passName = path.extname(fullName);
        const {name: functionName, ext: passIdWithDot} = path.parse(fullName.slice(0, -passName.length));
        const before = await read(filename);
        const after = await read(`${filename.slice(0, -beforeMir.length)}.after.mir`);

        let func = results[functionName];
        if (func === undefined) {
            func = results[functionName] = [];
        }
        const passId = passIdWithDot.slice(1);
        func.push({
            passId,
            name: `${passName.slice(1)} (${passId})`,
            machine: false,
            before: before.map(line => ({text: line})),
            after: after.map(line => ({text: line})),
            irChanged: before.slice(1).join('\n') !== after.slice(1).join('\n'),
        });
    }

    // sort by pass sequence number because `fs.glob` does not document an order
    for (const passes of Object.values(results)) {
        passes.sort(({passId: lhs}, {passId: rhs}) => {
            if (lhs < rhs) return -1;
            if (lhs > rhs) return 1;
            return 0;
        });
    }

    return results;
}
