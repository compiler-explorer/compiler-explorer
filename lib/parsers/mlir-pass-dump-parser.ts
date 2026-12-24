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

import {
    OptPipelineBackendOptions,
    OptPipelineResults,
    Pass,
} from '../../types/compilation/opt-pipeline-output.interfaces.js';
import {ResultLine} from '../../types/resultline/resultline.interfaces.js';
import {addDumpLine, makePass, type PassDump, parseIrDumpHeader, withoutInvalidated} from './pass-dump.js';

export class MlirPassDumpParser {
    locationDefine: RegExp;
    locationReference: RegExp;
    irDumpHeader: RegExp;
    functionDefine: RegExp;

    constructor() {
        // Location definitions: #loc0 = loc(...)
        this.locationDefine = /^#loc\d* = loc\(.+\)$/;

        // Location references: loc(#loc0), loc("/app/example.py":19:0), loc(unknown)
        this.locationReference = /\s*loc\([^)]*\)/g;

        // MLIR dump headers look like "// -----// IR Dump Before/After XYZ (xyz) ('operation-type' operation: @function_name) //----- //"
        this.irDumpHeader = /^\/\/ -----\/\/ (IR Dump (?:Before|After) .+) \/\/----- \/\/$/;

        // MLIR function definitions look like "func.func @function_name(...) {"
        // or "tt.func public @function_name(...) {"
        this.functionDefine = /^\s*(\w+\.func\s+(?:\w+\s+)?@(\w+).*\{)$/;
    }

    breakdownOutputIntoPassDumps(ir: ResultLine[]) {
        // break down output by "// -----// IR Dump Before/After XYZ //----- //" markers
        const rawPasses: PassDump[] = [];
        for (const line of ir) {
            const irMatch = line.text.match(this.irDumpHeader);
            if (irMatch) {
                rawPasses.push({...parseIrDumpHeader(irMatch[1]), lines: []});
            } else {
                const currentPass = rawPasses.at(-1);
                if (currentPass) addDumpLine(currentPass.lines, line);
            }
        }
        return rawPasses;
    }

    getFunctionName(dump: PassDump) {
        // Simplified version based on the assumption that:
        // 1. Functions always live inside a single module
        // 2. A single module always has a single function in it
        // 3. We use the name of the function to show the entire module
        for (const line of dump.lines) {
            const funcMatch = line.text.match(this.functionDefine);
            if (funcMatch) return funcMatch[2];
        }
        return 'module';
    }

    matchPassDumps(passDumps: PassDump[]): Pass[] {
        // Match the before/after dumps, handling the case where the same pass might occur multiple times
        const beforeDumps = passDumps.filter(dump => dump.when === 'before');
        const afterDumps = passDumps.filter(dump => dump.when === 'after');

        // If we only have before passes (no after passes), diff between consecutive before passes
        // This happened in Triton since it sets enableIRPrinting(printAfterOnlyOnFailure=false)
        if (afterDumps.length === 0) {
            return beforeDumps
                .slice(0, -1)
                .map(({passName, lines}, i) => makePass(passName, lines, beforeDumps[i + 1].lines));
        }

        const passes = afterDumps.map(after => {
            const passName = withoutInvalidated(after.passName);
            const index = beforeDumps.findIndex(before => before.passName === passName);
            const before = index === -1 ? [] : beforeDumps.splice(index, 1)[0].lines;
            return makePass(passName, before, after.lines);
        });
        // The dumps left over have no dump after the pass
        return passes.concat(beforeDumps.map(({passName, lines}) => makePass(passName, lines, [])));
    }

    breakdownOutput(ir: ResultLine[], optPipelineOptions: OptPipelineBackendOptions) {
        const passDumps = this.breakdownOutputIntoPassDumps(ir);

        // We don't work out which function a pass in a full module dump ran on, so all of them go in one entry
        const passDumpsByFunction = optPipelineOptions.fullModule
            ? {'<Full Module>': passDumps}
            : Object.groupBy(passDumps, dump => this.getFunctionName(dump));

        const results: OptPipelineResults = {};
        for (const [functionName, dumps] of Object.entries(passDumpsByFunction)) {
            results[functionName] = this.matchPassDumps(dumps!);
        }
        return results;
    }

    applyIrFilters(ir: ResultLine[]) {
        return ir
            .filter(line => line.text.match(this.locationDefine) === null)
            .map(line => ({
                ...line,
                text: line.text.replace(this.locationReference, ''),
            }));
    }

    process(output: ResultLine[], optPipelineOptions: OptPipelineBackendOptions) {
        // Crop out any junk before the pass dumps
        const ir = output.slice(output.findIndex(line => this.irDumpHeader.test(line.text)));

        const preprocessed_lines = this.applyIrFilters(ir);
        return this.breakdownOutput(preprocessed_lines, optPipelineOptions);
    }
}
