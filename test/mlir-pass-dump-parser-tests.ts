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

import {describe, expect, it} from 'vitest';

import {MlirPassDumpParser} from '../lib/parsers/mlir-pass-dump-parser.js';

function deepCopy<T>(obj: T): T {
    return JSON.parse(JSON.stringify(obj));
}

describe('mlir-pass-dump-parser', () => {
    const mlirPassDumpParser = new MlirPassDumpParser();

    const rawMlirDump = [
        {
            text: "// -----// IR Dump Before Inliner (inline) ('builtin.module' operation) //----- //",
        },
        {text: 'module {'},
        {
            text: '  tt.func public @add_kernel() attributes {noinline = false} {',
        },
        {text: '    %0 = tt.get_program_id x : i32 loc(#loc1)'},
        {text: '    tt.return loc(#loc2)'},
        {text: '  } loc(#loc)'},
        {text: '} loc(#loc)'},
        {text: '#loc = loc("/app/example.py":7:0)'},
        {text: '#loc1 = loc("/app/example.py":8:24)'},
        {text: '#loc2 = loc("/app/example.py":8:4)'},
        {text: ''},
        {text: ''},
        {
            text: "// -----// IR Dump Before Canonicalizer (canonicalize) ('tt.func' operation: @add_kernel) //----- //",
        },
        {text: 'module {'},
        {
            text: '  tt.func public @add_kernel() attributes {noinline = false} {',
        },
        {text: '    %0 = tt.get_program_id x : i32 loc(#loc1)'},
        {text: '    tt.return loc(#loc2)'},
        {text: '  } loc(#loc)'},
        {text: '} loc(#loc)'},
        {text: '#loc = loc("/app/example.py":7:0)'},
        {text: '#loc1 = loc("/app/example.py":8:24)'},
        {text: '#loc2 = loc("/app/example.py":8:4)'},
        {text: ''},
        {text: ''},
        {
            text: "// -----// IR Dump Before TritonRewriteTensorPointer (triton-rewrite-tensor-pointer) ('builtin.module' operation) //----- //",
        },
        {text: 'module {'},
        {
            text: '  tt.func public @add_kernel() attributes {noinline = false} {',
        },
        {text: '    tt.return loc(#loc1)'},
        {text: '  } loc(#loc)'},
        {text: '} loc(#loc)'},
        {text: '#loc = loc("/app/example.py":7:0)'},
        {text: '#loc1 = loc("/app/example.py":8:4)'},
        {text: ''},
        {text: ''},
    ];

    it('should break down output into pass dumps', () => {
        const passDumps = mlirPassDumpParser.breakdownOutputIntoPassDumps(deepCopy(rawMlirDump));

        expect(passDumps.length).toBe(3);
        expect(passDumps.every(dump => dump.when === 'before')).toBe(true);
        expect(passDumps[0].passName).toBe("Inliner (inline) ('builtin.module' operation)");
        expect(passDumps[1].passName).toBe("Canonicalizer (canonicalize) ('tt.func' operation: @add_kernel)");
        expect(passDumps[2].passName).toBe(
            "TritonRewriteTensorPointer (triton-rewrite-tensor-pointer) ('builtin.module' operation)",
        );

        // Check that the first pass dump has the correct lines
        expect(passDumps[0].lines.length).toBe(10);
        expect(passDumps[0].lines[0].text).toBe('module {');
        expect(passDumps[0].lines[1].text).toBe('  tt.func public @add_kernel() attributes {noinline = false} {');
    });

    it('should find the function that a dump shows', () => {
        const [dump] = mlirPassDumpParser.breakdownOutputIntoPassDumps(deepCopy(rawMlirDump));

        expect(mlirPassDumpParser.getFunctionName(dump)).toBe('add_kernel');
        expect(mlirPassDumpParser.getFunctionName({...dump, lines: [{text: 'module {'}, {text: '}'}]})).toBe('module');
    });

    it('should apply IR filters to remove location information', () => {
        const filtered = mlirPassDumpParser.applyIrFilters(deepCopy(rawMlirDump.slice(0, 7)));

        // Should filter out location references but keep the lines
        expect(filtered.length).toBe(7);
        expect(filtered[3].text).toBe('    %0 = tt.get_program_id x : i32');
        expect(filtered[4].text).toBe('    tt.return');
        expect(filtered[5].text).toBe('  }');
        expect(filtered[6].text).toBe('}');
    });

    it('should pair dumps by pass name and keep the ones without a partner', () => {
        const passDumps = mlirPassDumpParser.breakdownOutputIntoPassDumps(
            [
                '// -----// IR Dump Before Inliner //----- //',
                'a',
                '// -----// IR Dump Before CSE //----- //',
                'b',
                '// -----// IR Dump After CSE (invalidated) //----- //',
                'c',
                '// -----// IR Dump After Canonicalizer //----- //',
                'd',
                '// -----// IR Dump After Empty //----- //',
            ].map(text => ({text})),
        );

        expect(mlirPassDumpParser.matchPassDumps(passDumps)).toEqual([
            {name: 'CSE', machine: false, before: [{text: 'b'}], after: [{text: 'c'}], irChanged: true},
            {name: 'Canonicalizer', machine: false, before: [], after: [{text: 'd'}], irChanged: true},
            {name: 'Empty', machine: false, before: [], after: [], irChanged: false},
            {name: 'Inliner', machine: false, before: [{text: 'a'}], after: [], irChanged: true},
        ]);
    });

    it('should process the complete output correctly', () => {
        const optPipelineOptions = {
            fullModule: false,
            filterDebugInfo: false,
            filterIRMetadata: false,
            noDiscardValueNames: true,
            demangle: true,
            libraryFunctions: false,
        };
        const result = mlirPassDumpParser.process(deepCopy(rawMlirDump), optPipelineOptions);

        expect(Object.keys(result)).toContain('add_kernel');
        expect(result['add_kernel'].length).toBe(2);

        // Verify the passes are correctly identified
        expect(result['add_kernel'][0].name).toBe("Inliner (inline) ('builtin.module' operation)");
        expect(result['add_kernel'][1].name).toBe("Canonicalizer (canonicalize) ('tt.func' operation: @add_kernel)");

        // Verify the IR changes are correctly detected
        expect(result['add_kernel'][0].irChanged).toBe(false);
        expect(result['add_kernel'][1].irChanged).toBe(true);
    });

    it('should put the passes of every function in one entry when showing the full module', () => {
        const output = [
            {text: "// -----// IR Dump Before CSE (cse) ('func.func' operation: @first) //----- //"},
            {text: 'func.func @first() {'},
            {text: "// -----// IR Dump After CSE (cse) ('func.func' operation: @first) //----- //"},
            {text: 'func.func @first() {'},
            {text: "// -----// IR Dump Before CSE (cse) ('func.func' operation: @second) //----- //"},
            {text: 'func.func @second() {'},
            {text: "// -----// IR Dump After CSE (cse) ('func.func' operation: @second) //----- //"},
            {text: 'func.func private @second() {'},
        ];
        const result = mlirPassDumpParser.process(output, {
            fullModule: true,
            filterDebugInfo: false,
            filterIRMetadata: false,
            noDiscardValueNames: true,
            demangle: true,
            libraryFunctions: false,
        });

        expect(result).toEqual({
            '<Full Module>': [
                {
                    name: "CSE (cse) ('func.func' operation: @first)",
                    machine: false,
                    before: [{text: 'func.func @first() {'}],
                    after: [{text: 'func.func @first() {'}],
                    irChanged: false,
                },
                {
                    name: "CSE (cse) ('func.func' operation: @second)",
                    machine: false,
                    before: [{text: 'func.func @second() {'}],
                    after: [{text: 'func.func private @second() {'}],
                    irChanged: true,
                },
            ],
        });
    });
});
