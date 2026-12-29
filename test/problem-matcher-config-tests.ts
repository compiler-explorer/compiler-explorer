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

import {describe, expect, it} from 'vitest';

import {RUSTC_PROBLEM_MATCHER} from '../lib/compilers/rust-diagnostics.js';
import {
    CE_DEFAULT_PROBLEM_MATCHERS,
    GCC_PROBLEM_MATCHER,
    GENERIC_CE_PROBLEM_MATCHER,
    MSVC_PROBLEM_MATCHER,
    parseProblemMatcherProperty,
    resolveProblemMatcherConfig,
    TSC_PROBLEM_MATCHER,
    validateProblemMatcherConfig,
} from '../lib/diagnostics/index.js';

describe('problemMatcher property parsing and validation', () => {
    it('returns undefined when unset or whitespace', () => {
        expect(parseProblemMatcherProperty(undefined, 'c1')).toBeUndefined();
        expect(parseProblemMatcherProperty('', 'c1')).toBeUndefined();
        expect(parseProblemMatcherProperty('   \t ', 'c1')).toBeUndefined();
    });

    it.each([
        ['$gcc', '$gcc', [GCC_PROBLEM_MATCHER]],
        ['gcc', '$gcc', [GCC_PROBLEM_MATCHER]],
        ['$clang', '$gcc', [GCC_PROBLEM_MATCHER]],
        ['clang', '$gcc', [GCC_PROBLEM_MATCHER]],
        ['$msCompile', '$msCompile', [MSVC_PROBLEM_MATCHER]],
        ['msvc', '$msCompile', [MSVC_PROBLEM_MATCHER]],
        ['$tsc', '$tsc', [TSC_PROBLEM_MATCHER]],
        ['$rustc', '$rustc', [RUSTC_PROBLEM_MATCHER]],
        ['rustc', '$rustc', [RUSTC_PROBLEM_MATCHER]],
        ['$default', '$default', CE_DEFAULT_PROBLEM_MATCHERS],
    ])('canonicalises and resolves named matcher %s -> %s', (raw, canonical, expectedMatchers) => {
        const config = parseProblemMatcherProperty(raw, 'mycc');
        expect(config).toEqual([{kind: 'named', name: canonical}]);
        expect(resolveProblemMatcherConfig(config!, 'mycc')).toEqual(expectedMatchers);
    });

    it('parses colon-separated lists of named matchers in order', () => {
        const config = parseProblemMatcherProperty('gcc:$ce-generic', 'mycc');
        expect(config).toEqual([
            {kind: 'named', name: '$gcc'},
            {kind: 'named', name: '$ce-generic'},
        ]);
        expect(resolveProblemMatcherConfig(config!, 'mycc')).toEqual([GCC_PROBLEM_MATCHER, GENERIC_CE_PROBLEM_MATCHER]);
    });

    it('parses a custom VS Code-compatible JSON object and round-trips cleanly through JSON', () => {
        const raw = JSON.stringify({
            name: '$mycc',
            owner: 'mycc',
            severity: 'warning',
            fileLocation: ['relative', 'src'],
            pattern: {
                regexp: '^(.+):(\\d+):(\\d+):\\s+(.+)$',
                file: 1,
                line: 2,
                column: 3,
                message: 4,
            },
        });
        const config = parseProblemMatcherProperty(raw, 'mycc')!;
        expect(config).toHaveLength(1);
        expect(config[0]).toEqual({
            kind: 'custom',
            matcher: {
                name: '$mycc',
                owner: 'mycc',
                severity: 'warning',
                fileLocation: ['relative', 'src'],
                pattern: {
                    regexp: '^(.+):(\\d+):(\\d+):\\s+(.+)$',
                    file: 1,
                    line: 2,
                    column: 3,
                    message: 4,
                },
            },
        });

        const roundTripped = validateProblemMatcherConfig(JSON.parse(JSON.stringify(config)), 'mycc');
        expect(roundTripped).toEqual(config);
        expect(resolveProblemMatcherConfig(roundTripped, 'mycc')).toHaveLength(1);
    });

    it('parses a mixed JSON array with multi-line looping custom matcher and named fallback', () => {
        const raw = JSON.stringify([
            {
                owner: 'mylint',
                pattern: [
                    {regexp: '^File: (.+)$', file: 1},
                    {regexp: '^\\s+(\\d+): (error|warning) (.+)$', line: 1, severity: 2, message: 3, loop: true},
                ],
            },
            '$ce-generic',
        ]);
        const config = parseProblemMatcherProperty(raw, 'mylint')!;
        expect(config).toHaveLength(2);
        expect(config[0].kind).toBe('custom');
        expect(config[1]).toEqual({kind: 'named', name: '$ce-generic'});
        expect(resolveProblemMatcherConfig(config, 'mylint')).toHaveLength(2);
    });

    it.each([
        ['boolean coerced by toProperty', true, /mycc.*expected a string/],
        ['number coerced by toProperty', 42, /mycc.*expected a string/],
        ['unknown matcher name', 'bogus', /Unknown problemMatcher "bogus".*mycc/],
        ['trailing colon empty segment', '$gcc:', /empty problemMatcher name.*mycc/],
        ['malformed JSON', '{bad json', /Invalid problemMatcher JSON.*mycc/],
        ['empty JSON array', '[]', /mycc.*JSON array must not be empty/],
        [
            'unknown top-level key',
            '{"patterns":{"regexp":"(.*)","message":1}}',
            /Unknown problemMatcher key "patterns"/,
        ],
        ['missing pattern', '{"owner":"x"}', /missing required "pattern"/],
        ['empty pattern array', '{"pattern":[]}', /"pattern" array must not be empty/],
        [
            'unknown pattern key',
            '{"pattern":{"regex":"(.*)","message":1}}',
            /Unknown problemMatcher pattern key "regex"/,
        ],
        ['invalid RegExp syntax', '{"pattern":{"regexp":"[unterminated","message":1}}', /pattern\[0\]\.regexp/],
        ['non-positive capture group', '{"pattern":{"regexp":"(.*)","line":0,"message":1}}', /pattern\[0\]\.line/],
        ['non-integer capture group', '{"pattern":{"regexp":"(.*)","message":1.5}}', /pattern\[0\]\.message/],
        ['invalid severity', '{"severity":"critical","pattern":{"regexp":"(.*)","message":1}}', /severity/],
        [
            'invalid fileLocation',
            '{"fileLocation":"somewhere","pattern":{"regexp":"(.*)","message":1}}',
            /fileLocation/,
        ],
        [
            'loop on single-line pattern',
            '{"pattern":{"regexp":"(.*)","message":1,"loop":true}}',
            /loop is only supported/,
        ],
        [
            'loop on non-final multi-line pattern',
            '{"pattern":[{"regexp":"^(.*)$","file":1,"loop":true},{"regexp":"^(.*)$","message":1}]}',
            /loop is only supported/,
        ],
        [
            'missing message capture group',
            '{"pattern":{"regexp":"^(.+):(\\\\d+)$","file":1,"line":2}}',
            /"message" capture group/,
        ],
    ])('rejects invalid input: %s', (_label, raw, expectedError) => {
        expect(() => parseProblemMatcherProperty(raw, 'mycc')).toThrow(expectedError);
    });

    it('rejects corrupted prediscovered problemMatcher config', () => {
        expect(() => validateProblemMatcherConfig([], 'mycc')).toThrow(/non-empty array/);
        expect(() => validateProblemMatcherConfig([{kind: 'named', name: 'unknown'}], 'mycc')).toThrow(
            /Unknown problemMatcher/,
        );
        expect(() => validateProblemMatcherConfig([{kind: 'bogus'}], 'mycc')).toThrow(/kind "bogus"/);
    });
});
