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

import {ProblemMatcher} from '../../types/diagnostics/diagnostics.interfaces.js';

/**
 * GCC / Clang / LLVM style diagnostics:
 *   `<source>:12:5: warning: unused variable 'x' [-Wunused-variable]`
 *   `foo.cpp:4:10: fatal error: missing.h: No such file or directory`
 *   `<source>:8: note: declared here`
 */
export const GCC_PROBLEM_MATCHER: ProblemMatcher = {
    name: '$gcc',
    pattern: {
        regexp: /^\s*(<source>|<stdin>|[^:\r\n]+):(\d+)(?::(\d+))?:\s*(fatal error|error|warning|note|remark):\s*([^\r\n]*?)(?:\s+\[([-\w.=:+/]+)\])?$/i,
        file: 1,
        line: 2,
        column: 3,
        severity: 4,
        message: 5,
        code: 6,
    },
};

/**
 * MSVC (`cl.exe`) style diagnostics:
 *   `<source>(12,5): error C2065: 'foo': undeclared identifier`
 *   `example.cpp(7): warning C4101: 'x': unreferenced local variable`
 */
export const MSVC_PROBLEM_MATCHER: ProblemMatcher = {
    name: '$msCompile',
    pattern: {
        regexp: /^\s*(<source>|<stdin>|[^(\r\n]+)\((\d+(?:,\d+(?:,\d+,\d+)?)?)\)\s*:\s*(fatal error|error|warning|note|info)(?:\s+([A-Z]+\d+))?\s*:\s*([^\r\n]+)$/i,
        file: 1,
        location: 2,
        severity: 3,
        code: 4,
        message: 5,
    },
};

/**
 * TypeScript (`tsc`) style diagnostics:
 *   `example.ts(4,12): error TS2322: Type 'string' is not assignable to type 'number'.`
 */
export const TSC_PROBLEM_MATCHER: ProblemMatcher = {
    name: '$tsc',
    pattern: {
        regexp: /^\s*(<source>|<stdin>|[^(\r\n]+)\((\d+),(\d+)\):\s*(error|warning|message)\s+(TS\d+):\s*([^\r\n]+)$/i,
        file: 1,
        line: 2,
        column: 3,
        severity: 4,
        code: 5,
        message: 6,
    },
};

/**
 * Generic fallback matching CE's classic `<source>:line(:col)? message` and `file.ext:line(:col)? message`
 * outputs when a compiler omits an explicit `error:`/`warning:` keyword.
 */
export const GENERIC_CE_PROBLEM_MATCHER: ProblemMatcher = {
    name: '$ce-generic',
    severity: 'error',
    pattern: {
        regexp: /^\s*(<source>|<stdin>|[\w-]+(?:\.[\w-]+)+):(\d+)(?::(\d+))?:\s*([^\r\n]+)$/,
        file: 1,
        line: 2,
        column: 3,
        message: 4,
    },
};

/**
 * Generic parenthesised-location fallback matching `file.ext(line, col): message` and `file.ext(line): message`
 * without matching C++ call expressions like `obj.method(2, arg)`.
 */
export const GENERIC_PAREN_PROBLEM_MATCHER: ProblemMatcher = {
    name: '$ce-generic-paren',
    severity: 'error',
    pattern: {
        regexp: /^\s*(<source>|<stdin>|[\w-]+(?:\.[\w-]+)+)\((\d+(?:,\s*\d+)?)\):\s*([^\r\n]+)$/,
        file: 1,
        location: 2,
        message: 3,
    },
};

/** Ordered default matchers for Compiler Explorer compilers (most specific first). */
export const CE_DEFAULT_PROBLEM_MATCHERS: readonly ProblemMatcher[] = [
    GCC_PROBLEM_MATCHER,
    MSVC_PROBLEM_MATCHER,
    TSC_PROBLEM_MATCHER,
    GENERIC_CE_PROBLEM_MATCHER,
    GENERIC_PAREN_PROBLEM_MATCHER,
];

const registeredMatchers = new Map<string, readonly ProblemMatcher[]>();
const matcherAliases = new Map<string, string>();

/**
 * Registers a named problem matcher (or ordered list of matchers) so `.properties` files can
 * reference it by canonical name (e.g. `$gcc`, `$rustc`) or any declared alias.
 */
export function registerProblemMatcher(
    canonicalName: string,
    matcher: ProblemMatcher | readonly ProblemMatcher[],
    aliases: readonly string[] = [],
): void {
    const trimmed = canonicalName.trim();
    if (!trimmed) {
        throw new Error('Problem matcher canonical name must be a non-empty string');
    }
    const list: readonly ProblemMatcher[] = Array.isArray(matcher) ? matcher : [matcher];
    registeredMatchers.set(trimmed, list);
    matcherAliases.set(trimmed, trimmed);
    for (const alias of aliases) {
        const trimmedAlias = alias.trim();
        if (trimmedAlias) {
            matcherAliases.set(trimmedAlias, trimmed);
        }
    }
}

/** Resolves a registered matcher name or alias to its canonical `$name`, or `undefined` if unknown. */
export function canonicalizeProblemMatcherName(name: string): string | undefined {
    return matcherAliases.get(name.trim());
}

/** Returns the registered `ProblemMatcher[]` for a canonical name or alias, or `undefined` if unknown. */
export function getProblemMatcherByName(name: string): readonly ProblemMatcher[] | undefined {
    const canonical = canonicalizeProblemMatcherName(name);
    return canonical ? registeredMatchers.get(canonical) : undefined;
}

/** Lists all registered canonical problem matcher names (in registration order). */
export function getRegisteredProblemMatcherNames(): readonly string[] {
    return Array.from(registeredMatchers.keys());
}

registerProblemMatcher('$gcc', GCC_PROBLEM_MATCHER, ['gcc', '$clang', 'clang']);
registerProblemMatcher('$msCompile', MSVC_PROBLEM_MATCHER, ['msCompile', '$msvc', 'msvc']);
registerProblemMatcher('$tsc', TSC_PROBLEM_MATCHER, ['tsc']);
registerProblemMatcher('$ce-generic', GENERIC_CE_PROBLEM_MATCHER, ['ce-generic']);
registerProblemMatcher('$ce-generic-paren', GENERIC_PAREN_PROBLEM_MATCHER, ['ce-generic-paren']);
registerProblemMatcher('$default', CE_DEFAULT_PROBLEM_MATCHERS, ['default']);
