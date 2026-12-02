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

// An imported Quick Bench link that used libc++ keeps that choice as a setting of the pane rather than as text in the
// options, so it can follow the compiler: only clang-based compilers take -stdlib, and gcc fails on it.

export type Stdlib = 'libc++';

export const LIBCXX_FLAG = '-stdlib=libc++';

// The client is told which compilers are clang-based through their categories, not their compiler type, which the server
// keeps to itself.
export function acceptsStdlibFlag(compilerCategories: string[] | undefined): boolean {
    return compilerCategories?.includes('clang') ?? false;
}

// The flag the pane adds to the options it sends, if the choice is made and the compiler can take it.
export function stdlibFlagFor(
    stdlib: Stdlib | undefined,
    compilerCategories: string[] | undefined,
): string | undefined {
    return stdlib === 'libc++' && acceptsStdlibFlag(compilerCategories) ? LIBCXX_FLAG : undefined;
}

// What Quick Bench ran with and what the pane runs with, compared without regard to flag order.
export function sameFlags(a: string, b: string): boolean {
    const normal = (flags: string) => flags.split(/\s+/).filter(Boolean).sort().join(' ');
    return normal(a) === normal(b);
}
