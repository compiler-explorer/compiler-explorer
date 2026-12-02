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

// A Quick Bench link that used libc++ opens with -stdlib=libc++ in the options. Only clang-based compilers accept it,
// so switching the pane to anything else needs it dropped or the build fails with "unrecognized command-line option".

// Compiler types of clang-based compilers (clang, clang-intel, clang-hexagon, ticlang, ...) and zig c++, which is clang.
const STDLIB_COMPILER_TYPE_RE = /clang|^zigcxx$/;

export function acceptsStdlibFlag(compilerType: string | undefined): boolean {
    return STDLIB_COMPILER_TYPE_RE.test(compilerType ?? '');
}

const STDLIB_FLAG_RE = /(?:^|\s+)--?stdlib(?:=\S+|\s+\S+)(?=\s|$)/g;

// Everything else, including the spacing inside quoted flags, is left exactly as the user wrote it.
export function withoutStdlibFlag(options: string): string {
    return options.replace(STDLIB_FLAG_RE, '').trim();
}
