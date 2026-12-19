// Copyright (c) 2021, Compiler Explorer Authors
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

import * as monaco from 'monaco-editor';

import {defineLazyRegistry} from '../lazy.js';

// Core modes kept eager for the default C++ source + assembly layout.
import './asm-mode';
import './cppp-mode';

// Non-core modes register their language IDs synchronously and fetch their tokenizer chunks on demand.
export const lazyLanguageModes = defineLazyRegistry({
    ada: () => import('./ada-mode'),
    algol68: () => import('./algol68-mode'),
    asm6502: () => import('./asm6502-mode'),
    asmruby: () => import('./asmruby-mode'),
    c3: () => import('./c3-mode'),
    carbon: () => import('./carbon-mode'),
    'clang-ast': () => import('./clang-ast-mode'),
    clean: () => import('./clean-mode'),
    cmake: () => import('./cmake-mode'),
    co2: () => import('./co2-mode'),
    cobol: () => import('./cobol-mode'),
    'cpp-for-opencl': () => import('./cpp-for-opencl-mode'),
    'cpp2-cppfront': () => import('./cppfront-mode'),
    cppcircle: () => import('./cppcircle-mode'),
    'cppx-blue': () => import('./cppx-blue-mode'),
    'cppx-gold': () => import('./cppx-gold-mode'),
    crystal: () => import('./crystal-mode'),
    cuda: () => import('./cuda-mode'),
    d: () => import('./d-mode'),
    duckling: () => import('./duckling-mode'),
    erlang: () => import('./erlang-mode'),
    fortran: () => import('./fortran-mode'),
    'gccdump-rtl-gimple': () => import('./gccdump-rtl-gimple-mode'),
    gleam: () => import('./gleam-mode'),
    glsl: () => import('./glsl-mode'),
    haskell: () => import('./haskell-mode'),
    hlsl: () => import('./hlsl-mode'),
    hook: () => import('./hook-mode'),
    hylo: () => import('./hylo-mode'),
    ispc: () => import('./ispc-mode'),
    jakt: () => import('./jakt-mode'),
    koka: () => import('./koka-mode'),
    lapila: () => import('./lapila-mode'),
    lean: () => import('./lean-mode'),
    'llvm-ir': () => import('./llvm-ir-mode'),
    mach: () => import('./mach-mode'),
    'mach-ir': () => import('./mach-ir-mode'),
    makefile: () => import('./makefile-mode'),
    metal: () => import('./metal-mode'),
    mielia: () => import('./mielia-mode'),
    mlir: () => import('./mlir-mode'),
    modula2: () => import('./modula2-mode'),
    mojo: () => import('./mojo-mode'),
    nc: () => import('./nc-mode'),
    nexium: () => import('./nexium-mode'),
    nim: () => import('./nim-mode'),
    nix: () => import('./nix-mode'),
    'no-highlight': () => import('./no-highlight-mode'),
    ocaml: () => import('./ocaml-mode'),
    odin: () => import('./odin-mode'),
    openclc: () => import('./openclc-mode'),
    'perl-concise': () => import('./perl-concise-mode'),
    phorm: () => import('./phorm-mode'),
    pony: () => import('./pony-mode'),
    ptx: () => import('./ptx-mode'),
    revare: () => import('./revare-mode'),
    rubyp: () => import('./ruby-mode'),
    rustp: () => import('./rust-mode'),
    sail: () => import('./sail-mode'),
    salam: () => import('./salam-mode'),
    slang: () => import('./slang-mode'),
    spice: () => import('./spice-mode'),
    spirv: () => import('./spirv-mode'),
    sway: () => import('./sway-mode'),
    swiftp: () => import('./swift-mode'),
    tablegen: () => import('./tablegen-mode'),
    toml: () => import('./toml-mode'),
    v: () => import('./v-mode'),
    vala: () => import('./vala-mode'),
    wat: () => import('./wat-mode'),
    yul: () => import('./yul-mode'),
    zig: () => import('./zig-mode'),
});

for (const id of lazyLanguageModes.keys) {
    monaco.languages.register({id});
    monaco.languages.onLanguage(id, () => {
        void lazyLanguageModes.load(id);
    });
}
