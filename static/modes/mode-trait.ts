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

import * as monaco from 'monaco-editor';

/**
 * Strongly-typed trait for a custom Compiler Explorer Monaco language mode.
 * Place `<id>-mode.ts` in `static/modes/` and call `defineMonarchMode(...)`:
 * `_all.ts` discovers all `*-mode.ts` files via lazy `require.context` automatically.
 */
export interface MonarchModeSpec {
    readonly id: string;
    readonly tokens: monaco.languages.IMonarchLanguage;
    readonly configuration?: monaco.languages.LanguageConfiguration;
    readonly registerExtra?: () => void;
}

export function defineMonarchMode(spec: MonarchModeSpec): void {
    monaco.languages.register({id: spec.id});
    monaco.languages.setMonarchTokensProvider(spec.id, spec.tokens);
    if (spec.configuration) {
        monaco.languages.setLanguageConfiguration(spec.id, spec.configuration);
    }
    spec.registerExtra?.();
}
