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

import {defineLazyRegistry, type LazyRegistry} from '../lazy.js';

// Core modes kept eager for the default C++ source + assembly layout.
import './asm-mode';
import './cppp-mode';

/** Legacy files whose Monaco language ID differs from their `<stem>-mode.ts` filename. */
export const LEGACY_MODE_ID_OVERRIDES: Readonly<Record<string, string>> = {
    cppfront: 'cpp2-cppfront',
    ruby: 'rubyp',
    rust: 'rustp',
    swift: 'swiftp',
};

/** Subdomain labels (e.g. `rust.godbolt.org`, `c.godbolt.org`) whose Monaco mode ID differs from the subdomain. */
const SUBDOMAIN_MODE_ALIASES: Readonly<Record<string, string>> = {
    c: 'nc',
    cpp2: 'cpp2-cppfront',
    cppfront: 'cpp2-cppfront',
    llvm: 'llvm-ir',
    rs: 'rustp',
    ruby: 'rubyp',
    rust: 'rustp',
    swift: 'swiftp',
};

export function modeIdFromFilename(filename: string): string {
    const stem = filename.replace(/^\.\//, '').replace(/-mode\.ts$/, '');
    return LEGACY_MODE_ID_OVERRIDES[stem] ?? stem;
}

interface WebpackLazyContext {
    (id: string): Promise<unknown>;
    keys(): string[];
}

declare global {
    interface ImportMeta {
        webpackContext(
            directory: string,
            options: {recursive: boolean; regExp: RegExp; mode: 'lazy'},
        ): WebpackLazyContext;
    }
}

function buildLazyLanguageModes(): LazyRegistry<string, unknown> {
    try {
        // Webpack 5 ESM static context: emits one async chunk per `*-mode.ts` file (excluding eager core modes).
        // Under Vitest (no Webpack), `import.meta.webpackContext` is undefined and falls through cleanly.
        const modeContext = import.meta.webpackContext('./', {
            recursive: false,
            regExp: /^\.\/(?!asm-mode\.ts$|cppp-mode\.ts$).+-mode\.ts$/,
            mode: 'lazy',
        });
        const factories: Record<string, () => Promise<unknown>> = {};
        for (const key of modeContext.keys()) {
            const id = modeIdFromFilename(key);
            factories[id] = () => modeContext(key);
        }
        return defineLazyRegistry(factories);
    } catch {
        return defineLazyRegistry<string, unknown>({});
    }
}

export const lazyLanguageModes = buildLazyLanguageModes();

for (const id of lazyLanguageModes.keys) {
    monaco.languages.register({id});
    monaco.languages.onLanguage(id, () => {
        void lazyLanguageModes.load(id);
    });
}

/**
 * Resolves a host's leading subdomain (e.g. `haskell.godbolt.org` -> `haskell`,
 * `rust.godbolt.org` -> `rustp`) to a registered lazy Monaco mode ID, if any.
 */
export function resolveSubdomainModeId(
    hostname: string,
    knownModes: {has(id: string): boolean} = lazyLanguageModes,
): string | undefined {
    const parts = hostname.toLowerCase().split('.');
    // Need at least `<sublang>.<domain>.<tld>` (skip bare `godbolt.org`, `localhost`, IPv4 addresses).
    if (parts.length < 3 || /^\d+$/.test(parts[0])) return undefined;
    const sub = parts[0];
    const candidate = SUBDOMAIN_MODE_ALIASES[sub] ?? sub;
    return knownModes.has(candidate) ? candidate : undefined;
}

/** Starts fetching a lazy Monaco mode chunk in parallel with initial app boot when the subdomain hints a language. */
export function preloadModeForSubdomain(hostname: string): string | undefined {
    const modeId = resolveSubdomainModeId(hostname);
    if (modeId) {
        lazyLanguageModes.preload(modeId);
    }
    return modeId;
}

/** Preloads a lazy Monaco mode chunk for a known language's Monaco ID (e.g. from defaultLanguage or subdomain alias). */
export function preloadModeForLanguage(modeId: string | undefined): boolean {
    if (!modeId || !lazyLanguageModes.has(modeId)) return false;
    lazyLanguageModes.preload(modeId);
    return true;
}
