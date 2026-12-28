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

import fs from 'node:fs';
import path from 'node:path';

import {describe, expect, it} from 'vitest';

import {buildFontAwesomeSubsetCss} from '../../etc/webpack/fontawesome-subset-loader.js';

const REPO_ROOT = path.resolve(import.meta.dirname, '..', '..');
const MANIFEST_PATH = path.join(REPO_ROOT, 'static', 'styles', 'fontawesome-icons.json');
const SVG_ROOT = path.join(REPO_ROOT, 'node_modules', '@fortawesome', 'fontawesome-free', 'svgs');
const SCAN_DIRS = ['views', 'static', 'etc/config', 'lib/asm-docs/generated'];
const NON_ICON_TOKENS = new Set([
    'solid',
    'regular',
    'brands',
    'light',
    'thin',
    'duotone',
    'spin',
    'svg',
    'w',
    'floating-add-instruction',
]);

interface IconManifest {
    solid: string[];
    regular: string[];
    brands: string[];
}

function walkFiles(dir: string, out: string[]): void {
    for (const ent of fs.readdirSync(dir, {withFileTypes: true})) {
        const full = path.join(dir, ent.name);
        if (ent.isDirectory()) {
            walkFiles(full, out);
        } else if (/\.(pug|ts|js|css|properties|html)$/.test(ent.name)) {
            out.push(full);
        }
    }
}

describe('FontAwesome CSS subset', () => {
    const manifest: IconManifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf8'));

    it('resolves every registered icon to an SVG in @fortawesome/fontawesome-free', () => {
        for (const style of ['solid', 'regular', 'brands'] as const) {
            for (const name of manifest[style]) {
                const svgPath = path.join(SVG_ROOT, style, `${name}.svg`);
                expect(fs.existsSync(svgPath), `Missing SVG for ${style}/${name}`).toBe(true);
            }
        }
    });

    it('covers every fa-* icon referenced across views, static, config, and asm docs', () => {
        const registered = new Set([...manifest.solid, ...manifest.regular, ...manifest.brands]);
        const registeredRegular = new Set(manifest.regular);
        const files: string[] = [];
        for (const d of SCAN_DIRS) {
            walkFiles(path.join(REPO_ROOT, d), files);
        }

        const missingIcons: string[] = [];
        const missingRegular: string[] = [];
        for (const file of files) {
            if (file.endsWith('fontawesome-subset-tests.ts')) continue;
            const txt = fs.readFileSync(file, 'utf8');
            const rel = path.relative(REPO_ROOT, file);
            for (const m of txt.matchAll(/\bfa-([a-z0-9-]+)\b/g)) {
                const name = m[1];
                if (NON_ICON_TOKENS.has(name)) continue;
                if (!registered.has(name)) {
                    missingIcons.push(`${name} (${rel})`);
                }
            }
            for (const m of txt.matchAll(
                /(?:\bfar\b|\bfa-regular\b)[^"'\n;)]*?\bfa-([a-z0-9-]+)\b|\bfa-([a-z0-9-]+)\b[^"'\n;)]*?(?:\bfar\b|\bfa-regular\b)/g,
            )) {
                const name = m[1] || m[2];
                if (NON_ICON_TOKENS.has(name)) continue;
                if (!registeredRegular.has(name)) {
                    missingRegular.push(`${name} (${rel})`);
                }
            }
        }

        expect(missingIcons, 'Unregistered fa-* icons — add to static/styles/fontawesome-icons.json').toEqual([]);
        expect(
            missingRegular,
            'Unregistered far/fa-regular icons — add to regular[] in fontawesome-icons.json',
        ).toEqual([]);
    });

    it('emits self-contained mask-image CSS with high-contrast, fixed width, and CC BY 4.0 attribution', () => {
        const css: string = buildFontAwesomeSubsetCss(REPO_ROOT);
        expect(css).toContain('/*!');
        expect(css).toContain('Font Awesome Free');
        expect(css).toContain('CC BY 4.0');
        expect(css).toContain('https://creativecommons.org/licenses/by/4.0/');
        expect(css).toContain('display: inline-block;');
        expect(css).toContain('width: var(--fa-w, 0);');
        expect(css).toContain('forced-color-adjust: none;');
        expect(css).toContain('mask: var(--fa-svg, none)');
        expect(css).toContain('.fa-check-circle');
        expect(css).toContain('.fa-info { --fa-svg:');
        expect(css).toMatch(/\.fa-info \{[^}]*--fa-w: 1\.25em;/);
        expect(css).toContain(':is(.far, .fa-regular).fa-star');
        expect(css).toContain('.fa-github');
        expect(css).not.toContain('@font-face');
        expect(css).not.toContain('.woff2');
    });

    it('leaves no FontAwesome font-family or PUA glyph rules in static CSS', () => {
        const cssFiles: string[] = [];
        walkFiles(path.join(REPO_ROOT, 'static', 'styles'), cssFiles);
        const offending: string[] = [];
        for (const file of cssFiles) {
            if (!file.endsWith('.css')) continue;
            const txt = fs.readFileSync(file, 'utf8');
            const rel = path.relative(REPO_ROOT, file);
            if (/Font Awesome/i.test(txt)) {
                offending.push(`Font Awesome font-family (${rel})`);
            }
            for (const m of txt.matchAll(/content:\s*["']\\([ef][0-9a-f]{3})["']/gi)) {
                offending.push(`PUA glyph \\${m[1]} (${rel})`);
            }
        }
        expect(offending).toEqual([]);
    });
});
