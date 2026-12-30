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

const ICON_MIN_WIDTH_EM = 1.25;

function encodeSvgDataUri(svgText) {
    const viewBoxMatch = svgText.match(/viewBox="([^"]+)"/);
    const viewBox = viewBoxMatch ? viewBoxMatch[1] : '0 0 512 512';
    const [, , rawWidth, rawHeight] = viewBox.split(/\s+/).map(Number);
    const aspectEm = rawWidth && rawHeight ? +(rawWidth / rawHeight).toFixed(4) : ICON_MIN_WIDTH_EM;
    const widthEm = Math.max(ICON_MIN_WIDTH_EM, aspectEm);

    const paths = [...svgText.matchAll(/<path\b[^>]*\bd="([^"]+)"[^>]*\/?>/g)]
        .map(m => `<path d='${m[1]}'/>`)
        .join('');
    if (!paths) {
        throw new Error(`No <path> found in FontAwesome SVG (viewBox=${viewBox})`);
    }

    const compact = `<svg xmlns='http://www.w3.org/2000/svg' viewBox='${viewBox}'>${paths}</svg>`;
    const encoded = compact
        .replace(/%/g, '%25')
        .replace(/#/g, '%23')
        .replace(/"/g, '%22')
        .replace(/</g, '%3C')
        .replace(/>/g, '%3E');

    return {
        uri: `url("data:image/svg+xml,${encoded}")`,
        widthEm,
    };
}

export function buildFontAwesomeSubsetCss(repoRoot, addDependency) {
    const manifestPath = path.join(repoRoot, 'static', 'styles', 'fontawesome-icons.json');
    const faRoot = path.join(repoRoot, 'node_modules', '@fortawesome', 'fontawesome-free');
    const pkgPath = path.join(faRoot, 'package.json');
    const svgRoot = path.join(faRoot, 'svgs');
    if (addDependency) {
        addDependency(manifestPath);
        addDependency(pkgPath);
    }

    const {version} = JSON.parse(fs.readFileSync(pkgPath, 'utf8'));
    const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf8'));
    const rules = [
        `/*!`,
        ` * Font Awesome Free ${version} by @fontawesome - https://fontawesome.com`,
        ` * Icons licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)`,
        ` * License - https://fontawesome.com/license/free`,
        ` * Copyright Fonticons, Inc.`,
        ` */`,
        `:is(.fa, .fas, .far, .fab, .fa-solid, .fa-regular, .fa-brands) {`,
        `    display: inline-block;`,
        `    text-align: center;`,
        `}`,
        `:is(.fa, .fas, .far, .fab, .fa-solid, .fa-regular, .fa-brands)::before {`,
        `    content: "";`,
        `    display: inline-block;`,
        `    width: var(--fa-w, 0);`,
        `    height: 1em;`,
        `    vertical-align: -0.125em;`,
        `    background-color: currentColor;`,
        `    forced-color-adjust: none;`,
        `    -webkit-mask: var(--fa-svg, none) no-repeat center / contain;`,
        `    mask: var(--fa-svg, none) no-repeat center / contain;`,
        `}`,
        `@keyframes fa-spin {`,
        `    0% { transform: rotate(0deg); }`,
        `    100% { transform: rotate(360deg); }`,
        `}`,
        `.fa-spin {`,
        `    animation: fa-spin 2s infinite linear;`,
        `}`,
    ];

    const emitIcon = (style, name, selector) => {
        const svgPath = path.join(svgRoot, style, `${name}.svg`);
        if (addDependency) addDependency(svgPath);
        const svgText = fs.readFileSync(svgPath, 'utf8');
        const {uri, widthEm} = encodeSvgDataUri(svgText);
        rules.push(`${selector} { --fa-svg: ${uri}; --fa-w: ${widthEm}em; }`);
    };

    for (const name of manifest.solid) {
        emitIcon('solid', name, `.fa-${name}`);
    }
    for (const name of manifest.brands) {
        emitIcon('brands', name, `.fa-${name}`);
    }
    for (const name of manifest.regular) {
        emitIcon('regular', name, `:is(.far, .fa-regular).fa-${name}`);
    }

    return `${rules.join('\n')}\n`;
}

export default function fontAwesomeSubsetLoader() {
    const repoRoot = path.resolve(this.context, '..', '..');
    return buildFontAwesomeSubsetCss(repoRoot, dep => this.addDependency(dep));
}
