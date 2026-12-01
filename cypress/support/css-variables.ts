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

// Theme colours are CSS custom properties defined on a few scope elements (the page root for ours; each
// `.monaco-editor`, `.monaco-diff-editor` and `.monaco-component` for Monaco's). Anything rendered outside every scope, such as a popup hosted in the wrong place by a
// new Monaco release, silently loses them: a rule like `background-color: var(--vscode-menu-background)` falls back to
// transparent. This finds rendered elements that use a variable which a scope defines but which hasn't reached them.
// Variables no scope defines are skipped: Monaco's CSS refers to many workbench ones that the standalone editor never
// sets.

type Use = {property: string; variable: string};

/** The index of the quote that closes the string opening at `start`, honouring backslash escapes. */
function endOfString(text: string, start: number) {
    let i = start + 1;
    while (i < text.length && text[i] !== text[start]) i += text[i] === '\\' ? 2 : 1;
    return Math.min(i, text.length - 1);
}

/**
 * The variables a value reads with no fallback, ignoring any inside another var()'s fallback. Without a fallback an
 * unset variable makes the whole declaration invalid, which for colours means transparent or inherited.
 */
export function variablesWithoutFallback(value: string): string[] {
    const found: string[] = [];
    // One entry per open parenthesis: whether it belongs to a var(), and whether that var() has a fallback.
    const open: {isVar: boolean; name: string; hasFallback: boolean}[] = [];
    for (let i = 0; i < value.length; i++) {
        const c = value[i];
        if (c === '"' || c === "'") {
            i = endOfString(value, i);
        } else if (c === '(') {
            const isVar = /var$/.test(value.slice(Math.max(0, i - 3), i));
            const name = isVar ? (/^\s*(--[\w-]+)/.exec(value.slice(i + 1))?.[1] ?? '') : '';
            open.push({isVar, name, hasFallback: false});
        } else if (c === ',' && open.length > 0) {
            open[open.length - 1].hasFallback = true;
        } else if (c === ')') {
            const closed = open.pop();
            const insideAnotherVar = open.some(entry => entry.isVar);
            if (closed?.isVar && closed.name && !closed.hasFallback && !insideAnotherVar) found.push(closed.name);
        }
    }
    return found;
}

/** Declarations from `cssText`, so that shorthands such as `border-left: 2px var(--x) solid` are seen whole. */
export function declarationsIn(cssText: string): {property: string; value: string}[] {
    const declarations: {property: string; value: string}[] = [];
    let depth = 0;
    let start = 0;
    for (let i = 0; i <= cssText.length; i++) {
        const c = cssText[i];
        if (c === '"' || c === "'") i = endOfString(cssText, i);
        else if (c === '(') depth++;
        else if (c === ')') depth--;
        else if ((c === ';' && depth === 0) || i === cssText.length) {
            const declaration = cssText.slice(start, i);
            const colon = declaration.indexOf(':');
            if (colon > 0)
                declarations.push({
                    property: declaration.slice(0, colon).trim(),
                    value: declaration.slice(colon + 1).trim(),
                });
            start = i + 1;
        }
    }
    return declarations;
}

function usesIn(style: CSSStyleDeclaration): Use[] {
    const uses: Use[] = [];
    for (const {property, value} of declarationsIn(style.cssText)) {
        if (property.startsWith('--')) continue;
        for (const variable of variablesWithoutFallback(value)) uses.push({property, variable});
    }
    return uses;
}

class UnresolvedVariableFinder {
    private readonly scopes: Element[];
    private readonly definedCache = new Map<string, boolean>();
    readonly problems = new Set<string>();

    constructor(private readonly win: Window & typeof globalThis) {
        this.scopes = [
            win.document.documentElement,
            ...win.document.querySelectorAll('.monaco-editor, .monaco-diff-editor, .monaco-component'),
        ];
    }

    private isDefined(variable: string) {
        let result = this.definedCache.get(variable);
        if (result === undefined) {
            result = this.scopes.some(scope => this.win.getComputedStyle(scope).getPropertyValue(variable).trim());
            this.definedCache.set(variable, result);
        }
        return result;
    }

    private check(element: Element, uses: Use[], source: string) {
        if (uses.length === 0 || element.getClientRects().length === 0) return;
        const computed = this.win.getComputedStyle(element);
        for (const {property, variable} of uses) {
            if (!computed.getPropertyValue(variable).trim() && this.isDefined(variable)) {
                const name = element.getAttribute('class') || element.tagName;
                this.problems.add(`${source}: ${property} uses ${variable}, unset on rendered "${name}"`);
            }
        }
    }

    private walkRules(rules: CSSRuleList, root: Document | ShadowRoot, parentSelector?: string) {
        for (const rule of rules) {
            if (rule instanceof this.win.CSSStyleRule) {
                const selector = resolveNesting(rule.selectorText, parentSelector);
                this.walkRules(rule.cssRules, root, selector);
                const uses = usesIn(rule.style);
                if (uses.length > 0) this.checkSelector(root, selector, uses);
            } else if (rule instanceof this.win.CSSImportRule) {
                if (rule.styleSheet) this.walkSheet(rule.styleSheet, root);
            } else if (rule instanceof this.win.CSSMediaRule) {
                if (this.win.matchMedia(rule.media.mediaText).matches)
                    this.walkRules(rule.cssRules, root, parentSelector);
            } else if (rule instanceof this.win.CSSSupportsRule) {
                if (this.win.CSS.supports(rule.conditionText)) this.walkRules(rule.cssRules, root, parentSelector);
            } else if (parentSelector && 'style' in rule) {
                // Declarations after a nested rule (CSSNestedDeclarations) apply to the parent's elements.
                const uses = usesIn((rule as CSSRule & {style: CSSStyleDeclaration}).style);
                if (uses.length > 0) this.checkSelector(root, parentSelector, uses);
            } else if (rule instanceof this.win.CSSGroupingRule) {
                // @layer, @container and the like: check the rules inside and let element matching sort it out.
                this.walkRules(rule.cssRules, root, parentSelector);
            }
        }
    }

    private checkSelector(root: Document | ShadowRoot, selector: string, uses: Use[]) {
        let elements: NodeListOf<Element>;
        try {
            elements = root.querySelectorAll(withoutPseudoElements(selector));
        } catch {
            return; // `:host` and friends only mean something inside the stylesheet's own matching.
        }
        for (const element of elements) this.check(element, uses, selector);
    }

    private walkSheet(sheet: CSSStyleSheet, root: Document | ShadowRoot) {
        let rules: CSSRuleList;
        try {
            rules = sheet.cssRules;
        } catch {
            return; // cross-origin stylesheet
        }
        this.walkRules(rules, root);
    }

    scan(root: Document | ShadowRoot) {
        for (const element of root.querySelectorAll<HTMLElement>('[style*="var(--"]'))
            this.check(element, usesIn(element.style), 'inline style');
        for (const sheet of [...root.styleSheets, ...root.adoptedStyleSheets]) this.walkSheet(sheet, root);
    }
}

/** Splits a selector list on its top-level commas. */
function selectorList(selector: string): string[] {
    const parts: string[] = [];
    let depth = 0;
    let start = 0;
    for (let i = 0; i < selector.length; i++) {
        const c = selector[i];
        if (c === '(' || c === '[') depth++;
        else if (c === ')' || c === ']') depth--;
        else if (c === ',' && depth === 0) {
            parts.push(selector.slice(start, i).trim());
            start = i + 1;
        }
    }
    parts.push(selector.slice(start).trim());
    return parts;
}

export function resolveNesting(selector: string, parentSelector?: string) {
    if (!parentSelector) return selector;
    const parent = `:is(${parentSelector})`;
    return selectorList(selector)
        .map(part => (part.includes('&') ? part.split('&').join(parent) : `${parent} ${part}`))
        .join(', ');
}

export function withoutPseudoElements(selector: string) {
    return selector.replace(/::[\w-]+(\([^)]*\))?|:(before|after|first-line|first-letter)(?![\w-])/g, '');
}

export function findUnresolvedCssVariables(win: Window & typeof globalThis): string[] {
    const roots: (Document | ShadowRoot)[] = [win.document];
    for (let i = 0; i < roots.length; i++) {
        for (const element of roots[i].querySelectorAll('*')) if (element.shadowRoot) roots.push(element.shadowRoot);
    }
    const finder = new UnresolvedVariableFinder(win);
    for (const root of roots) finder.scan(root);
    return [...finder.problems];
}
