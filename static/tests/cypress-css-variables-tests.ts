// Copyright (c) 2026, Compiler Explorer Authors
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     Redistributions of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//     Redistributions in binary form must reproduce the above copyright
//     notice, this list of conditions and the following disclaimer in the
//     documentation and/or other materials provided with the distribution.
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

import {
    declarationsIn,
    resolveNesting,
    variablesWithoutFallback,
    withoutPseudoElements,
} from '../../cypress/support/css-variables.js';

describe('variablesWithoutFallback', () => {
    it.each([
        ['var(--a)', ['--a']],
        ['2px var(--a) solid', ['--a']],
        ['var( --a )', ['--a']],
        ['var(--a, red)', []],
        ['var(--a, var(--b))', []],
        ['color-mix(in srgb, var(--a) 50%, var(--b))', ['--a', '--b']],
        ['calc(var(--a) * 2)', ['--a']],
        ['red', []],
        ['"var(--a)"', []],
        ["'(' var(--a)", ['--a']],
    ])('finds the unguarded variables in %s', (value, expected) => {
        expect(variablesWithoutFallback(value)).toEqual(expected);
    });
});

describe('declarationsIn', () => {
    it('splits on semicolons outside parentheses only', () => {
        expect(declarationsIn('border-left: 2px var(--a) solid; background: url("a;b"); --x: 1px;')).toEqual([
            {property: 'border-left', value: '2px var(--a) solid'},
            {property: 'background', value: 'url("a;b")'},
            {property: '--x', value: '1px'},
        ]);
    });
});

describe('declarationsIn with strings', () => {
    it('is not thrown by parentheses or semicolons in strings', () => {
        expect(declarationsIn("content: ')'; color: var(--a); --b: var(--c)")).toEqual([
            {property: 'content', value: "')'"},
            {property: 'color', value: 'var(--a)'},
            {property: '--b', value: 'var(--c)'},
        ]);
    });

    it('keeps the last declaration after an unterminated string', () => {
        expect(declarationsIn("color: var(--a); content: 'x")).toEqual([
            {property: 'color', value: 'var(--a)'},
            {property: 'content', value: "'x"},
        ]);
    });
});

describe('withoutPseudoElements', () => {
    it.each([
        ['.a::before', '.a'],
        ['.a:after', '.a'],
        ['.a::-webkit-scrollbar-thumb', '.a'],
        ['.a::part(x)', '.a'],
        ['input:placeholder-shown', 'input:placeholder-shown'],
        ['input:-webkit-autofill', 'input:-webkit-autofill'],
        ['.a:hover', '.a:hover'],
    ])('turns %s into %s', (selector, expected) => {
        expect(withoutPseudoElements(selector)).toBe(expected);
    });
});

describe('resolveNesting', () => {
    it.each([
        ['.b', undefined, '.b'],
        ['&:hover', '.a', ':is(.a):hover'],
        ['.b, .c', '.a', ':is(.a) .b, :is(.a) .c'],
        ['> .b, .c:is(.d, .e)', '.a', ':is(.a) > .b, :is(.a) .c:is(.d, .e)'],
        ['> .b', '.a', ':is(.a) > .b'],
    ])('resolves %s under %s', (selector, parent, expected) => {
        expect(resolveNesting(selector, parent)).toBe(expected);
    });
});
