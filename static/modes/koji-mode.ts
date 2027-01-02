// Copyright (c) 2027, Compiler Explorer Authors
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

import type * as monaco from 'monaco-editor';

import {defineMonarchMode} from './mode-trait.js';

const tokens: monaco.languages.IMonarchLanguage = {
    defaultToken: 'invalid',

    // The keywords of compiler/lexer.kj in https://github.com/koji-language/koji, with the constants and `self`.
    // `var`, `const` and `let` are reserved there to point to `mut` and `immut`.
    keywords: [
        'and',
        'async',
        'await',
        'break',
        'const',
        'continue',
        'default',
        'else',
        'export',
        'fallthrough',
        'false',
        'for',
        'from',
        'function',
        'if',
        'immut',
        'import',
        'in',
        'interface',
        'is',
        'let',
        'match',
        'mut',
        'not',
        'or',
        'return',
        'self',
        'take',
        'true',
        'type',
        'var',
        'while',
    ],

    typeKeywords: ['boolean', 'byte', 'char', 'decimal', 'float', 'int', 'string', 'void'],

    escapes: /\\[\s\S]/,

    tokenizer: {
        root: [
            [/[ \t\r\n]+/, 'white'],
            [/#.*$/, 'comment'],
            // `test 'name'`: a test block, at the top level of a file.
            [/^test(?=[ \t]+['"])/, 'keyword'],

            [
                /[a-z_][\w]*/,
                {
                    cases: {
                        '@keywords': 'keyword',
                        '@typeKeywords': 'type',
                        '@default': 'identifier',
                    },
                },
            ],
            [/[A-Z][\w]*/, 'type.identifier'],

            // Numbers, as compiler/lexer.kj reads them.
            [/0[xX][0-9a-fA-F]*\.?[0-9a-fA-F]*([pP][+-]?\d+)?/, 'number.hex'],
            [/\d+(\.\d+)?[eE][+-]?\d+/, 'number.float'],
            [/\d+\.\d+/, 'number.float'],
            [/\d+/, 'number'],

            [/'/, 'string', '@single'],
            [/"/, 'string', '@double'],
            [/`/, 'string', '@template'],

            [/[{}()[\]]/, '@brackets'],
            [/=>|->|\.\.|(\*\*|\/\/|<<|>>|[-+*/%&|^=!<>])=?|[~?]/, 'operator'],
            [/[,.;:]/, 'delimiter'],
        ],

        single: [
            [/@escapes/, 'string.escape'],
            [/'/, 'string', '@pop'],
            [/[^\\']+/, 'string'],
        ],

        double: [
            [/@escapes/, 'string.escape'],
            [/"/, 'string', '@pop'],
            [/[^\\"]+/, 'string'],
        ],

        template: [
            [/@escapes/, 'string.escape'],
            [/\$\{/, 'delimiter.bracket', '@interpolation'],
            [/`/, 'string', '@pop'],
            [/[^\\`$]+/, 'string'],
            [/\$/, 'string'],
        ],

        interpolation: [[/\}/, 'delimiter.bracket', '@pop'], [/\{/, '@brackets', '@braces'], {include: 'root'}],

        braces: [[/\}/, '@brackets', '@pop'], [/\{/, '@brackets', '@push'], {include: 'root'}],
    },
};

const configuration: monaco.languages.LanguageConfiguration = {
    comments: {
        lineComment: '#',
    },
    brackets: [
        ['{', '}'],
        ['[', ']'],
        ['(', ')'],
    ],
    autoClosingPairs: [
        {open: '{', close: '}'},
        {open: '[', close: ']'},
        {open: '(', close: ')'},
        {open: "'", close: "'", notIn: ['string', 'comment']},
        {open: '"', close: '"', notIn: ['string', 'comment']},
        {open: '`', close: '`', notIn: ['string', 'comment']},
    ],
    surroundingPairs: [
        {open: '{', close: '}'},
        {open: '[', close: ']'},
        {open: '(', close: ')'},
        {open: "'", close: "'"},
        {open: '"', close: '"'},
        {open: '`', close: '`'},
    ],
};

defineMonarchMode({id: 'koji', tokens, configuration});
