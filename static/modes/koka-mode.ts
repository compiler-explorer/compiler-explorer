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

monaco.languages.register({id: 'koka'});

// Keywords follow reservedNames in Koka's src/Syntax/Lexer.x, leaving out the deprecated and future-reserved ones.
monaco.languages.setMonarchTokensProvider('koka', {
    keywords: [
        'abstract',
        'alias',
        'as',
        'con',
        'ctl',
        'ctx',
        'effect',
        'elif',
        'else',
        'exists',
        'extern',
        'final',
        'fn',
        'forall',
        'fun',
        'handle',
        'handler',
        'hole',
        'if',
        'import',
        'in',
        'infix',
        'infixl',
        'infixr',
        'mask',
        'match',
        'module',
        'named',
        'override',
        'pub',
        'raw',
        'return',
        'some',
        'struct',
        'then',
        'type',
        'val',
        'var',
        'with',
    ],
    builtins: ['True', 'False', 'Nothing', 'Just', 'Nil', 'Cons'],
    // Identifiers may contain dashes (is-even) and end in primes (x'), see @lowerid in Koka's lexer.
    identifier: /@?[a-z][\w]*(?:-[a-zA-Z][\w]*)*'*/,
    typeIdentifier: /@?[A-Z][\w]*(?:-[a-zA-Z][\w]*)*'*/,
    symbols: /[$%&*+~!\\^#=.:\-|<>/]+/,
    tokenizer: {
        root: [
            [/\/\/.*$/, 'comment'],
            [/\/\*/, 'comment', '@comment'],
            // The state remembers the closing delimiter: r#"..."# ends at "#.
            [/r(#*)"/, {token: 'string', next: '@rawstring."$1'}],
            [/@typeIdentifier/, {cases: {'@builtins': 'constant', '@default': 'type.identifier'}}],
            [/@identifier/, {cases: {'@keywords': 'keyword', '@default': 'identifier'}}],
            [/_[\w]*/, 'identifier'],
            [/0[xX][0-9a-fA-F]+(?:_[0-9a-fA-F]+)*/, 'number.hex'],
            [/\d+(?:_\d+)*\.\d+(?:_\d+)*(?:[eE][+-]?\d+)?/, 'number.float'],
            [/\d+(?:_\d+)*/, 'number'],
            [/"/, 'string', '@string'],
            [/'(?:[^\\']|\\(?:[nrt\\'"]|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{6}))'/, 'string'],
            [/@symbols/, 'operator'],
            [/[{}()[\]]/, '@brackets'],
            [/[,;?]/, 'delimiter'],
        ],
        comment: [
            [/[^/*]+/, 'comment'],
            [/\/\*/, 'comment', '@push'],
            [/\*\//, 'comment', '@pop'],
            [/[/*]/, 'comment'],
        ],
        string: [
            [/[^\\"]+/, 'string'],
            [/\\(?:[nrt\\'"]|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{6})/, 'string.escape'],
            [/\\./, 'string.escape.invalid'],
            [/"/, 'string', '@pop'],
        ],
        rawstring: [
            [
                /"#*/,
                {
                    cases: {
                        '$0==$S2': {token: 'string', next: '@pop'},
                        '@default': 'string',
                    },
                },
            ],
            [/[^"]+/, 'string'],
        ],
    },
});

monaco.languages.setLanguageConfiguration('koka', {
    comments: {lineComment: '//', blockComment: ['/*', '*/']},
    brackets: [
        ['{', '}'],
        ['[', ']'],
        ['(', ')'],
    ],
    autoClosingPairs: [
        {open: '{', close: '}'},
        {open: '[', close: ']'},
        {open: '(', close: ')'},
        {open: '"', close: '"', notIn: ['string', 'comment']},
    ],
});
