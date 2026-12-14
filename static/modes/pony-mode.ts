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

monaco.languages.register({id: 'pony'});

monaco.languages.setMonarchTokensProvider('pony', {
    keywords: [
        '__loc',
        'actor',
        'addressof',
        'and',
        'as',
        'be',
        'break',
        'class',
        'compile_error',
        'compile_intrinsic',
        'consume',
        'continue',
        'digestof',
        'do',
        'else',
        'elseif',
        'embed',
        'end',
        'error',
        'false',
        'for',
        'fun',
        'if',
        'ifdef',
        'iftype',
        'in',
        'interface',
        'is',
        'isnt',
        'let',
        'match',
        'new',
        'not',
        'object',
        'or',
        'primitive',
        'recover',
        'repeat',
        'return',
        'struct',
        'then',
        'this',
        'trait',
        'true',
        'try',
        'type',
        'until',
        'use',
        'var',
        'where',
        'while',
        'with',
        'xor',
    ],
    capabilities: ['box', 'iso', 'ref', 'tag', 'trn', 'val'],
    tokenizer: {
        root: [
            [/\/\/.*$/, 'comment'],
            [/\/\*/, 'comment', '@comment'],
            [/"""/, 'string', '@docstring'],
            [/"/, 'string', '@string'],
            // A character literal may hold several characters or escapes, which Pony packs into one integer.
            [/'(?:[^\\']|\\.)+'/, 'string'],
            [/#(?:read|send|share|alias|any)\b/, 'keyword'],
            [/[A-Z]\w*'*/, 'type.identifier'],
            [/[a-z_]\w*'*/, {cases: {'@keywords': 'keyword', '@capabilities': 'keyword', '@default': 'identifier'}}],
            [/0[bB][01_]+/, 'number.binary'],
            [/0[xX][0-9a-fA-F_]+/, 'number.hex'],
            [/\d[\d_]*(?:\.\d[\d_]*)?(?:[eE][+-]?\d[\d_]*)?/, 'number'],
            [/[{}()[\]]/, '@brackets'],
            [/[=><!+\-*/%&|^~?.,:;@]/, 'operator'],
        ],
        // Pony block comments nest.
        comment: [
            [/[^/*]+/, 'comment'],
            [/\/\*/, 'comment', '@push'],
            [/\*\//, 'comment', '@pop'],
            [/[/*]/, 'comment'],
        ],
        string: [
            [/[^\\"]+/, 'string'],
            [/\\(?:[\\'"0abefnrtv]|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{6})/, 'string.escape'],
            [/\\./, 'string.escape.invalid'],
            [/"/, 'string', '@pop'],
        ],
        docstring: [
            [/[^"]+/, 'string'],
            // A triple-quoted string ends at the last quote of a run of three or more.
            [/"""(?!")/, 'string', '@pop'],
            [/"/, 'string'],
        ],
    },
});

monaco.languages.setLanguageConfiguration('pony', {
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
