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

// https://blood-lang.org/, after the TextMate grammar in the compiler's repository
function definition(): monaco.languages.IMonarchLanguage {
    return {
        defaultToken: '',

        brackets: [
            {open: '{', close: '}', token: 'delimiter.curly'},
            {open: '[', close: ']', token: 'delimiter.square'},
            {open: '(', close: ')', token: 'delimiter.parenthesis'},
        ],

        keywords: [
            'assert',
            'break',
            'bundle',
            'catch',
            'const',
            'continue',
            'default',
            'defer',
            'dyn',
            'else',
            'ensures',
            'enum',
            'errdefer',
            'extern',
            'fail',
            'fails',
            'false',
            'fn',
            'for',
            'from',
            'if',
            'impl',
            'in',
            'is',
            'layer',
            'let',
            'linear',
            'loop',
            'match',
            'move',
            'mut',
            'namespace',
            'needs',
            'priv',
            'prop',
            'provide',
            'pub',
            'quote',
            'requires',
            'return',
            'self',
            'Self',
            'service',
            'shareable',
            'struct',
            'test',
            'trait',
            'true',
            'try',
            'type',
            'view',
            'where',
            'while',
        ],

        // These are ordinary names unless a block follows.
        blockKeywords: ['all', 'fork', 'race', 'race_ok', 'scope'],

        typeKeywords: ['bool', 'str', 'u8', 'u16', 'u32', 'u64', 'i8', 'i16', 'i32', 'i64', 'f16', 'f32', 'f64'],

        escapes: /\\(?:["'\\nrt0]|x[0-9a-fA-F]{2}|u\{\+?[0-9a-fA-F]+\})/,
        intSuffix: /(?:[ui](?:8|16|32|64))?/,

        tokenizer: {
            root: [[/[{}]/, '@brackets'], {include: '@code'}],

            code: [
                [/[ \t\r\n]+/, 'white'],
                [/\/\/\/.*$/, 'comment.doc'],
                [/\/\/.*$/, 'comment'],
                [/@#?[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*/, 'annotation'],

                [/r(#*)"/, {token: 'string', next: '@rawString.$1'}],
                [/"""[ \t]*$/, {token: 'string', next: '@blockString'}],
                [/[bc]"/, {token: 'string', next: '@bytes'}],
                [/"/, {token: 'string', next: '@string'}],
                [/'[^\\']'/, 'string'],
                [/(')(@escapes)(')/, ['string', 'string.escape', 'string']],

                [/r#[a-zA-Z_]\w*/, 'identifier'],
                // after a dot, a keyword is a plain member name
                [/(\.)([a-z_]\w*)/, ['delimiter', 'identifier']],
                [/(fn)(\s+)([a-zA-Z_][\w.]*)/, ['keyword', 'white', 'entity.name.function']],
                [
                    /[a-z_]\w*(?=\s*\{)/,
                    {
                        cases: {
                            '@blockKeywords': 'keyword',
                            '@typeKeywords': 'keyword.type',
                            '@keywords': 'keyword',
                            '@default': 'identifier',
                        },
                    },
                ],
                [
                    /[a-z_]\w*/,
                    {
                        cases: {
                            '@typeKeywords': 'keyword.type',
                            '@keywords': 'keyword',
                            '@default': 'identifier',
                        },
                    },
                ],
                [/[A-Z]\w*/, {cases: {'@keywords': 'keyword', '@default': 'type.identifier'}}],

                [/0[xX][0-9a-fA-F_]+?@intSuffix\b/, 'number.hex'],
                [/0[oO][0-7_]+@intSuffix\b/, 'number.octal'],
                [/0[bB][01_]+@intSuffix\b/, 'number.binary'],
                [/\d[\d_]*\.\d[\d_]*(?:[eE][-+]?\d[\d_]*)?(?:f32|f64)?/, 'number.float'],
                [/\d[\d_]*(?:[eE][-+]?\d[\d_]*(?:f32|f64)?|f32|f64)\b/, 'number.float'],
                [/\d[\d_]*@intSuffix/, 'number'],

                [/[()[\]]/, '@brackets'],
                [/[,;:]/, 'delimiter'],
                [/[=><!?&|+\-*/^%~.]+/, 'operator'],
            ],

            rawString: [
                [/"(#*)/, {cases: {'$1==$S2': {token: 'string', next: '@pop'}, '@default': {token: 'string'}}}],
                [/[^"]+/, 'string'],
            ],

            blockString: [[/^[ \t]*"""/, {token: 'string', next: '@pop'}], {include: '@interpolated'}, [/"/, 'string']],

            string: [{include: '@interpolated'}, [/"/, {token: 'string', next: '@pop'}]],

            bytes: [
                [/@escapes/, 'string.escape'],
                [/\\./, 'string.escape.invalid'],
                [/[^\\"]+/, 'string'],
                [/"/, {token: 'string', next: '@pop'}],
            ],

            interpolated: [
                [/\$\$/, 'string.escape'],
                [/\$\{/, {token: 'delimiter.bracket', next: '@interpolation'}],
                [/\$[a-zA-Z_]\w*/, 'variable'],
                [/@escapes/, 'string.escape'],
                [/\\./, 'string.escape.invalid'],
                [/[^\\"$]+/, 'string'],
                [/\$/, 'string'],
            ],

            interpolation: [
                [/\{/, {token: 'delimiter.bracket', next: '@interpolation'}],
                [/\}/, {token: 'delimiter.bracket', next: '@pop'}],
                {include: '@code'},
            ],
        },
    };
}

const configuration: monaco.languages.LanguageConfiguration = {
    comments: {lineComment: '//'},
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
};

const def = definition();
monaco.languages.register({id: 'blood'});
monaco.languages.setMonarchTokensProvider('blood', def);
monaco.languages.setLanguageConfiguration('blood', configuration);

export default def;
