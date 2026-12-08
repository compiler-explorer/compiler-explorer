// Copyright (c) 2026, Athumjs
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

function definition(): monaco.languages.IMonarchLanguage {
    return {
        defaultToken: 'invalid',

        keywords: [
            'const',
            'var',
            'set',
            'struct',
            'enum',
            'import',
            'using',
            'extern',
            'public',
            'private',
            'if',
            'else',
            'do',
            'while',
            'for',
            'return',
            'break',
            'continue',
            'as',
            'sizeof',
            'this',
            'true',
            'false',
        ],

        typeKeywords: [
            'void',
            'bool',
            'char',
            'byte',
            'ubyte',
            'short',
            'ushort',
            'int',
            'uint',
            'long',
            'ulong',
            'float',
            'double',
            'auto',
            'typeof',
        ],

        operators: [
            '=',
            '+=',
            '-=',
            '*=',
            '/=',
            '%=',
            '|=',
            '^=',
            '&=',
            '<<=',
            '>>=',
            '+',
            '-',
            '*',
            '/',
            '%',
            '!',
            '==',
            '!=',
            '>',
            '>=',
            '<',
            '<=',
            '~',
            '|',
            '^',
            '&',
            '<<',
            '>>',
            '||',
            '&&',
            '++',
            '--',
            '?',
            ':',
        ],

        symbols: /[=><!~?:&|+\-*/^%]+/,

        tokenizer: {
            root: [
                [
                    /[a-zA-Z_]\w*/,
                    {
                        cases: {
                            '@typeKeywords': 'keyword.type',
                            '@keywords': 'keyword',
                            '@default': 'identifier',
                        },
                    },
                ],

                {include: '@whitespace'},
                [/[{}()[\]]/, '@brackets'],

                [/::|\.\.\./, 'delimiter'],
                [/@[a-zA-Z_]\w*/, 'annotation'],

                [
                    /@symbols/,
                    {
                        cases: {
                            '@operators': 'operator',
                            '@default': '',
                        },
                    },
                ],

                [/\d*\.\d+([eE][-+]?\d+)?[fF]?/, 'number.float'],
                [/0[xX][0-9a-fA-F_]*[0-9a-fA-F][uU]?[lL]?/, 'number.hex'],
                [/0[oO][0-7_]*[0-7][uU]?[lL]?/, 'number.octal'],
                [/0[bB][0-1_]*[0-1][uU]?[lL]?/, 'number.binary'],
                [/[0-9][0-9_]*[uU]?[lL]?/, 'number'],

                [/\$"/, 'string.quote', '@templateString'],
                [/"([^"\\]|\\.)*"/, 'string'],
                [/'([^'\\]|\\.)*'/, 'string'],

                [/[;,.]/, 'delimiter'],
            ],

            whitespace: [
                [/[ \t\r\n]+/, 'white'],
                [/\/\*/, 'comment', '@comment'],
                [/\/\/.*$/, 'comment'],
            ],

            comment: [
                [/[^/*]+/, 'comment'],
                [/\*\//, 'comment', '@pop'],
                [/[/*]/, 'comment'],
            ],

            templateString: [
                [/{/, {token: 'delimiter.bracket', next: '@templateExpr'}],
                [/[^\\"{]+/, 'string'],
                [/\\./, 'string.escape'],
                [/"/, 'string.quote', '@pop'],
            ],

            templateExpr: [[/}/, {token: 'delimiter.bracket', next: '@pop'}], {include: '@root'}],
        },
    };
}

const def = definition();
monaco.languages.register({id: 'wlang'});
monaco.languages.setMonarchTokensProvider('wlang', def);

export default def;
