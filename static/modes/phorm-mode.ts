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

const definition: monaco.languages.IMonarchLanguage = {
    keywords: [
        'actor',
        'as',
        'break',
        'case',
        'const',
        'continue',
        'default',
        'else',
        'enum',
        'export',
        'extern',
        'false',
        'for',
        'function',
        'if',
        'import',
        'move',
        'operator',
        'return',
        'self',
        'spawn',
        'struct',
        'switch',
        'trait',
        'true',
        'union',
        'while',
    ],
    types: [
        'auto',
        'bool',
        'char',
        'double',
        'float',
        'int',
        'size_t',
        'string',
        'void',
        'i8',
        'i16',
        'i32',
        'i64',
        'u8',
        'u16',
        'u32',
        'u64',
    ],
    tokenizer: {
        root: [
            [/\/\/.*$/, 'comment'],
            [/\/\*/, 'comment', '@comment'],
            [/#[a-zA-Z_]\w*/, 'keyword'],
            [/[a-zA-Z_]\w*/, {cases: {'@keywords': 'keyword', '@types': 'type', '@default': 'identifier'}}],
            [/0[xX][0-9a-fA-F_]+|0[bB][01_]+|\d[\d_]*(?:\.\d+)?(?:[Ee][+-]?\d+)?/, 'number'],
            [/"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|`(?:[^`\\]|\\.)*`/, 'string'],
            [/[{}()[\]]/, '@brackets'],
            [/[.,;:]/, 'delimiter'],
            [/[=><!~?:&|+\-*/%@^]+/, 'operator'],
        ],
        comment: [
            [/\*\//, 'comment', '@pop'],
            [/[^*]+|\*/, 'comment'],
        ],
    },
};

monaco.languages.register({id: 'phorm'});
monaco.languages.setMonarchTokensProvider('phorm', definition);

export default definition;
