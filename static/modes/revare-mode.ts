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

import {definition} from './lapila-mode.js';

const keywords = [
    'routine',
    'entity',
    'record',
    'choice',
    'flags',
    'crashable',
    'variant',
    'protocol',
    'var',
    'preset',
    'lateinit',
    'secret',
    'posted',
    'common',
    'me',
    'Me',
    'obeys',
    'needs',
    'relates',
    'everywhere',
    'if',
    'elseif',
    'else',
    'then',
    'when',
    'is',
    'isnot',
    'until',
    'loop',
    'for',
    'with',
    'break',
    'continue',
    'return',
    'throw',
    'todo',
    'becomes',
    'in',
    'to',
    'til',
    'by',
    'steal',
    'import',
    'module',
    'using',
    'as',
    'define',
    'nothing',
    'given',
    'drop',
    'viewing',
    'modifying',
    'and',
    'or',
    'not',
    'true',
    'false',
    'None',
    'none',
    'danger',
    'dangerous',
    'expand',
    'infallible',
    'try',
    'check',
    'inf',
    'nan',
];

monaco.languages.register({id: 'revare'});
monaco.languages.setMonarchTokensProvider('revare', definition(keywords));
