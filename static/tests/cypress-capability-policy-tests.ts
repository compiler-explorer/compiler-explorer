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

import {describe, expect, it} from 'vitest';

import {
    CAPABILITY_MODE_ENV_VAR,
    type CapabilityMode,
    type CapabilityModeOptions,
    parseExposedCapabilityMode,
    resolveCapabilityMode,
} from '../../cypress/support/capability-policy.js';

describe('resolveCapabilityMode', () => {
    it.each<[string, CapabilityModeOptions, CapabilityMode]>([
        [
            'explicit strict overrides local darwin',
            {env: {[CAPABILITY_MODE_ENV_VAR]: 'strict'}, platform: 'darwin'},
            'strict',
        ],
        [
            'explicit allow-skip overrides linux and CI',
            {env: {[CAPABILITY_MODE_ENV_VAR]: 'allow-skip', CI: 'true'}, platform: 'linux'},
            'allow-skip',
        ],
        [
            'trims whitespace around explicit value',
            {env: {[CAPABILITY_MODE_ENV_VAR]: '  strict  '}, platform: 'darwin'},
            'strict',
        ],
        [
            'empty explicit value falls through to default',
            {env: {[CAPABILITY_MODE_ENV_VAR]: '   '}, platform: 'darwin'},
            'allow-skip',
        ],
        ['CI overrides darwin default', {env: {CI: 'true'}, platform: 'darwin'}, 'strict'],
        [
            'CI overrides defaultLocalMode allow-skip',
            {env: {CI: '1'}, platform: 'linux', defaultLocalMode: 'allow-skip'},
            'strict',
        ],
        ['non-CI darwin defaults to allow-skip', {env: {}, platform: 'darwin'}, 'allow-skip'],
        ['non-CI linux defaults to strict', {env: {}, platform: 'linux'}, 'strict'],
        ['non-CI win32 defaults to strict', {env: {}, platform: 'win32'}, 'strict'],
        [
            'defaultLocalMode allow-skip applies on non-CI linux (cypress:live)',
            {env: {}, platform: 'linux', defaultLocalMode: 'allow-skip'},
            'allow-skip',
        ],
        [
            'explicit strict overrides defaultLocalMode allow-skip',
            {env: {[CAPABILITY_MODE_ENV_VAR]: 'strict'}, platform: 'darwin', defaultLocalMode: 'allow-skip'},
            'strict',
        ],
    ])('%s', (_name, options, expected) => {
        expect(resolveCapabilityMode(options)).toBe(expected);
    });

    it.each(['bogus', 'STRICT', 'skip', 'true'])(`throws on invalid ${CAPABILITY_MODE_ENV_VAR}=%s`, invalid => {
        expect(() => resolveCapabilityMode({env: {[CAPABILITY_MODE_ENV_VAR]: invalid}, platform: 'linux'})).toThrow(
            new RegExp(`${CAPABILITY_MODE_ENV_VAR}.*strict.*allow-skip`),
        );
    });
});

describe('parseExposedCapabilityMode', () => {
    it.each<[unknown, CapabilityMode]>([
        ['strict', 'strict'],
        ['allow-skip', 'allow-skip'],
        [undefined, 'strict'],
        [null, 'strict'],
        ['', 'strict'],
        ['bogus', 'strict'],
        [42, 'strict'],
    ])('maps exposed %j to %s', (value, expected) => {
        expect(parseExposedCapabilityMode(value)).toBe(expected);
    });
});
