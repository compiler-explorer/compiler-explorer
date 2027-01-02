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

import {versionedDocumentationUrl} from '../asm-docs-url.js';

const latest = 'https://docs.python.org/3/library/dis.html#opcode-BINARY_OP';

describe('Versioned documentation links', () => {
    it("links a Python opcode to the docs of the compiler's version", () => {
        expect(versionedDocumentationUrl(latest, 'python', '3.12')).toBe(
            'https://docs.python.org/3.12/library/dis.html#opcode-BINARY_OP',
        );
        expect(versionedDocumentationUrl(latest, 'python', '3.5')).toBe(
            'https://docs.python.org/3.5/library/dis.html#opcode-BINARY_OP',
        );
    });

    it('takes the major and minor version from a nightly or PyPy semver', () => {
        expect(versionedDocumentationUrl(latest, 'python', '3.11 (nightly)')).toBe(
            'https://docs.python.org/3.11/library/dis.html#opcode-BINARY_OP',
        );
        expect(versionedDocumentationUrl(latest, 'python', '2.7')).toBe(
            'https://docs.python.org/2.7/library/dis.html#opcode-BINARY_OP',
        );
        expect(versionedDocumentationUrl(latest, 'python', '3.12.1')).toBe(
            'https://docs.python.org/3.12/library/dis.html#opcode-BINARY_OP',
        );
    });

    it('keeps the latest docs when the semver has no major.minor version', () => {
        expect(versionedDocumentationUrl(latest, 'python', undefined)).toBe(latest);
        expect(versionedDocumentationUrl(latest, 'python', '')).toBe(latest);
        expect(versionedDocumentationUrl(latest, 'python', 'trunk')).toBe(latest);
    });

    it('leaves other instruction sets and other links alone', () => {
        expect(versionedDocumentationUrl(latest, 'amd64', '3.12')).toBe(latest);
        expect(versionedDocumentationUrl(latest, null, '3.12')).toBe(latest);
        const java = 'https://docs.oracle.com/javase/specs/jvms/se16/html/jvms-6.html#jvms-6.5.iadd';
        expect(versionedDocumentationUrl(java, 'java', '21')).toBe(java);
        const elsewhere = 'https://example.com/3/library/dis.html';
        expect(versionedDocumentationUrl(elsewhere, 'python', '3.12')).toBe(elsewhere);
    });
});
