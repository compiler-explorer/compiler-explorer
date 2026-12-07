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

import {Win32Compiler} from '../../lib/compilers/win32.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from '../utils.js';

describe('Win32Compiler fixIncompatibleOptions', () => {
    const compiler = new Win32Compiler(
        makeFakeCompilerInfo({exe: 'cl.exe', lang: 'c++'}),
        makeCompilationEnvironment({languages: {'c++': {id: 'c++'}}}),
    );

    it.each(['/source-charset:windows-1252', '-source-charset:windows-1252'])(
        'drops the configured /utf-8 when the user passes %s',
        userOption => {
            const [options] = compiler.fixIncompatibleOptions(['/nologo', '/utf-8'], [userOption], []);
            expect(options).toEqual(['/nologo']);
        },
    );

    it.each(['/execution-charset:windows-1252', '-execution-charset:windows-1252'])(
        'drops the configured /utf-8 when the user passes %s',
        userOption => {
            const [options] = compiler.fixIncompatibleOptions(['/nologo', '/utf-8'], [userOption], []);
            expect(options).toEqual(['/nologo']);
        },
    );

    it('drops a configured -utf-8 as well', () => {
        const [options] = compiler.fixIncompatibleOptions(['/nologo', '-utf-8'], ['/source-charset:windows-1252'], []);
        expect(options).toEqual(['/nologo']);
    });

    it('keeps /utf-8 when no charset option is given', () => {
        const [options] = compiler.fixIncompatibleOptions(['/nologo', '/utf-8'], ['/O2'], []);
        expect(options).toEqual(['/nologo', '/utf-8']);
    });

    it('does not modify the array it was given', () => {
        const original = ['/nologo', '/utf-8'];
        compiler.fixIncompatibleOptions(original, ['-source-charset:windows-1252'], []);
        expect(original).toEqual(['/nologo', '/utf-8']);
    });
});
