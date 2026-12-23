// Copyright (c) 2026, Compiler Explorer Authors
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     Redistributions of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//     Redistributions in binary form must reproduce the above copyright
//     notice, this list of conditions and the following disclaimer in the
//     documentation and/or other materials provided with the distribution.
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

import JSZip from 'jszip';
import {afterEach, describe, expect, it, vi} from 'vitest';

import {type MultifileFile, MultifileService} from '../multifile-service.js';
import {languagesService} from '../services/languages.service.js';

describe('Loading a project from a zip file', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('keeps precompiled header sources, and still skips unknown files', async () => {
        vi.spyOn(languagesService, 'getLanguagesOrFail').mockReturnValue({
            c: {id: 'c', extensions: ['.c', '.h']},
        } as any);
        const zip = new JSZip();
        zip.file('project/prefix.pch', '#include <stdio.h>\n');
        zip.file('project/logo.png', 'not source');
        zip.file('project/main.c', 'int main() {}\n');
        const upload = Object.assign(await zip.generateAsync({type: 'uint8array'}), {name: 'project.zip'});
        const service = new MultifileService({} as any, {} as any, {} as any);
        const loaded: MultifileFile[] = [];

        await service.loadProjectFromFile(upload, (file: MultifileFile) => loaded.push(file));

        await vi.waitFor(() => expect(loaded.map(file => file.filename)).toContain('main.c'));
        expect(loaded.map(file => [file.filename, file.content])).toEqual([
            ['prefix.pch', '#include <stdio.h>\n'],
            ['main.c', 'int main() {}\n'],
        ]);
    });
});
