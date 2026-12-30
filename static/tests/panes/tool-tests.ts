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

import {afterEach, describe, expect, it, vi} from 'vitest';

import {Tool} from '../../panes/tool.js';
import {toolsService} from '../../services/tools.service.js';

function makeTool() {
    const tool = Object.create(Tool.prototype) as Tool;
    const toggleUsable = vi.fn();
    Object.assign(tool, {compilerInfo: {editorId: 1}, toolId: 'clangtidytrunk', toggleUsable});
    return {tool, toggleUsable};
}

describe('Tool language changes', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('ignores a language lookup that finishes after a newer one', async () => {
        const lookups: Record<string, (tools: any) => void> = {};
        vi.spyOn(toolsService, 'getToolsForLang').mockImplementation(
            langId => new Promise(resolve => (lookups[langId] = resolve)),
        );
        const {tool, toggleUsable} = makeTool();

        const toC = tool.onLanguageChange(1, 'c');
        const toCpp = tool.onLanguageChange(1, 'c++');
        lookups['c++']({clangtidytrunk: {}});
        await toCpp;
        lookups.c({});
        await toC;

        expect(toggleUsable.mock.calls).toEqual([[true]]);
    });

    it('leaves the pane alone when the lookup fails', async () => {
        vi.spyOn(toolsService, 'getToolsForLang').mockRejectedValue(new Error('offline'));
        const {tool, toggleUsable} = makeTool();

        await tool.onLanguageChange(1, 'c++');

        expect(toggleUsable).not.toHaveBeenCalled();
    });
});
