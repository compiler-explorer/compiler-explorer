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
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

import {beforeEach, describe, expect, it} from 'vitest';

import {sortedList, trackHistory} from '../history.js';

class FakeLayout {
    private handler: (() => void) | null = null;

    constructor(private config: any) {}

    on(event: string, handler: () => void): void {
        if (event === 'stateChanged') this.handler = handler;
    }

    toConfig(): any {
        return this.config;
    }

    /** Changes the layout and waits out the history's debounce. */
    async change(config: any): Promise<void> {
        this.config = config;
        this.handler?.();
        await new Promise(resolve => setTimeout(resolve, 600));
    }
}

function editor(source: string) {
    return {type: 'component', componentName: 'codeEditor', componentState: {lang: 'c++', source}};
}

function layoutOf(...components: any[]) {
    return {content: [{type: 'row', content: components}]};
}

function componentNames(config: any): string[] {
    return config.content.flatMap((c: any) => (c.content ? componentNames(c) : [c.componentName]));
}

describe('History', () => {
    beforeEach(() => {
        window.localStorage.clear();
    });

    it('keeps the latest layout when the sources have not changed', async () => {
        const layout = new FakeLayout(layoutOf(editor('int x;')));
        trackHistory(layout);
        await layout.change(layoutOf(editor('int x;')));

        await layout.change(layoutOf(editor('int x;'), {type: 'component', componentName: 'tree', componentState: {}}));

        const entries = sortedList();
        expect(entries).toHaveLength(1);
        expect(componentNames(entries[0].config)).toEqual(['codeEditor', 'tree']);
    });

    it('does not replace an entry with a layout that has fewer sources', async () => {
        const layout = new FakeLayout(layoutOf(editor('int a;'), editor('int b;')));
        trackHistory(layout);
        await layout.change(layoutOf(editor('int a;'), editor('int b;')));

        await layout.change(layoutOf(editor('int a;')));

        const entries = sortedList();
        expect(entries.map(e => e.sources.map(s => s.source))).toEqual([['int a;'], ['int a;', 'int b;']]);
    });
});
