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

import {Container} from 'golden-layout';
import $ from 'jquery';
import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {CompilationResult} from '../../../types/compilation/compilation.interfaces.js';
import {CompilerInfo} from '../../../types/compiler.interfaces.js';
import {DiagnosticSeverity} from '../../../types/resultline/resultline.interfaces.js';
import {Hub} from '../../hub.js';
import {Output} from '../../panes/output.js';

const OUTPUT_TEMPLATE = `
<div id="compiler-output">
  <div class="top-bar btn-toolbar options-toolbar bg-light" role="toolbar">
    <div class="btn-group btn-group-sm">
      <button class="btn btn-sm btn-light fs-button" type="button"></button>
      <div class="font-size-list dropdown-menu"></div>
    </div>
    <div class="btn-group btn-group-sm options" role="group">
      <div class="button-checkbox">
        <button class="btn btn-sm btn-light wrap-lines" type="button" title="Wrap lines" data-bind="wrap" aria-pressed="false">
          <span>Wrap lines</span>
        </button>
        <input class="d-none" type="checkbox" />
      </div>
      <div class="button-checkbox">
        <button class="btn btn-sm btn-light ansi-colours active" type="button" title="Ansi colours" data-bind="ansiColours" aria-pressed="true">
          <span>Ansi colours</span>
        </button>
        <input class="d-none" type="checkbox" checked />
      </div>
    </div>
    <div class="btn-group btn-group-sm" role="group">
      <button class="btn btn-sm btn-light select-all" type="button" title="Select all lines"></button>
    </div>
  </div>
  <pre class="content output-content" aria-live="polite" role="log"></pre>
</div>`;

function makeOutputPane(editorId = 1) {
    const emit = vi.fn();
    const eventHub = {
        on: vi.fn(),
        emit,
        unsubscribe: vi.fn(),
    };
    const domRoot = $('<div>').appendTo(document.body);
    const container = {
        getElement: () => domRoot,
        on: vi.fn(),
        setState: vi.fn(),
        setTitle: vi.fn(),
        close: vi.fn(),
    } as unknown as Container;
    const hub = {
        createEventHub: () => eventHub,
        getTreeById: () => undefined,
        layout: {eventHub},
    } as unknown as Hub;

    const output = new Output(hub, container);
    output.initialize({
        id: 1,
        compilerName: 'gcc',
        editorid: editorId,
        treeid: 0,
        wrap: false,
    });
    return {output, emit, domRoot};
}

describe('Output pane', () => {
    beforeEach(() => {
        document.body.innerHTML = OUTPUT_TEMPLATE;
    });

    afterEach(() => {
        document.body.replaceChildren();
        vi.restoreAllMocks();
    });

    it('renders compilation output, exec output, jump links, and quickfixes without innerHTML', () => {
        const {output, emit} = makeOutputPane(7);
        const compiler = {name: 'x86-64 gcc 14'} as CompilerInfo;
        const result: CompilationResult = {
            code: 1,
            timedOut: false,
            stdout: [],
            stderr: [
                {
                    text: '\x1b[1m<source>:5:10:\x1b[0m \x1b[31merror:\x1b[0m expected ; <img src=x onerror=alert(1)>',
                    tag: {
                        line: 5,
                        column: 10,
                        file: '<source>',
                        text: 'expected ;',
                        severity: DiagnosticSeverity.Error,
                        fixes: [
                            {
                                title: 'Insert ;',
                                edits: [{line: 5, column: 10, endline: 5, endcolumn: 10, text: ';'}],
                            },
                        ],
                    },
                },
            ],
            execResult: {
                code: 0,
                timedOut: false,
                didExecute: true,
                stdout: [{text: '\x1b[32mhello stdout\x1b[0m'}],
                stderr: [{text: 'hello stderr'}],
            },
        };

        output.onCompileResult(1, compiler, result);

        const content = output.contentRoot[0];
        expect(content.querySelectorAll('img')).toHaveLength(0);
        expect(content.textContent).toContain('<img src=x onerror=alert(1)>');
        expect(content.textContent).toContain('hello stdout');
        expect(content.textContent).toContain('hello stderr');

        const sourceLink = content.querySelector<HTMLAnchorElement>('a.ce-source-link');
        expect(sourceLink).not.toBeNull();
        sourceLink!.dispatchEvent(new MouseEvent('mouseover', {bubbles: true}));
        sourceLink!.dispatchEvent(new MouseEvent('click', {bubbles: true, cancelable: true}));
        expect(emit).toHaveBeenCalledWith('editorLinkLine', 7, 5, 10, 11, false);
        expect(emit).toHaveBeenCalledWith('editorLinkLine', 7, 5, 10, 11, true);

        const quickfixLine = content.querySelector<HTMLElement>('.linked-compiler-output-line.quickfix-action');
        expect(quickfixLine).not.toBeNull();
        quickfixLine!.dispatchEvent(new MouseEvent('click', {bubbles: true, cancelable: true}));
        expect(emit).toHaveBeenCalledWith(
            'editorApplyQuickfix',
            7,
            {startLineNumber: 5, startColumn: 10, endLineNumber: 5, endColumn: 10},
            ';',
        );
        expect(quickfixLine!.classList.contains('quickfix-action')).toBe(false);

        output.close();
    });

    it('supports incremental streaming hooks (onCompileStreamChunk, finishStream, clear) and Ansi colours toggle', () => {
        const {output} = makeOutputPane(1);

        output.onCompileStreamChunk('\x1b[31m<source>:3');
        output.onCompileStreamChunk(':2: boom\x1b[0m\npartial');
        output.finishStream();

        const content = output.contentRoot[0];
        expect(content.textContent).toContain('<source>:3:2: boom');
        expect(content.textContent).toContain('partial');
        expect(content.querySelector<HTMLAnchorElement>('a.ce-source-link')?.dataset.line).toBe('3');

        output.ansiColoursButton.trigger('click');
        expect(content.classList.contains('ce-ansi-plain')).toBe(true);
        expect(content.querySelector('a.ce-source-link')).not.toBeNull();

        output.clear();
        expect(content.childNodes).toHaveLength(0);
        output.close();
    });
});
