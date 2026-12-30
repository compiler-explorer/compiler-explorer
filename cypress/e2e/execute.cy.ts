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

import {requireCapability} from '../support/capabilities';
import {
    assertNoConsoleOutput,
    assertWholeCells,
    compilerOutput,
    findPane,
    monacoEditorTextShouldContain,
    openExecutor,
    setMonacoEditorContent,
    setupAndWaitForCompilation,
    visitPage,
    waitForEditors,
} from '../support/utils';

function executorPane() {
    return findPane('Executor');
}

beforeEach(visitPage);

afterEach(() => {
    return cy.window().then(_win => {
        assertNoConsoleOutput();
    });
});

describe('Executor', () => {
    it('should open an executor pane from the compiler toolbar', () => {
        setupAndWaitForCompilation();
        openExecutor();
        executorPane().should('exist');
    });

    it('should show program stdout', function () {
        requireCapability(this, 'canExecute', 'host compiler cannot execute binaries locally');
        waitForEditors();
        setMonacoEditorContent(`\
#include <cstdio>
int main() { printf("hello from cypress"); return 0; }`);
        monacoEditorTextShouldContain(compilerOutput(), 'main');
        openExecutor();
        executorPane().find('.execution-stdout', {timeout: 15000}).should('contain.text', 'hello from cypress');
    });

    it('should lay out program output on whole device pixels', function () {
        requireCapability(this, 'canExecute', 'host compiler cannot execute binaries locally');
        waitForEditors();
        setMonacoEditorContent(`\
#include <cstdio>
int main() { printf("hello from cypress"); return 0; }`);
        monacoEditorTextShouldContain(compilerOutput(), 'main');
        openExecutor();
        executorPane().find('.execution-stdout > div', {timeout: 15000}).should(assertWholeCells(1));
    });

    it('should draw box drawing characters in program output', function () {
        requireCapability(this, 'canExecute', 'host compiler cannot execute binaries locally');
        waitForEditors();
        setMonacoEditorContent(`\
#include <cstdio>
int main() { printf("\\x1b[4;9m┌─┐\\x1b[0m"); return 0; }`);
        monacoEditorTextShouldContain(compilerOutput(), 'main');
        openExecutor();
        executorPane()
            .find('.execution-stdout .box-drawing', {timeout: 15000})
            .should($cells => {
                expect($cells).to.have.length(3);
                const win = $cells[0].ownerDocument.defaultView!;
                const rowHeight = $cells[0].closest('div')!.getBoundingClientRect().height;
                for (const cell of $cells) {
                    const drawing = win.getComputedStyle(cell, '::after');
                    expect(drawing.content).to.equal('""');
                    expect(drawing.backgroundImage).to.contain('linear-gradient');
                    expect(cell.getBoundingClientRect().height, 'cell height').to.equal(rowHeight);
                    // An inline block doesn't get the lines of the text around it.
                    expect(win.getComputedStyle(cell).textDecorationLine).to.equal('underline line-through');
                }
            });
    });

    it('should show non-zero exit code', function () {
        requireCapability(this, 'canExecute', 'host compiler cannot execute binaries locally');
        waitForEditors();
        setMonacoEditorContent('int main() { return 42; }');
        monacoEditorTextShouldContain(compilerOutput(), 'main');
        openExecutor();
        executorPane().find('.execution-output', {timeout: 15000}).should('contain.text', 'Program returned: 42');
    });

    it('should show stderr output', function () {
        requireCapability(this, 'canExecute', 'host compiler cannot execute binaries locally');
        waitForEditors();
        setMonacoEditorContent(`\
#include <cstdio>
int main() { fprintf(stderr, "error output"); return 0; }`);
        monacoEditorTextShouldContain(compilerOutput(), 'main');
        openExecutor();
        executorPane().find('.execution-output', {timeout: 15000}).should('contain.text', 'error output');
    });
});
