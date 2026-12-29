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
    findPane,
    monacoEditorTextShouldContain,
    openPaneFromCompiler,
    setMonacoEditorContent,
    setupAndWaitForCompilation,
    visitPage,
} from '../support/utils';

// CI has only gcc and clang, which can't hand on their output. So the C++ compilers are made to look like ones that
// hand on C: their compiler info gets a hand-off language, their compiles hand on the source they were given, and a
// downstream compile has its upstream replaced by that text, as the server would, before it goes on to the real server.
// A test can add files beside the main one, and give the hand-off's lines' sources.
let filesBeside: {filename: string; contents: string}[] = [];
let lineSources: {file: string; lines: (number | null)[]} | undefined;

function stubHandoffs() {
    cy.intercept('GET', /\/api\/compilers\/c%2B%2B\?/, req => {
        req.continue(res => {
            for (const compiler of res.body) compiler.handoffLanguage = 'c';
        });
    });
    cy.intercept('POST', '**/api/compiler/*/compile', req => {
        const compilerOptions = req.body.options?.compilerOptions ?? {};
        if (compilerOptions.upstream) {
            req.alias = 'downstreamCompile';
            req.body.source = compilerOptions.upstream.source;
            delete compilerOptions.upstream;
        } else if (compilerOptions.produceHandoff) {
            const source = req.body.source;
            req.continue(res => {
                if (res.body.code === 0)
                    res.body.handoff = {
                        lang: 'c',
                        mainFile: 'example.c',
                        files: [{filename: 'example.c', contents: source}, ...filesBeside],
                        lineSources,
                    };
            });
        }
    });
}

function derivedEditor() {
    return findPane('C from').find('.monaco-editor');
}

function downstreamCompiler() {
    return findPane('Editor #2');
}

function compileOutput() {
    setupAndWaitForCompilation();
    openPaneFromCompiler('compile-output');
    // The C label, where g++ would write square(int).
    monacoEditorTextShouldContain(downstreamCompiler().find('.monaco-editor'), 'square:', 20000);
}

beforeEach(() => {
    // Wide enough that the derived editor's tab, beside the source's, isn't in the overflow menu.
    cy.viewport(1800, 900);
    filesBeside = [];
    lineSources = undefined;
    stubHandoffs();
    visitPage();
});

afterEach(() => {
    return cy.window().then(_win => {
        assertNoConsoleOutput();
    });
});

describe('Chained compilers', () => {
    it("compiles the upstream's output with another compiler", () => {
        compileOutput();
        cy.wait('@downstreamCompile').its('request.body.lang').should('equal', 'c');
        cy.contains('span.lm_title', 'C from').click();
        monacoEditorTextShouldContain(derivedEditor(), 'return num * num;');
        derivedEditor().closest('.lm_content').should('contain.text', 'Read-only');
    });

    it('follows a change upstream', () => {
        compileOutput();
        setMonacoEditorContent('int cube(int num) { return num * num * num; }');
        monacoEditorTextShouldContain(downstreamCompiler().find('.monaco-editor'), 'cube:', 20000);
    });

    it("shows the upstream's failure instead of compiling", () => {
        compileOutput();
        cy.get('@downstreamCompile.all').then(before => {
            setMonacoEditorContent('int square(int num) { return num * ; }');
            cy.contains('span.lm_title', 'C from').click();
            monacoEditorTextShouldContain(derivedEditor(), 'compilation failed', 20000);
            downstreamCompiler().find('.monaco-editor').should('not.contain.text', 'square:');
            cy.get('@downstreamCompile.all').should('have.length', before.length);
        });
    });

    it('executes the output', function () {
        requireCapability(this, 'canExecute', 'host compiler cannot execute binaries locally');
        setupAndWaitForCompilation();
        setMonacoEditorContent('#include <stdio.h>\nint main(void) { puts("from the chain"); return 0; }');
        openPaneFromCompiler('execute-output');
        cy.wait('@downstreamCompile').its('request.body.lang').should('equal', 'c');
        findPane('Executor').find('.execution-stdout', {timeout: 20000}).should('contain.text', 'from the chain');
    });

    it('keeps the chain across a reload', () => {
        compileOutput();
        cy.wait('@downstreamCompile');
        cy.reload();
        monacoEditorTextShouldContain(downstreamCompiler().find('.monaco-editor'), 'square:', 20000);
        cy.wait('@downstreamCompile');
    });

    it('detaches into an ordinary editor, which its compiler follows instead of the upstream', () => {
        compileOutput();
        cy.contains('span.lm_title', 'C from').click();
        cy.get('.derived-editor .detach').should('not.be.disabled').click();
        cy.get('.derived-editor').should('not.exist');
        cy.contains('span.lm_title', 'Editor #3').should('exist');
        // Its edits reach the compiler.
        cy.contains('span.lm_title', 'C source').click();
        findPane('C source')
            .find('.monaco-editor:visible')
            .then(([node]) => {
                cy.window().then(win => {
                    const editor = win.monaco.editor.getEditors().find(e => e.getDomNode() === node);
                    editor!.getModel()!.setValue('int cube(int num) { return num * num * num; }');
                });
            });
        monacoEditorTextShouldContain(findPane('Editor #3').find('.monaco-editor'), 'cube:', 20000);
    });

    it("won't detach a hand-off with headers, which an ordinary editor can't hold", () => {
        filesBeside = [{filename: 'example.h', contents: 'int square(int);'}];
        compileOutput();
        cy.contains('span.lm_title', 'C from').click();
        cy.get('.derived-editor .detach').should('be.disabled');
    });

    it("marks the downstream compiler's errors of the upstream's source in its editor, until it closes", () => {
        // Valid C++ but not C, whose lines come from example.cpp2 as cppfront's would.
        lineSources = {file: 'example.cpp2', lines: [null, 1]};
        setupAndWaitForCompilation();
        setMonacoEditorContent('#line 1 "example.cpp2"\nnamespace n { int f(); }');
        openPaneFromCompiler('compile-output');
        monacoEditorTextShouldContain(derivedEditor(), 'namespace', 20000);
        // Only the markers passed on to the upstream's editor are owned by "<editor> compiler <id>".
        const passedOn = (win: Cypress.AUTWindow) =>
            win.monaco.editor.getModelMarkers({}).filter(m => m.owner.includes('compiler'));
        cy.window({timeout: 20000}).should(win => {
            expect([...new Set(passedOn(win).map(m => m.startLineNumber))]).to.deep.equal([1]);
        });
        cy.contains('span.lm_title', 'Editor #2').closest('.lm_tab').find('.lm_close_tab').click({force: true});
        cy.window().should(win => expect(passedOn(win)).to.be.empty);
    });
});
