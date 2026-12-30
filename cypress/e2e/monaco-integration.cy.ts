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

// These tests cover the places where Compiler Explorer reaches into Monaco (or monaco-vim) internals that are not part
// of Monaco's documented API. A Monaco upgrade that moves or renames any of them should fail here, not in production.

import {serialiseState} from '../../shared/url-serialization.js';
import {
    compilerOutput,
    setMonacoEditorContent,
    setupAndWaitForCompilation,
    sourceEditor,
    stubConsoleOutput,
    visitPage,
    waitForEditors,
} from '../support/utils';

function sourceModelValue(): Cypress.Chainable<string> {
    return cy.window().then((win: Cypress.AUTWindow) => win.monaco.editor.getEditors()[0].getModel()!.getValue());
}

function sourceLine(lineNumber: number): Cypress.Chainable<string> {
    return cy
        .window()
        .then((win: Cypress.AUTWindow) => win.monaco.editor.getEditors()[0].getModel()!.getLineContent(lineNumber));
}

function sourceCursorLine(): Cypress.Chainable<number> {
    return cy.window().then((win: Cypress.AUTWindow) => win.monaco.editor.getEditors()[0].getPosition()!.lineNumber);
}

describe('Monaco language workers', () => {
    beforeEach(visitPage);

    it('runs the TypeScript worker and reports diagnostics', () => {
        waitForEditors();
        let resource: ReturnType<Cypress.AUTWindow['monaco']['Uri']['parse']>;
        cy.window().then((win: Cypress.AUTWindow) => {
            resource = win.monaco.Uri.parse('inmemory://worker-test.ts');
            win.monaco.editor.createModel('const x: number = "not a number";', 'typescript', resource);
        });
        cy.window({timeout: 30_000}).should((win: Cypress.AUTWindow) => {
            const markers = win.monaco.editor.getModelMarkers({resource});
            expect(markers.map(marker => marker.message).join('\n')).to.contain('not assignable');
        });
    });
});

describe('Monaco language modes', () => {
    beforeEach(visitPage);

    it('highlights Lua', () => {
        waitForEditors();
        cy.window().then((win: Cypress.AUTWindow) => {
            expect(win.monaco.languages.getLanguages().map(language => language.id)).to.include('lua');
            // colorize() resolves once the language's tokenizer has loaded, which tokenize() doesn't wait for
            return cy.wrap(win.monaco.editor.colorize('local x = 1', 'lua', {})).then(() => {
                const tokens = win.monaco.editor.tokenize('local x = 1', 'lua')[0].map(token => token.type);
                expect(tokens).to.include.members(['keyword.local.lua', 'identifier.lua', 'number.lua']);
            });
        });
    });
});

describe('Vim mode', () => {
    beforeEach(() => {
        cy.visit('/', {
            onBeforeLoad: win => {
                win.localStorage.setItem('settings', JSON.stringify({useVim: true}));
                stubConsoleOutput(win);
            },
        });
        waitForEditors();
        setMonacoEditorContent('first\nsecond\nthird');
        sourceEditor().click();
        // Type into the focused input: typing into the editor element would click it again and move the cursor
        cy.focused().type('gg');
    });

    it('shows the vim status bar and enters insert mode on "i"', () => {
        cy.get('.v-status').should('be.visible');
        cy.focused().type('i');
        cy.get('.v-status').should('contain.text', 'INSERT');
    });

    it('leaves insert mode on Escape', () => {
        cy.focused().type('i');
        cy.get('.v-status').should('contain.text', 'INSERT');
        cy.focused().type('{esc}');
        cy.get('.v-status').should('not.contain.text', 'INSERT');
    });

    it('leaves visual mode on Escape', () => {
        cy.focused().type('v');
        cy.get('.v-status').should('contain.text', 'VISUAL');
        cy.focused().type('{esc}');
        cy.get('.v-status').should('not.contain.text', 'VISUAL');
    });

    it('enters insert mode on the Insert key', () => {
        cy.focused().type('{insert}');
        cy.get('.v-status').should('contain.text', 'INSERT');
    });

    it('moves the cursor with G and gg', () => {
        cy.window().then((win: Cypress.AUTWindow) => {
            win.monaco.editor.getEditors()[0].setPosition({lineNumber: 2, column: 1});
        });
        cy.focused().type('G');
        sourceCursorLine().should('equal', 3);
        cy.focused().type('gg');
        sourceCursorLine().should('equal', 1);
    });

    it('runs normal mode commands against the model', () => {
        cy.focused().type('dd');
        sourceModelValue().should('equal', 'second\nthird');
    });

    it("indents with >> (monaco-vim drives Monaco's internal ShiftCommand)", () => {
        cy.focused().type('>>');
        sourceModelValue().should('match', /^\s+first\n/);
    });

    // Lines already on a tab stop take a simpler path through the shift command than lines that are not
    it('indents a line that is not on a tab stop with >> to the next one', () => {
        setMonacoEditorContent('a\n  b\nc');
        cy.focused().type('ggj>>');
        sourceLine(2).should('equal', '    b');
    });

    it('unindents a line that is not on a tab stop with << to the previous one', () => {
        setMonacoEditorContent('a\n      b\nc');
        cy.focused().type('ggj<<');
        sourceLine(2).should('equal', '    b');
    });
});

describe('Print view', () => {
    beforeEach(visitPage);

    it('extracts the Monaco theme CSS when printing', () => {
        setupAndWaitForCompilation();
        cy.window().then((win: Cypress.AUTWindow) => {
            win.dispatchEvent(new win.Event('beforeprint'));
        });
        cy.get('#printview style').invoke('text').should('contain', '#printview .mtk1');
    });
});

describe('Compiler pane context menu', () => {
    beforeEach(visitPage);

    it('opens through the patched context menu handler and offers the asm documentation action', () => {
        setupAndWaitForCompilation();
        compilerOutput().find('.view-line span').contains(/^ret$/).first().rightclick();
        // Monaco renders its context menu inside a shadow root
        cy.contains('.monaco-menu .action-label', 'View assembly documentation', {includeShadowDom: true})
            .closest('.action-item')
            .should('not.have.class', 'disabled');
    });

    it('does not offer the asm documentation action when the click is not on an instruction', () => {
        setupAndWaitForCompilation();
        // The context key defaults to true, so this only passes if the patched handler updates it for the click
        compilerOutput()
            .find('.view-line span')
            .contains(/^square/)
            .first()
            .rightclick();
        cy.contains('.monaco-menu .action-label', 'Copy', {includeShadowDom: true}).should('exist');
        cy.contains('.monaco-menu .action-label', 'View assembly documentation', {includeShadowDom: true}).should(
            'not.exist',
        );
    });
});

describe('Quick fix popup', () => {
    beforeEach(visitPage);

    it('is wide enough for its title', () => {
        waitForEditors();
        setMonacoEditorContent('int main() {\n    return static_cast<int>(42);\n}\n');
        cy.window()
            .then(
                (win: Cypress.AUTWindow) =>
                    new Cypress.Promise<{clientWidth: number; scrollWidth: number}>(resolve => {
                        // The popup closes when the editor loses focus, which can happen before the next Cypress
                        // command runs, so measure the title as soon as it renders
                        const observer = new win.MutationObserver(() => {
                            const title = win.document.querySelector<HTMLElement>(
                                '.action-widget .monaco-list-row.action .title',
                            );
                            if (title?.offsetParent) {
                                observer.disconnect();
                                resolve({clientWidth: title.clientWidth, scrollWidth: title.scrollWidth});
                            }
                        });
                        observer.observe(win.document.body, {childList: true, subtree: true, attributes: true});
                        const editor = win.monaco.editor.getEditors()[0];
                        win.monaco.languages.registerCodeActionProvider(editor.getModel()!.getLanguageId(), {
                            provideCodeActions: () => ({
                                actions: [{title: 'Remove this redundant cast.', kind: 'quickfix', isPreferred: true}],
                                dispose: () => {},
                            }),
                        });
                        editor.setPosition({lineNumber: 2, column: 12});
                        editor.focus();
                        editor.trigger('test', 'editor.action.quickFix', {});
                    }),
            )
            .then(({clientWidth, scrollWidth}) => {
                expect(scrollWidth, 'width the title needs').to.be.at.most(clientWidth);
            });
    });
});

describe('Editor context menu', () => {
    beforeEach(visitPage);

    // The support file's CSS variable check does the real work once the menu is open.
    it('opens', () => {
        waitForEditors();
        sourceEditor().find('.view-lines').rightclick();
        cy.contains('.monaco-menu .action-label', 'Copy', {includeShadowDom: true}).should('be.visible');
    });
});

describe('Editor in a tab that opens hidden', () => {
    // Monaco measures a line with non-ASCII text in the DOM on every platform, and any line only in Firefox, Safari
    // and on Linux
    const line1 = 'int answer = 42; // déjà vu';
    const hiddenEditor = (win: Cypress.AUTWindow) =>
        win.monaco.editor.getEditors().find(editor => editor.getModel()?.getLineContent(1) === line1);

    it('puts the cursor where line 1 is clicked', () => {
        const editorState = (id: number, source: string) => ({
            type: 'component',
            componentName: 'codeEditor',
            componentState: {id, lang: 'c++', source},
        });
        const state = {
            version: 4,
            content: [
                {
                    type: 'row',
                    content: [
                        {
                            type: 'stack',
                            activeItemIndex: 0,
                            content: [editorState(1, '// visible tab\n'), editorState(2, `${line1}\nint other = 7;\n`)],
                        },
                    ],
                },
            ],
        };
        cy.visit(`/#${serialiseState(state)}`, {
            onBeforeLoad: win => {
                stubConsoleOutput(win);
            },
        });
        // Monaco measures line widths 200ms after it renders lines, and the hidden editor renders a few times as it
        // starts up. Once it has rendered nothing for longer than that, its widths were measured while it was hidden.
        cy.window()
            .should(
                (win: Cypress.AUTWindow) => expect(hiddenEditor(win) !== undefined, 'hidden editor exists').to.be.true,
            )
            .then(
                (win: Cypress.AUTWindow) =>
                    new Cypress.Promise<void>(resolve => {
                        const settled = () => {
                            observer.disconnect();
                            resolve();
                        };
                        let timer = setTimeout(settled, 500);
                        const observer = new win.MutationObserver(() => {
                            clearTimeout(timer);
                            timer = setTimeout(settled, 500);
                        });
                        observer.observe(hiddenEditor(win)!.getDomNode()!, {childList: true, subtree: true});
                    }),
            );
        cy.window().then((win: Cypress.AUTWindow) => {
            expect(hiddenEditor(win)!.getWidthOfLine(1), 'width of line 1 while hidden').to.equal(0);
        });
        cy.contains('span.lm_title', 'C++ source #2').click();
        cy.window().then((win: Cypress.AUTWindow) => {
            const editor = hiddenEditor(win)!;
            const {left, top, height} = editor.getScrolledVisiblePosition({lineNumber: 1, column: 5})!;
            cy.wrap(editor.getDomNode()!).click(left + 2, top + height / 2);
        });
        cy.window().then((win: Cypress.AUTWindow) => {
            expect(hiddenEditor(win)!.getPosition()!.toString()).to.equal('(1,5)');
        });
    });
});
