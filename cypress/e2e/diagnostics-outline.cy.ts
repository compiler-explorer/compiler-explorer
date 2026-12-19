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

import {assertNoConsoleOutput, setMonacoEditorContent, setupAndWaitForCompilation, visitPage} from '../support/utils';

beforeEach(visitPage);

afterEach(() => {
    return cy.window().then(_win => {
        assertNoConsoleOutput();
    });
});

describe('Bottom-bar diagnostics outline', () => {
    it('shows live error/warning counts in the bottom bar, opens the outline, filters, and jumps to editor line', () => {
        setupAndWaitForCompilation();

        // Clean default example has 0 errors
        cy.get('[data-cy="diagnostics-outline-btn"]:visible').first().find('.diag-err-count').should('have.text', '0');

        // Trigger a compile error on line 3
        setMonacoEditorContent('int ok() { return 1; }\nint bad() {\n    return undeclared_outline_symbol;\n}\n');

        cy.get('[data-cy="diagnostics-outline-btn"]:visible', {timeout: 10_000})
            .first()
            .should('have.class', 'has-errors')
            .find('.diag-err-count')
            .should($el => {
                expect(Number.parseInt($el.text(), 10)).to.be.at.least(1);
            });

        // Open the bottom diagnostics outline drawer
        cy.get('[data-cy="diagnostics-outline-btn"]:visible').first().click();
        cy.get('[data-cy="diagnostics-outline-panel"]:visible')
            .first()
            .should('contain.text', 'undeclared_outline_symbol');

        // Clicking the error row jumps the source Monaco editor to line 3
        cy.get('[data-cy="diagnostics-outline-panel"]:visible').first().find('.diag-outline-row').first().click();

        cy.window().should((win: Cypress.AUTWindow) => {
            const sourceEd = win.monaco.editor
                .getEditors()
                .find(e => e.getModel()?.getValue().includes('undeclared_outline_symbol'));
            expect(Boolean(sourceEd), 'source Monaco editor found').to.be.true;
            expect(sourceEd!.getPosition()?.lineNumber, 'cursor jumped to diagnostic line').to.equal(3);
        });

        // Filter to Warnings (0) then back to Errors (>=1)
        cy.get('[data-cy="diagnostics-outline-panel"]:visible').first().find('[data-cy="diag-filter-warning"]').click();
        cy.get('[data-cy="diagnostics-outline-panel"]:visible')
            .first()
            .find('[data-cy="diag-outline-item"]')
            .should('have.length', 0);

        cy.get('[data-cy="diagnostics-outline-panel"]:visible').first().find('[data-cy="diag-filter-error"]').click();
        cy.get('[data-cy="diagnostics-outline-panel"]:visible')
            .first()
            .find('[data-cy="diag-outline-item"]')
            .should('have.length.at.least', 1);

        // Close drawer via close button
        cy.get('[data-cy="diagnostics-outline-panel"]:visible')
            .first()
            .find('[data-cy="diagnostics-outline-close"]')
            .click();
        cy.get('[data-cy="diagnostics-outline-panel"]:visible').should('not.exist');
    });

    it('renders untrusted HTML in diagnostics strictly as literal text without XSS', () => {
        setupAndWaitForCompilation();

        const payload = '<img src=x onerror="window.__ceOutlineXss=1">';
        setMonacoEditorContent(`static_assert(false, ${JSON.stringify(payload)});\n`);

        cy.get('[data-cy="diagnostics-outline-btn"]:visible', {timeout: 10_000})
            .first()
            .should('have.class', 'has-errors')
            .click();

        cy.get('[data-cy="diagnostics-outline-panel"]:visible')
            .first()
            .should('contain.text', '<img src=x')
            .find('img')
            .should('not.exist');

        cy.window().should(win => {
            expect((win as unknown as {__ceOutlineXss?: number}).__ceOutlineXss).to.be.undefined;
        });
    });
});
