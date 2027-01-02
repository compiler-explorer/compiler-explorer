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
    compilerOutput,
    compilerPane,
    findPane,
    monacoEditorTextShouldContain,
    openExecutor,
    setMonacoEditorContent,
    setupAndWaitForCompilation,
    visitPage,
    waitForEditors,
} from '../support/utils';

beforeEach(visitPage);

afterEach(() => {
    return cy.window().then(() => {
        cy.get('@consoleError').should('not.be.called');
    });
});

function openCompilerPickerDropdown() {
    compilerPane()
        .find('.compiler-picker')
        .first()
        .then($el => {
            if ($el.is('select') && !$el.hasClass('tomselected')) {
                cy.wrap($el).trigger('mousedown');
            }
        });
    compilerPane().find('.ts-wrapper .ts-control', {timeout: 15000}).click();
}

function openSettingsModal() {
    let shown = false;
    cy.get('#settings').then($modal => {
        $modal[0].addEventListener(
            'shown.bs.modal',
            () => {
                shown = true;
            },
            {once: true},
        );
    });
    cy.get('#moreDropdown').click();
    cy.get('#setting').click();
    cy.wrap(null).should(() => {
        expect(shown, 'settings modal shown.bs.modal event').to.be.true;
    });
    cy.get('#settings.show').should('be.visible');
}

describe('Live site validation', () => {
    it('serves page, compiler catalogue and first-party assets cleanly', () => {
        const failedRequests: string[] = [];
        cy.intercept('**/*', req => {
            req.on('response', res => {
                if (res.statusCode >= 400 && req.url.startsWith(Cypress.config('baseUrl') ?? '')) {
                    failedRequests.push(`${res.statusCode} ${req.url}`);
                }
            });
        });

        visitPage();
        setupAndWaitForCompilation();

        cy.request<{id: string}[]>({
            url: '/api/compilers/c++?fields=id',
            headers: {Accept: 'application/json'},
        }).then(res => {
            expect(res.status).to.equal(200);
            expect(res.body.length, 'live site should expose multiple C++ compilers').to.be.greaterThan(1);
        });

        cy.wrap(null).then(() => {
            expect(failedRequests, 'first-party HTTP >= 400 responses').to.deep.equal([]);
        });
    });

    it('switches compilers via both dropdown and popout modal and recompiles', () => {
        setupAndWaitForCompilation();

        openCompilerPickerDropdown();
        cy.get('.ts-dropdown .option:visible', {timeout: 15000}).should('have.length.greaterThan', 1);
        cy.get('.ts-dropdown .option:visible')
            .not('.selected')
            .first()
            .then($opt => {
                const chosenName = $opt.text().trim();
                cy.wrap($opt).click();
                compilerPane().find('.ts-wrapper .ts-control .item').should('contain.text', chosenName);
            });
        monacoEditorTextShouldContain(compilerOutput(), 'square', 20000);

        compilerPane().find('.picker-popout-button').click();
        cy.get('#compiler-picker-modal.show', {timeout: 10000}).should('be.visible');
        cy.get('#compiler-picker-modal.show .compiler-search', {timeout: 10000}).should('be.focused');
        cy.get('#compiler-picker-modal.show .compilers-col .compiler:visible')
            .should('have.length.greaterThan', 1)
            .not('.selected')
            .first()
            .click();
        cy.get('#compiler-picker-modal.show').should('not.exist');
        monacoEditorTextShouldContain(compilerOutput(), 'square', 20000);
    });

    it('executes user code remotely and renders stdout, stderr and exit code', function () {
        requireCapability(this, 'canExecute', 'target CE instance does not support execution');
        waitForEditors();
        setMonacoEditorContent(`\
#include <cstdio>
int main() {
    printf("live stdout ok\\n");
    fprintf(stderr, "live stderr ok\\n");
    return 7;
}`);
        monacoEditorTextShouldContain(compilerOutput(), 'main', 20000);

        openExecutor();
        findPane('Executor').find('.execution-stdout', {timeout: 30000}).should('contain.text', 'live stdout ok');
        findPane('Executor').find('.execution-output', {timeout: 30000}).should('contain.text', 'live stderr ok');
        findPane('Executor').find('.execution-output', {timeout: 30000}).should('contain.text', 'Program returned: 7');
    });

    it('renders clean compiler output, diagnostics with source links and wrap toggle', () => {
        setupAndWaitForCompilation();
        cy.get('[data-cy="new-output-pane-btn"]:visible').first().click();
        findPane('Output').find('.content', {timeout: 15000}).should('contain.text', 'Compiler returned: 0');

        setMonacoEditorContent('int main() { return live_undeclared_symbol; }');
        findPane('Output').find('.content', {timeout: 15000}).should('contain.text', 'live_undeclared_symbol');
        findPane('Output').find('.linked-compiler-output-line', {timeout: 15000}).first().click();

        findPane('Output').find('.wrap-lines').click();
        findPane('Output').find('.content').should('have.class', 'wrap');
    });

    const themeCases: ReadonlyArray<readonly [string, string]> = [
        ['default', 'rgb(255, 255, 255)'],
        ['dark', 'rgb(51, 51, 51)'],
        ['onedark', 'rgb(40, 44, 52)'],
        ['pink', 'rgb(250, 198, 250)'],
    ];

    for (const [themeId, expectedBg] of themeCases) {
        it(`switches live UI cleanly to ${themeId} theme with valid CSS variables`, () => {
            setupAndWaitForCompilation();
            cy.get('[data-cy="new-output-pane-btn"]:visible').first().click();
            findPane('Output').find('.content', {timeout: 15000}).should('contain.text', 'Compiler returned: 0');

            openSettingsModal();
            cy.get('#settings select.theme').select(themeId);
            cy.get('body').should('have.css', 'background-color', expectedBg);
            cy.get('#settings .modal-footer button[data-bs-dismiss="modal"]').click();
            cy.get('#settings.show').should('not.exist');
        });
    }
});
