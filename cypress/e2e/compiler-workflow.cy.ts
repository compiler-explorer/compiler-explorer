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
    return cy.window().then(_win => {
        assertNoConsoleOutput();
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
    compilerPane().find('.ts-wrapper .ts-control', {timeout: 10000}).click();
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

describe('Core workflow: select compiler, run code, view output', () => {
    it('selects a compiler from the compiler picker dropdown and recompiles', () => {
        setupAndWaitForCompilation();

        openCompilerPickerDropdown();
        cy.get('.ts-dropdown .option:visible', {timeout: 10000}).should('have.length.at.least', 1);

        cy.get('.ts-dropdown .option:visible').then($options => {
            const target = $options.length > 1 ? $options.not('.selected').first() : $options.first();
            const chosenName = target.text().trim();
            cy.wrap(target).click();
            compilerPane().find('.ts-wrapper .ts-control .item').should('contain.text', chosenName);
        });

        monacoEditorTextShouldContain(compilerOutput(), 'square');
    });

    it('opens the compiler picker modal and selects a compiler', () => {
        setupAndWaitForCompilation();

        compilerPane().find('.picker-popout-button').click();
        cy.get('#compiler-picker-modal.show', {timeout: 10000}).should('be.visible');
        // Wait for shown.bs.modal (which focuses .compiler-search) before clicking so Bootstrap does not drop hide().
        cy.get('#compiler-picker-modal.show .compiler-search', {timeout: 10000}).should('be.focused');
        cy.get('#compiler-picker-modal.show .compilers-col .compiler:visible')
            .should('have.length.at.least', 1)
            .first()
            .click();
        cy.get('#compiler-picker-modal.show').should('not.exist');
        monacoEditorTextShouldContain(compilerOutput(), 'square');
    });

    it('runs code in the executor pane and displays stdout, stderr and exit code', function () {
        requireCapability(this, 'canExecute', 'host compiler cannot execute binaries locally');
        waitForEditors();
        setMonacoEditorContent(`\
#include <cstdio>
int main() {
    printf("workflow stdout ok\\n");
    fprintf(stderr, "workflow stderr ok\\n");
    return 7;
}`);
        monacoEditorTextShouldContain(compilerOutput(), 'main');

        openExecutor();
        findPane('Executor').find('.execution-stdout', {timeout: 15000}).should('contain.text', 'workflow stdout ok');
        findPane('Executor').find('.execution-output', {timeout: 15000}).should('contain.text', 'workflow stderr ok');
        findPane('Executor').find('.execution-output', {timeout: 15000}).should('contain.text', 'Program returned: 7');
    });

    it('views compiler output for both clean builds and diagnostics and toggles wrap lines', () => {
        setupAndWaitForCompilation();
        cy.get('[data-cy="new-output-pane-btn"]:visible').first().click();

        findPane('Output').find('.content', {timeout: 10000}).should('contain.text', 'Compiler returned: 0');

        setMonacoEditorContent('int main() { return undeclared_symbol_check; }');
        findPane('Output').find('.content', {timeout: 10000}).should('contain.text', 'undeclared_symbol_check');
        findPane('Output').find('.linked-compiler-output-line', {timeout: 10000}).first().click();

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
        it(`keeps compiler picker, output pane and styles valid under ${themeId} theme`, () => {
            setupAndWaitForCompilation();
            cy.get('[data-cy="new-output-pane-btn"]:visible').first().click();
            findPane('Output').find('.content', {timeout: 10000}).should('contain.text', 'Compiler returned: 0');

            openSettingsModal();
            cy.get('#settings select.theme').select(themeId);
            cy.get('body').should('have.css', 'background-color', expectedBg);
            cy.get('#settings .modal-footer button[data-bs-dismiss="modal"]').click();
            cy.get('#settings.show').should('not.exist');

            openCompilerPickerDropdown();
            cy.get('.ts-dropdown .option:visible', {timeout: 10000}).should('have.length.at.least', 1);
            cy.get('body').type('{esc}');
        });
    }
});
