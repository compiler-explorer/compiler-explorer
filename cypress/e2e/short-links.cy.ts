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
    openGccDump,
    setupAndWaitForCompilation,
    visitPage,
    waitForCompilationToSettle,
} from '../support/utils';

beforeEach(visitPage);

afterEach(() => {
    return cy.window().then(_win => {
        assertNoConsoleOutput();
    });
});

describe("A short link's client state", () => {
    // The panes are opened through the UI, so the server reads the state they saved themselves.
    it("keeps a compiler's Output and GCC dump panes", function () {
        requireCapability(this, 'supportsGccDump', 'default compiler does not support GCC Tree/RTL dumps');
        setupAndWaitForCompilation();
        cy.get('[data-cy="new-output-pane-btn"]:visible').first().click();
        findPane('Output').find('.content', {timeout: 10_000}).should('contain.text', 'Compiler returned: 0');
        waitForCompilationToSettle();
        openGccDump();
        cy.get('.gccdump-pass-picker', {timeout: 10_000}).should('exist');

        cy.get('#share').click();
        // The item's right-hand end is its copy-to-clipboard button.
        cy.get('#shareShort').click('left');
        cy.get('#share-permalink', {timeout: 10_000})
            .invoke('val')
            .should('contain', '/z/')
            .then(link => {
                const id = String(link).split('/z/')[1];
                cy.request(`/api/shortlinkinfo/${id}`)
                    .its('body.sessions.0.compilers.0.specialoutputs')
                    .should('have.members', ['compilerOutput', 'gccdump']);
            });
    });
});
