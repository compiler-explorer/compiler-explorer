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

// The no-script page only loads its script for mobile viewers, which CloudFront flags with this header.
describe('No-script page on mobile', () => {
    beforeEach(() => {
        cy.viewport('iphone-x');
        cy.visit('/noscript/c++', {headers: {'CloudFront-Is-Mobile-Viewer': 'true'}});
    });

    it('collapses the option lists into dropdowns', () => {
        cy.get('.noscriptdropdown').should('not.exist');
        cy.get('.nodropdown-toggle').should('not.exist');

        cy.get('[aria-labelledby="languageDropdown"]').should('have.class', 'dropdown-menu').and('not.be.visible');
        cy.get('#languageDropdown').should('have.class', 'dropdown-toggle').click();
        cy.get('[aria-labelledby="languageDropdown"]').should('be.visible');
    });

    it('turns the filter checkboxes into toggle buttons that still drive the form', () => {
        const checkbox = '.filters .button-checkbox input[name="trim"]';
        const button = '.filters .button-checkbox:has(input[name="trim"]) button';
        cy.get(checkbox).should('not.be.visible').and('not.be.checked');

        cy.get('#filtersDropdown').click();
        cy.get(button).should('be.visible').and('not.have.class', 'active').click();

        cy.get(checkbox).should('be.checked');
        cy.get(button).should('have.class', 'active');
    });
});
