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

import {
    assertNoConsoleOutput,
    assertWholeCells,
    findPane,
    setMonacoEditorContent,
    setupAndWaitForCompilation,
    stubConsoleOutput,
    visitPage,
} from '../support/utils';

beforeEach(visitPage);

afterEach(() => {
    return cy.window().then(_win => {
        assertNoConsoleOutput();
    });
});

function openOutputPane() {
    cy.get('[data-cy="new-output-pane-btn"]:visible').first().click();
    return findPane('Output');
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
    cy.wrap(null, {timeout: 10_000}).should(() => {
        expect(shown, '#settings modal finished opening').to.be.true;
    });
}

describe('Output pane', () => {
    it('shows clean compilation exit code and updates on subsequent diagnostics', () => {
        setupAndWaitForCompilation();
        openOutputPane();

        findPane('Output').find('.content', {timeout: 10_000}).should('contain.text', 'Compiler returned: 0');

        setMonacoEditorContent('int main() {\n    return undeclared_output_test_var;\n}\n');
        findPane('Output')
            .find('.content', {timeout: 10_000})
            .should('contain.text', 'undeclared_output_test_var')
            .and('not.contain.text', 'Compiler returned: 0');
    });

    it('jumps to the editor line when clicking a linked diagnostic line and handles hover', () => {
        setupAndWaitForCompilation();
        openOutputPane();

        setMonacoEditorContent('int ok() { return 1; }\nint bad() {\n    return missing_symbol_for_jump;\n}\n');
        findPane('Output').find('.content', {timeout: 10_000}).should('contain.text', 'missing_symbol_for_jump');

        findPane('Output').find('.linked-compiler-output-line', {timeout: 10_000}).first().trigger('mouseover');
        findPane('Output').find('.linked-compiler-output-line').first().click();

        cy.window().should((win: Cypress.AUTWindow) => {
            const editors = win.monaco.editor.getEditors();
            const sourceEd = editors.find(e => e.getModel()?.getValue().includes('missing_symbol_for_jump'));
            expect(Boolean(sourceEd), 'source Monaco editor found').to.be.true;
            expect(sourceEd!.getPosition()?.lineNumber, 'cursor jumped to diagnostic line').to.equal(3);
        });
    });

    it('renders raw HTML in compiler diagnostics strictly as literal text without XSS', () => {
        setupAndWaitForCompilation();
        openOutputPane();

        const payload = '<img src=x onerror="window.__ceXssFired=1">';
        setMonacoEditorContent(`static_assert(false, ${JSON.stringify(payload)});\n`);

        findPane('Output').find('.content', {timeout: 10_000}).should('contain.text', '<img src=x');
        findPane('Output').find('.content img').should('not.exist');
        cy.window().should(win => {
            expect((win as unknown as {__ceXssFired?: number}).__ceXssFired).to.be.undefined;
        });
    });

    it('toggles Wrap lines and supports Select all', () => {
        setupAndWaitForCompilation();
        openOutputPane();
        findPane('Output').find('.content', {timeout: 10_000}).should('contain.text', 'Compiler returned: 0');

        findPane('Output').find('.wrap-lines').click();
        findPane('Output').find('.content').should('have.class', 'wrap');
        findPane('Output').find('.wrap-lines').click();
        findPane('Output').find('.content').should('not.have.class', 'wrap');

        findPane('Output').find('.select-all').click();
        cy.window().should(win => {
            const selected = win.getSelection()?.toString() ?? '';
            expect(selected).to.contain('Compiler returned: 0');
        });
    });

    it('lays out characters on whole device pixels', () => {
        setupAndWaitForCompilation();
        openOutputPane();
        findPane('Output').find('.content', {timeout: 10_000}).should('contain.text', 'Compiler returned: 0');

        // At this size neither the width nor the height is whole without the rounding.
        findPane('Output').find('button.fs-button').click();
        findPane('Output').find('.font-size-list .dropdown-item').contains(/^17$/).click();
        findPane('Output')
            .find('.content > div')
            .last()
            .should(assertWholeCells(1.5))
            // Browsers drop ligatures from text laid out like this without it. No font here has any to look for.
            .and('have.css', 'font-feature-settings')
            .and('contain', '"liga"')
            .and('contain', '"calt"');
    });

    it('lays panes out again when the window moves to a screen of another scale', () => {
        const queries: MediaQueryList[] = [];
        cy.visit('/', {
            onBeforeLoad(win) {
                stubConsoleOutput(win);
                const matchMedia = win.matchMedia.bind(win);
                win.matchMedia = text => {
                    const query = matchMedia(text);
                    if (text.startsWith('(resolution:')) queries.push(query);
                    return query;
                };
            },
        });
        setupAndWaitForCompilation();
        openOutputPane();
        findPane('Output')
            .find('.content')
            .then($content => {
                const height = $content.height();
                $content.height(10);
                const win = $content[0].ownerDocument.defaultView!;
                Object.defineProperty(win, 'devicePixelRatio', {value: win.devicePixelRatio + 1, configurable: true});
                for (const query of [...queries]) query.dispatchEvent(new win.Event('change'));
                expect($content.height()).to.equal(height);
            });
    });

    it('draws box drawing characters over their text', () => {
        setupAndWaitForCompilation();
        openOutputPane();
        setMonacoEditorContent('static_assert(false, "┌─┐╭");\n');

        findPane('Output')
            .find('.content .box-drawing:not(.box-256d)', {timeout: 10_000})
            .should($cells => {
                const win = $cells[0].ownerDocument.defaultView!;
                const row = $cells[0].closest('div')!;
                const letter = win.document.createRange();
                letter.setStart(win.document.createTreeWalker(row, NodeFilter.SHOW_TEXT).nextNode()!, 0);
                letter.setEnd(letter.startContainer, 1);
                const {width} = letter.getBoundingClientRect();
                for (const cell of $cells) {
                    const area = cell.getBoundingClientRect();
                    expect(area.width, 'cell width').to.be.closeTo(width, 0.02);
                    expect(area.height, 'cell height').to.equal(row.getBoundingClientRect().height);
                    // Or an italic one can make its row taller in Chromium.
                    expect(win.getComputedStyle(cell).verticalAlign).to.equal('top');
                    const drawing = win.getComputedStyle(cell, '::after');
                    expect(drawing.content).to.equal('""');
                    expect(drawing.pointerEvents).to.equal('none');
                    expect(drawing.backgroundImage).to.contain('linear-gradient');
                    expect(Number.parseFloat(drawing.width), 'drawing width').to.be.closeTo(area.width, 0.02);
                    expect(Number.parseFloat(drawing.height), 'drawing height').to.be.closeTo(area.height, 0.02);

                    const colours = ['::first-line', '::first-letter'].map(
                        part => win.getComputedStyle(cell, part).color,
                    );
                    expect(colours, 'text colours').to.include('rgba(0, 0, 0, 0)');
                    const selected = win.getComputedStyle(cell, '::selection');
                    expect(selected.color, 'colour of selected text').to.equal('rgba(0, 0, 0, 0)');
                    expect(selected.backgroundColor, 'background of a selection').not.to.equal('rgba(0, 0, 0, 0)');
                    // Selecting goes by the place of the text, which can't be seen.
                    const text = win.document.createRange();
                    text.selectNodeContents(cell);
                    const {top, bottom, right} = text.getBoundingClientRect();
                    expect((top + bottom) / 2, 'middle of the text').to.be.closeTo((area.top + area.bottom) / 2, 3);
                    expect(right, 'right of the text').to.be.closeTo(area.right, 0.02);

                    // Wider than two cells, as from a font for Chinese, in a pane that wraps lines. The drawing starts
                    // a cell before the end of the text, on the same line.
                    cell.style.cssText = 'letter-spacing: 10px; white-space: pre-wrap';
                    const wideText = text.getBoundingClientRect();
                    cell.style.cssText = '';
                    expect(wideText.width, 'width of wide text').to.be.above(2 * area.width);
                    expect(wideText.right, 'right of wide text').to.be.closeTo(area.right, 0.02);
                }

                const corner = win.getComputedStyle(row.querySelector('.box-256d')!, '::after');
                expect(Number.parseFloat(corner.borderTopWidth), 'top of the rounded corner').to.be.above(0);
                expect(Number.parseFloat(corner.borderLeftWidth), 'left of the rounded corner').to.be.above(0);

                // At most this, or bold text can make its row taller, and not 0, or rows overlap when pasted.
                const lineHeight = Number.parseFloat(win.getComputedStyle(row.firstElementChild!).lineHeight);
                const rowHeight = row.getBoundingClientRect().height;
                expect(lineHeight, 'line height of text').to.be.closeTo(rowHeight - 2 / win.devicePixelRatio, 0.02);

                // From the start of a row to its end, as a triple click selects.
                const selection = win.getSelection()!;
                selection.collapse(row, 0);
                selection.modify('extend', 'forward', 'line');
                expect(selection.toString().trim()).to.equal(row.textContent);
            });

        findPane('Output').find('.select-all').click();
        cy.window().should(win => {
            expect(win.getSelection()?.toString()).to.contain('┌─┐');
        });
    });

    // Only Chromium has a way for a test to force colours.
    it('leaves box drawing characters to the font with forced colours', {browser: '!firefox'}, () => {
        const forceColours = (value: string) =>
            cy.then(() =>
                Cypress.automation('remote:debugger:protocol', {
                    command: 'Emulation.setEmulatedMedia',
                    params: {features: [{name: 'forced-colors', value}]},
                }),
            );
        setupAndWaitForCompilation();
        openOutputPane();
        setMonacoEditorContent('static_assert(false, "┌─┐╭");\n');
        findPane('Output').find('.content .box-256d', {timeout: 10_000});

        forceColours('active');
        findPane('Output')
            .find('.content .box-256d')
            .then($cell => {
                const win = $cell[0].ownerDocument.defaultView!;
                return [win.getComputedStyle($cell[0]).display, win.getComputedStyle($cell[0], '::after').content];
            })
            .as('forced');
        // Before the check, as a failure would leave it on for the next test.
        forceColours('');
        cy.get('@forced').should('deep.equal', ['inline', 'none']);
    });

    it('scales output font size and preserves rendered output across live theme switches', () => {
        setupAndWaitForCompilation();
        openOutputPane();
        findPane('Output').find('.content', {timeout: 10_000}).should('contain.text', 'Compiler returned: 0');

        findPane('Output').find('button.fs-button').click();
        findPane('Output').find('.font-size-list .dropdown-item').contains(/^20$/).click();
        findPane('Output').find('.content').should('have.css', 'font-size', '20px');

        openSettingsModal();
        cy.get('#settings select.theme').select('dark');
        cy.get('body').should('have.css', 'background-color', 'rgb(51, 51, 51)');
        cy.get('#settings select.theme').select('default');
        cy.get('body').should('have.css', 'background-color', 'rgb(255, 255, 255)');
        cy.get('#settings .modal-footer button[data-bs-dismiss="modal"]').click();
        cy.get('#settings.show').should('not.exist');

        findPane('Output').find('.content').should('contain.text', 'Compiler returned: 0');
    });
});
