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

import {serialiseState} from '../../shared/url-serialization.js';
import {
    findPane,
    monacoEditorTextShouldContain,
    monacoEditorTextShouldNotContain,
    setMonacoEditorContent,
    setupAndWaitForCompilation,
    visitPage,
    waitForCompilationToSettle,
} from '../support/utils';

/**
 * These tests build a C++ -> C chain: the first pane preprocesses C++, and the next compiles that output as C.
 * Using C for the compiler step, because it will produce the assembly label `square:` (rather than C++'s
 * `square(int):`), which simplifies the test a bit.
 * Comments name the compiler panes A, B, C, ... in chain order.
 */
const PREPROCESS = '-E';
/** `-P` also drops the `# 1 "file"` linemarkers, so the output differs from `-E` alone. */
const PREPROCESS_NO_LINEMARKERS = '-E -P';

/** Marks a chained pane's title (see Compiler.getPaneTag). */
const CHAIN_MARKER = '🔗';

const SQUARE_SOURCE = 'int square(int num) {\n    return num * num;\n}\n';
const CUBE_SOURCE = 'int cube(int num) {\n    return num * num * num;\n}\n';
/** Fails during preprocessing, so it fails even for a pane running `-E`. */
const UNPREPROCESSABLE_SOURCE = '#include <no_such_header_xyzzy.h>\nint square(int num) { return num * num; }\n';

/**
 * Content areas of every compiler pane, chained or not, in layout order. Found by the "Add
 * new..." dropdown, which only compiler panes have.
 */
function compilerPanes() {
    return cy
        .get('.lm_content')
        .filter((_, content) => Cypress.$(content).find('[data-cy="new-compiler-dropdown-btn"]').length > 0);
}

/** Visible tabs of only the chained compiler panes. */
function chainedTabs() {
    return cy.get('span.lm_title:visible').filter(`:contains("${CHAIN_MARKER}")`);
}

/** Content area of the nth compiler pane (0-based, layout order). */
function paneAt(index: number) {
    return compilerPanes().eq(index);
}

/** Monaco output editor of the nth compiler pane. */
function paneOutputAt(index: number) {
    return paneAt(index).find('.monaco-editor');
}

/**
 * The compiler pane with exactly these options.
 * Use it to find a pane again after adding another, which changes pane indices and replaces their DOM elements.
 */
function paneWithOptions(options: string) {
    return compilerPanes().filter((_, pane) => Cypress.$(pane).find('input.options').val() === options);
}

/** Wait for every compiler pane to settle, for when a new pane's position is not known. */
function waitForEveryPaneToSettle() {
    compilerPanes().each($pane => {
        cy.wrap($pane)
            .find('.status-icon.fa-check-circle, .status-icon.fa-times-circle', {timeout: 30_000})
            .should('exist');
    });
}

/** Set the compiler options of the nth compiler pane and wait for the recompile. */
function setCompilerOptions(index: number, options: string) {
    paneAt(index).find('input.options').first().should('be.visible').clear().type(`${options}{enter}`);
    waitForCompilationToSettle();
}

/**
 * Set the nth pane's chain output language. `languageName` must equal the option's text exactly (no partial matches).
 * The picker appears once the pane has a downstream, and renders its dropdown on <body>.
 */
function setChainLanguage(index: number, languageName: string) {
    paneAt(index).find('.chain-language-select .ts-control').should('be.visible').click();
    cy.get('.ts-dropdown .option:visible')
        .filter((_i, el) => el.innerText.trim() === languageName)
        .first()
        .click();
    waitForCompilationToSettle();
}

/** The source editor pane's own language picker control. */
function editorLanguagePicker() {
    return findPane('source').find('select.change-language + .ts-wrapper .ts-control');
}

/** The nth compiler pane's chain output language picker control. */
function chainLanguagePicker(index: number) {
    return paneAt(index).find('select.change-chain-language + .ts-wrapper .ts-control');
}

/**
 * Open a TomSelect language picker and capture the language names it offers under `alias`.
 * The options only exist in the DOM while the dropdown is open, and it renders on <body>.
 */
function captureLanguageOptions($control: JQuery<HTMLElement>, alias: string) {
    cy.wrap($control).click();
    cy.get('.ts-dropdown .option:visible')
        .should('have.length.greaterThan', 0)
        .then($options => $options.toArray().map(option => option.innerText.trim()))
        .as(alias);
}

/** Open a new chained compiler taking its source from the nth compiler pane's output. */
function chainFrom(index: number) {
    paneAt(index).find('[data-cy="new-compiler-dropdown-btn"]').first().should('be.visible').click();
    cy.get('[data-cy="new-add-chained-compiler-btn"]:visible').first().click();
    waitForCompilationToSettle();
}

/** Clone the nth compiler pane via its "Add new" dropdown. */
function cloneFrom(index: number) {
    paneAt(index).find('[data-cy="new-compiler-dropdown-btn"]').first().should('be.visible').click();
    cy.get('[data-cy="new-add-compiler-btn"]:visible').first().click();
    waitForCompilationToSettle();
}

/**
 * Close the nth compiler pane via its tab's close button.
 * With several panes side by side, the stack's close button overlaps the tab's, hence `force: true`.
 */
function closePaneAt(index: number) {
    paneAt(index).then($content => {
        const stack = $content.closest('.lm_item.lm_stack');
        const tabIndex = stack.find('.lm_content').index($content);
        cy.wrap(stack).find('.lm_tab').eq(tabIndex).find('.lm_close_tab').click({force: true});
    });
}

/** A layout holding one C++ editor and compiler panes saved with exactly these states. */
function craftedState(compilers: Record<string, unknown>[]) {
    return {
        version: 4,
        content: [
            {
                type: 'row',
                content: [
                    {
                        type: 'component',
                        componentName: 'codeEditor',
                        componentState: {id: 1, lang: 'c++', source: SQUARE_SOURCE},
                        isClosable: true,
                    },
                    ...compilers.map(componentState => ({
                        type: 'component',
                        componentName: 'compiler',
                        componentState,
                        isClosable: true,
                    })),
                ],
            },
        ],
    };
}

function visitCrafted(compilers: Record<string, unknown>[]) {
    cy.intercept('POST', '**/api/compiler/**/compile*').as('compileRequest');
    cy.visit(`/#${serialiseState(craftedState(compilers))}`);
    cy.get('span.lm_title:visible', {timeout: 30_000}).should('exist');
}

describe('Chained compiler panes', () => {
    beforeEach(() => {
        visitPage();
        setupAndWaitForCompilation();
        // A is the default layout's C++ compiler. B, chained from it, compiles its preprocessed output as C code.
        setCompilerOptions(0, PREPROCESS);
        chainFrom(0);
        setChainLanguage(0, 'C');
    });

    it('chains a pane to the upstream output and propagates edits down the chain', () => {
        // A has one downstream, and only the downstream is marked chained.
        compilerPanes().should('have.length', 2);
        chainedTabs().should('have.length', 1);

        // Only A shows the chain output language picker. B has no downstream yet.
        paneAt(0).find('.chain-language-select').should('be.visible');
        paneAt(1).find('.chain-language-select').should('not.be.visible');

        // B compiled A's output as C code.
        monacoEditorTextShouldContain(paneOutputAt(1), 'square:');

        // Extend to editor -> A (C++, -E) -> B (C, -E -P) -> C (C), then edit the source.
        // B's -P makes its output differ from A's, so each assertion below checks one specific pane.
        setCompilerOptions(1, PREPROCESS_NO_LINEMARKERS);
        chainFrom(1);
        compilerPanes().should('have.length', 3);

        setMonacoEditorContent(CUBE_SOURCE);
        waitForCompilationToSettle();

        // The edit has to travel editor -> A -> B -> C to reach the far end. A preprocesses and
        // keeps the linemarkers, B preprocesses and strips them, C compiles to assembly.
        monacoEditorTextShouldContain(paneOutputAt(0), 'cube');
        monacoEditorTextShouldContain(paneOutputAt(0), '# 1 "');
        monacoEditorTextShouldContain(paneOutputAt(1), 'cube');
        monacoEditorTextShouldNotContain(paneOutputAt(1), '# 1 "');
        monacoEditorTextShouldContain(paneOutputAt(2), 'cube:');
    });

    it('offers the same languages for chain output as the editor offers for source', () => {
        // Find both controls before opening either.
        // An open dropdown shifts the layout enough to break the lookups by tab title.
        editorLanguagePicker().then($editorControl => {
            chainLanguagePicker(0).then($chainControl => {
                captureLanguageOptions($editorControl, 'editorLanguages');
                captureLanguageOptions($chainControl, 'chainLanguages');

                cy.get('@editorLanguages').then(editorLanguages => {
                    cy.get('@chainLanguages').then(chainLanguages => {
                        // Ignore CMake, which the server always adds for tree mode even though it has no compilers.
                        const withoutCmake = (names: unknown) =>
                            (names as string[]).filter(name => name !== 'CMake').sort();
                        expect(withoutCmake(chainLanguages), 'chain output languages').to.deep.equal(
                            withoutCmake(editorLanguages),
                        );
                    });
                });
            });
        });
    });

    it('reports upstream failure downstream without issuing a compile request for it', () => {
        cy.intercept('POST', '**/api/compiler/**/compile*').as('compileRequest');

        setMonacoEditorContent(UNPREPROCESSABLE_SOURCE);
        waitForCompilationToSettle();

        monacoEditorTextShouldContain(paneOutputAt(1), '<Upstream compilation failed>');

        // The downstream reports the failure locally, without sending the failure text to be compiled.
        cy.get('@compileRequest.all').then(interceptions => {
            const wasted = (interceptions as unknown as {request: {body?: {source?: string}}}[]).filter(i =>
                (i.request.body?.source ?? '').includes('Upstream compilation failed'),
            );
            expect(wasted, 'no compile request for the upstream failure text').to.have.length(0);
        });
    });

    it('turns the next pane into an editor when an intermediate pane is closed', () => {
        // editor -> A -> B -> C (-E -P) -> D -> E.
        // C strips the linemarkers, so its output differs from its input. E should stay chained after closing B.
        setCompilerOptions(1, PREPROCESS);
        chainFrom(1);
        setCompilerOptions(2, PREPROCESS_NO_LINEMARKERS);
        chainFrom(2);
        chainFrom(3);
        compilerPanes().should('have.length', 5);
        chainedTabs().should('have.length', 4);

        cy.get('span.lm_title:visible').filter(':contains("Editor #1")').should('have.length', 5);

        closePaneAt(1);

        // B closed, so C has become an editor.
        compilerPanes().should('have.length', 3);
        cy.contains('span.lm_title:visible', 'C source #2').should('exist');
        // D is a compiler directly linked to the new editor, so it no longer counts as "chained".
        chainedTabs().should('have.length', 1);

        // The editor shows the contents C had (no linemarkers), not B's output (which has them).
        monacoEditorTextShouldContain(findPane('C source #2').find('.monaco-editor'), 'square');
        monacoEditorTextShouldNotContain(findPane('C source #2').find('.monaco-editor'), '# 1 "');

        // D's and E's titles show "Editor #2": D is bound to it, and D passed it on to E as the root.
        cy.get('span.lm_title:visible').filter(':contains("Editor #2")').should('have.length', 2);
        chainedTabs().should('contain.text', 'Editor #2');
        // Only A's title still shows "Editor #1".
        cy.get('span.lm_title:visible').filter(':contains("Editor #1")').should('have.length', 1);

        // B was A's only downstream, so A no longer shows the chain output language picker.
        paneAt(0).find('.chain-language-select').should('not.be.visible');
    });

    it('does not recompile a downstream when another downstream is added', () => {
        // Give B its own options, so the downstream added below sends a different request and doesn't hit the cache.
        setCompilerOptions(1, PREPROCESS_NO_LINEMARKERS);
        // Wait for B's new output (preprocessed source) before reading its timing label.
        monacoEditorTextShouldContain(paneOutputAt(1), 'int square(int num)');

        // The pane added below goes next to A, which moves B to a different index.
        paneWithOptions(PREPROCESS_NO_LINEMARKERS)
            .find('.compile-info')
            .invoke('text')
            .then(before => {
                // A timing (rather than "cached") shows B really compiled.
                expect(before, 'B should have compiled for real first').to.match(/\dms/);

                chainFrom(0);
                waitForEveryPaneToSettle();

                // B's label would change (to "- cached", or to a new timing) if B had compiled again.
                paneWithOptions(PREPROCESS_NO_LINEMARKERS).find('.compile-info').should('have.text', before);
            });
    });

    it('clones a chained pane, keeping the copy independent and both chains fed', () => {
        // editor -> A (C++, -E) -> B (C, -E) -> C (C), then clone B.
        setCompilerOptions(1, PREPROCESS);
        chainFrom(1);
        compilerPanes().should('have.length', 3);

        cloneFrom(1);

        // The copy is also fed by A, so all three downstream panes are chained. C isn't copied.
        compilerPanes().should('have.length', 4);
        chainedTabs().should('have.length', 3);
        // The copy has B's options.
        paneAt(3).find('input.options').first().should('have.value', PREPROCESS);

        // Drop the copy's linemarkers, so its output differs from B's.
        setCompilerOptions(3, PREPROCESS_NO_LINEMARKERS);

        paneAt(3).find('input.options').first().should('have.value', PREPROCESS_NO_LINEMARKERS);
        monacoEditorTextShouldNotContain(paneOutputAt(3), '# 1 "');
        // B keeps its options and output, and C, fed by B, is unchanged.
        paneAt(1).find('input.options').first().should('have.value', PREPROCESS);
        monacoEditorTextShouldContain(paneOutputAt(1), '# 1 "');
        monacoEditorTextShouldContain(paneOutputAt(2), 'square');

        // A now feeds two chains. An edit reaches the end of both.
        setMonacoEditorContent(CUBE_SOURCE);
        waitForCompilationToSettle();

        monacoEditorTextShouldContain(paneOutputAt(2), 'cube');
        monacoEditorTextShouldContain(paneOutputAt(3), 'cube');
    });
});

describe('Saved chained compiler layouts', () => {
    it('shows the language its downstream was saved with in the chain language picker', () => {
        visitCrafted([
            {id: 1, source: 1, lang: 'c++', compiler: 'gdefault', options: PREPROCESS},
            // No compiler, so the downstream uses the default C compiler.
            {id: 2, inputCompiler: 1, lang: 'c'},
        ]);

        // Exact match, since "C++" also contains "C".
        chainLanguagePicker(0)
            .find('.item')
            .should($item => expect($item.text().trim()).to.equal('C'));
        paneAt(0).find('.chain-language-select').should('have.attr', 'aria-label', 'Chain output language');
    });
});

describe('Chained compiler cycle guards', () => {
    const QUIET_PERIOD_MS = 3000;

    /** Compiler panes saved with these chain links, and otherwise identical. */
    const linkedPanes = (links: {id: number; inputCompiler: number}[]) =>
        links.map(link => ({...link, compiler: 'gdefault', lang: 'c++'}));

    /** Passes if no compile requests arrive for QUIET_PERIOD_MS. Tries up to five times before failing. */
    function shouldHaveStoppedCompiling(attemptsLeft = 5) {
        cy.get('@compileRequest.all').then(before => {
            const countBefore = (before as unknown as unknown[]).length;
            cy.wait(QUIET_PERIOD_MS);
            cy.get('@compileRequest.all').then(after => {
                const countAfter = (after as unknown as unknown[]).length;
                if (countAfter === countBefore) return;
                if (attemptsLeft <= 1) {
                    throw new Error(
                        `compilations should stop, not loop for ever (still rising: ${countBefore} -> ${countAfter})`,
                    );
                }
                shouldHaveStoppedCompiling(attemptsLeft - 1);
            });
        });
    }

    it("ignores a compiler's chain link to itself", () => {
        visitCrafted(linkedPanes([{id: 1, inputCompiler: 1}]));

        // Wait for the pane before asserting nothing is chained, or an empty page satisfies it.
        compilerPanes().should('have.length', 1);
        // The self-link is discarded at construction, so the pane comes up editor-backed.
        chainedTabs().should('have.length', 0);
        shouldHaveStoppedCompiling();
    });

    it('severs a two-pane chain cycle', () => {
        visitCrafted(
            linkedPanes([
                {id: 1, inputCompiler: 2},
                {id: 2, inputCompiler: 1},
            ]),
        );

        // Wait for the panes before asserting about them, or an empty page satisfies it.
        compilerPanes().should('have.length', 2);
        // The event hub holds back events until every pane is built, so each pane hears the other and both detach.
        chainedTabs().should('have.length', 0);
        shouldHaveStoppedCompiling();
    });
});
