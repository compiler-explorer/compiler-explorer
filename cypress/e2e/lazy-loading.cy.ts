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
    openConformanceView,
    openDiffView,
    setMonacoEditorContent,
    setupAndWaitForCompilation,
    sourceEditor,
    stubConsoleOutput,
    visitPage,
    waitForEditors,
} from '../support/utils';

beforeEach(visitPage);

afterEach(() => {
    return cy.window().then(_win => {
        assertNoConsoleOutput();
    });
});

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

describe('Monaco editor features after trimming unused contrib modules', () => {
    it('supports Find widget search across source lines', () => {
        waitForEditors();
        setMonacoEditorContent('int alpha = 1;\nint beta = 2;\nint alpha2 = alpha;\n');
        cy.window().then((win: Cypress.AUTWindow) => {
            const editor = win.monaco.editor.getEditors()[0];
            editor.focus();
            editor.trigger('test', 'actions.find', {});
        });
        sourceEditor().find('.find-widget.visible [aria-label="Find"]').should('exist').type('alpha', {force: true});
        sourceEditor().find('.find-widget .matchesCount').should('contain.text', 'of 3');
    });

    it('toggles line comments with editor.action.commentLine', () => {
        waitForEditors();
        setMonacoEditorContent('int answer = 42;\n');
        cy.window().then((win: Cypress.AUTWindow) => {
            const editor = win.monaco.editor.getEditors()[0];
            editor.setPosition({lineNumber: 1, column: 1});
            editor.focus();
            editor.trigger('test', 'editor.action.commentLine', {});
            expect(editor.getModel()!.getLineContent(1)).to.equal('// int answer = 42;');
            editor.trigger('test', 'editor.action.commentLine', {});
            expect(editor.getModel()!.getLineContent(1)).to.equal('int answer = 42;');
        });
    });

    it('opens the Command Palette and Go to Line quick input widgets', () => {
        waitForEditors();
        cy.window().then((win: Cypress.AUTWindow) => {
            const editor = win.monaco.editor.getEditors()[0];
            editor.focus();
            editor.trigger('test', 'editor.action.quickCommand', {});
        });
        cy.get('.quick-input-widget:visible').should('exist');
        cy.get('body').type('{esc}');

        cy.window().then((win: Cypress.AUTWindow) => {
            const editor = win.monaco.editor.getEditors()[0];
            editor.focus();
            editor.trigger('test', 'editor.action.gotoLine', {});
        });
        cy.get('.quick-input-widget:visible').should('exist');
        cy.get('body').type('{esc}');
    });

    it('folds and unfolds a multi-line function block', () => {
        waitForEditors();
        setMonacoEditorContent('int compute(int x) {\n    int y = x + 1;\n    int z = y * 2;\n    return z;\n}\n');
        // The editor briefly still shows the old content, so wait for all six lines before folding
        sourceEditor().find('.view-line').should('have.length', 6);
        cy.window().then((win: Cypress.AUTWindow) => {
            const editor = win.monaco.editor.getEditors()[0];
            editor.setPosition({lineNumber: 1, column: 1});
            editor.focus();
            editor.trigger('test', 'editor.fold', {});
        });
        // The function's first line, its closing brace and the empty last line
        sourceEditor().find('.view-line').should('have.length', 3);
        cy.window().then((win: Cypress.AUTWindow) => {
            const editor = win.monaco.editor.getEditors()[0];
            editor.trigger('test', 'editor.unfold', {});
        });
        sourceEditor().find('.view-line').should('have.length', 6);
    });

    it('highlights lookalike and invisible Unicode characters', () => {
        waitForEditors();
        // Cyrillic small letter 'а' (U+0430) and zero-width space (U+200B)
        setMonacoEditorContent('int \u0430 = 1;\nint b\u200b = 2;\n');
        sourceEditor().find('.unicode-highlight').should('have.length.at.least', 2);
    });

    it('opens autocomplete suggestions on Ctrl+Space', () => {
        waitForEditors();
        setMonacoEditorContent('int customAutocompleteSymbol = 1;\nint x = custom\n');
        cy.window().then((win: Cypress.AUTWindow) => {
            const editor = win.monaco.editor.getEditors()[0];
            editor.setPosition({lineNumber: 2, column: 15});
            editor.focus();
        });
        cy.focused().type('{ctrl} ', {force: true});
        cy.get('.suggest-widget.visible').should('contain.text', 'customAutocompleteSymbol');
        cy.get('body').type('{esc}');
    });

    it('supports TypeScript completions, parameter hints, go to definition, quick outline, references, and rename', () => {
        waitForEditors();
        const tsSource = [
            'function addNumbers(firstArg: number, secondArg: number): number {',
            '    return firstArg + secondArg;',
            '}',
            'const total = addNumbers(1, 2);',
            'const doubled = total * 2;',
            'const root = Math.sq',
        ].join('\n');

        // Wait for tsMode.js to register providers and ts.worker.js to finish its initial typecheck
        // (`Math.sq` produces a 'typescript' diagnostic marker once the worker is ready).
        cy.window({timeout: 15_000}).then(
            (win: Cypress.AUTWindow) =>
                new Cypress.Promise<void>(resolve => {
                    const editor = win.monaco.editor.getEditors()[0];
                    const model = editor.getModel()!;
                    const isWorkerReady = () =>
                        win.monaco.editor.getModelMarkers({resource: model.uri, owner: 'typescript'}).length > 0;
                    const disposable = win.monaco.editor.onDidChangeMarkers(() => {
                        if (isWorkerReady()) {
                            disposable.dispose();
                            resolve();
                        }
                    });
                    win.monaco.editor.setModelLanguage(model, 'typescript');
                    model.setValue(tsSource);
                    if (isWorkerReady()) {
                        disposable.dispose();
                        resolve();
                    }
                }),
        );

        cy.window().then((win: Cypress.AUTWindow) => {
            const editor = win.monaco.editor.getEditors()[0];
            editor.setPosition({lineNumber: 6, column: 21});
            editor.focus();
            editor.trigger('test', 'editor.action.triggerSuggest', {});
        });
        cy.get('.suggest-widget.visible', {timeout: 15_000}).should('contain.text', 'sqrt');
        cy.get('body').type('{esc}');

        // Parameter hints inside addNumbers(1, 2)
        cy.window().then((win: Cypress.AUTWindow) => {
            const editor = win.monaco.editor.getEditors()[0];
            editor.setPosition({lineNumber: 4, column: 26});
            editor.focus();
            editor.trigger('test', 'editor.action.triggerParameterHints', {});
        });
        cy.get('.parameter-hints-widget.visible', {timeout: 15_000}).should('contain.text', 'firstArg: number');
        cy.get('body').type('{esc}');

        // Go to Definition from addNumbers call on line 4 to declaration on line 1
        cy.window().then((win: Cypress.AUTWindow) => {
            const editor = win.monaco.editor.getEditors()[0];
            editor.setPosition({lineNumber: 4, column: 18});
            editor.focus();
            editor.trigger('test', 'editor.action.revealDefinition', {});
        });
        cy.window({timeout: 15_000}).should((win: Cypress.AUTWindow) => {
            const editor = win.monaco.editor.getEditors()[0];
            expect(editor.getPosition()?.lineNumber, 'jumped to addNumbers definition').to.equal(1);
        });

        // Quick Outline / Go to Symbol
        cy.window().then((win: Cypress.AUTWindow) => {
            const editor = win.monaco.editor.getEditors()[0];
            editor.focus();
            editor.trigger('test', 'editor.action.quickOutline', {});
        });
        cy.get('.quick-input-widget:visible', {timeout: 15_000}).should('contain.text', 'addNumbers');
        cy.get('body').type('{esc}');

        // Find References on addNumbers
        cy.window().then((win: Cypress.AUTWindow) => {
            const editor = win.monaco.editor.getEditors()[0];
            editor.setPosition({lineNumber: 1, column: 12});
            editor.focus();
            editor.trigger('test', 'editor.action.referenceSearch.trigger', {});
        });
        cy.get('.reference-zone-widget', {timeout: 15_000}).should('be.visible').and('contain.text', 'addNumbers');
        cy.get('body').type('{esc}');

        // Rename Symbol on total — apply rename end-to-end and verify both declaration and usage update
        cy.window().then((win: Cypress.AUTWindow) => {
            const editor = win.monaco.editor.getEditors()[0];
            editor.setPosition({lineNumber: 4, column: 8});
            editor.focus();
            editor.trigger('test', 'editor.action.rename', {});
        });
        cy.focused({timeout: 15_000}).should('have.value', 'total').type('{selectall}sumTotal{enter}');
        cy.window({timeout: 15_000}).should((win: Cypress.AUTWindow) => {
            const value = win.monaco.editor.getEditors()[0].getModel()!.getValue();
            expect(value, 'renamed total declaration').to.include('const sumTotal = addNumbers(1, 2);');
            expect(value, 'renamed total reference').to.include('const doubled = sumTotal * 2;');
        });
    });
});

describe('Lazy-loaded JS and CSS chunks', () => {
    it('loads async JS chunks on demand when opening non-core panes', () => {
        setupAndWaitForCompilation();
        const loadedJs: string[] = [];
        cy.intercept('GET', '**/*.js', req => {
            req.on('response', res => {
                expect(res.statusCode).to.be.oneOf([200, 304]);
                loadedJs.push(req.url);
            });
        });

        openDiffView();
        openConformanceView();

        cy.get('.lm_tab:contains("Diff") .lm_modify_tab_title').should('exist');
        cy.get('.lm_tab:contains("Conformance") .lm_modify_tab_title').should('exist');

        cy.wrap(null).should(() => {
            expect(loadedJs.length, 'async pane JS chunks fetched').to.be.greaterThan(0);
        });
    });

    it('loads async custom CE language modes on demand and tokenizes source', () => {
        waitForEditors();
        const loadedJs: string[] = [];
        cy.intercept('GET', '**/*.js', req => {
            req.on('response', res => {
                expect(res.statusCode).to.be.oneOf([200, 304]);
                loadedJs.push(req.url);
            });
        });

        cy.window().then((win: Cypress.AUTWindow) => {
            const ids = win.monaco.languages.getLanguages().map(l => l.id);
            expect(ids).to.include.members(['zig', 'llvm-ir']);
            const zigModel = win.monaco.editor.createModel('pub fn main() void {}', 'zig');
            const irModel = win.monaco.editor.createModel('define i32 @f() { ret i32 0 }', 'llvm-ir');
            cy.wrap({zigModel, irModel});
        });

        cy.window({timeout: 15_000}).should((win: Cypress.AUTWindow) => {
            const zigTokens = win.monaco.editor.tokenize('pub fn main() void {}', 'zig')[0].map(t => t.type);
            const irTokens = win.monaco.editor.tokenize('define i32 @f() { ret i32 0 }', 'llvm-ir')[0].map(t => t.type);
            expect(
                zigTokens.some(t => t.includes('keyword')),
                'zig keywords tokenized',
            ).to.be.true;
            expect(
                irTokens.some(t => t.includes('keyword')),
                'llvm-ir keywords tokenized',
            ).to.be.true;
            expect(loadedJs.length, 'async mode JS chunks fetched').to.be.greaterThan(0);
        });
    });

    it('loads the active theme stylesheet in head and batches remaining themes in one deferred CSS file', () => {
        const loadedCss: string[] = [];
        cy.intercept('GET', '**/*.css', req => {
            req.on('response', res => {
                expect(res.statusCode).to.be.oneOf([200, 304]);
                loadedCss.push(req.url);
            });
        });

        cy.visit('/', {
            onBeforeLoad: win => {
                win.localStorage.setItem('settings', JSON.stringify({theme: 'default'}));
                stubConsoleOutput(win);
            },
        });
        waitForEditors();

        let countBeforeSwitch = 0;
        cy.get('head link[rel="stylesheet"][data-ce-theme="default"]').should('exist');
        cy.get('head link[rel="stylesheet"][data-ce-theme="all"]', {timeout: 10_000}).should(
            'have.attr',
            'media',
            'all',
        );
        cy.wrap(null, {timeout: 10_000})
            .should(() => {
                expect(
                    loadedCss.some(url => /themes-all\./.test(url)),
                    'deferred batched themes-all CSS chunk loaded after first content',
                ).to.be.true;
            })
            .then(() => {
                countBeforeSwitch = loadedCss.length;
            });

        openSettingsModal();
        cy.get('#settings select.theme').select('onedark');
        cy.get('body', {timeout: 10_000}).should('have.css', 'background-color', 'rgb(40, 44, 52)');
        cy.get('#settings select.theme').select('pink');
        cy.get('body', {timeout: 10_000}).should('have.css', 'background-color', 'rgb(250, 198, 250)');
        cy.get('#settings .modal-footer button[data-bs-dismiss="modal"]').click();
        cy.get('#settings.show').should('not.exist');

        cy.wrap(null).should(() => {
            expect(loadedCss.length, 'no extra CSS requests needed when switching themes').to.equal(countBeforeSwitch);
        });
    });

    it('loads the saved one-dark stylesheet immediately in head without waiting for main.js', () => {
        cy.visit('/', {
            onBeforeLoad: win => {
                win.localStorage.setItem('settings', JSON.stringify({theme: 'onedark'}));
                stubConsoleOutput(win);
            },
        });
        waitForEditors();

        cy.get('head link[rel="stylesheet"][data-ce-theme="one-dark"]').should('exist');
        cy.get('body').should('have.css', 'background-color', 'rgb(40, 44, 52)');
    });

    it('loads the changelog document lazily when clicking Changelog', () => {
        waitForEditors();
        const loadedJs: string[] = [];
        cy.intercept('GET', '**/*.js', req => {
            req.on('response', res => {
                expect(res.statusCode).to.be.oneOf([200, 304]);
                loadedJs.push(req.url);
            });
        });

        cy.get('#otherDropdown').click();
        cy.get('#changes').click();
        cy.get('#alert.show', {timeout: 10_000}).should('be.visible').and('contain.text', 'Changelog');
        cy.wrap(null).should(() => {
            expect(loadedJs.length, 'async changelog chunk fetched').to.be.greaterThan(0);
        });
    });

    it('loads monaco-vim lazily when Vim mode is enabled in settings', () => {
        waitForEditors();
        const loadedJs: string[] = [];
        cy.intercept('GET', '**/*.js', req => {
            req.on('response', res => {
                expect(res.statusCode).to.be.oneOf([200, 304]);
                loadedJs.push(req.url);
            });
        });

        openSettingsModal();
        cy.get('#settings a[href="#keybindings"]').click();
        cy.get('#settings input.useVim').check();
        cy.get('#settings .modal-footer button[data-bs-dismiss="modal"]').click();
        cy.get('#settings.show').should('not.exist');

        cy.get('.v-status', {timeout: 10_000}).should('be.visible');
        cy.wrap(null).should(() => {
            expect(loadedJs.length, 'async monaco-vim chunk fetched').to.be.greaterThan(0);
        });
    });

    it('preloads a non-core language mode during initial main load when selected as default language', () => {
        const loadedJs: string[] = [];
        cy.intercept('GET', '**/*.js', req => {
            req.on('response', res => {
                expect(res.statusCode).to.be.oneOf([200, 304]);
                loadedJs.push(req.url);
            });
        });

        cy.visit('/', {
            onBeforeLoad: win => {
                win.localStorage.setItem('settings', JSON.stringify({defaultLanguage: 'c'}));
                stubConsoleOutput(win);
            },
        });
        waitForEditors();

        cy.window({timeout: 15_000}).should((win: Cypress.AUTWindow) => {
            // `c` uses lazy custom mode `nc`, which should already be preloaded & active during main boot.
            const tokens = win.monaco.editor.tokenize('int main(void) { return 0; }', 'nc')[0].map(t => t.type);
            expect(
                tokens.some(t => t.includes('keyword')),
                'preloaded nc mode tokenized C keywords',
            ).to.be.true;
            // Verify an async chunk beyond runtime/monaco/vendor/main/editor.worker was fetched during main load.
            const asyncChunks = loadedJs.filter(url => !/\/(runtime|monaco|vendor|main|editor\.worker)\./.test(url));
            expect(asyncChunks.length, 'preloaded nc mode async JS chunk fetched during main load').to.be.greaterThan(
                0,
            );
        });
    });

    it('loads chart.js lazily when opening the compilation timing breakdown modal', () => {
        setupAndWaitForCompilation();
        const loadedJs: string[] = [];
        cy.intercept('GET', '**/*.js', req => {
            req.on('response', res => {
                expect(res.statusCode).to.be.oneOf([200, 304]);
                loadedJs.push(req.url);
            });
        });

        let shown = false;
        cy.get('#timing-info').then($modal => {
            $modal[0].addEventListener(
                'shown.bs.modal',
                () => {
                    shown = true;
                },
                {once: true},
            );
        });
        cy.get('.full-timing-info').first().click();
        cy.wrap(null, {timeout: 10_000}).should(() => {
            expect(shown, '#timing-info modal finished opening').to.be.true;
        });
        cy.get('#timing-info.show').should('be.visible');
        cy.get('#timing-info #timing-chart').should('exist');
        cy.get('#timing-info .modal-footer button[data-bs-dismiss="modal"], #timing-info .btn-close').first().click();
        cy.get('#timing-info.show').should('not.exist');

        cy.wrap(null).should(() => {
            expect(loadedJs.length, 'async chart.js chunk fetched on demand').to.be.greaterThan(0);
        });
    });

    it('renders FontAwesome icons via inline SVG mask-image without loading woff2 webfonts', () => {
        const woffRequests: string[] = [];
        cy.intercept('GET', '**/*.woff*', req => {
            woffRequests.push(req.url);
        });
        setupAndWaitForCompilation();

        cy.get('.status-icon.fa-check-circle')
            .first()
            .then($el => {
                const win = $el[0].ownerDocument.defaultView!;
                const before = win.getComputedStyle($el[0], '::before');
                const mask = before.maskImage || before.webkitMaskImage;
                expect(mask, 'fa-check-circle ::before mask-image').to.contain('data:image/svg+xml');
                expect(Number.parseFloat(before.width), 'fa-check-circle ::before width > 0').to.be.greaterThan(0);
            });

        cy.wrap(null).should(() => {
            expect(woffRequests, 'zero FontAwesome woff2 requests').to.have.length(0);
        });
    });
});
