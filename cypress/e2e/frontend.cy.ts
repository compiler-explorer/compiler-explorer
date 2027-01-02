// Copyright (c) 2023, Compiler Explorer Authors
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

import {risonify, serialiseState} from '../../shared/url-serialization.js';
import {requireCapability} from '../support/capabilities';
import {
    assertNoConsoleOutput,
    compilerOutput,
    findPane,
    monacoEditorTextShouldContain,
    setupAndWaitForCompilation,
    stubConsoleOutput,
} from '../support/utils';

const PANE_DATA_MAP = {
    codeEditor: {name: 'Editor', selector: 'new-editor'},
    compiler: {name: 'Compiler', selector: 'new-compiler'},
    conformance: {name: 'Conformance', selector: 'new-conformance'},
    output: {name: 'Output', selector: 'new-output-pane'},
    executor: {name: 'Executor', selector: 'create-executor'},
    opt: {name: 'Opt Viewer', selector: 'view-optimization'},
    stackusage: {name: 'Stack Usage Viewer', selector: 'view-stack-usage'},
    pp: {name: 'Preprocessor', selector: 'view-pp'},
    ast: {name: 'Ast Viewer', selector: 'view-ast'},
    ir: {name: 'LLVM IR', selector: 'view-ir'},
    llvmOptPipelineView: {name: 'Pipeline', selector: 'view-opt-pipeline'},
    device: {name: 'Device', selector: 'view-device'},
    rustmir: {name: 'MIR', selector: 'view-rustmir'},
    rusthir: {name: 'HIR', selector: 'view-rusthir'},
    rustmacroexp: {name: 'Macro', selector: 'view-rustmacroexp'},
    haskellCore: {name: 'Core', selector: 'view-haskellCore'},
    machIr: {name: 'Mach IR', selector: 'view-machIr'},
    haskellStg: {name: 'STG', selector: 'view-haskellStg'},
    haskellCmm: {name: 'Cmm', selector: 'view-haskellCmm'},
    yul: {name: 'Yul', selector: 'view-yul'},
    clojuremacroexp: {name: 'Clojure Macro', selector: 'view-clojuremacroexp'},
    gccdump: {name: 'Tree/RTL', selector: 'view-gccdump'},
    gnatdebugtree: {name: 'Tree', selector: 'view-gnatdebugtree'},
    gnatdebug: {name: 'Debug', selector: 'view-gnatdebug'},
    cfg: {name: 'CFG', selector: 'view-cfg'},
    explain: {name: 'Claude Explain', selector: 'view-explain'},
};

describe('Individual pane testing', () => {
    beforeEach(() => {
        cy.visit('/', {
            onBeforeLoad: win => {
                stubConsoleOutput(win);
            },
        });

        setupAndWaitForCompilation();

        cy.get('[data-cy="new-compiler-dropdown-btn"]:visible').click();
        // Shows every pane button even if the compiler does not support it
        cy.get('[data-cy="new-compiler-pane-dropdown"]:visible button').each($btn => {
            $btn.prop('disabled', false).show();
        });
    });

    afterEach(() => {
        // Ensure no output in console
        return cy.window().then(_win => {
            assertNoConsoleOutput();
        });
    });

    function addPaneOpenTest(paneData) {
        it(paneData.name + ' pane', () => {
            cy.get(`[data-cy="new-${paneData.selector}-btn"]:visible`).click();
            // Not the most consistent way, but the easiest one!
            cy.get('span.lm_title:visible').contains(paneData.name);
        });
    }

    addPaneOpenTest(PANE_DATA_MAP.executor);
    addPaneOpenTest(PANE_DATA_MAP.opt);
    addPaneOpenTest(PANE_DATA_MAP.pp);
    addPaneOpenTest(PANE_DATA_MAP.ast);
    addPaneOpenTest(PANE_DATA_MAP.ir);
    addPaneOpenTest(PANE_DATA_MAP.llvmOptPipelineView);
    addPaneOpenTest(PANE_DATA_MAP.device);
    addPaneOpenTest(PANE_DATA_MAP.rustmir);
    addPaneOpenTest(PANE_DATA_MAP.rusthir);
    addPaneOpenTest(PANE_DATA_MAP.rustmacroexp);
    addPaneOpenTest(PANE_DATA_MAP.haskellCore);
    addPaneOpenTest(PANE_DATA_MAP.machIr);
    addPaneOpenTest(PANE_DATA_MAP.haskellStg);
    addPaneOpenTest(PANE_DATA_MAP.haskellCmm);
    addPaneOpenTest(PANE_DATA_MAP.yul);
    addPaneOpenTest(PANE_DATA_MAP.clojuremacroexp);
    addPaneOpenTest(PANE_DATA_MAP.gccdump);
    addPaneOpenTest(PANE_DATA_MAP.gnatdebugtree);
    addPaneOpenTest(PANE_DATA_MAP.gnatdebug);
    addPaneOpenTest(PANE_DATA_MAP.stackusage);
    addPaneOpenTest(PANE_DATA_MAP.explain);
    addPaneOpenTest(PANE_DATA_MAP.cfg);

    it('Output pane', () => {
        // Hide the dropdown
        cy.get('[data-cy="new-compiler-dropdown-btn"]:visible').click();
        cy.get(`[data-cy="new-output-pane-btn"]:visible`).click();
        cy.get('span.lm_title:visible').contains('Output');
    });

    it('Conformance view pane', () => {
        // First, hide the dropdown
        cy.get('[data-cy="new-compiler-dropdown-btn"]:visible').click();
        cy.get('[data-cy="new-editor-dropdown-btn"]:visible').click();
        cy.get('[data-cy="new-conformance-btn"]:visible').click();
        cy.get('span.lm_title:visible').contains('Conformance');
    });
});

// Programmatically built state containing all pane types for comprehensive testing.
// This replaced the hard-coded base64 URL that was 4812 characters long.
// The state is human-readable and maintainable, then serialized to the same compressed format.
function buildKnownGoodState() {
    const editorId = 1;
    const compilerId = 1;
    const lang = 'c++';
    const source = '// Type your code here, or load an example.\nint square(int num) {\n    return num * num;\n}';

    // Helper functions to reduce boilerplate
    const pane = (componentName: string, componentState: any) => ({
        type: 'component',
        componentName,
        componentState,
        isClosable: true,
    });

    const stack = (content: any) => ({
        type: 'stack',
        isClosable: true,
        activeItemIndex: 0,
        content: [content],
    });

    // Define minimal component states for each pane type
    const paneStates: Record<string, any> = {
        codeEditor: {id: editorId, lang, source},
        compiler: {compiler: 'gdefault', id: compilerId, lang, source: editorId},
        conformance: {editorid: editorId, langId: lang, source},
        output: {compiler: compilerId},
        executor: {compiler: compilerId},
        opt: {compilerName: 'g++ default', editorid: editorId, id: compilerId},
        stackusage: {compilerName: 'g++ default', editorid: editorId, id: compilerId},
        pp: {compilerName: 'g++ default', editorid: editorId, id: compilerId},
        ast: {compilerName: 'g++ default', editorid: editorId, id: compilerId},
        ir: {compilerName: 'g++ default', editorid: editorId, id: compilerId},
        llvmOptPipelineView: {compilerName: 'g++ default', editorid: editorId, id: compilerId},
        device: {compilerName: 'g++ default', editorid: editorId, id: compilerId},
        rustmir: {compilerName: 'g++ default', editorid: editorId, id: compilerId, treeid: 0},
        rusthir: {compilerName: 'g++ default', editorid: editorId, id: compilerId, treeid: 0},
        rustmacroexp: {compilerName: 'g++ default', editorid: editorId, id: compilerId},
        haskellCore: {compilerName: 'g++ default', editorid: editorId, id: compilerId},
        machIr: {compilerName: 'g++ default', editorid: editorId, id: compilerId},
        haskellStg: {compilerName: 'g++ default', editorid: editorId, id: compilerId},
        haskellCmm: {compilerName: 'g++ default', editorid: editorId, id: compilerId},
        yul: {compilerName: 'g++ default', editorid: editorId, id: compilerId},
        clojuremacroexp: {compilerName: 'g++ default', editorid: editorId, id: compilerId},
        gccdump: {
            compilerName: 'g++ default',
            editorid: editorId,
            id: compilerId,
            treeid: 0,
            gccDumpOptions: {},
        },
        gnatdebugtree: {compilerName: 'g++ default', editorid: editorId, id: compilerId, treeid: 0},
        gnatdebug: {compilerName: 'g++ default', editorid: editorId, id: compilerId},
        cfg: {editorid: editorId, id: compilerId},
        explain: {compilerName: 'g++ default', editorid: editorId, id: compilerId},
    };

    // Build all panes from PANE_DATA_MAP
    const allPanes = Object.keys(PANE_DATA_MAP).map(key => stack(pane(key, paneStates[key])));

    // Chunk panes into rows of 8 for a more reasonable layout
    const panesPerRow = 8;
    const rows: {type: string; content: ReturnType<typeof stack>[]}[] = [];
    for (let i = 0; i < allPanes.length; i += panesPerRow) {
        rows.push({
            type: 'row',
            content: allPanes.slice(i, i + panesPerRow),
        });
    }

    return {
        version: 4,
        content: [{type: 'column', content: rows}],
    };
}

describe('Known good state test', () => {
    beforeEach(() => {
        const state = buildKnownGoodState();
        const hash = serialiseState(state);
        cy.visit(`/#${hash}`, {
            onBeforeLoad: win => {
                stubConsoleOutput(win);
            },
        });
    });

    afterEach(() => {
        return cy.window().then(_win => {
            assertNoConsoleOutput();
        });
    });

    it('Correctly loads the page for a state with every pane active', () => {
        for (const paneId in PANE_DATA_MAP) {
            const pane = PANE_DATA_MAP[paneId];
            cy.get('span.lm_title:visible').contains(pane.name);
        }
    });
});

describe('Unloadable state test', () => {
    beforeEach(() => {
        const state = {
            version: 4,
            content: [
                {
                    type: 'row',
                    content: [{type: 'component', componentName: 'editor', componentState: {id: 1, lang: 'c++'}}],
                },
            ],
        };
        cy.visit(`/#${serialiseState(state)}`, {
            onBeforeLoad: win => {
                stubConsoleOutput(win);
            },
        });
    });

    it('Falls back to the default layout when the state names an unknown component', () => {
        cy.get('@consoleLog').should('be.calledWithMatch', 'resetting layout to default');
        cy.get('span.lm_title:visible').contains('source');
        cy.get('span.lm_title:visible').contains('Editor #1');
    });
});

describe('Links without an editor language', () => {
    // Old links can store an editor's source without its language, so the editor has to take the language from the
    // compiler of the first pane that opens on it. The default language is C++, so a C compiler shows the difference.
    const source =
        '#include <stdio.h>\nint lang_marker(int num) { return num * 3; }\nint main(void) { printf("from C"); }';

    function visitLinkWith(componentName: 'compiler' | 'executor') {
        const state = {
            version: 4,
            content: [
                {
                    type: 'row',
                    content: [
                        {type: 'component', componentName: 'codeEditor', componentState: {id: 1, source}},
                        {type: 'component', componentName, componentState: {compiler: 'cgdefault', source: 1}},
                    ],
                },
            ],
        };
        cy.visit(`/#${serialiseState(state)}`, {
            onBeforeLoad: win => {
                stubConsoleOutput(win);
            },
        });
    }

    afterEach(() => {
        return cy.window().then(_win => {
            assertNoConsoleOutput();
        });
    });

    it('takes the language from a compiler pane', () => {
        visitLinkWith('compiler');
        cy.get('span.lm_title:visible').contains('C source');
        monacoEditorTextShouldContain(compilerOutput(), 'lang_marker');
    });

    it('takes the language from an executor pane', function () {
        visitLinkWith('executor');
        cy.get('span.lm_title:visible').contains('C source');
        requireCapability(this, 'canExecute', 'host compiler cannot execute binaries locally');
        findPane('Executor').find('.execution-stdout', {timeout: 15000}).should('contain.text', 'from C');
    });

    it('takes the language from the compiler of a version 3 link', () => {
        const oldState = {version: 3, compilers: [{source, compiler: 'cgdefault', options: ''}], filterAsm: {}};
        cy.visit(`/#${risonify(oldState)}`, {
            onBeforeLoad: win => {
                stubConsoleOutput(win);
            },
        });
        cy.get('span.lm_title:visible').contains('C source');
        monacoEditorTextShouldContain(compilerOutput(), 'lang_marker');
    });
});

describe("A compiler's Output button", () => {
    // The output pane sits behind a second editor's tab, where it is easy to miss.
    beforeEach(() => {
        const state = {
            version: 4,
            content: [
                {
                    type: 'row',
                    content: [
                        {type: 'component', componentName: 'codeEditor', componentState: {id: 1, lang: 'c++'}},
                        {type: 'component', componentName: 'compiler', componentState: {id: 1, source: 1, lang: 'c++'}},
                        {
                            type: 'stack',
                            activeItemIndex: 1,
                            content: [
                                {type: 'component', componentName: 'output', componentState: {compiler: 1, editor: 1}},
                                {type: 'component', componentName: 'codeEditor', componentState: {id: 2, lang: 'c++'}},
                            ],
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
    });

    afterEach(() => {
        return cy.window().then(_win => {
            assertNoConsoleOutput();
        });
    });

    function outputTab() {
        return cy.get('.lm_tab').filter(':contains("Output of")');
    }

    function outputButton() {
        return cy.get('.output-btn:visible');
    }

    // Moving more than ten pixels makes Golden Layout start the drag at once, rather than after its delay.
    function dragOutputButton() {
        outputButton().trigger('mousedown', {button: 0});
        cy.document().trigger('mousemove', {pageX: 300, pageY: 300});
    }

    it('shows the open output pane instead of opening another', () => {
        outputTab().should('not.have.class', 'lm_active');
        outputButton().click();
        outputTab().should('have.length', 1).and('have.class', 'lm_active');
    });

    it('only starts a drag while the output pane is closed', () => {
        dragOutputButton();
        cy.get('.lm_dragProxy').should('not.exist');
        cy.document().trigger('mouseup');

        outputTab().find('.lm_close_tab').click();
        outputTab().should('not.exist');
        dragOutputButton();
        cy.get('.lm_dragProxy').should('exist');
        cy.document().trigger('mouseup');
    });
});
