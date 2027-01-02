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

import * as monaco from 'monaco-editor';
import {ShiftCommand} from 'monaco-editor/editor/common/commands/shiftCommand';
import {afterEach, describe, expect, it, vi} from 'vitest';

// the editor module builds one of these at import time, and its constructor asks the server for the builtin sources
vi.mock('../../widgets/load-save.js', () => ({LoadSave: class {}}));
vi.mock('monaco-vim', () => ({initVimMode: () => undefined}));

import {CompilationResult} from '../../../types/compilation/compilation.interfaces.js';
import {CompilerInfo} from '../../../types/compiler.interfaces.js';
import {DiagnosticSeverity, ResultLine} from '../../../types/resultline/resultline.interfaces.js';
import {CompilerService} from '../../compiler-service.js';
import {Editor, patchVimIndentLine, patchVimReplaceStack} from '../../panes/editor.js';
import {compilersService} from '../../services/compilers.service.js';
import {type LanguageMap, languagesService} from '../../services/languages.service.js';

/**
 * What the parser hands the editor for rustc 1.96 building `example.rs` with `mod a;`: an error in the main source, a
 * note in the crate's `a/mod.rs`, and a note inside the standard library, which lies outside the directory the crate
 * was written to (see test/rust/diagnostics).
 */
const diagnostics: (ResultLine & {sourcePane: string})[] = [
    {
        text: 'error[E0308]: mismatched types',
        sourcePane: 'rustc #1',
        tag: {file: 'example.rs', line: 9, column: 10, text: 'error[E0308]: mismatched types', severity: 3},
    },
    {
        text: 'note: function defined here',
        sourcePane: 'rustc #1',
        tag: {file: 'a/mod.rs', line: 1, column: 8, text: 'note: function defined here', severity: 1},
    },
    {
        text: 'note: method defined here',
        sourcePane: 'rustc #1',
        tag: {
            file: '../opt/compiler-explorer/rust-1.96.0/lib/rustlib/src/rust/library/alloc/src/vec/mod.rs',
            line: 1003,
            column: 12,
            text: 'note: method defined here',
            severity: 1,
        },
    },
];

/** The tree of the crate: `example.rs` in one editor, `a/mod.rs` in another, and `b/mod.rs` in a third. */
const tree = {
    multifileService: {
        getEditorIdByFilename: (filename: string) =>
            ({'example.rs': 1, 'a/mod.rs': 2, 'b/mod.rs': 3})[filename] ?? null,
        getMainSourceEditorId: () => 1,
    },
};

function pane(id: number, tree?: unknown) {
    const view = Object.create(Editor.prototype) as Editor;
    Object.assign(view, {
        id,
        hub: {getTree: () => tree},
        editor: {getModel: () => null},
        getTokenSpan: () => ({colBegin: 0, colEnd: 0}),
        currentLanguage: {extensions: ['.rs']},
    });
    return view;
}

function marked(view: Editor, output = diagnostics) {
    return view.collectOutputWidgets(output).widgets.map(w => [w.startLineNumber, w.message]);
}

describe('initial editor selection', () => {
    it('restores the saved position after loading the source moves the cursor', () => {
        vi.useFakeTimers();
        try {
            const savedSelection = new monaco.Selection(1, 1, 1, 1);
            const setSelection = vi.fn();
            const revealLinesInCenter = vi.fn();
            const view = Object.create(Editor.prototype) as Editor;

            Object.assign(view, {
                selection: savedSelection,
                awaitingInitialResults: false,
                editor: {
                    getModel: () => ({getFullModelRange: () => new monaco.Range(1, 1, 1, 1)}),
                    setSelection,
                    revealLinesInCenter,
                },
                applyEdit: vi.fn(),
                updateState: vi.fn(),
            });

            view.updateSource('int main() {}');
            view.updateSource('int main() {\n}\n');
            view.onDidChangeCursorSelection({selection: new monaco.Selection(3, 1, 3, 1)} as any);
            vi.advanceTimersByTime(500);

            expect(setSelection).toHaveBeenCalledWith(savedSelection);
            expect(revealLinesInCenter).toHaveBeenCalledWith(1, 1);
        } finally {
            vi.useRealTimers();
        }
    });
});

describe('Editor diagnostics', () => {
    it('marks nothing from outside the compiled sources when there is no tree', () => {
        // a single-file compile: the standard library's note would otherwise mark line 1003 of the user's file
        const single = diagnostics.filter(d => d.tag?.file !== 'a/mod.rs');
        expect(marked(pane(1), single)).toEqual([[9, 'error[E0308]: mismatched types']]);
    });

    it('marks the editor holding the file a diagnostic names, subdirectories included', () => {
        expect(marked(pane(1, tree))).toEqual([[9, 'error[E0308]: mismatched types']]);
        expect(marked(pane(2, tree))).toEqual([[1, 'note: function defined here']]);
    });

    it('marks no editor of a tree for a file the crate does not hold', () => {
        // b/mod.rs shares a basename with a/mod.rs and with the standard library's vec/mod.rs
        expect(marked(pane(3, tree))).toEqual([]);
    });

    it('still marks a single editor for a file named other than the compiled one', () => {
        // co2 compiles `example.rs` but tags its diagnostics with the user's `example.co2`
        const co2: (ResultLine & {sourcePane: string})[] = [
            {
                text: 'error: expected `;`',
                sourcePane: 'co2 #1',
                tag: {file: 'example.co2', line: 3, column: 1, text: 'error: expected `;`', severity: 3},
            },
        ];
        expect(marked(pane(1), co2)).toEqual([[3, 'error: expected `;`']]);
    });

    it("gives each marker a severity on Monaco's own scale", () => {
        const at = (line: number, severity: number): ResultLine & {sourcePane: string} => ({
            text: `line ${line}`,
            sourcePane: 'gcc #1',
            tag: {line, column: 1, text: `line ${line}`, severity},
        });
        // 0, 4 and 8 are off CE's scale: results written by older or remote code have held each of them
        const output = [
            at(1, DiagnosticSeverity.Note),
            at(2, DiagnosticSeverity.Warning),
            at(3, DiagnosticSeverity.Error),
            at(4, 0),
            at(5, 4),
            at(6, 8),
        ];
        const severities = pane(1)
            .collectOutputWidgets(output)
            .widgets.map(w => [w.startLineNumber, w.severity]);
        expect(severities).toEqual([
            [1, monaco.MarkerSeverity.Hint],
            [2, monaco.MarkerSeverity.Warning],
            [3, monaco.MarkerSeverity.Error],
            [4, monaco.MarkerSeverity.Error],
            [5, monaco.MarkerSeverity.Error],
            [6, monaco.MarkerSeverity.Error],
        ]);
    });
});

describe('Editor diagnostics from the executors of a tree', () => {
    /** A build that fails in the crate's `a/mod.rs`, the file editor 2 holds. */
    const failedBuild = {
        stdout: [],
        stderr: [],
        buildResult: {stdout: [], stderr: diagnostics.filter(d => d.tag?.file === 'a/mod.rs')},
    } as unknown as CompilationResult;
    const cleanBuild = {stdout: [], stderr: [], buildResult: {stdout: [], stderr: []}} as unknown as CompilationResult;
    const rustc = {name: 'rustc'} as CompilerInfo;

    /**
     * An editor beside the given executor pane, one of another source and one not built yet, in a layout whose tree #1
     * includes the files of editors 1 and 2.
     */
    function editorBeside(id: number, executor: {id: number; treeId: number | null}, componentName = 'executor') {
        const view = pane(id);
        const other = {id: 4, treeId: executor.treeId === 1 ? null : 1};
        const project = {
            multifileService: {...tree.multifileService, isEditorPartOfProject: (editor: number) => editor < 3},
        };
        Object.assign(view, {
            hub: {getTree: () => project, getTreeById: (treeId: number) => (treeId === 1 ? project : undefined)},
            ourExecutors: {},
            container: {
                layoutManager: {
                    root: {
                        getComponentsByName: (name: string) =>
                            name === componentName ? [undefined, other, executor] : [],
                    },
                },
            },
            setDecorationTags: vi.fn(),
            numberUsedLines: vi.fn(),
        });
        return view;
    }

    function markedBy(view: Editor) {
        return vi
            .mocked(view.setDecorationTags)
            .mock.calls.map(([widgets, owner]) => [owner, widgets.map(w => [w.startLineNumber, w.message])]);
    }

    it.each(['executor', 'benchmark'])("marks the file named by a tree's %s pane, and no other", name => {
        const inMain = editorBeside(1, {id: 5, treeId: 1}, name);
        const inModule = editorBeside(2, {id: 5, treeId: 1}, name);

        inMain.onExecuteResponse(5, rustc, failedBuild);
        inModule.onExecuteResponse(5, rustc, failedBuild);

        expect(markedBy(inMain)).toEqual([['Executor 5', []]]);
        expect(markedBy(inModule)).toEqual([['Executor 5', [[1, 'note: function defined here']]]]);
    });

    it('takes the marks back when the executor closes', () => {
        const setModelMarkers = vi.spyOn(monaco.editor, 'setModelMarkers').mockImplementation(() => {});
        try {
            const model = {};
            const view = editorBeside(2, {id: 5, treeId: 1});
            view.onExecuteResponse(5, rustc, failedBuild);
            Object.assign(view, {editor: {getModel: () => model}});

            view.onExecutorClose(5);

            expect(setModelMarkers).toHaveBeenCalledWith(model, 'Executor 5', []);
        } finally {
            setModelMarkers.mockRestore();
        }
    });

    it('takes the marks back when the tree closes, and ignores the executor it leaves open', () => {
        const setModelMarkers = vi.spyOn(monaco.editor, 'setModelMarkers').mockImplementation(() => {});
        try {
            const model = {};
            const view = editorBeside(2, {id: 5, treeId: 1});
            view.onExecuteResponse(5, rustc, failedBuild);
            Object.assign(view, {editor: {getModel: () => model}});

            view.onTreeClose(1);
            Object.assign(view, {hub: {getTree: () => undefined, getTreeById: () => undefined}});
            view.onExecuteResponse(5, rustc, failedBuild);

            expect(setModelMarkers).toHaveBeenCalledWith(model, 'Executor 5', []);
            expect(view.setDecorationTags).toHaveBeenCalledTimes(1);
        } finally {
            setModelMarkers.mockRestore();
        }
    });

    it('keeps its own executor when a tree closes', () => {
        const view = editorBeside(2, {id: 5, treeId: null});
        Object.assign(view, {ourExecutors: {5: true}});

        view.onTreeClose(1);

        expect((view as any).ourExecutors).toEqual({5: true});
    });

    it('hears of a tree closing', () => {
        const {view} = registeredView();

        expect((view as any).eventHub.on).toHaveBeenCalledWith('treeClose', view.onTreeClose, view);
    });

    it('ignores the answer of an executor that has no compiler', () => {
        const view = editorBeside(2, {id: 5, treeId: 1});

        expect(() => view.onExecuteResponse(5, null as unknown as CompilerInfo, cleanBuild)).not.toThrow();
        expect(view.setDecorationTags).not.toHaveBeenCalled();
    });

    it('takes the marks back when its file has left the tree by the next result', () => {
        const view = editorBeside(2, {id: 5, treeId: 1});
        view.onExecuteResponse(5, rustc, failedBuild);
        vi.spyOn((view as any).hub.getTree().multifileService, 'isEditorPartOfProject').mockReturnValue(false);

        view.onExecuteResponse(5, rustc, cleanBuild);

        expect(markedBy(view).at(-1)).toEqual(['Executor 5', []]);
        expect(view.setDecorationTags).toHaveBeenCalledTimes(2);
    });

    it.each([
        ['an executor of another editor', 2, {id: 5, treeId: null}],
        ['an executor of a tree that has closed', 2, {id: 5, treeId: 7}],
        ['an executor of a tree without its file', 3, {id: 5, treeId: 1}],
    ])('ignores %s', (_name, id, executor) => {
        const view = editorBeside(id, executor);

        view.onExecuteResponse(5, rustc, failedBuild);

        expect(view.setDecorationTags).not.toHaveBeenCalled();
    });
});

describe('vim indentation', () => {
    const cursorConfig = {tabSize: 4, indentSize: 4, insertSpaces: true, useTabStops: true, autoIndent: 4};

    function makeVimMode() {
        const languageConfigurationService = {getLanguageConfiguration: vi.fn()};
        const editor = {
            _getViewModel: () => ({cursorConfig}),
            executeCommand: vi.fn(),
            languageConfigurationService,
        };
        const vimMode: any = {editor};
        patchVimIndentLine(vimMode);
        return {vimMode, editor, languageConfigurationService};
    }

    it('hands the editor language configuration service to the shift command', () => {
        const {vimMode, editor, languageConfigurationService} = makeVimMode();

        vimMode.indentLine(1);

        const [source, command] = editor.executeCommand.mock.calls[0];
        expect(source).toBe('vim');
        expect(command).toBeInstanceOf(ShiftCommand);
        expect((command as any)._languageConfigurationService).toBe(languageConfigurationService);
    });

    it('indents the requested line and unindents when asked to', () => {
        const {vimMode, editor} = makeVimMode();

        vimMode.indentLine(2, true);
        vimMode.indentLine(2, false);

        const [indent, unindent] = editor.executeCommand.mock.calls.map(([, command]) => command as any);
        expect(indent._selection.startLineNumber).toBe(3);
        expect(indent._opts.isUnshift).toBe(false);
        expect(unindent._opts.isUnshift).toBe(true);
    });
});

describe('vim replace mode', () => {
    async function makeVimMode() {
        const {VimMode} = await vi.importActual<any>('monaco-vim');
        const editor = {
            getPosition: () => new monaco.Position(1, 2),
            getModel: () => ({getValueInRange: () => 'b'}),
            executeEdits: vi.fn(),
            setPosition: vi.fn(),
        };
        const vimMode = Object.assign(Object.create(VimMode.prototype), {editor});
        patchVimReplaceStack(vimMode);
        const event = {preventDefault: vi.fn(), stopPropagation: vi.fn()};
        return {vimMode, editor, event};
    }

    it('ignores Backspace before anything has been replaced', async () => {
        const {vimMode, editor, event} = await makeVimMode();

        expect(() => vimMode.handleReplaceMode('Backspace', event)).not.toThrow();
        expect(editor.executeEdits).not.toHaveBeenCalled();
    });

    it('restores the replaced character on Backspace', async () => {
        const {vimMode, editor, event} = await makeVimMode();

        vimMode.handleReplaceMode("'x'", event);
        vimMode.handleReplaceMode('Backspace', event);

        const texts = editor.executeEdits.mock.calls.map(([, edits]) => edits[0].text);
        expect(texts).toEqual(['x', 'b']);
    });
});

function registeredView(delayAfterChange = 0) {
    const callbacks: Record<string, () => void> = {};
    const container = {
        on: vi.fn((event: string, cb: () => void) => {
            callbacks[event] = cb;
        }),
        layoutManager: {on: vi.fn()},
    };
    let changeContent = () => {};
    const editorInstance = {
        resetLineWidthCaches: vi.fn(),
        getModel: () => ({
            onDidChangeContent: (cb: () => void) => {
                changeContent = cb;
            },
        }),
        onMouseMove: vi.fn(),
        onDidChangeCursorSelection: vi.fn(),
        onDidFocusEditorText: vi.fn(),
        onDidBlurEditorText: vi.fn(),
        onDidChangeCursorPosition: vi.fn(),
        dispose: vi.fn(),
    };
    const view = Object.create(Editor.prototype) as Editor;
    Object.assign(view, {
        container,
        editor: editorInstance,
        eventHub: {on: vi.fn(), emit: vi.fn(), unsubscribe: vi.fn()},
        hub: {removeEditor: vi.fn()},
        settings: {delayAfterChange},
        resize: vi.fn(),
        updateState: vi.fn(),
        maybeEmitChange: vi.fn(),
    });

    view.registerCallbacks();

    return {view, callbacks, container, editorInstance, changeContent: () => changeContent()};
}

const sleep = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));

describe('Editor shown lifecycle', () => {
    it('drops the line widths Monaco measured while hidden when the container is shown', () => {
        const {view, callbacks, container, editorInstance} = registeredView();

        expect(container.on).toHaveBeenCalledWith('shown', expect.any(Function));

        callbacks.shown();

        expect(view.resize).toHaveBeenCalled();
        expect(editorInstance.resetLineWidthCaches).toHaveBeenCalled();
    });
});

describe('Editor language from a link without one', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('takes the language from the compiler of the executor that opens', async () => {
        const executor = {id: 2, originalCompilerId: 'cgdefault'};
        const view = Object.create(Editor.prototype) as Editor;
        Object.assign(view, {
            id: 1,
            waitingForLanguage: true,
            ourExecutors: {},
            container: {
                layoutManager: {root: {getComponentsByName: (name: string) => (name === 'executor' ? [executor] : [])}},
            },
            hub: {compilerService: {processFromLangAndCompiler: async () => ({langId: 'c', compiler: {lang: 'c'}})}},
            changeLanguage: vi.fn(),
            maybeEmitChange: vi.fn(),
        });

        await view.onExecutorOpen(2, 1);

        expect(view.changeLanguage).toHaveBeenCalledWith('c');
        expect(view.maybeEmitChange).toHaveBeenCalledWith(true);
        expect(vi.mocked(view.changeLanguage).mock.invocationCallOrder[0]).toBeLessThan(
            vi.mocked(view.maybeEmitChange).mock.invocationCallOrder[0],
        );
    });

    // An editor waiting for a language, with an executor pane open on it, looked up through a real CompilerService
    // that knows one C compiler.
    function waitingViewWithExecutor(executor: object, currentLanguage = 'c++') {
        vi.spyOn(languagesService, 'getLanguagesOrFail').mockReturnValue({
            'c++': {id: 'c++'},
            c: {id: 'c'},
        } as unknown as LanguageMap);
        const cgdefault = {id: 'cgdefault', lang: 'c', alias: []} as unknown as CompilerInfo;
        vi.spyOn(compilersService, 'getCompilersForLang').mockImplementation(
            async (langId: string): Promise<Record<string, CompilerInfo>> => (langId === 'c' ? {cgdefault} : {}),
        );
        const view = Object.create(Editor.prototype) as Editor;
        Object.assign(view, {
            id: 1,
            waitingForLanguage: true,
            currentLanguage: {id: currentLanguage},
            ourExecutors: {},
            editor: {getModel: () => null},
            container: {
                layoutManager: {root: {getComponentsByName: (name: string) => (name === 'executor' ? [executor] : [])}},
            },
            hub: {compilerService: new CompilerService({on: () => {}} as any)},
            changeLanguage: vi.fn(),
            maybeEmitChange: vi.fn(),
        });
        return view;
    }

    it('falls back to the pane language when its compiler no longer exists', async () => {
        const view = waitingViewWithExecutor({id: 2, originalCompilerId: 'removed-compiler', originalLang: 'c'});

        await view.onExecutorOpen(2, 1);

        expect(view.changeLanguage).toHaveBeenCalledWith('c');
    });

    it('stops waiting when the pane names the language the editor already has', async () => {
        const view = waitingViewWithExecutor({id: 2, originalCompilerId: 'cgdefault'}, 'c');

        await view.onExecutorOpen(2, 1);

        expect(view.changeLanguage).not.toHaveBeenCalled();
        expect((view as any).waitingForLanguage).toBe(false);
    });

    it('stops waiting, without a lookup, when the pane has neither a compiler nor a language', async () => {
        const view = waitingViewWithExecutor({id: 2, originalCompilerId: ''});

        await view.onExecutorOpen(2, 1);

        expect(compilersService.getCompilersForLang).not.toHaveBeenCalled();
        expect(view.changeLanguage).not.toHaveBeenCalled();
        expect((view as any).waitingForLanguage).toBe(false);
    });

    it('still registers the executor and emits when the compiler list fails to load', async () => {
        const view = waitingViewWithExecutor({id: 2, originalCompilerId: 'cgdefault'});
        vi.mocked(compilersService.getCompilersForLang).mockRejectedValue(new Error('offline'));

        await view.onExecutorOpen(2, 1);

        expect((view as any).ourExecutors[2]).toBe(true);
        expect(view.maybeEmitChange).toHaveBeenCalledWith(true);
        expect((view as any).waitingForLanguage).toBe(false);
    });

    it('does not take back an executor that closes during the lookup', async () => {
        const view = waitingViewWithExecutor({id: 2, originalCompilerId: 'cgdefault'});

        const opening = view.onExecutorOpen(2, 1);
        view.onExecutorClose(2);
        await opening;

        expect((view as any).ourExecutors[2]).toBeUndefined();
    });

    it('emits straight away, without looking up the pane, when it already has a language', () => {
        const getComponentsByName = vi.fn(() => []);
        const view = Object.create(Editor.prototype) as Editor;
        Object.assign(view, {
            id: 1,
            waitingForLanguage: false,
            ourExecutors: {},
            container: {layoutManager: {root: {getComponentsByName}}},
            maybeEmitChange: vi.fn(),
        });

        void view.onExecutorOpen(2, 1);

        expect(view.maybeEmitChange).toHaveBeenCalledWith(true);
        expect(getComponentsByName).not.toHaveBeenCalled();
    });

    it('keeps waiting through the initial language the constructor sets', () => {
        vi.spyOn(languagesService, 'getLanguagesOrFail').mockReturnValue({
            'c++': {id: 'c++', monaco: 'cppp'},
        } as unknown as LanguageMap);
        const view = Object.create(Editor.prototype) as Editor;
        Object.assign(view, {
            id: 1,
            waitingForLanguage: true,
            settings: {},
            editor: {getModel: () => null},
            eventHub: {emit: vi.fn()},
            isCpp: {set: vi.fn()},
            isClean: {set: vi.fn()},
            initLoadSaver: vi.fn(),
            updateLanguageTooltip: vi.fn(),
            updateTitle: vi.fn(),
            updateState: vi.fn(),
        });

        view.onLanguageChange('c++', true);
        expect((view as any).waitingForLanguage).toBe(true);

        view.onLanguageChange('c++');
        expect((view as any).waitingForLanguage).toBe(false);
    });
});

describe('Editor close', () => {
    it('emits an edit once the change delay passes', async () => {
        const {view, changeContent} = registeredView(5);

        changeContent();
        await sleep(30);

        expect(view.maybeEmitChange).toHaveBeenCalledTimes(1);
    });

    it('drops an edit still waiting on the change delay when the editor closes', async () => {
        // emitting after close would run format-on-compile against a disposed Monaco editor, which has no actions
        const {view, changeContent} = registeredView(5);

        changeContent();
        view.close();
        await sleep(30);

        expect(view.maybeEmitChange).not.toHaveBeenCalled();
    });
});
