// Copyright (c) 2026, Compiler Explorer Authors
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
//     Redistributions of source code must retain the above copyright notice,
//     this list of conditions and the following disclaimer.
//     Redistributions in binary form must reproduce the above copyright
//     notice, this list of conditions and the following disclaimer in the
//     documentation and/or other materials provided with the distribution.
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

import $ from 'jquery';
import * as monaco from 'monaco-editor';
import {afterEach, describe, expect, it, vi} from 'vitest';

import type {CompilationResult} from '../../../types/compilation/compilation.interfaces.js';
import {CompilerOverrideType, ConfiguredOverrides} from '../../../types/compilation/compiler-overrides.interfaces.js';
import type {CompilerInfo} from '../../../types/compiler.interfaces.js';
import type {Language, LanguageKey} from '../../../types/languages.interfaces.js';
import {CompilerShared} from '../../compiler-shared.js';
import type {NewPaneStart} from '../../components.interfaces.js';
import type {Library} from '../../options.interfaces.js';
import type {CompilerState} from '../../panes/compiler.interfaces.js';
import {Compiler} from '../../panes/compiler.js';
import {outputViewNames, outputViews} from '../../panes/output-views.js';
import {compilersService} from '../../services/compilers.service.js';
import * as fetchJson from '../../services/fetch-json.js';
import {type LanguageMap, LanguagesService, languagesService} from '../../services/languages.service.js';
import {libsService} from '../../services/libs.service.js';
import {SetupQueue} from '../../setup-queue.js';

const platform = vi.hoisted(() => ({isMacintosh: false}));

vi.mock('../../utils.js', async importOriginal => ({
    ...(await importOriginal<typeof import('../../utils.js')>()),
    get isMacintosh() {
        return platform.isMacintosh;
    },
}));

vi.mock('../../widgets/compiler-picker.js', () => ({
    CompilerPicker: class {
        update = vi.fn();
    },
}));

describe('Compiler output editor', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('does not enable color decorators for assembly output', () => {
        const createEditor = vi
            .spyOn(monaco.editor, 'create')
            .mockImplementation(() => ({}) as monaco.editor.IStandaloneCodeEditor);
        const compiler = Object.create(Compiler.prototype) as Compiler;

        compiler.createEditor(document.createElement('div'));

        expect(createEditor).toHaveBeenCalledWith(
            expect.anything(),
            expect.objectContaining({
                colorDecorators: false,
                language: 'asm',
                readOnly: true,
            }),
        );
    });

    it('keeps the compiler id from its state for an editor that is waiting for a language', () => {
        const compiler = Object.create(Compiler.prototype) as Compiler;
        Object.assign(compiler, {hub: {compilerService: {}}});

        compiler.initializeStateDependentProperties({compiler: 'cgdefault', source: 1} as any);

        expect(compiler.originalCompilerId).toBe('cgdefault');
    });
});

describe('Compiler effective filters', () => {
    function effectiveFilters(compilerInfo: Partial<CompilerInfo>) {
        const compiler = Object.create(Compiler.prototype) as Compiler;
        Object.assign(compiler, {
            compiler: {disabledFilters: [], ...compilerInfo},
            filters: {get: () => ({binary: true, execute: true})},
        });
        return compiler.getEffectiveFilters();
    }

    it('drops execute for compilers that support binary but have execution turned off', () => {
        expect(effectiveFilters({supportsBinary: true, supportsExecute: false})).toEqual({binary: true});
    });

    it('keeps execute for compilers that support execution', () => {
        expect(effectiveFilters({supportsBinary: true, supportsExecute: true})).toEqual({binary: true, execute: true});
    });
});

describe('Compiler default options', () => {
    afterEach(() => {
        vi.clearAllTimers();
        vi.useRealTimers();
        vi.restoreAllMocks();
        $(document).off('keyup.editable').off('click');
    });

    function compilerWithOptions(initialOptions: string) {
        vi.spyOn(languagesService, 'getLanguagesOrFail').mockReturnValue({
            'c++': {id: 'c++', defaultOptions: '-O2'},
        } as LanguageMap);
        const compiler = Object.create(Compiler.prototype) as Compiler;
        const optionsField = $('<input>').val(initialOptions);
        const sentOptions: string[] = [];
        Object.assign(compiler, {
            options: initialOptions,
            optionsChangedBeforeInitialStateLoad: false,
            initialStateLoaded: false,
            optionsField,
            filters: {on: vi.fn()},
            fullTimingInfo: $('<div>'),
            compileClearCache: $('<button>'),
            compilerLicenseButton: $('<button>'),
            libsButton: $('<button>'),
            editor: {onMouseMove: vi.fn(), onDidChangeCursorSelection: vi.fn(), onMouseUp: vi.fn()},
            hub: {deferred: false},
            eventHub: {emit: vi.fn()},
            sourceEditorId: 1,
            initLangAndCompiler: vi.fn(async () => {
                Reflect.set(compiler, 'currentLangId', 'c++');
            }),
            initLibraries: vi.fn(),
            sendCompiler: vi.fn(() => sentOptions.push(Reflect.get(compiler, 'options'))),
            updateCompilerInfo: vi.fn(),
            updateButtons: vi.fn(),
            initToolButtons: vi.fn(),
            updateState: vi.fn(),
            compile: vi.fn(),
            undefer: vi.fn(),
        });
        return {compiler, optionsField, displayedOptions: () => optionsField.val(), sentOptions};
    }

    it('requests default options with language metadata', async () => {
        const fetch = vi.spyOn(fetchJson, 'fetchJson').mockResolvedValue([{id: 'c++', defaultOptions: '-O2'}]);
        const service = new LanguagesService();

        expect((await service.getLanguages())['c++']?.defaultOptions).toBe('-O2');
        expect(fetch).toHaveBeenCalledWith(expect.stringContaining(',defaultOptions&hash='));
    });

    it.each([
        [undefined, '-O2'],
        ['', ''],
        ['-O3', '-O3'],
    ])('initializes stored options %s as %s before sending the compiler', async (storedOptions, expectedOptions) => {
        const fixture = compilerWithOptions(storedOptions ?? '');
        const state: CompilerState = {compiler: 'gdefault', options: storedOptions};

        await Reflect.get(fixture.compiler, 'loadState').call(fixture.compiler, state);

        expect(fixture.displayedOptions()).toBe(expectedOptions);
        expect(fixture.sentOptions).toEqual([expectedOptions]);
    });

    it.each([
        [['-Og'], '-Og'],
        [['-Og', ''], ''],
    ])('preserves raw options input before the debounce runs: %s', async (edits, expectedOptions) => {
        vi.useFakeTimers();
        const fixture = compilerWithOptions('');
        fixture.compiler.initCallbacks();
        const optionsChanged = vi.spyOn(fixture.compiler, 'onOptionsChange');
        let finishInit = () => {};
        Reflect.set(
            fixture.compiler,
            'initLangAndCompiler',
            () =>
                new Promise<void>(resolve => {
                    finishInit = () => {
                        Reflect.set(fixture.compiler, 'currentLangId', 'c++');
                        resolve();
                    };
                }),
        );
        const initializing = Reflect.get(fixture.compiler, 'loadState').call(fixture.compiler, {
            compiler: 'gdefault',
        });

        vi.advanceTimersByTime(100);
        for (const edit of edits) {
            fixture.optionsField.val(edit).trigger('input');
        }
        vi.advanceTimersByTime(100);
        expect(optionsChanged).not.toHaveBeenCalled();
        finishInit();
        await initializing;

        expect(fixture.displayedOptions()).toBe(expectedOptions);
        expect(optionsChanged).not.toHaveBeenCalled();
    });

    it.each(['-Og', ''])('persists and compiles options %s before initial state loads', async expectedOptions => {
        const fixture = compilerWithOptions('-O3');
        fixture.compiler.initCallbacks();
        let finishInit = () => {};
        Reflect.set(
            fixture.compiler,
            'initLangAndCompiler',
            () =>
                new Promise<void>(resolve => {
                    finishInit = () => {
                        Reflect.set(fixture.compiler, 'currentLangId', 'c++');
                        resolve();
                    };
                }),
        );
        const initializing = Reflect.get(fixture.compiler, 'loadState').call(fixture.compiler, {
            compiler: 'gdefault',
        });

        fixture.optionsField.val(expectedOptions).trigger('input');
        await vi.waitFor(
            () => {
                expect(fixture.compiler.updateState).toHaveBeenCalledTimes(1);
                expect(fixture.compiler.compile).toHaveBeenCalledTimes(1);
                expect(fixture.sentOptions).toEqual([expectedOptions]);
            },
            {timeout: 2000},
        );
        finishInit();
        await initializing;

        expect(fixture.displayedOptions()).toBe(expectedOptions);
        expect(fixture.sentOptions).toEqual([expectedOptions, expectedOptions]);
    });
});

describe('Compiler language change', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    function compilerForEditor(compileOnChange: boolean) {
        vi.spyOn(languagesService, 'getLanguagesOrFail').mockReturnValue({
            'c++': {id: 'c++'},
            c: {id: 'c'},
        } as LanguageMap);
        const compiler = Object.create(Compiler.prototype) as Compiler;
        const editor = {
            id: 1,
            currentLanguage: {id: 'c++'},
            getSource: () => 'int main() {}',
            newPaneStart: vi.fn((): NewPaneStart => ({})),
        };
        Object.assign(compiler, {
            setup: new SetupQueue(() => compiler.undefer()),
            deferCompiles: false,
            needsCompile: false,
            sourceEditorId: 1,
            sourceTreeId: null,
            currentLangId: 'c++',
            infoByLang: {},
            settings: {compileOnChange},
            // Like updateLibraries(), whose libraries widget reports a change once it has the new language
            initLangAndCompiler: vi.fn(async () => compiler.onLibsChanged()),
            updateCompilersSelector: vi.fn(),
            updateState: vi.fn(),
            updateCompilerUI: vi.fn(),
            setAssembly: vi.fn(),
            sendCompiler: vi.fn(),
            compileInfoLabel: $('<span>'),
            getCurrentState: vi.fn(() => ({})),
            getEffectiveFilters: vi.fn(() => ({})),
            getActiveTools: vi.fn(() => []),
            compileFromEditorSource: vi.fn(),
            openOutputViews: {},
            optPipelineViewOpenCount: vi.fn(),
            hub: {derivedEditorId: () => undefined, getEditorById: () => editor},
            compilerShared: {getOverrides: vi.fn(() => []), setOverrides: vi.fn()},
        });
        return compiler;
    }

    // As its editor does: it takes the new language, then says so.
    function changeEditorLanguage(compiler: Compiler, lang: string) {
        Reflect.get(compiler, 'hub').getEditorById(1).currentLanguage = {id: lang} as Language;
        compiler.onLanguageChange(1, lang as LanguageKey);
    }

    it('restores the overrides of a language when switching back to it', async () => {
        const compiler = compilerForEditor(false);
        const cppOverrides: ConfiguredOverrides = [{name: CompilerOverrideType.stdver, value: 'c++20'}];
        let overrides = cppOverrides;
        Object.assign(compiler, {
            updateCompilersSelector: Compiler.prototype.updateCompilersSelector,
            optionsField: $('<input>'),
            compilerShared: {
                getOverrides: () => overrides,
                setOverrides: (restored: ConfiguredOverrides) => {
                    overrides = restored;
                },
            },
        });

        changeEditorLanguage(compiler, 'c');
        await vi.waitFor(() => expect(compiler.sendCompiler).toHaveBeenCalledTimes(1));
        expect(overrides).toEqual([]);

        overrides = [{name: CompilerOverrideType.stdver, value: 'c11'}];
        changeEditorLanguage(compiler, 'c++');
        await vi.waitFor(() => expect(compiler.sendCompiler).toHaveBeenCalledTimes(2));
        expect(overrides).toEqual(cppOverrides);
    });

    it.each([
        [true, 1],
        [false, 0],
    ])('with compileOnChange %s compiles the new source %i times', async (compileOnChange, compilations) => {
        const compiler = compilerForEditor(compileOnChange);

        // The editor broadcasts the new language, then its new source, before the compiler for that language loads
        changeEditorLanguage(compiler, 'c');
        compiler.onEditorChange(1, 'int main() {}', 'c');
        await vi.waitFor(() => expect(compiler.sendCompiler).toHaveBeenCalled());

        expect(compiler.compileFromEditorSource).toHaveBeenCalledTimes(compilations);
    });

    it("starts a language it hasn't had as a new pane on its editor would", async () => {
        const compiler = compilerForEditor(false);
        const libs = [{name: 'nimbase', ver: '242'}];
        const addLibs = vi.fn();
        Reflect.get(compiler, 'hub').getEditorById(1).newPaneStart = () => ({libs, options: '-w'});
        Object.assign(compiler, {libsWidget: {addLibs}});
        changeEditorLanguage(compiler, 'c');
        await vi.waitFor(() => expect(compiler.sendCompiler).toHaveBeenCalled());
        expect(addLibs).toHaveBeenCalledWith(libs);
        expect(compiler.updateCompilersSelector).toHaveBeenCalledWith({options: '-w'});
    });

    it('changes language only once its own state has loaded, keeping the libraries its editor starts panes with', async () => {
        const compiler = compilerForEditor(false);
        const libs = [{name: 'nimbase', ver: '242'}];
        const addLibs = vi.fn();
        Reflect.get(compiler, 'hub').getEditorById(1).newPaneStart = () => ({libs});
        let finishLoading = () => {};
        const loading = Reflect.get(compiler, 'queueSetup').call(
            compiler,
            () =>
                new Promise<void>(resolve => {
                    finishLoading = () => {
                        Object.assign(compiler, {libsWidget: {addLibs}});
                        resolve();
                    };
                }),
        );
        changeEditorLanguage(compiler, 'c');
        await Promise.resolve();
        expect(compiler.initLangAndCompiler).not.toHaveBeenCalled();
        finishLoading();
        await loading;
        await vi.waitFor(() => expect(compiler.sendCompiler).toHaveBeenCalled());
        expect(addLibs).toHaveBeenCalledWith(libs);
    });

    it("goes by its editor's language when the change runs, not when it was queued", async () => {
        const compiler = compilerForEditor(false);
        // A link's editor with no language announces a default one while the pane loads, then takes the pane's.
        compiler.onLanguageChange(1, 'c');
        await Reflect.get(compiler, 'queueSetup').call(compiler, async () => {});
        expect(compiler.initLangAndCompiler).not.toHaveBeenCalled();
    });

    it('still compiles when asked to while switching, whatever compileOnChange says', async () => {
        const compiler = compilerForEditor(false);
        changeEditorLanguage(compiler, 'c');
        compiler.onEditorChange(1, 'int main() {}', 'c');
        compiler.onRequestCompilation(1, false);
        await vi.waitFor(() => expect(compiler.sendCompiler).toHaveBeenCalled());
        expect(compiler.compileFromEditorSource).toHaveBeenCalledTimes(1);
    });
});

describe('Compiler label links', () => {
    afterEach(() => {
        platform.isMacintosh = false;
    });

    it.each([
        {isMacintosh: true, ctrlKey: false, metaKey: true, jumps: 1},
        {isMacintosh: true, ctrlKey: true, metaKey: false, jumps: 0},
        {isMacintosh: false, ctrlKey: true, metaKey: false, jumps: 1},
        {isMacintosh: false, ctrlKey: false, metaKey: true, jumps: 0},
    ])(
        'with isMacintosh $isMacintosh, ctrl $ctrlKey and cmd $metaKey, a click jumps $jumps times',
        ({isMacintosh, ctrlKey, metaKey, jumps}) => {
            platform.isMacintosh = isMacintosh;
            const compiler = Object.create(Compiler.prototype) as Compiler;
            const jumpToLabel = vi.fn();
            Object.assign(compiler, {jumpToLabel});

            compiler.onMouseUp({
                event: {ctrlKey, metaKey, leftButton: true},
                target: {position: new monaco.Position(1, 1)},
            });

            expect(jumpToLabel).toHaveBeenCalledTimes(jumps);
        },
    );
});

describe('Compiler change', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    function rustc(id: string, defaultEdition: string) {
        return {
            id,
            lang: 'rust',
            possibleOverrides: [
                {
                    type: 'options',
                    name: 'edition',
                    display_title: 'Edition',
                    description: '',
                    flags: ['--edition', '<value>'],
                    values: ['2015', '2018', '2021', '2024'].map(edition => ({name: edition, value: edition})),
                    default: defaultEdition,
                },
            ],
        } as unknown as CompilerInfo;
    }

    it('compiles with the overrides of the new compiler', async () => {
        vi.spyOn(compilersService, 'getCompilersForLang').mockResolvedValue({
            r1970: rustc('r1970', '2024'),
            r1840: rustc('r1840', '2021'),
        });
        const compilerShared = new CompilerShared(
            $('<div><button class="btn show-overrides"></button></div>'),
            () => {},
        );
        await compilerShared.updateState({compiler: 'r1970', lang: 'rust'} as CompilerState);

        const compiler = Object.create(Compiler.prototype) as Compiler;
        const compiledWith: unknown[] = [];
        const container = {setState: vi.fn()};
        Object.assign(compiler, {
            compilerService: {findCompiler: vi.fn(async (_lang: string, id: string) => ({id}))},
            currentLangId: 'rust',
            compilerShared,
            container,
            getCurrentState: () => ({
                compiler: Reflect.get(compiler, 'compiler').id,
                lang: 'rust',
                overrides: compilerShared.getOverrides(),
            }),
            updateLibraries: vi.fn(async () => {}),
            updateCompilerUI: vi.fn(),
            compile: vi.fn(() => compiledWith.push(compilerShared.getOverrides())),
            sendCompiler: vi.fn(),
            setup: new SetupQueue(() => compiler.undefer()),
        });

        await compiler.onCompilerChange('r1840');

        expect(compiledWith).toEqual([[{name: 'edition', value: '2021'}]]);
        expect(container.setState).toHaveBeenLastCalledWith(
            expect.objectContaining({compiler: 'r1840', overrides: [{name: 'edition', value: '2021'}]}),
        );
    });
});

describe('Compiler resend', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('resends the source that produced the last result, not the edited source', () => {
        const compiler = Object.create(Compiler.prototype) as Compiler;
        const language = {id: 'c++'};
        vi.spyOn(languagesService, 'getLanguagesOrFail').mockReturnValue({
            'c++': language,
        } as LanguageMap);
        const compilerInfo = {lang: 'c++'} as unknown as CompilerInfo;
        const lastResult = {code: 0} as unknown as CompilationResult;
        const lastRequest = {source: 'int main() {}'};
        const emit = vi.fn();
        Object.assign(compiler, {
            id: 7,
            compiler: compilerInfo,
            currentLangId: 'c++',
            lastResult,
            lastRequest,
            lastSource: 'int main() {}',
            source: 'int main() { return 0; }',
            eventHub: {emit},
        });

        expect(compiler.resendResult()).toBe(true);
        expect(emit).toHaveBeenCalledWith(
            'compileResult',
            7,
            compilerInfo,
            lastResult,
            'int main() {}',
            language,
            lastRequest,
        );
    });
});

describe('Compiler libraries', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    it("still gets a libraries widget when its first library list can't be fetched", async () => {
        Object.assign(window, {compilerExplorerOptions: {}});
        vi.spyOn(languagesService, 'getLanguages').mockResolvedValue({});
        vi.spyOn(compilersService, 'getCompilersForLang').mockResolvedValue({});
        const fmt: Library = {
            name: 'fmt',
            dependencies: [],
            versions: {'1': {alias: [], hidden: false, libId: 'fmt', used: false, version: '1'}},
        };
        vi.spyOn(libsService, 'getLibsForLang').mockRejectedValueOnce(new Error('offline')).mockResolvedValue({fmt});
        const compiler = Object.create(Compiler.prototype) as Compiler;
        Object.assign(compiler, {
            currentLangId: 'c++',
            compiler: {id: 'g162', name: 'x86-64 gcc 16.2', libsArr: []},
            libsButton: $('<button>'),
            onLibsChanged: vi.fn(),
            compilerInfo: {},
            paneRenaming: {addState: vi.fn()},
            fontScale: {addState: vi.fn()},
            filters: {get: () => ({})},
            compilerShared: {getOverrides: () => [], getRuntimeTools: () => []},
        });

        await compiler.initLibraries({libs: [{name: 'fmt', ver: '1'}]});
        expect(compiler.getCurrentState().libs).toEqual([{name: 'fmt', ver: '1'}]);
        await compiler.updateLibraries();

        expect((compiler as any).libsWidget.get()).toEqual([{name: 'fmt', ver: '1'}]);
    });
});

describe('Compiler announcing its compiler', () => {
    it('says it has none once its state has loaded, but not before', () => {
        const compiler = Object.create(Compiler.prototype) as Compiler;
        const emit = vi.fn();
        Object.assign(compiler, {
            id: 3,
            compiler: null,
            initialStateLoaded: false,
            eventHub: {emit},
            sourceEditorId: 1,
        });
        vi.spyOn(compiler, 'getSourceName').mockReturnValue('Editor #1');
        compiler.sendCompiler();
        expect(emit).not.toHaveBeenCalled();
        Object.assign(compiler, {initialStateLoaded: true});
        compiler.sendCompiler();
        expect(emit).toHaveBeenCalledWith('compiler', 3, null, undefined, 1, 0, 'Editor #1', undefined);
    });
});

describe('Compiler whose editor is replaced', () => {
    it('follows the new editor, and tells it and editors taking its output', () => {
        const compiler = Object.create(Compiler.prototype) as Compiler;
        const emit = vi.fn();
        Object.assign(compiler, {id: 3, eventHub: {emit}, sourceEditorId: 1});
        const sendCompiler = vi.spyOn(compiler, 'sendCompiler').mockImplementation(() => {});
        vi.spyOn(compiler, 'updateTitle').mockImplementation(() => {});
        vi.spyOn(compiler, 'updateState').mockImplementation(() => {});
        compiler.onEditorReplace(2, 5);
        expect(emit).not.toHaveBeenCalled();
        compiler.onEditorReplace(1, 5);
        expect(emit).toHaveBeenCalledWith('compilerOpen', 3, 5, 0);
        expect(sendCompiler).toHaveBeenCalled();
        // Its old editor's closing no longer closes it.
        const close = vi.spyOn(compiler, 'close');
        compiler.onEditorClose(1);
        expect(close).not.toHaveBeenCalled();
    });
});

describe('Compiler answering without the server', () => {
    it('drops the response to a request still in flight, which would replace the answer', async () => {
        const compiler = Object.create(Compiler.prototype) as Compiler;
        let respond: (value: unknown) => void = () => {};
        const onCompileResponse = vi.fn(function (this: any, request: unknown) {
            this.pendingRequestSentAt = 0;
        });
        Object.assign(compiler, {
            pendingRequestSentAt: 0,
            eventHub: {emit: vi.fn()},
            compilerService: {submit: () => new Promise(resolve => (respond = resolve))},
            makeCompilingPlaceholderTimeout: () => undefined,
            requestProgress: () => undefined,
            onCompileResponse,
        });
        const inFlight = {source: 'good'} as any;
        const upstreamError = {source: ''} as any;
        compiler.sendCompile(inFlight);
        (compiler as any).answerNow(upstreamError, {code: -1});
        respond({result: {code: 0}});
        await Promise.resolve();
        expect(onCompileResponse.mock.calls.map(call => call[0])).toEqual([upstreamError]);
    });
});

describe('Compiler output views', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    function compilerWithViewButtons() {
        const compiler = Object.create(Compiler.prototype) as Compiler;
        const buttons = Object.fromEntries(outputViewNames.map(view => [view, $('<button>')]));
        const callbacks: Record<string, (id: number) => void> = {};
        const compile = vi.fn();
        Object.assign(compiler, {
            id: 5,
            source: 'int main() {}',
            compiler: {name: 'gcc'},
            lastResult: {
                optOutput: ['a remark'],
                stackUsageOutput: ['a stack usage'],
                irOutput: 'some IR',
                clangirOutput: 'some ClangIR',
            },
            sourceEditorId: 1,
            sourceTreeId: null,
            container: {on: vi.fn(), layoutManager: {on: vi.fn(), off: vi.fn(), isInitialised: false}},
            eventHub: {
                on: (event: string, callback: (id: number) => void) => {
                    callbacks[event] = callback;
                },
            },
            outputViewButtons: buttons,
            openOutputViews: {},
            compile,
            updateDebugCallsFilter: vi.fn(),
            updateState: vi.fn(),
        });
        return {compiler, buttons, callbacks, compile};
    }

    it.each([
        ['stackUsage', 'suOutput', ['a stack usage']],
        ['clangir', 'clangirOutput', 'some ClangIR'],
        ['opt', 'optOutput', ['a remark']],
    ] as const)('opens the %s view with its own output', (view, stateKey, output) => {
        const {compiler} = compilerWithViewButtons();
        const config = Reflect.get(compiler, 'createOutputView').call(compiler, view);
        expect(config.componentName).toBe(outputViews[view].component);
        expect(config.componentState).toEqual({
            id: 5,
            source: 'int main() {}',
            [stateKey]: output,
            compilerName: 'gcc',
            editorid: 1,
            treeid: 0,
        });
    });

    it.each(outputViewNames)('disables the button of the %s view while it is open', view => {
        const {compiler, buttons, callbacks, compile} = compilerWithViewButtons();
        compiler.registerCallbacks();

        callbacks[`${view}ViewOpened`](6);
        expect(buttons[view].prop('disabled')).toBe(false);
        callbacks[`${view}ViewOpened`](5);
        expect(buttons[view].prop('disabled')).toBe(true);
        expect(compile).toHaveBeenCalledTimes(outputViews[view].opensWithoutCompile ? 0 : 1);

        compile.mockClear();
        callbacks[`${view}ViewClosed`](5);
        expect(buttons[view].prop('disabled')).toBe(false);
        expect(compile).not.toHaveBeenCalled();
    });
});

describe('Compiler filter buttons', () => {
    afterEach(() => {
        vi.restoreAllMocks();
    });

    function buttonStates(info: Partial<CompilerInfo>, filters: Record<string, boolean>) {
        vi.spyOn(languagesService, 'getLanguagesOrFail').mockReturnValue({} as LanguageMap);
        const names = ['binary', 'execute', 'intel', 'demangle', 'verboseDemangling', 'labels', 'trim', 'debugCalls'];
        const domRoot = $('<div>');
        for (const name of names) {
            const active = filters[name] ? 'active' : '';
            domRoot.append(`<div><button data-bind="${name}" title="${name}" class="${active}"></button></div>`);
        }
        const compiler = Object.create(Compiler.prototype) as Compiler;
        Object.assign(compiler, {
            domRoot,
            compiler: {lang: 'c++', disabledFilters: [], ...info},
            options: '',
            openOutputViews: {},
            outputViewButtons: Object.fromEntries(outputViewNames.map(view => [view, $('<button>')])),
            getEffectiveFilters: () => filters,
            enableToolButtons: vi.fn(),
        });
        for (const name of ['gccDump', 'optPipeline', 'rustMirOptPipeline', 'cfg', 'executor', 'benchmark']) {
            Reflect.set(compiler, `${name}Button`, $('<button>'));
        }
        Reflect.set(compiler, 'compilerLicenseButton', $('<button>'));
        compiler.initFilterButtons();
        compiler.updateButtons();

        return Object.fromEntries(
            names.map(name => {
                const button = domRoot.find(`[data-bind='${name}']`);
                const isHidden = [button, button.parent()].some(element => element.css('display') === 'none');
                return [name, isHidden ? 'hidden' : button.prop('title')];
            }),
        );
    }

    it('locks or hides what the compiler does not support', () => {
        expect(buttonStates({disabledFilters: ['labels', 'debugCalls']}, {labels: true})).toEqual({
            binary: 'hidden',
            execute: '[OFF] execute [LOCKED]',
            intel: 'hidden',
            demangle: '[OFF] demangle [LOCKED]',
            verboseDemangling: 'hidden',
            labels: '[ON] labels [LOCKED]',
            trim: '[OFF] trim',
            debugCalls: '[OFF] debugCalls [LOCKED]',
        });
    });

    it('unlocks what the compiler supports', () => {
        const info = {
            lang: 'llvm',
            supportsBinary: true,
            supportsExecute: true,
            supportsDemangle: true,
            supportsVerboseDemangling: true,
        } as const;
        // Binaries are disassembled by objdump, which can write Intel syntax whatever the compiler supports.
        expect(buttonStates(info, {binary: true})).toEqual({
            binary: '[ON] binary',
            execute: '[OFF] execute',
            intel: '[OFF] intel',
            demangle: '[OFF] demangle',
            verboseDemangling: '[OFF] verboseDemangling [LOCKED]',
            labels: '[OFF] labels',
            trim: '[OFF] trim',
            debugCalls: '[OFF] debugCalls',
        });
    });
});

describe('Compiler popular arguments', () => {
    const popular = {'-O2': {description: 'Optimize more'}};

    function makeCompiler() {
        const compiler = Object.create(Compiler.prototype) as Compiler;
        const requestPopularArguments = vi.fn(async () => ({result: popular}));
        const handlePopularArgumentsResult = vi.fn();
        Object.assign(compiler, {
            id: 1,
            compiler: {id: 'gcc'},
            flagsViewOpen: false,
            optionsField: $('<input>'),
            initialOptionsFieldPlacehoder: '',
            compilerService: {requestPopularArguments},
            handlePopularArgumentsResult,
            updateButtons: vi.fn(),
            checkForHints: vi.fn(),
            offerFilesIfPossible: vi.fn(),
            updateState: vi.fn(),
        });
        const compiled = (options: string, result: Partial<CompilationResult>) =>
            compiler.postCompilationResult({options: {userArguments: options}}, result);
        return {compiler, requestPopularArguments, handlePopularArgumentsResult, compiled};
    }

    it('shows the ones a result comes with, without asking the server', () => {
        const {requestPopularArguments, handlePopularArgumentsResult, compiled} = makeCompiler();
        compiled('-O1', {popularArguments: popular} as any);
        expect(handlePopularArgumentsResult).toHaveBeenCalledWith(popular);
        expect(requestPopularArguments).not.toHaveBeenCalled();
    });

    it("reuses the last ones for a result that hasn't any, if the flags haven't changed", () => {
        const {requestPopularArguments, handlePopularArgumentsResult, compiled} = makeCompiler();
        compiled('-O1', {popularArguments: popular} as any);
        compiled('-O1', {code: -1});
        expect(handlePopularArgumentsResult).toHaveBeenLastCalledWith(popular);
        expect(requestPopularArguments).not.toHaveBeenCalled();
    });

    it("asks the server for a result that hasn't any once the flags have changed", async () => {
        const {requestPopularArguments, handlePopularArgumentsResult, compiled} = makeCompiler();
        compiled('-O1', {popularArguments: popular} as any);
        compiled('-O3', {code: -1});
        expect(requestPopularArguments).toHaveBeenCalledWith('gcc', '-O3');
        await vi.waitFor(() => expect(handlePopularArgumentsResult).toHaveBeenCalledTimes(2));
    });

    it('reuses the ones that came while the flags view was open when it closes', () => {
        const {compiler, requestPopularArguments, handlePopularArgumentsResult, compiled} = makeCompiler();
        (compiler as any).flagsViewOpen = true;
        compiled('-O1 -g', {popularArguments: popular} as any);
        compiler.onFlagsViewClosed(1, '-O1 -g');
        expect(handlePopularArgumentsResult).toHaveBeenLastCalledWith(popular);
        expect(requestPopularArguments).not.toHaveBeenCalled();
    });

    it('asks the server when the flags view closes with flags it has none for', () => {
        const {compiler, requestPopularArguments} = makeCompiler();
        compiler.onFlagsViewClosed(1, '-O1 -g');
        expect(requestPopularArguments).toHaveBeenCalledWith('gcc', '-O1 -g');
    });
});
