// Copyright (c) 2021, Compiler Explorer Authors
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

import {saveAs} from 'file-saver';
import {Container, Header, Tab} from 'golden-layout';
import $ from 'jquery';
import type * as monaco from 'monaco-editor';
import TomSelect from 'tom-select';
import _ from 'underscore';

import {assert, unwrap, unwrapString} from '../../shared/assert.js';
import type {BuildSystemId, TreeBuildSystem} from '../../shared/build-systems.js';
import {escapeHTML} from '../../shared/common-utils.js';
import type {CompilerInfo} from '../../types/compiler.interfaces.js';
import {LanguageKey} from '../../types/languages.interfaces.js';
import {ResultLine} from '../../types/resultline/resultline.interfaces.js';
import * as Components from '../components.js';
import {createDragSource} from '../components.js';
import {EventHub} from '../event-hub.js';
import {Hub} from '../hub.js';
import {LineColouring} from '../line-colouring.js';
import {
    getCMakeStandardOption,
    getLspUrl,
    isLspFileLanguage,
    isLspPath,
    LspClient,
    type LspFile,
} from '../lsp-client.js';
import {MultifileFile, MultifileService, MultifileServiceState} from '../multifile-service.js';
import {languagesService} from '../services/languages.service.js';
import {Settings, SiteSettings} from '../settings.js';
import {highlightBestMatchOnSearch} from '../tom-select-utils.js';
import * as utils from '../utils.js';
import {Alert} from '../widgets/alert.js';
import {PaneRenaming} from '../widgets/pane-renaming.js';
import type {Compiler} from './compiler.js';

export interface TreeState extends MultifileServiceState {
    id: number;
    cmakeArgs: string;
    customOutputFilename: string;
    /**
     * The arguments given to each build system that has been picked, so that switching between them restores what was
     * typed for each rather than carrying one build system's arguments to the next. Having an entry at all is what
     * marks a build system as picked before: one selected for the first time is prefilled with its default arguments,
     * and one whose entry is empty was deliberately cleared and stays that way.
     */
    buildSystemArgs?: Partial<Record<BuildSystemId, string>>;
}

export class Tree {
    public readonly id: number;
    private readonly container: Container;
    private readonly domRoot: JQuery;
    private readonly hub: Hub;
    private readonly eventHub: EventHub;
    private readonly settings: SiteSettings;
    private readonly alertSystem: Alert;
    private readonly root: JQuery;
    private readonly rowTemplate: JQuery;
    private readonly namedItems: JQuery;
    private readonly unnamedItems: JQuery;
    private readonly langKeys: string[];
    private readonly cmakeArgsInput: JQuery;
    private readonly customOutputFilenameInput: JQuery;
    /** See {@link TreeState.buildSystemArgs}. Holds the build systems not currently selected; the box holds that one. */
    private buildSystemArgs: Partial<Record<BuildSystemId, string>>;
    public multifileService: MultifileService;
    private readonly lineColouring: LineColouring;
    private readonly ourCompilers: Record<number, boolean>;
    private readonly busyCompilers: Record<number, boolean>;
    private readonly asmByCompiler: Record<number, ResultLine[]>;
    private readonly selectize: TomSelect;
    private languageBtn: JQuery;
    private buildSystemBtn: JQuery;
    private buildSystemMenu: JQuery;
    private debouncedEmitChange: () => void = () => {};
    private readonly hideable: JQuery;
    private readonly topBar: JQuery;
    paneName: string | undefined;
    private readonly paneRenaming: PaneRenaming;
    private unguardClosing?: () => void;
    private lspClient: LspClient | null = null;
    private readonly lspCompilers: Map<number, {compiler: CompilerInfo; options: string}> = new Map();
    private lspEnabled = false;

    constructor(hub: Hub, container: Container, state: TreeState) {
        this.id = state.id || hub.nextTreeId();
        this.container = container;
        this.domRoot = container.getElement();
        this.domRoot.html($('#tree').html());
        this.hub = hub;
        this.eventHub = hub.createEventHub();
        this.settings = Settings.getStoredSettings();
        this.alertSystem = new Alert();
        this.alertSystem.prefixMessage = 'Tree #' + this.id;

        this.root = this.domRoot.find('.tree');
        this.rowTemplate = $('#tree-editor-tpl');
        this.namedItems = this.domRoot.find('.named-editors');
        this.unnamedItems = this.domRoot.find('.unnamed-editors');
        this.hideable = this.domRoot.find('.hideable');
        this.topBar = this.domRoot.find('.top-bar.mainbar');

        this.langKeys = Object.keys(languagesService.getLanguagesOrFail());

        this.cmakeArgsInput = this.domRoot.find('.cmake-arguments');
        this.customOutputFilenameInput = this.domRoot.find('.cmake-customOutputFilename');

        const availableLangs = languagesService.getLanguagesOrFail();
        if (!(state.compilerLanguageId as any) || !(state.compilerLanguageId in availableLangs)) {
            const fallbackLang = this.settings.defaultLanguage ?? 'c++';
            state.compilerLanguageId = (fallbackLang in availableLangs ? fallbackLang : 'c++') as LanguageKey;
        }

        this.multifileService = new MultifileService(this.hub, this.alertSystem, state);
        this.lineColouring = new LineColouring(this.multifileService);
        this.ourCompilers = {};
        this.busyCompilers = {};
        this.asmByCompiler = {};

        this.paneRenaming = new PaneRenaming(this, state, hub);

        this.initInputs(state);
        this.initButtons(state);
        this.initCallbacks();
        this.onSettingsChange(this.settings);

        assert(this.languageBtn[0] instanceof HTMLSelectElement);
        this.selectize = new TomSelect(this.languageBtn[0], {
            sortField: 'name',
            valueField: 'id',
            labelField: 'name',
            searchField: ['name'],
            options: Object.values(languagesService.getLanguagesOrFail()),
            items: [this.multifileService.getLanguageId()],
            dropdownParent: 'body',
            plugins: ['input_autogrow'],
            maxOptions: 1000,
            onChange: (val: any) => this.onLanguageChange(val),
        });

        highlightBestMatchOnSearch(this.selectize);
        this.selectize.on('dropdown_close', () => {
            // scroll back to the selection on the next open
            const selection = this.selectize.getOption(this.multifileService.getLanguageId());
            this.selectize.setActiveOption(selection);
        });

        this.onLanguageChange(this.multifileService.getLanguageId());

        this.refresh();
        _.defer(() => {
            this.eventHub.emit('findEditors');
        });
    }

    private initInputs(state: TreeState) {
        if (state.cmakeArgs) {
            this.cmakeArgsInput.val(state.cmakeArgs);
        }

        // A link predating this carries only the arguments of the build system it was saved with, so credit them to
        // that one. Every other build system then reads as never picked, and is prefilled when it first is.
        const savedWith = this.multifileService.getBuildSystem();
        this.buildSystemArgs =
            state.buildSystemArgs ?? (savedWith === 'none' ? {} : {[savedWith]: state.cmakeArgs ?? ''});

        if (state.customOutputFilename) {
            this.customOutputFilenameInput.val(state.customOutputFilename);
        }

        const buildSystem = this.multifileService.getBuildSystemDescriptor();
        if (buildSystem) {
            this.cmakeArgsInput.prop('placeholder', buildSystem.argsPlaceholder);
            this.customOutputFilenameInput.prop('placeholder', buildSystem.defaultArtifactName);
        }
    }

    private getCmakeArgs(): string {
        return unwrapString(this.cmakeArgsInput.val());
    }

    private getCustomOutputFilename(): string {
        return escapeHTML(unwrapString(this.customOutputFilenameInput.val()));
    }

    /** What has been given to each build system, the selected one's being whatever the input holds right now. */
    private getBuildSystemArgs(): Partial<Record<BuildSystemId, string>> {
        const buildSystem = this.multifileService.getBuildSystem();
        if (buildSystem === 'none') return this.buildSystemArgs;
        return {...this.buildSystemArgs, [buildSystem]: this.getCmakeArgs()};
    }

    public currentState(): TreeState {
        const state = {
            id: this.id,
            cmakeArgs: this.getCmakeArgs(),
            customOutputFilename: this.getCustomOutputFilename(),
            buildSystemArgs: this.getBuildSystemArgs(),
            ...this.multifileService.getState(),
        };
        this.paneRenaming.addState(state);
        return state;
    }

    private updateState() {
        const state = this.currentState();
        this.container.setState(state);

        this.updateButtons(state);
        this.updateLsp();
    }

    private onCompiler(
        compilerId: number,
        compiler: CompilerInfo | null,
        options: string,
        editorId: number,
        treeId: number,
    ) {
        if (compiler && treeId === this.id) this.lspCompilers.set(compilerId, {compiler, options});
        else this.lspCompilers.delete(compilerId);
        this.updateLsp();
    }

    private onLspSettingChange(newSettings: SiteSettings) {
        this.lspEnabled = newSettings.enableLsp;
        this.updateLsp();
    }

    /** Whether an editor gets its code completion from the project, rather than from a compiler of its own. */
    hasLspFor(editorId: number): boolean {
        return (
            getLspUrl(this.multifileService.getLanguageId()) !== undefined &&
            Object.keys(this.ourCompilers).length > 0 &&
            this.multifileService.isEditorPartOfProject(editorId)
        );
    }

    private updateLsp() {
        const languageId = this.multifileService.getLanguageId();
        const url = getLspUrl(languageId);
        // With several compilers on the project, the one that was there first.
        const [first] = [...this.lspCompilers].sort(([a], [b]) => a - b);
        const wanted = url && this.lspEnabled && first;
        if (!wanted || this.lspClient?.languageId !== languageId) {
            this.lspClient?.dispose();
            this.lspClient = null;
        }
        if (!wanted) return;
        this.lspClient ??= new LspClient(url, languageId, message =>
            this.alertSystem.notify(message, {group: 'lsp', dismissTime: 5000}),
        );

        const editors = new Map<monaco.editor.IStandaloneCodeEditor, string>();
        const files: LspFile[] = [];
        let cmakeText = this.getCmakeArgs();
        this.multifileService.forEachFile((file: MultifileFile) => {
            if (!file.isIncluded || !isLspPath(file.filename)) return;
            const editor = file.isOpen ? this.hub.getEditorById(file.editorId) : undefined;
            const langId = editor?.currentLanguage?.id ?? file.langId;
            if (langId === 'cmake') cmakeText += `\n${this.multifileService.getFileContents(file)}`;
            else if (editor && isLspFileLanguage(languageId, langId)) editors.set(editor.editor, file.filename);
            else files.push({path: file.filename, text: this.multifileService.getFileContents(file)});
        });
        this.lspClient.setProject(editors, files);

        const [paneId, {compiler, options}] = first;
        const pane: Compiler | undefined = _.find(
            this.container.layoutManager.root.getComponentsByName('compiler'),
            component => component.id === paneId,
        );
        const standard = this.multifileService.getBuildSystem() === 'cmake' && getCMakeStandardOption(cmakeText);
        this.lspClient.setContext({
            compiler: compiler.id,
            options: standard ? `${standard} ${options}` : options,
            libraries: pane?.getSelectedLibraries() ?? [],
        });
    }

    private paneRenamedExternally() {
        this.multifileService.takeNamesFromEditors();
        this.refresh();
    }

    private initCallbacks() {
        this.container.on('resize', this.resize, this);
        this.container.on('shown', this.resize, this);
        this.container.on('open', () => {
            this.eventHub.emit('treeOpen', this.id);
        });
        this.container.on('destroy', this.close, this);
        this.container.on('tab', (tab: Tab) => this.guardClosing(tab.header));

        this.eventHub.on('renamePane', this.paneRenamedExternally, this);

        this.eventHub.on('editorOpen', this.onEditorOpen, this);
        this.eventHub.on('editorClose', this.onEditorClose, this);
        this.eventHub.on('compilerOpen', this.onCompilerOpen, this);
        this.eventHub.on('compilerClose', this.onCompilerClose, this);

        this.eventHub.on('compileResult', this.onCompileResponse, this);

        this.eventHub.on('compiler', this.onCompiler, this);
        // A change of libraries is only announced by the compilation it causes.
        this.eventHub.on('compiling', this.updateLsp, this);
        this.eventHub.on('settingsChange', this.onLspSettingChange, this);
        this.lspEnabled = this.settings.enableLsp;

        this.cmakeArgsInput.on('change', this.updateCMakeArgs.bind(this));
        this.customOutputFilenameInput.on('change', this.updateCustomOutputFilename.bind(this));
    }

    private updateCMakeArgs() {
        this.updateState();

        this.debouncedEmitChange();
    }

    private updateCustomOutputFilename() {
        this.updateState();

        this.debouncedEmitChange();
    }

    /** Rebuild the menu for the current language and show which build system is selected. */
    private updateBuildSystemButton() {
        const available = this.multifileService.getAvailableBuildSystems();
        const selected = this.multifileService.getBuildSystemDescriptor();

        this.buildSystemBtn.prop('disabled', available.length === 0);
        this.buildSystemBtn.find('.build-system-name').text(selected ? selected.name : 'No build');
        this.buildSystemBtn.prop('title', selected ? `Built with ${selected.name}` : 'Not built with a build system');

        this.buildSystemMenu.empty();
        for (const buildSystem of [null, ...available]) {
            const id: TreeBuildSystem = buildSystem ? buildSystem.id : 'none';
            const item = $('<button></button>')
                .addClass('dropdown-item btn btn-sm btn-light')
                .toggleClass('active', id === this.multifileService.getBuildSystem())
                .text(buildSystem ? buildSystem.name : 'No build')
                .on('click', () => this.onBuildSystemChange(id));
            this.buildSystemMenu.append(item);
        }
    }

    private onBuildSystemChange(buildSystem: TreeBuildSystem) {
        const previous = this.multifileService.getBuildSystem();
        if (buildSystem === previous) return;

        if (previous !== 'none') this.buildSystemArgs[previous] = this.getCmakeArgs();

        this.multifileService.setBuildSystem(buildSystem);

        const descriptor = this.multifileService.getBuildSystemDescriptor();
        if (descriptor) {
            this.cmakeArgsInput.prop('placeholder', descriptor.argsPlaceholder);
            this.customOutputFilenameInput.prop('placeholder', descriptor.defaultArtifactName);
            // Whatever was last given to this build system, or the arguments it is usually driven with if this is the
            // first time it has been picked. Either way the arguments meant for the last one do not follow it here.
            const remembered = this.buildSystemArgs[descriptor.id];
            this.cmakeArgsInput.val(remembered ?? descriptor.defaultArgs);
        }

        this.updateBuildSystemButton();
        this.updateState();
        this.debouncedEmitChange();
    }

    private onLanguageChange(newLangId: LanguageKey) {
        if (newLangId in languagesService.getLanguagesOrFail()) {
            // Note this can clear the build system, if it can't build the new language.
            this.multifileService.setLanguageId(newLangId);
            this.eventHub.emit('languageChange', false, newLangId, this.id);
        }

        this.updateBuildSystemButton();
        this.updateState();

        this.refresh();
    }

    private sendCompilerChangesToEditor(compilerId: number) {
        this.multifileService.forEachOpenFile((file: MultifileFile) => {
            if (file.isIncluded) {
                this.eventHub.emit('treeCompilerEditorIncludeChange', this.id, file.editorId, compilerId);
            } else {
                this.eventHub.emit('treeCompilerEditorExcludeChange', this.id, file.editorId, compilerId);
            }
        });

        this.eventHub.emit('resendCompilation', compilerId);
    }

    private sendCompileRequests() {
        this.eventHub.emit('requestCompilation', false, this.id);
    }

    private sendChangesToAllEditors() {
        for (const compilerId in this.ourCompilers) {
            this.sendCompilerChangesToEditor(Number.parseInt(compilerId, 10));
        }
    }

    private onCompilerOpen(compilerId: number, unused: number, treeId: number | boolean) {
        if (treeId === this.id) {
            this.ourCompilers[compilerId] = true;
            this.sendCompilerChangesToEditor(compilerId);
        }
    }

    private onCompilerClose(compilerId: number, treeId: number | boolean) {
        if (treeId === this.id) {
            delete this.ourCompilers[compilerId];
            this.lspCompilers.delete(compilerId);
            this.updateLsp();
        }
    }

    private onEditorOpen(editorId: number) {
        const file = this.multifileService.getFileByEditorId(editorId);
        // Another compiler's output isn't a file of the project: building the tree would compile it without the files
        // it needs, and without the upstream's errors. A layout saved before this knew may have it as one.
        if (this.hub.getEditorById(editorId)?.isDerived) {
            if (file) {
                this.multifileService.removeFileByFileId(file.fileId);
                for (const compilerId in this.ourCompilers) {
                    const id = Number.parseInt(compilerId, 10);
                    this.eventHub.emit('treeCompilerEditorExcludeChange', this.id, editorId, id);
                }
                if (file.isIncluded) this.sendCompileRequests();
                this.refresh();
                this.updateState();
            }
            return;
        }
        if (!file) this.multifileService.addFileForEditorId(editorId);
        this.refresh();
        this.sendChangesToAllEditors();
    }

    private onEditorClose(editorId: number) {
        this.multifileService.closeEditor(editorId);
        this.refresh();
    }

    private removeFile(fileId: number) {
        const file = this.multifileService.removeFileByFileId(fileId);
        if (file) {
            if (file.isOpen) {
                const editor = this.hub.getEditorById(file.editorId);
                if (editor) {
                    editor.container.close();
                }
            }
        }

        this.refresh();
    }

    private removeFileByFilename(filename: string) {
        const file = this.multifileService.removeFileByFilename(filename);
        if (file) {
            if (file.isOpen) {
                const editor = this.hub.getEditorById(file.editorId);
                if (editor) {
                    editor.container.close();
                }
            }
        }

        this.refresh();
    }

    private addRowToTreelist(file: MultifileFile) {
        const item = $(this.rowTemplate.children()[0].cloneNode(true));
        const stageButton = item.find('.stage-file');
        const unstageButton = item.find('.unstage-file');
        const renameButton = item.find('.rename-file');
        const deleteButton = item.find('.delete-file');

        item.data('fileId', file.fileId);
        if (file.filename) {
            item.find('.filename').text(file.filename);
        } else if (file.editorId > 0) {
            const editor = this.hub.getEditorById(file.editorId);
            if (editor) {
                item.find('.filename').text(editor.getPaneName());
            } else {
                // wait for editor to appear first
                return;
            }
        } else {
            item.find('.filename').text('Unknown file');
        }

        item.on('click', e => {
            const fileId = $(e.currentTarget).data('fileId');
            this.editFile(fileId);
        });

        renameButton.on('click', async e => {
            e.stopPropagation();
            const fileId = $(e.currentTarget).parent('li').data('fileId');
            await this.multifileService.renameFile(fileId);
            this.refresh();
        });

        deleteButton.on('click', e => {
            e.stopPropagation();
            const fileId = $(e.currentTarget).parent('li').data('fileId');
            const file = this.multifileService.getFileByFileId(fileId);
            if (file) {
                this.alertSystem.ask(
                    'Delete file',
                    `Are you sure you want to delete ${file.filename ? escapeHTML(file.filename) : 'this file'}?`,
                    {
                        yes: () => {
                            this.removeFile(fileId);
                        },
                        yesClass: 'btn-danger',
                        yesHtml: 'Delete',
                        noClass: 'btn-primary',
                        noHtml: 'Cancel',
                    },
                );
            }
        });

        stageButton.on('click', async e => {
            e.stopPropagation();
            const fileId = $(e.currentTarget).parent('li').data('fileId');
            await this.moveToInclude(fileId);
        });
        unstageButton.on('click', async e => {
            e.stopPropagation();
            const fileId = $(e.currentTarget).parent('li').data('fileId');
            await this.moveToExclude(fileId);
        });
        stageButton.toggle(!file.isIncluded);
        unstageButton.toggle(file.isIncluded);
        item.appendTo(file.isIncluded ? this.namedItems : this.unnamedItems);
    }

    refresh() {
        this.updateState();

        this.namedItems.html('');
        this.unnamedItems.html('');

        this.multifileService.forEachFile((file: MultifileFile) => this.addRowToTreelist(file));
    }

    private editFile(fileId: number) {
        const file = this.multifileService.getFileByFileId(fileId);
        if (file) {
            if (!file.isOpen) {
                const dragConfig = this.getConfigForNewEditor(file);
                file.isOpen = true;

                this.hub.addInEditorStackIfPossible(dragConfig);
            } else {
                const editor = this.hub.getEditorById(file.editorId);
                this.hub.activateTabForContainer(editor?.container);
            }

            this.sendChangesToAllEditors();
        }
    }

    private async moveToInclude(fileId: number) {
        await this.multifileService.includeByFileId(fileId);

        this.refresh();
        this.sendChangesToAllEditors();
    }

    private async moveToExclude(fileId: number) {
        await this.multifileService.excludeByFileId(fileId);
        this.refresh();
        this.sendChangesToAllEditors();
    }

    private bindClickToOpenPane(dragSource, dragConfig) {
        createDragSource(this.container.layoutManager, dragSource, () => dragConfig.bind(this)());

        dragSource.on('click', () => {
            this.hub.addInEditorStackIfPossible(dragConfig.bind(this));
        });
    }

    private getConfigForNewCompiler() {
        return Components.getCompilerForTree(this.id, this.currentState().compilerLanguageId);
    }

    private getConfigForNewExecutor() {
        return Components.getExecutorForTree(this.id, this.currentState().compilerLanguageId);
    }

    private getConfigForNewEditor(file: MultifileFile | undefined) {
        let editor;
        const editorId = this.hub.nextEditorId();

        if (!file) {
            this.multifileService.addFileForEditorId(editorId);
            editor = Components.getEditor(this.multifileService.getLanguageId(), editorId);
        } else {
            file.editorId = editorId;
            editor = Components.getEditor(file.langId, editorId);

            editor.componentState.source = file.content;
            if (file.filename) {
                editor.componentState.filename = file.filename;
            }
        }

        return editor;
    }

    private static triggerSaveAs(blob) {
        const dt = utils.formatDateTimeWithSpaces(new Date());
        saveAs(blob, `project-${dt}.zip`);
    }

    private initButtons(state: TreeState) {
        const addCompilerButton = this.domRoot.find('.add-compiler');
        const addExecutorButton = this.domRoot.find('.add-executor');
        const addEditorButton = this.domRoot.find('.add-editor');
        const saveProjectButton = this.domRoot.find('.save-project-to-file');

        saveProjectButton.on('click', async () => {
            await this.multifileService.saveProjectToZipfile(Tree.triggerSaveAs.bind(this));
        });

        const loadProjectFromFile = this.domRoot.find('.load-project-from-file') as JQuery<HTMLInputElement>;
        loadProjectFromFile.on('change', async e => {
            const files = e.target.files;
            if (files && files.length > 0) {
                await this.openZipFile(files[0]);
            }

            loadProjectFromFile.val('');
        });

        this.bindClickToOpenPane(addCompilerButton, this.getConfigForNewCompiler);
        this.bindClickToOpenPane(addExecutorButton, this.getConfigForNewExecutor);
        this.bindClickToOpenPane(addEditorButton, this.getConfigForNewEditor);

        this.languageBtn = this.domRoot.find('.change-language');
        if (!(this.languageBtn[0] instanceof HTMLSelectElement)) {
            throw new Error('.language-button is not an HTMLSelectElement');
        }
        if (this.langKeys.length <= 1) {
            this.languageBtn.prop('disabled', true);
        }

        this.buildSystemBtn = this.domRoot.find('.build-system');
        this.buildSystemMenu = this.domRoot.find('.build-system-menu');

        let drophereHideTimeout;
        this.root.on('dragover', ev => {
            ev.preventDefault();

            if (drophereHideTimeout) clearTimeout(drophereHideTimeout);

            const drophere = this.root.find('.drophere');
            drophere.show();
        });

        this.root.on('dragleave', () => {
            const drophere = this.root.find('.drophere');
            drophereHideTimeout = setTimeout(() => {
                drophere.hide();
            }, 1000);
        });

        this.root.on('drop', async (ev: any) => {
            ev.preventDefault();

            const drophere = this.root.find('.drophere');
            drophere.hide();

            const dataTransfer = ev.originalEvent.dataTransfer;
            const files: File[] = dataTransfer.items
                ? [...dataTransfer.items].filter(item => item.kind === 'file').map(item => item.getAsFile())
                : [...dataTransfer.files];
            await this.addDroppedFiles(files);
        });
    }

    private async addDroppedFiles(files: File[]) {
        for (const file of files) {
            if (file.name.endsWith('.zip')) {
                this.openZipFile(file);
            } else {
                await this.addSingleFile(file);
            }
        }
    }

    private async openZipFile(htmlfile) {
        if (!htmlfile.name.toLowerCase().endsWith('.zip')) {
            this.alertSystem.alert('Load project file', 'Projects can only be loaded from .zip files', {isError: true});
            return;
        }

        this.multifileService.forEachFile((file: MultifileFile) => {
            this.removeFile(file.fileId);
        });

        await this.multifileService.loadProjectFromFile(htmlfile, (file: MultifileFile) => {
            this.refresh();
            if (file.filename === 'CMakeLists.txt') {
                // todo: find a way to toggle on CMake checkbox...
                this.editFile(file.fileId);
            }
        });
    }

    private async askForOverwriteAndDo(filename): Promise<void> {
        return new Promise((resolve, reject) => {
            if (this.multifileService.fileExists(filename)) {
                this.alertSystem.ask('Overwrite file', `${escapeHTML(filename)} already exists, overwrite this file?`, {
                    yes: () => {
                        this.removeFileByFilename(filename);
                        resolve();
                    },
                    no: () => {
                        reject(new Error(`User cancelled file overwrite for: ${filename}`));
                    },
                    onClose: () => {
                        reject(new Error(`User cancelled file overwrite for: ${filename}`));
                    },
                    yesClass: 'btn-danger',
                    yesHtml: 'Yes',
                    noClass: 'btn-primary',
                    noHtml: 'No',
                });
            } else {
                resolve();
            }
        });
    }

    private async addSingleFile(htmlfile): Promise<void> {
        try {
            await this.askForOverwriteAndDo(htmlfile.name);

            return new Promise(resolve => {
                const fr = new FileReader();
                fr.onload = () => {
                    this.multifileService.addNewTextFile(htmlfile.name, fr.result?.toString() || '');
                    this.refresh();
                    resolve();
                };
                fr.readAsText(htmlfile);
            });
        } catch {
            // expected when user says no
        }
    }

    private numberUsedLines() {
        if (_.any(this.busyCompilers)) return;

        if (!this.settings.colouriseAsm) {
            this.updateColoursNone();
            return;
        }

        this.lineColouring.clear();

        for (const [compilerId, asm] of Object.entries(this.asmByCompiler)) {
            this.lineColouring.addFromAssembly(Number.parseInt(compilerId, 10), asm);
        }

        this.lineColouring.calculate();

        this.updateColours();
    }

    private updateColours() {
        for (const compilerId in this.ourCompilers) {
            const id: number = Number.parseInt(compilerId, 10);
            this.eventHub.emit(
                'coloursForCompiler',
                id,
                this.lineColouring.getColoursForCompiler(id),
                this.settings.colourScheme,
            );
        }

        this.multifileService.forEachOpenFile((file: MultifileFile) => {
            this.eventHub.emit(
                'coloursForEditor',
                file.editorId,
                this.lineColouring.getColoursForEditor(file.editorId),
                this.settings.colourScheme,
            );
        });
    }

    private updateColoursNone() {
        for (const compilerId in this.ourCompilers) {
            this.eventHub.emit('coloursForCompiler', Number.parseInt(compilerId, 10), {}, this.settings.colourScheme);
        }

        this.multifileService.forEachOpenFile((file: MultifileFile) => {
            this.eventHub.emit('coloursForEditor', file.editorId, {}, this.settings.colourScheme);
        });
    }

    private onCompileResponse(compilerId: number, compiler, result) {
        if (!this.ourCompilers[compilerId]) return;

        this.busyCompilers[compilerId] = false;

        // todo: parse errors and warnings and relate them to lines in the code
        // note: requires info about the filename, do we currently have that?

        // {"text":"/tmp/compiler-explorer-compiler2021428-7126-95g4xc.zfo8p/example.cpp:4:21: error: expected ‘;’ before ‘}’ token"}

        if (result.result?.asm) {
            this.asmByCompiler[compilerId] = result.result.asm;
        } else {
            this.asmByCompiler[compilerId] = result.asm;
        }

        this.numberUsedLines();
    }

    private updateButtons(state: TreeState) {
        if (state.buildSystem !== 'none') {
            this.cmakeArgsInput.parent().removeClass('d-none');
            this.customOutputFilenameInput.parent().removeClass('d-none');
        } else {
            this.cmakeArgsInput.parent().addClass('d-none');
            this.customOutputFilenameInput.parent().addClass('d-none');
        }
    }

    private resize() {
        utils.updateAndCalcTopBarHeight(this.domRoot, this.topBar, this.hideable);

        const mainbarHeight = unwrap(this.topBar.outerHeight(true));
        const argsHeight = unwrap(this.domRoot.find('.panel-args').outerHeight(true));
        const outputfileHeight = unwrap(this.domRoot.find('.panel-outputfile').outerHeight(true));
        const innerHeight = unwrap(this.domRoot.innerHeight());

        this.root.height(innerHeight - mainbarHeight - argsHeight - outputfileHeight);
    }

    private onSettingsChange(newSettings) {
        this.debouncedEmitChange = _.debounce(() => {
            this.sendCompileRequests();
        }, newSettings.delayAfterChange);
    }

    private getPaneName() {
        return `Tree #${this.id}`;
    }

    updateTitle() {
        const name = this.paneName ? this.paneName : this.getPaneName();
        this.container.setTitle(name);
    }

    /**
     * GoldenLayout can't cancel a close, so the header's close controls are caught on their way down, before they act:
     * the tab's close button, a middle click on the tab, and the close button of the stack holding it.
     */
    private guardClosing(header: Header) {
        this.unguardClosing?.();
        const element = header.element[0];
        const listener = (event: Event) => this.onHeaderPress(event);
        const types = ['click', 'touchstart', 'mousedown'];
        for (const type of types) element.addEventListener(type, listener, true);
        this.unguardClosing = () => {
            for (const type of types) element.removeEventListener(type, listener, true);
        };
    }

    private onHeaderPress(event: Event) {
        const closing = this.closingBy(event);
        if (!closing || !this.multifileService.wouldLeaveFilesUnopened(closing.editorIds)) return;

        event.stopPropagation();
        event.preventDefault();
        this.alertSystem.ask(
            'Close tree',
            "Closing this leaves some of the tree's files without an editor. Opening a tree again brings them back, " +
                'but until then shared links leave them out, and reloading the page loses them.',
            {yes: closing.close, yesClass: 'btn-danger', yesHtml: 'Close', noClass: 'btn-primary', noHtml: 'Cancel'},
        );
    }

    /** What the press would close if it closes the tree, and the editors that would close with it. */
    private closingBy(event: Event): {close: () => void; editorIds: number[]} | undefined {
        const tab = this.container.tab;
        const target = event.target;
        if (!(target instanceof Node)) return undefined;

        const closeTree = {close: () => this.container.close(), editorIds: []};
        if (event.type === 'mousedown') {
            const middleClick = event instanceof MouseEvent && event.button === 1;
            return middleClick && tab.element[0].contains(target) ? closeTree : undefined;
        }
        if (tab.closeElement[0]?.contains(target)) return closeTree;
        if (tab.header.controlsContainer.find('.lm_close')[0]?.contains(target)) {
            const stack = tab.header.parent;
            const editorIds = this.hub.editors
                .filter(editor => stack.contentItems.includes(editor.container.parent))
                .map(editor => editor.id);
            return {close: () => stack.remove(), editorIds};
        }
        return undefined;
    }

    private close() {
        this.unguardClosing?.();
        this.lspClient?.dispose();
        this.eventHub.unsubscribe();
        this.eventHub.emit('treeClose', this.id);
        this.hub.removeTree(this.id);
        $('#add-tree').prop('disabled', false);
    }
}
