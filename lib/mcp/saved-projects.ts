// Copyright (c) 2027, Compiler Explorer Authors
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

import {type BuildSystemId, BuildSystems, getBuildSystemByManifestFilename} from '../../shared/build-systems.js';
import type {FiledataPair} from '../../types/compilation/compilation.interfaces.js';
import type {Language, LanguageKey} from '../../types/languages.interfaces.js';
import type {ClientStateTree, ClientStateTreeJson, MultifileFileJson} from '../clientstate.js';

type Languages = Partial<Record<LanguageKey, Language>>;

/** What a short link keeps of a project, apart from its compilers. Without a build system, one file is the source. */
export type Project = {
    buildSystem?: BuildSystemId;
    files: FiledataPair[];
    buildSystemArgs?: string;
    outputFilename?: string;
};

function sourceExtension(languages: Languages, language: string): string {
    return languages[language as LanguageKey]?.extensions[0] ?? '.cpp';
}

/** The file a project without a build system compiles. The tree pane finds it by this name too. */
export function mainSourceFilename(languages: Languages, language: string): string {
    if (language === 'pascal') return 'example.dpr';
    return `example${sourceExtension(languages, language)}`;
}

/** The language to show a file as: the project's own if it could be, or the one whose extension it most is. */
function languageOfFile(languages: Languages, projectLanguage: string, filename: string): string {
    const manifestOf = getBuildSystemByManifestFilename(filename);
    if (manifestOf) return manifestOf.manifestLanguageId;
    const rank = (lang: Language | undefined) => lang?.extensions.findIndex(ext => filename.endsWith(ext)) ?? -1;
    if (rank(languages[projectLanguage as LanguageKey]) >= 0) return projectLanguage;
    const [best] = Object.values(languages)
        .filter(lang => rank(lang) >= 0)
        .sort((a, b) => rank(a) - rank(b));
    return best?.id ?? 'c++';
}

/** A project as the client state's tree, with the file to start reading at open in an editor. */
export function treeFromProject(languages: Languages, language: string, project: Project) {
    const {buildSystem = 'none', files, buildSystemArgs = '', outputFilename = ''} = project;
    const mainFilename =
        buildSystem === 'none' ? mainSourceFilename(languages, language) : BuildSystems[buildSystem].manifestFilename;
    const mainFile = files.find(file => file.filename === mainFilename);
    const sources = files.filter(
        file =>
            file !== mainFile &&
            languages[language as LanguageKey]?.extensions.some(ext => file.filename.endsWith(ext)),
    );
    const firstSource = sources.find(file => !/\.h(pp|xx)?$/.test(file.filename)) ?? sources[0];
    const openFile = buildSystem === 'none' ? mainFile : (firstSource ?? mainFile);
    const editorId = 1;

    const treeFiles = files.map(
        (file, index): MultifileFileJson => ({
            fileId: index + 1,
            isIncluded: true,
            isOpen: file === openFile,
            isMainSource: file.filename === mainFilename,
            filename: file.filename,
            content: file.contents,
            editorId: file === openFile ? editorId : -1,
            langId: languageOfFile(languages, language, file.filename),
        }),
    );
    const tree: ClientStateTreeJson = {
        id: 1,
        cmakeArgs: buildSystemArgs,
        customOutputFilename: outputFilename,
        isCMakeProject: buildSystem === 'cmake',
        buildSystem,
        compilerLanguageId: language as LanguageKey,
        files: treeFiles,
        newFileId: files.length + 1,
    };
    const sessions = openFile
        ? [
              {
                  id: editorId,
                  language: languageOfFile(languages, language, openFile.filename),
                  source: openFile.contents,
                  filename: openFile.filename,
                  compilers: [],
              },
          ]
        : [];
    return {tree, sessions};
}

/** The project in a saved tree, in the shape build_project takes. */
export function projectFromTree(tree: ClientStateTree): Project {
    const files = tree.files.map(file => ({filename: file.filename ?? '', contents: file.content}));
    if (tree.buildSystem === 'none') return {files};
    return {
        buildSystem: tree.buildSystem,
        files,
        ...(tree.cmakeArgs && {buildSystemArgs: tree.cmakeArgs}),
        ...(tree.customOutputFilename && {outputFilename: tree.customOutputFilename}),
    };
}
