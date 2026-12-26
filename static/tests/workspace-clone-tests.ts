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

import {describe, expect, it} from 'vitest';

import {ItemConfig} from '../components.interfaces.js';
import {CloneIdAllocators, cloneWorkspaceContent, hasTreeComponent} from '../workspace-clone.js';

function makeAllocators(startEditor = 2, startCompiler = 2, startExecutor = 2): CloneIdAllocators {
    let editor = startEditor;
    let compiler = startCompiler;
    let executor = startExecutor;
    return {
        nextEditorId: () => editor++,
        nextCompilerId: () => compiler++,
        nextExecutorId: () => executor++,
    };
}

describe('cloneWorkspaceContent', () => {
    it('clones a standard editor + compiler workspace without mutating the original', () => {
        const original: ItemConfig[] = [
            {
                type: 'row',
                content: [
                    {
                        type: 'stack',
                        content: [
                            {
                                type: 'component',
                                componentName: 'codeEditor',
                                title: 'C++ source #1',
                                componentState: {id: 1, lang: 'c++', source: 'int f() { return 1; }'},
                            },
                        ],
                    },
                    {
                        type: 'stack',
                        content: [
                            {
                                type: 'component',
                                componentName: 'compiler',
                                title: 'x86-64 gcc (Editor #1)',
                                componentState: {
                                    id: 1,
                                    compiler: 'g152',
                                    source: 1,
                                    editorid: 1,
                                    options: '-O3',
                                    filters: {binary: false, labels: true},
                                } as any,
                            },
                        ],
                    },
                ],
            },
        ];

        const snapshot = JSON.stringify(original);
        const cloned = cloneWorkspaceContent(original, makeAllocators());

        expect(JSON.stringify(original)).toBe(snapshot);
        expect(cloned).toEqual([
            {
                type: 'row',
                content: [
                    {
                        type: 'stack',
                        content: [
                            {
                                type: 'component',
                                componentName: 'codeEditor',
                                componentState: {id: 2, lang: 'c++', source: 'int f() { return 1; }'},
                            },
                        ],
                    },
                    {
                        type: 'stack',
                        content: [
                            {
                                type: 'component',
                                componentName: 'compiler',
                                componentState: {
                                    id: 2,
                                    compiler: 'g152',
                                    source: 2,
                                    editorid: 2,
                                    options: '-O3',
                                    filters: {binary: false, labels: true},
                                },
                            },
                        ],
                    },
                ],
            },
        ]);
    });

    it('remaps cross-pane references regardless of component order in the layout', () => {
        const items: ItemConfig[] = [
            {
                type: 'row',
                content: [
                    {
                        type: 'component',
                        componentName: 'tool',
                        componentState: {id: 3, editorid: 2, toolId: 'llvm-mca', args: '-mcpu=znver4'} as any,
                    },
                    {
                        type: 'component',
                        componentName: 'toolInputView',
                        componentState: {id: 3, compilerId: 3, editorid: 2, toolId: 't', toolName: 'T'} as any,
                    },
                    {
                        type: 'component',
                        componentName: 'output',
                        componentState: {compiler: 3, editor: 2, id: 3, editorid: 2} as any,
                    },
                    {
                        type: 'component',
                        componentName: 'optPipelineView',
                        componentState: {id: 3, editorid: 2, compilerName: 'clang'} as any,
                    },
                    {
                        type: 'component',
                        componentName: 'diff',
                        componentState: {lhs: 3, rhs: 'source_2'} as any,
                    },
                    {
                        type: 'component',
                        componentName: 'diff',
                        componentState: {lhs: '5_exec', rhs: '3'} as any,
                    },
                    {
                        type: 'component',
                        componentName: 'derivedEditor',
                        componentState: {id: 4, lang: 'c++', upstream: {compiler: 3, output: 'handoff'}},
                    },
                    {
                        type: 'component',
                        componentName: 'compiler',
                        componentState: {id: 3, source: 2, compiler: 'clang_trunk', options: '-O2'},
                    },
                    {
                        type: 'component',
                        componentName: 'executor',
                        componentState: {
                            id: 5,
                            source: 2,
                            compiler: 'g152',
                            lang: 'c++',
                            options: '',
                            execArgs: '--help',
                            compilationPanelShown: true,
                            compilerOutShown: true,
                            libs: [],
                        },
                    },
                    {
                        type: 'component',
                        componentName: 'benchmark',
                        componentState: {
                            id: 6,
                            source: 4,
                            compiler: 'g152',
                            lang: 'c++',
                            options: '-O3',
                            compilationPanelShown: false,
                            compilerOutShown: false,
                            libs: [],
                        },
                    },
                    {
                        type: 'component',
                        componentName: 'conformance',
                        componentState: {editorid: 2, treeid: 0, langId: 'c++', source: ''},
                    },
                    {
                        type: 'component',
                        componentName: 'codeEditor',
                        componentState: {id: 2, lang: 'c++', source: 'int a();'},
                    },
                ],
            },
        ];

        const cloned = cloneWorkspaceContent(items, makeAllocators(10, 20, 30));
        const row = cloned[0];
        if (row.type === 'component') throw new Error('Expected row');
        const components = row.content as any[];

        // Primary allocations in layout order:
        // derivedEditor (4 -> 10), compiler (3 -> 20), executor (5 -> 30), benchmark (6 -> 31), codeEditor (2 -> 11)
        expect(components[0].componentState).toMatchObject({
            id: 20,
            editorid: 11,
            toolId: 'llvm-mca',
            args: '-mcpu=znver4',
        });
        expect(components[1].componentState).toMatchObject({id: 20, compilerId: 20, editorid: 11});
        expect(components[2].componentState).toMatchObject({compiler: 20, editor: 11, id: 20, editorid: 11});
        expect(components[3].componentState).toMatchObject({id: 20, editorid: 11});
        expect(components[4].componentState).toMatchObject({lhs: 20, rhs: 'source_11'});
        expect(components[5].componentState).toMatchObject({lhs: '30_exec', rhs: '20'});
        expect(components[6].componentState).toMatchObject({id: 10, upstream: {compiler: 20, output: 'handoff'}});
        expect(components[7].componentState).toMatchObject({id: 20, source: 11, compiler: 'clang_trunk'});
        expect(components[8].componentState).toMatchObject({id: 30, source: 11, execArgs: '--help'});
        expect(components[9].componentState).toMatchObject({id: 31, source: 10});
        expect(components[10].componentState).toMatchObject({editorid: 11});
        expect(components[11].componentState).toMatchObject({id: 11});
    });

    it('strips __glMaximised markers so cloned items do not collide with maximised panes', () => {
        const items: any[] = [
            {
                type: 'stack',
                id: '__glMaximised',
                content: [
                    {
                        type: 'component',
                        id: '__glMaximised',
                        componentName: 'codeEditor',
                        componentState: {id: 1, lang: 'c++', source: ''},
                    },
                ],
            },
        ];

        const cloned = cloneWorkspaceContent(items, makeAllocators()) as any[];
        expect(cloned[0].id).toBeUndefined();
        expect(cloned[0].content[0].id).toBeUndefined();
        expect(items[0].id).toBe('__glMaximised');
    });
});

describe('hasTreeComponent', () => {
    it('detects tree components nested inside layout containers', () => {
        const withTree: ItemConfig[] = [
            {
                type: 'row',
                content: [
                    {type: 'stack', content: [{type: 'component', componentName: 'tree', componentState: {}}]},
                    {type: 'component', componentName: 'codeEditor', componentState: {id: 1}},
                ],
            },
        ];
        const withoutTree: ItemConfig[] = [
            {
                type: 'row',
                content: [{type: 'component', componentName: 'codeEditor', componentState: {id: 1}}],
            },
        ];

        expect(hasTreeComponent(withTree)).toBe(true);
        expect(hasTreeComponent(withoutTree)).toBe(false);
    });
});
