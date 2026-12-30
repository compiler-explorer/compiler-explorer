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

import {describe, expect, expectTypeOf, it, vi} from 'vitest';

import {
    AST_VIEW_COMPONENT_NAME,
    BENCHMARK_COMPONENT_NAME,
    CFG_VIEW_COMPONENT_NAME,
    COMPILER_COMPONENT_NAME,
    CONFORMANCE_VIEW_COMPONENT_NAME,
    DIFF_VIEW_COMPONENT_NAME,
    EDITOR_COMPONENT_NAME,
    EXECUTOR_COMPONENT_NAME,
    FLAGS_VIEW_COMPONENT_NAME,
    LLVM_OPT_PIPELINE_VIEW_COMPONENT_NAME,
    OPT_PIPELINE_VIEW_COMPONENT_NAME,
    OPT_VIEW_COMPONENT_NAME,
    TOOL_COMPONENT_NAME,
    TOOL_INPUT_VIEW_COMPONENT_NAME,
} from '../components.interfaces.js';
import {
    type AsyncPaneCtor,
    type CompileBlockingLazyComponentName,
    defineLazyPane,
    getLazyPaneDefinition,
    isLazyPane,
    type LazyPaneDependencyOf,
    lazyPaneDefinitions,
    lazyPaneNames,
} from '../lazy-panes.js';

describe('lazyPaneDefinitions', () => {
    it('registers every lazy pane with matching componentName and valid dependency metadata', () => {
        expect(lazyPaneNames.length).toBeGreaterThan(25);
        for (const name of lazyPaneNames) {
            expect(isLazyPane(name)).toBe(true);
            const def = getLazyPaneDefinition(name);
            expect(def.componentName).toBe(name);
            expect(typeof def.loader.load).toBe('function');
            if (def.dependsOn.kind === 'compiler-output' || def.dependsOn.kind === 'pane-output') {
                expect(def.dependsOn.outputs.length).toBeGreaterThan(0);
                expect(def.dependsOn.blocksInitialCompile).toBe(true);
            } else {
                expect(def.dependsOn.blocksInitialCompile).toBe(false);
            }
        }
        expect(isLazyPane(COMPILER_COMPONENT_NAME)).toBe(false);
        expect(isLazyPane(EDITOR_COMPONENT_NAME)).toBe(false);
    });

    it('shares a single loader between optPipelineView and its historical llvmOptPipelineView alias', () => {
        expect(lazyPaneDefinitions[OPT_PIPELINE_VIEW_COMPONENT_NAME].loader).toBe(
            lazyPaneDefinitions[LLVM_OPT_PIPELINE_VIEW_COMPONENT_NAME].loader,
        );
    });

    it('exposes upstream output dependencies and compile-blocking status at the type level', () => {
        expectTypeOf<LazyPaneDependencyOf<typeof AST_VIEW_COMPONENT_NAME>>().toEqualTypeOf<{
            readonly kind: 'compiler-output';
            readonly producer: typeof COMPILER_COMPONENT_NAME;
            readonly outputs: readonly ['astOutput'];
            readonly blocksInitialCompile: true;
        }>();
        expectTypeOf<LazyPaneDependencyOf<typeof CFG_VIEW_COMPONENT_NAME>>().toEqualTypeOf<{
            readonly kind: 'compiler-output';
            readonly producer: typeof COMPILER_COMPONENT_NAME;
            readonly outputs: readonly ['cfg', 'irOutput'];
            readonly blocksInitialCompile: true;
        }>();
        expectTypeOf<LazyPaneDependencyOf<typeof DIFF_VIEW_COMPONENT_NAME>>().toEqualTypeOf<{
            readonly kind: 'pane-output';
            readonly producers: readonly [typeof COMPILER_COMPONENT_NAME, typeof EXECUTOR_COMPONENT_NAME];
            readonly outputs: readonly ['asm', 'stdout', 'stderr'];
            readonly blocksInitialCompile: true;
        }>();
        expectTypeOf<LazyPaneDependencyOf<typeof CONFORMANCE_VIEW_COMPONENT_NAME>>().toEqualTypeOf<{
            readonly kind: 'editor-source';
            readonly producer: typeof EDITOR_COMPONENT_NAME;
            readonly blocksInitialCompile: false;
        }>();
        expectTypeOf<LazyPaneDependencyOf<typeof FLAGS_VIEW_COMPONENT_NAME>>().toEqualTypeOf<{
            readonly kind: 'pane-peer';
            readonly producer: typeof COMPILER_COMPONENT_NAME;
            readonly blocksInitialCompile: false;
        }>();
        expectTypeOf<LazyPaneDependencyOf<typeof TOOL_INPUT_VIEW_COMPONENT_NAME>>().toEqualTypeOf<{
            readonly kind: 'pane-peer';
            readonly producer: typeof TOOL_COMPONENT_NAME;
            readonly blocksInitialCompile: false;
        }>();

        // Compile-blocking union includes compiler/executor result consumers and excludes independent panes
        expectTypeOf<typeof AST_VIEW_COMPONENT_NAME>().toExtend<CompileBlockingLazyComponentName>();
        expectTypeOf<typeof OPT_VIEW_COMPONENT_NAME>().toExtend<CompileBlockingLazyComponentName>();
        expectTypeOf<typeof DIFF_VIEW_COMPONENT_NAME>().toExtend<CompileBlockingLazyComponentName>();
        expectTypeOf<typeof TOOL_COMPONENT_NAME>().toExtend<CompileBlockingLazyComponentName>();
        expectTypeOf<typeof CONFORMANCE_VIEW_COMPONENT_NAME>().not.toExtend<CompileBlockingLazyComponentName>();
        expectTypeOf<typeof BENCHMARK_COMPONENT_NAME>().not.toExtend<CompileBlockingLazyComponentName>();
        expectTypeOf<typeof FLAGS_VIEW_COMPONENT_NAME>().not.toExtend<CompileBlockingLazyComponentName>();
    });

    it('defineLazyPane builds a deduplicated, retryable loader from a load callback', async () => {
        class FakePane {}
        const load = vi
            .fn<() => Promise<AsyncPaneCtor>>()
            .mockRejectedValueOnce(new Error('offline'))
            .mockResolvedValue(FakePane as unknown as AsyncPaneCtor);

        const def = defineLazyPane(AST_VIEW_COMPONENT_NAME, {
            load,
            dependsOn: {
                kind: 'compiler-output',
                producer: COMPILER_COMPONENT_NAME,
                outputs: ['astOutput'],
                blocksInitialCompile: true,
            },
        });

        await expect(def.loader.load()).rejects.toThrow('offline');
        const [a, b] = await Promise.all([def.loader.load(), def.loader.load()]);
        expect(a).toBe(FakePane);
        expect(b).toBe(FakePane);
        expect(load).toHaveBeenCalledTimes(2);
    });
});
