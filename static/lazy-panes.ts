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

import type GoldenLayout from 'golden-layout';

import type {CompilationResult} from '../types/compilation/compilation.interfaces.js';
import {
    AST_VIEW_COMPONENT_NAME,
    BENCHMARK_COMPONENT_NAME,
    CFG_VIEW_COMPONENT_NAME,
    CLANGIR_VIEW_COMPONENT_NAME,
    CLOJURE_MACRO_EXP_VIEW_COMPONENT_NAME,
    COMPILER_COMPONENT_NAME,
    CONFORMANCE_VIEW_COMPONENT_NAME,
    type ComponentStateMap,
    DERIVED_EDITOR_COMPONENT_NAME,
    DEVICE_VIEW_COMPONENT_NAME,
    DIFF_VIEW_COMPONENT_NAME,
    EDITOR_COMPONENT_NAME,
    EXECUTOR_COMPONENT_NAME,
    EXPLAIN_VIEW_COMPONENT_NAME,
    FLAGS_VIEW_COMPONENT_NAME,
    GCC_DUMP_VIEW_COMPONENT_NAME,
    GNAT_DEBUG_TREE_VIEW_COMPONENT_NAME,
    GNAT_DEBUG_VIEW_COMPONENT_NAME,
    HASKELL_CMM_VIEW_COMPONENT_NAME,
    HASKELL_CORE_VIEW_COMPONENT_NAME,
    HASKELL_STG_VIEW_COMPONENT_NAME,
    IR_VIEW_COMPONENT_NAME,
    JVM_BYTECODE_VIEW_COMPONENT_NAME,
    LEAN_C_VIEW_COMPONENT_NAME,
    LLVM_OPT_PIPELINE_VIEW_COMPONENT_NAME,
    MACH_IR_VIEW_COMPONENT_NAME,
    OPT_PIPELINE_VIEW_COMPONENT_NAME,
    OPT_VIEW_COMPONENT_NAME,
    OUTPUT_COMPONENT_NAME,
    PP_VIEW_COMPONENT_NAME,
    RUST_HIR_VIEW_COMPONENT_NAME,
    RUST_MACRO_EXP_VIEW_COMPONENT_NAME,
    RUST_MIR_VIEW_COMPONENT_NAME,
    STACK_USAGE_VIEW_COMPONENT_NAME,
    TOOL_COMPONENT_NAME,
    TOOL_INPUT_VIEW_COMPONENT_NAME,
    TREE_COMPONENT_NAME,
    YUL_VIEW_COMPONENT_NAME,
} from './components.interfaces.js';
import type {Hub} from './hub.js';
import {defineLazyLoader, type LazyLoader} from './lazy.js';
import {diffEditorLoader} from './monaco-diff.js';
import type {Pane} from './panes/pane.js';

/** Panes bundled eagerly in main.js because they form the core editing/compilation shell. */
export type CoreComponentName =
    | typeof EDITOR_COMPONENT_NAME
    | typeof DERIVED_EDITOR_COMPONENT_NAME
    | typeof TREE_COMPONENT_NAME
    | typeof COMPILER_COMPONENT_NAME
    | typeof EXECUTOR_COMPONENT_NAME
    | typeof OUTPUT_COMPONENT_NAME;

/** Every non-core component in ComponentStateMap must be registered as a lazy pane below. */
export type LazyComponentName = Exclude<keyof ComponentStateMap, CoreComponentName>;

export type AsyncPaneCtor = new (hub: Hub, container: GoldenLayout.Container) => Pane<any>;

export type CompilationOutputField = keyof CompilationResult;

/**
 * Typed relationship declaring which upstream pane's result or state a lazy pane depends on.
 *
 * `blocksInitialCompile` controls whether `Hub.initLayout()` waits for this pane's chunk to settle before
 * undeferring events and firing `initialised`:
 * - Panes consuming a compiler/executor compilation result (`compiler-output`, `pane-output`) set
 *   `blocksInitialCompile: true` so the initial layout triggers a single compilation with all requested outputs.
 * - Independent panes (`editor-source`, `pane-peer`) set `blocksInitialCompile: false` so they never delay
 *   first compilation.
 */
export type PaneResultDependency =
    | {
          readonly kind: 'compiler-output';
          readonly producer: typeof COMPILER_COMPONENT_NAME;
          readonly outputs: readonly [CompilationOutputField, ...CompilationOutputField[]];
          readonly blocksInitialCompile: true;
      }
    | {
          readonly kind: 'pane-output';
          readonly producers: readonly [
              typeof COMPILER_COMPONENT_NAME | typeof EXECUTOR_COMPONENT_NAME,
              ...(typeof COMPILER_COMPONENT_NAME | typeof EXECUTOR_COMPONENT_NAME)[],
          ];
          readonly outputs: readonly [CompilationOutputField, ...CompilationOutputField[]];
          readonly blocksInitialCompile: true;
      }
    | {
          readonly kind: 'pane-peer';
          readonly producer: typeof COMPILER_COMPONENT_NAME | typeof TOOL_COMPONENT_NAME;
          readonly blocksInitialCompile: false;
      }
    | {
          readonly kind: 'editor-source';
          readonly producer: typeof EDITOR_COMPONENT_NAME;
          readonly blocksInitialCompile: false;
      };

export interface LazyPaneSpec<D extends PaneResultDependency = PaneResultDependency> {
    readonly load: () => Promise<AsyncPaneCtor>;
    readonly dependsOn: D;
}

export interface LazyPaneDefinition<
    K extends LazyComponentName = LazyComponentName,
    D extends PaneResultDependency = PaneResultDependency,
> {
    readonly componentName: K;
    readonly loader: LazyLoader<AsyncPaneCtor>;
    readonly dependsOn: D;
}

function compilerOutput<const O extends readonly [CompilationOutputField, ...CompilationOutputField[]]>(...outputs: O) {
    return {
        kind: 'compiler-output',
        producer: COMPILER_COMPONENT_NAME,
        outputs,
        blocksInitialCompile: true,
    } as const;
}

function paneOutput<
    const P extends readonly [
        typeof COMPILER_COMPONENT_NAME | typeof EXECUTOR_COMPONENT_NAME,
        ...(typeof COMPILER_COMPONENT_NAME | typeof EXECUTOR_COMPONENT_NAME)[],
    ],
    const O extends readonly [CompilationOutputField, ...CompilationOutputField[]],
>(producers: P, outputs: O) {
    return {
        kind: 'pane-output',
        producers,
        outputs,
        blocksInitialCompile: true,
    } as const;
}

function panePeer<const P extends typeof COMPILER_COMPONENT_NAME | typeof TOOL_COMPONENT_NAME>(producer: P) {
    return {
        kind: 'pane-peer',
        producer,
        blocksInitialCompile: false,
    } as const;
}

function editorSource() {
    return {
        kind: 'editor-source',
        producer: EDITOR_COMPONENT_NAME,
        blocksInitialCompile: false,
    } as const;
}

/**
 * Helper for declaring a lazy pane with an explicit upstream result dependency.
 * Adding a new component to ComponentStateMap and listing it in `lazyPaneDefinitions` automatically wires
 * GoldenLayout registration, initial-compile gating, chunk deduplication, error/retry UI, and tab renaming.
 */
export function defineLazyPane<K extends LazyComponentName, D extends PaneResultDependency>(
    componentName: K,
    spec: LazyPaneSpec<D> | {readonly loader: LazyLoader<AsyncPaneCtor>; readonly dependsOn: D},
): LazyPaneDefinition<K, D> {
    return {
        componentName,
        loader: 'loader' in spec ? spec.loader : defineLazyLoader(spec.load),
        dependsOn: spec.dependsOn,
    };
}

const optPipelineLoader = defineLazyLoader<AsyncPaneCtor>(async () => {
    const [, mod] = await Promise.all([diffEditorLoader.load(), import('./panes/opt-pipeline.js')]);
    return mod.OptPipeline;
});

/**
 * Exhaustive map of every lazy GoldenLayout component.
 * TypeScript enforces that every non-core key in `ComponentStateMap` has a matching entry here.
 */
export const lazyPaneDefinitions = {
    [BENCHMARK_COMPONENT_NAME]: defineLazyPane(BENCHMARK_COMPONENT_NAME, {
        load: async () => (await import('./panes/benchmark.js')).Benchmark,
        dependsOn: editorSource(),
    }),
    [TOOL_COMPONENT_NAME]: defineLazyPane(TOOL_COMPONENT_NAME, {
        load: async () => (await import('./panes/tool.js')).Tool,
        dependsOn: compilerOutput('tools'),
    }),
    [TOOL_INPUT_VIEW_COMPONENT_NAME]: defineLazyPane(TOOL_INPUT_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/tool-input-view.js')).ToolInputView,
        dependsOn: panePeer(TOOL_COMPONENT_NAME),
    }),
    [DIFF_VIEW_COMPONENT_NAME]: defineLazyPane(DIFF_VIEW_COMPONENT_NAME, {
        load: async () => {
            const [, mod] = await Promise.all([diffEditorLoader.load(), import('./panes/diff.js')]);
            return mod.Diff;
        },
        dependsOn: paneOutput([COMPILER_COMPONENT_NAME, EXECUTOR_COMPONENT_NAME], ['asm', 'stdout', 'stderr']),
    }),
    [OPT_VIEW_COMPONENT_NAME]: defineLazyPane(OPT_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/opt-view.js')).Opt,
        dependsOn: compilerOutput('optOutput'),
    }),
    [STACK_USAGE_VIEW_COMPONENT_NAME]: defineLazyPane(STACK_USAGE_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/stack-usage-view.js')).StackUsage,
        dependsOn: compilerOutput('stackUsageOutput'),
    }),
    [FLAGS_VIEW_COMPONENT_NAME]: defineLazyPane(FLAGS_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/flags-view.js')).Flags,
        dependsOn: panePeer(COMPILER_COMPONENT_NAME),
    }),
    [PP_VIEW_COMPONENT_NAME]: defineLazyPane(PP_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/pp-view.js')).PP,
        dependsOn: compilerOutput('ppOutput'),
    }),
    [AST_VIEW_COMPONENT_NAME]: defineLazyPane(AST_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/ast-view.js')).Ast,
        dependsOn: compilerOutput('astOutput'),
    }),
    [IR_VIEW_COMPONENT_NAME]: defineLazyPane(IR_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/ir-view.js')).Ir,
        dependsOn: compilerOutput('irOutput'),
    }),
    [CLANGIR_VIEW_COMPONENT_NAME]: defineLazyPane(CLANGIR_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/clangir-view.js')).Clangir,
        dependsOn: compilerOutput('clangirOutput'),
    }),
    [OPT_PIPELINE_VIEW_COMPONENT_NAME]: defineLazyPane(OPT_PIPELINE_VIEW_COMPONENT_NAME, {
        loader: optPipelineLoader,
        dependsOn: compilerOutput('optPipelineOutput', 'rustMirOptPipelineOutput'),
    }),
    // Historical LLVM-specific name preserved to keep old links working
    [LLVM_OPT_PIPELINE_VIEW_COMPONENT_NAME]: defineLazyPane(LLVM_OPT_PIPELINE_VIEW_COMPONENT_NAME, {
        loader: optPipelineLoader,
        dependsOn: compilerOutput('optPipelineOutput', 'rustMirOptPipelineOutput'),
    }),
    [DEVICE_VIEW_COMPONENT_NAME]: defineLazyPane(DEVICE_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/device-view.js')).DeviceAsm,
        dependsOn: compilerOutput('devices'),
    }),
    [GNAT_DEBUG_TREE_VIEW_COMPONENT_NAME]: defineLazyPane(GNAT_DEBUG_TREE_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/gnatdebugtree-view.js')).GnatDebugTree,
        dependsOn: compilerOutput('gnatDebugTreeOutput'),
    }),
    [GNAT_DEBUG_VIEW_COMPONENT_NAME]: defineLazyPane(GNAT_DEBUG_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/gnatdebug-view.js')).GnatDebug,
        dependsOn: compilerOutput('gnatDebugOutput'),
    }),
    [RUST_MIR_VIEW_COMPONENT_NAME]: defineLazyPane(RUST_MIR_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/rustmir-view.js')).RustMir,
        dependsOn: compilerOutput('rustMirOutput'),
    }),
    [RUST_MACRO_EXP_VIEW_COMPONENT_NAME]: defineLazyPane(RUST_MACRO_EXP_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/rustmacroexp-view.js')).RustMacroExp,
        dependsOn: compilerOutput('rustMacroExpOutput'),
    }),
    [RUST_HIR_VIEW_COMPONENT_NAME]: defineLazyPane(RUST_HIR_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/rusthir-view.js')).RustHir,
        dependsOn: compilerOutput('rustHirOutput'),
    }),
    [HASKELL_CORE_VIEW_COMPONENT_NAME]: defineLazyPane(HASKELL_CORE_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/haskellcore-view.js')).HaskellCore,
        dependsOn: compilerOutput('haskellCoreOutput'),
    }),
    [HASKELL_STG_VIEW_COMPONENT_NAME]: defineLazyPane(HASKELL_STG_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/haskellstg-view.js')).HaskellStg,
        dependsOn: compilerOutput('haskellStgOutput'),
    }),
    [HASKELL_CMM_VIEW_COMPONENT_NAME]: defineLazyPane(HASKELL_CMM_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/haskellcmm-view.js')).HaskellCmm,
        dependsOn: compilerOutput('haskellCmmOutput'),
    }),
    [LEAN_C_VIEW_COMPONENT_NAME]: defineLazyPane(LEAN_C_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/leanc-view.js')).LeanC,
        dependsOn: compilerOutput('leanCOutput'),
    }),
    [MACH_IR_VIEW_COMPONENT_NAME]: defineLazyPane(MACH_IR_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/machir-view.js')).MachIr,
        dependsOn: compilerOutput('machIrOutput'),
    }),
    [JVM_BYTECODE_VIEW_COMPONENT_NAME]: defineLazyPane(JVM_BYTECODE_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/jvm-bytecode-view.js')).JvmBytecode,
        dependsOn: compilerOutput('jvmBytecodeOutput'),
    }),
    [CLOJURE_MACRO_EXP_VIEW_COMPONENT_NAME]: defineLazyPane(CLOJURE_MACRO_EXP_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/clojuremacroexp-view.js')).ClojureMacroExp,
        dependsOn: compilerOutput('clojureMacroExpOutput'),
    }),
    [GCC_DUMP_VIEW_COMPONENT_NAME]: defineLazyPane(GCC_DUMP_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/gccdump-view.js')).GccDump,
        dependsOn: compilerOutput('gccDumpOutput'),
    }),
    [CFG_VIEW_COMPONENT_NAME]: defineLazyPane(CFG_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/cfg-view.js')).Cfg,
        dependsOn: compilerOutput('cfg', 'irOutput'),
    }),
    [CONFORMANCE_VIEW_COMPONENT_NAME]: defineLazyPane(CONFORMANCE_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/conformance-view.js')).Conformance,
        dependsOn: editorSource(),
    }),
    [EXPLAIN_VIEW_COMPONENT_NAME]: defineLazyPane(EXPLAIN_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/explain-view.js')).ExplainView,
        dependsOn: compilerOutput('asm'),
    }),
    [YUL_VIEW_COMPONENT_NAME]: defineLazyPane(YUL_VIEW_COMPONENT_NAME, {
        load: async () => (await import('./panes/yul-view.js')).Yul,
        dependsOn: compilerOutput('yulOutput'),
    }),
} as const satisfies {readonly [K in LazyComponentName]: LazyPaneDefinition<K>};

export const lazyPaneNames = Object.keys(lazyPaneDefinitions) as readonly LazyComponentName[];

export type LazyPaneDependencyOf<K extends LazyComponentName> = (typeof lazyPaneDefinitions)[K]['dependsOn'];

/** Component names whose initial load must settle before Hub undefers initial compilation. */
export type CompileBlockingLazyComponentName = {
    [K in LazyComponentName]: LazyPaneDependencyOf<K>['blocksInitialCompile'] extends true ? K : never;
}[LazyComponentName];

export function isLazyPane(name: string): name is LazyComponentName {
    return Object.hasOwn(lazyPaneDefinitions, name);
}

export function getLazyPaneDefinition<K extends LazyComponentName>(name: K): (typeof lazyPaneDefinitions)[K] {
    return lazyPaneDefinitions[name];
}
