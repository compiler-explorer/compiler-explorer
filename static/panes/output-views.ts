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

import {keys} from '../../shared/common-utils.js';
import {CompilationResult} from '../../types/compilation/compilation.interfaces.js';
import {CompilerInfo} from '../../types/compiler.interfaces.js';
import {
    AST_VIEW_COMPONENT_NAME,
    CLANGIR_VIEW_COMPONENT_NAME,
    CLOJURE_MACRO_EXP_VIEW_COMPONENT_NAME,
    ComponentStateMap,
    DEVICE_VIEW_COMPONENT_NAME,
    GNAT_DEBUG_TREE_VIEW_COMPONENT_NAME,
    GNAT_DEBUG_VIEW_COMPONENT_NAME,
    HASKELL_CMM_VIEW_COMPONENT_NAME,
    HASKELL_CORE_VIEW_COMPONENT_NAME,
    HASKELL_STG_VIEW_COMPONENT_NAME,
    IR_VIEW_COMPONENT_NAME,
    JVM_BYTECODE_VIEW_COMPONENT_NAME,
    LEAN_C_VIEW_COMPONENT_NAME,
    MACH_IR_VIEW_COMPONENT_NAME,
    OPT_VIEW_COMPONENT_NAME,
    PP_VIEW_COMPONENT_NAME,
    RUST_HIR_VIEW_COMPONENT_NAME,
    RUST_MACRO_EXP_VIEW_COMPONENT_NAME,
    RUST_MIR_VIEW_COMPONENT_NAME,
    STACK_USAGE_VIEW_COMPONENT_NAME,
    YUL_VIEW_COMPONENT_NAME,
} from '../components.interfaces.js';

type OutputView = {
    component: keyof ComponentStateMap;
    /** The class of the button that opens the view. */
    button: string;
    supportedBy: keyof CompilerInfo;
    /** The part of a compilation result that the view shows. */
    output: keyof CompilationResult;
    /** What the view's state calls that output, if not the same. */
    stateKey?: string;
    /** Whether opening the view leaves the compiler pane as it is, rather than making it compile again. */
    opensWithoutCompile?: boolean;
};

const views = {
    opt: {
        component: OPT_VIEW_COMPONENT_NAME,
        button: 'view-optimization',
        supportedBy: 'supportsOptOutput',
        output: 'optOutput',
    },
    stackUsage: {
        component: STACK_USAGE_VIEW_COMPONENT_NAME,
        button: 'view-stack-usage',
        supportedBy: 'supportsStackUsageOutput',
        output: 'stackUsageOutput',
        stateKey: 'suOutput',
    },
    pp: {
        component: PP_VIEW_COMPONENT_NAME,
        button: 'view-pp',
        supportedBy: 'supportsPpView',
        output: 'ppOutput',
        opensWithoutCompile: true,
    },
    ast: {
        component: AST_VIEW_COMPONENT_NAME,
        button: 'view-ast',
        supportedBy: 'supportsAstView',
        output: 'astOutput',
    },
    ir: {
        component: IR_VIEW_COMPONENT_NAME,
        button: 'view-ir',
        supportedBy: 'supportsIrView',
        output: 'irOutput',
    },
    clangir: {
        component: CLANGIR_VIEW_COMPONENT_NAME,
        button: 'view-clangir',
        supportedBy: 'supportsClangirView',
        output: 'clangirOutput',
    },
    device: {
        component: DEVICE_VIEW_COMPONENT_NAME,
        button: 'view-device',
        supportedBy: 'supportsDeviceAsmView',
        output: 'devices',
    },
    gnatDebugTree: {
        component: GNAT_DEBUG_TREE_VIEW_COMPONENT_NAME,
        button: 'view-gnatdebugtree',
        supportedBy: 'supportsGnatDebugViews',
        output: 'gnatDebugTreeOutput',
    },
    gnatDebug: {
        component: GNAT_DEBUG_VIEW_COMPONENT_NAME,
        button: 'view-gnatdebug',
        supportedBy: 'supportsGnatDebugViews',
        output: 'gnatDebugOutput',
    },
    rustMir: {
        component: RUST_MIR_VIEW_COMPONENT_NAME,
        button: 'view-rustmir',
        supportedBy: 'supportsRustMirView',
        output: 'rustMirOutput',
    },
    rustMacroExp: {
        component: RUST_MACRO_EXP_VIEW_COMPONENT_NAME,
        button: 'view-rustmacroexp',
        supportedBy: 'supportsRustMacroExpView',
        output: 'rustMacroExpOutput',
    },
    rustHir: {
        component: RUST_HIR_VIEW_COMPONENT_NAME,
        button: 'view-rusthir',
        supportedBy: 'supportsRustHirView',
        output: 'rustHirOutput',
    },
    haskellCore: {
        component: HASKELL_CORE_VIEW_COMPONENT_NAME,
        button: 'view-haskellCore',
        supportedBy: 'supportsHaskellCoreView',
        output: 'haskellCoreOutput',
    },
    machIr: {
        component: MACH_IR_VIEW_COMPONENT_NAME,
        button: 'view-machIr',
        supportedBy: 'supportsMachIrView',
        output: 'machIrOutput',
    },
    haskellStg: {
        component: HASKELL_STG_VIEW_COMPONENT_NAME,
        button: 'view-haskellStg',
        supportedBy: 'supportsHaskellStgView',
        output: 'haskellStgOutput',
    },
    haskellCmm: {
        component: HASKELL_CMM_VIEW_COMPONENT_NAME,
        button: 'view-haskellCmm',
        supportedBy: 'supportsHaskellCmmView',
        output: 'haskellCmmOutput',
    },
    jvmBytecode: {
        component: JVM_BYTECODE_VIEW_COMPONENT_NAME,
        button: 'view-jvmBytecode',
        supportedBy: 'supportsJvmBytecodeView',
        output: 'jvmBytecodeOutput',
        opensWithoutCompile: true,
    },
    leanC: {
        component: LEAN_C_VIEW_COMPONENT_NAME,
        button: 'view-leanC',
        supportedBy: 'supportsLeanCView',
        output: 'leanCOutput',
        opensWithoutCompile: true,
    },
    clojureMacroExp: {
        component: CLOJURE_MACRO_EXP_VIEW_COMPONENT_NAME,
        button: 'view-clojuremacroexp',
        supportedBy: 'supportsClojureMacroExpView',
        output: 'clojureMacroExpOutput',
    },
    yul: {
        component: YUL_VIEW_COMPONENT_NAME,
        button: 'view-yul',
        supportedBy: 'supportsYulView',
        output: 'yulOutput',
    },
} satisfies Record<string, OutputView>;

export type OutputViewName = keyof typeof views;
/**
 * The panes that each show one of a compiler's outputs. A compiler pane has a button for each, which is disabled while
 * the view is open. A view called `x` says that it opens and closes with the events `xViewOpened` and `xViewClosed`.
 */
export const outputViews: Record<OutputViewName, OutputView> = views;
export const outputViewNames = keys(views);
