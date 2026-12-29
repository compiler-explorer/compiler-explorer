// Copyright (c) 2022, Compiler Explorer Authors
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

import {AllCompilerOverrideOptions} from './compilation/compiler-overrides.interfaces.js';
import type {ProblemMatcherConfig} from './diagnostics/diagnostics.interfaces.js';
import {PossibleRuntimeTools} from './execution/execution.interfaces.js';
import {InstructionSet} from './instructionsets.js';
import {LanguageKey} from './languages.interfaces.js';
import {Library, SelectedLibraryVersion} from './libraries/libraries.interfaces.js';
import {Tool, ToolInfo} from './tool.interfaces.js';

export type Remote = {
    target: string;
    path: string;
    cmakePath: string;
    /**
     * Base of the generic build system route; the build system id is appended. Optional because sub-servers running an
     * older version don't have the route at all — see `CompileHandler.getRemoteBuildUrl`.
     */
    buildPath?: string;
    basePath: string;
    /**
     * Where the browser reaches this remote's API (e.g. its library list). A root-relative path (just `basePath`) when
     * the remote is served from the same origin as this site, so browsers go through the site's own front door rather
     * than `target`. Absent on compilers discovered by older versions, in which case `target + basePath` is used.
     */
    browserUrl?: string;
};

// What kind of release a compiler represents. Inferred from isSemVer/isNightly/semver
// in compiler-finder, with optional `compiler.releaseTrack=` / `group.releaseTrack=`
// override in .properties for cases the heuristic gets wrong.
//
// - 'stable':       a numbered release (gcc 14.2.0, rust 1.95.0, ...)
// - 'nightly':      the canonical bleeding-edge build (gcc snapshot, clang trunk, rust nightly)
// - 'prerelease':   release-candidate / beta of an upcoming numbered release (rust beta)
// - 'experimental': feature-branch fork or proposal implementation that isn't on the
//                   release path (gcc contracts-trunk, gcc modules-trunk, ...)
export const RELEASE_TRACKS = ['stable', 'nightly', 'prerelease', 'experimental'] as const;
export type ReleaseTrack = (typeof RELEASE_TRACKS)[number];

export type CompilerInfo = {
    id: string;
    exe: string;
    name: string;
    version: string;
    fullVersion: string;
    baseName: string;
    alias: string[];
    options: string;
    versionFlag: string[] | undefined;
    versionRe?: string;
    explicitVersion?: string;
    compilerType: string;
    // groups are more fine-grained, e.g. gcc x86-64, gcc arm, clang x86-64, ...
    // category is more broad: gcc, clang, msvc, ...
    compilerCategories?: string[];
    debugPatched: boolean;
    demangler: string;
    demanglerType: string;
    demanglerArgs: string[];
    objdumper: string;
    objdumperType: string;
    objdumperArgs: string[];
    llvmDisassembler: string;
    llvmObjdumper: string;
    intelAsm: string;
    supportsAsmDocs: boolean;
    instructionSet: InstructionSet | null;
    needsMulti: boolean;
    adarts: string;
    supportsDeviceAsmView?: boolean;
    /** The CE language id of the intermediate this compiler can hand on to another compiler, if any. */
    handoffLanguage?: string;
    /** Hands on its output only with some options, which also pick its language (e.g. clang's -E or -emit-llvm). */
    handoffFromOptions?: boolean;
    /** Libraries a compiler of the handed-on output needs, e.g. cppfront's for its cpp2util.h. */
    handoffLibraries?: SelectedLibraryVersion[];
    /** Options a compiler of the handed-on output starts with, e.g. the C++ standard it needs. */
    handoffOptions?: string;
    supportsDemangle?: boolean;
    supportsVerboseDemangling?: boolean;
    supportsBinary?: boolean;
    supportsBinaryObject?: boolean;
    supportsIntel?: boolean;
    emulated?: boolean;
    interpreted?: boolean;
    // (interpreted || supportsBinary) && supportsExecute
    supportsExecute?: boolean;
    supportsGccDump?: boolean;
    supportsFiltersInBinary?: boolean;
    supportsOptOutput?: boolean;
    supportsVerboseAsm?: boolean;
    supportsStackUsageOutput?: boolean;
    supportsPpView?: boolean;
    supportsAstView?: boolean;
    supportsIrView?: boolean;
    supportsIrViewOptToggleOption?: boolean;
    supportsClangirView?: boolean;
    supportsRustMirView?: boolean;
    supportsRustMacroExpView?: boolean;
    supportsRustHirView?: boolean;
    supportsHaskellCoreView?: boolean;
    supportsHaskellStgView?: boolean;
    supportsHaskellCmmView?: boolean;
    supportsMachIrView?: boolean;
    supportsLeanCView?: boolean;
    supportsJvmBytecodeView?: boolean;
    supportsClojureMacroExpView?: boolean;
    supportsYulView?: boolean;
    supportsCfg?: boolean;
    supportsGnatDebugViews?: boolean;
    supportsLibraryCodeFilter?: boolean;
    // Whether the compiler colours its output differently when asked for colours that suit a dark background. Only
    // these compilers cache a compilation separately for light and dark themes.
    supportsDarkBackgroundColours?: boolean;
    // Whether the compiler natively supports emitting SARIF 2.1.0 diagnostics (e.g. GCC/Clang -fdiagnostics-format=sarif*).
    supportsSarif?: boolean;
    // Optional VS Code-compatible diagnostic problem matcher(s) declared in .properties.
    problemMatcher?: ProblemMatcherConfig;
    supportsMarch?: boolean;
    supportsTarget?: boolean;
    supportsTargetIs?: boolean;
    supportsHyphenTarget?: boolean;
    executionWrapper: string;
    executionWrapperArgs: string[];
    postProcess: string[];
    lang: LanguageKey;
    group: string;
    groupName: string;
    includeFlag: string;
    includePath: string;
    linkFlag: string;
    rpathFlag: string;
    libpathFlag: string;
    libPath: string[];
    ldPath: string[];
    extraPath: string[];
    // [env, setting][]
    envVars: [string, string][];
    notification: string;
    isSemVer: boolean;
    semver: string;
    isNightly: boolean;
    releaseTrack: ReleaseTrack;
    libsArr: Library['id'][];
    tools: Record<ToolInfo['id'], Tool>;
    unwiseOptions: string[];
    hidden: boolean;
    skipExeCheck: boolean;
    buildenvsetup?: {
        id: string;
        props: (name: string, def?: any) => any;
    };
    license?: {
        link?: string;
        name?: string;
        preamble?: string;
        invasive?: boolean;
    };
    remote?: Remote;
    possibleOverrides?: AllCompilerOverrideOptions;
    possibleRuntimeTools?: PossibleRuntimeTools;
    disabledFilters: string[];
    optArg?: string;
    stackUsageArg?: string;
    externalparser: {
        id: string;
        exe: string;
        args: string;
    };
    removeEmptyGccDump?: boolean;
    irArg?: string[];
    minIrArgs?: string[];
    optPipeline?: OptPipelineOptions & {
        arg?: string[];
        moduleScopeArg?: string[];
        noDiscardValueNamesArg?: string[];
    };
    rustMirOptPipeline?: OptPipelineOptions;
    cachedPossibleArguments?: any;
    cachedMachTargets?: MachTarget[];
    nvdisasm?: string;
    tileirdisasm?: string;
    ptxas?: string;
    mtime?: any;
    $order: number;
};

type OptPipelineOptions = {
    groupName?: string;
    supportedOptions?: string[];
    supportedFilters?: string[];
    monacoLanguage?: string;
    initialOptionsState?: Record<string, boolean>;
    initialFiltersState?: Record<string, boolean>;
};

/** One platform tuple a Mach compiler supports, keyed by the name a user passes to `--target`. */
export type MachTarget = {
    name: string;
    platform: string;
    sys: string;
    arch: string;
    abi: string;
    defaultAbi?: boolean;
    isa?: string;
    kind?: 'module';
    /** Whether the compiler writes an assembly listing for the target. The asm view of one without is its objects. */
    listing: boolean;
};

// Compiler information collected by the compiler-finder
export type PreliminaryCompilerInfo = Omit<CompilerInfo, 'version' | 'fullVersion' | 'baseName' | 'disabledFilters'> & {
    version?: string;
};

/** Whether a compiler can hand on its output to another, with some options or any. */
export function canHandOn(compiler: Pick<CompilerInfo, 'handoffLanguage' | 'handoffFromOptions'>): boolean {
    return !!compiler.handoffLanguage || !!compiler.handoffFromOptions;
}
