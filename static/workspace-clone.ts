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

import cloneDeep from 'lodash.clonedeep';

import {
    AnyComponentConfig,
    BENCHMARK_COMPONENT_NAME,
    COMPILER_COMPONENT_NAME,
    DERIVED_EDITOR_COMPONENT_NAME,
    DIFF_VIEW_COMPONENT_NAME,
    EDITOR_COMPONENT_NAME,
    EXECUTOR_COMPONENT_NAME,
    ItemConfig,
    isComponentConfig,
    OUTPUT_COMPONENT_NAME,
    TOOL_COMPONENT_NAME,
    TOOL_INPUT_VIEW_COMPONENT_NAME,
    TREE_COMPONENT_NAME,
} from './components.interfaces.js';

export type CloneIdAllocators = {
    nextEditorId: () => number;
    nextCompilerId: () => number;
    nextExecutorId: () => number;
};

type RawState = Record<string, unknown>;

const EDITOR_COMPONENTS = new Set<string>([EDITOR_COMPONENT_NAME, DERIVED_EDITOR_COMPONENT_NAME]);
const EXECUTOR_COMPONENTS = new Set<string>([EXECUTOR_COMPONENT_NAME, BENCHMARK_COMPONENT_NAME]);

function collectComponents(items: ItemConfig[], result: AnyComponentConfig[] = []): AnyComponentConfig[] {
    for (const item of items) {
        if ((item as {id?: unknown}).id === '__glMaximised') {
            delete (item as {id?: unknown}).id;
        }
        if (isComponentConfig(item)) {
            delete item.title;
            result.push(item);
        } else if (Array.isArray(item.content)) {
            collectComponents(item.content, result);
        }
    }
    return result;
}

export function hasTreeComponent(items: ItemConfig[]): boolean {
    for (const item of items) {
        if (isComponentConfig(item)) {
            if (item.componentName === TREE_COMPONENT_NAME) return true;
        } else if (Array.isArray(item.content) && hasTreeComponent(item.content)) {
            return true;
        }
    }
    return false;
}

function remapId(value: unknown, map: Map<number, number>): unknown {
    if (typeof value !== 'number') return value;
    return map.get(value) ?? value;
}

function remapDiffTarget(
    target: unknown,
    compilerIdMap: Map<number, number>,
    executorIdMap: Map<number, number>,
    editorIdMap: Map<number, number>,
): unknown {
    if (typeof target === 'number') {
        return compilerIdMap.get(target) ?? target;
    }
    if (typeof target !== 'string') {
        return target;
    }
    const execMatch = /^(\d+)_exec$/.exec(target);
    if (execMatch) {
        const oldExecId = Number.parseInt(execMatch[1], 10);
        const mapped = executorIdMap.get(oldExecId);
        return mapped !== undefined ? `${mapped}_exec` : target;
    }
    const sourceMatch = /^source_(\d+)$/.exec(target);
    if (sourceMatch) {
        const oldEditorId = Number.parseInt(sourceMatch[1], 10);
        const mapped = editorIdMap.get(oldEditorId);
        return mapped !== undefined ? `source_${mapped}` : target;
    }
    if (/^\d+$/.test(target)) {
        const mapped = compilerIdMap.get(Number.parseInt(target, 10));
        return mapped !== undefined ? String(mapped) : target;
    }
    return target;
}

/**
 * Deep-clone GoldenLayout items for duplicating an entire workspace inside the same tab, allocating fresh editor,
 * compiler, and executor IDs and rewriting every cross-pane reference in two passes so pane ordering never matters.
 */
export function cloneWorkspaceContent(items: ItemConfig[], allocators: CloneIdAllocators): ItemConfig[] {
    const cloned = cloneDeep(items);
    const components = collectComponents(cloned);

    const editorIdMap = new Map<number, number>();
    const compilerIdMap = new Map<number, number>();
    const executorIdMap = new Map<number, number>();
    const assignedPrimaryIds = new Map<AnyComponentConfig, number>();

    // Pass 1: allocate fresh IDs for every primary owner before rewriting cross-pane links.
    for (const component of components) {
        const state = (component.componentState ??= {}) as RawState;
        if (EDITOR_COMPONENTS.has(component.componentName)) {
            const newId = allocators.nextEditorId();
            if (typeof state.id === 'number') editorIdMap.set(state.id, newId);
            assignedPrimaryIds.set(component, newId);
        } else if (component.componentName === COMPILER_COMPONENT_NAME) {
            const newId = allocators.nextCompilerId();
            if (typeof state.id === 'number') compilerIdMap.set(state.id, newId);
            assignedPrimaryIds.set(component, newId);
        } else if (EXECUTOR_COMPONENTS.has(component.componentName)) {
            const newId = allocators.nextExecutorId();
            if (typeof state.id === 'number') executorIdMap.set(state.id, newId);
            assignedPrimaryIds.set(component, newId);
        }
    }

    // Pass 2: rewrite primary IDs and all references across editors, compilers, executors, outputs, tools, and diffs.
    for (const component of components) {
        const state = component.componentState as RawState;
        const assignedId = assignedPrimaryIds.get(component);

        if (assignedId !== undefined) {
            state.id = assignedId;
            if (
                component.componentName === COMPILER_COMPONENT_NAME ||
                EXECUTOR_COMPONENTS.has(component.componentName)
            ) {
                state.source = remapId(state.source, editorIdMap);
                if ('editorid' in state) {
                    state.editorid = remapId(state.editorid, editorIdMap);
                }
            } else if (component.componentName === DERIVED_EDITOR_COMPONENT_NAME) {
                const upstream = state.upstream as {compiler?: unknown} | undefined;
                if (upstream && typeof upstream === 'object' && 'compiler' in upstream) {
                    upstream.compiler = remapId(upstream.compiler, compilerIdMap);
                }
            }
            continue;
        }

        if (component.componentName === DIFF_VIEW_COMPONENT_NAME) {
            if ('lhs' in state) {
                state.lhs = remapDiffTarget(state.lhs, compilerIdMap, executorIdMap, editorIdMap);
            }
            if ('rhs' in state) {
                state.rhs = remapDiffTarget(state.rhs, compilerIdMap, executorIdMap, editorIdMap);
            }
        } else if (component.componentName === TOOL_INPUT_VIEW_COMPONENT_NAME) {
            if ('compilerId' in state) {
                state.compilerId = remapId(state.compilerId, compilerIdMap);
            }
        } else if (
            component.componentName === OUTPUT_COMPONENT_NAME ||
            component.componentName === TOOL_COMPONENT_NAME
        ) {
            // Historical states may carry numeric compiler/editor aliases rather than id/editorid.
            if (typeof state.compiler === 'number') {
                state.compiler = remapId(state.compiler, compilerIdMap);
            }
            if (typeof state.editor === 'number') {
                state.editor = remapId(state.editor, editorIdMap);
            }
        }

        if ('id' in state) {
            state.id = remapId(state.id, compilerIdMap);
        }
        if ('editorid' in state) {
            state.editorid = remapId(state.editorid, editorIdMap);
        }
    }

    return cloned;
}
