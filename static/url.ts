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

import lzstring from 'lz-string';
import _ from 'underscore';

import * as urlSerialization from '../shared/url-serialization.js';
import {GoldenLayoutConfig, ItemConfig, isLayoutItem} from './components.interfaces.js';
import * as Components from './components.js';

const ITEM_TYPES = new Set(['row', 'column', 'stack', 'component']);

// Component state fields CE has only ever written as lists. Hand-written links sometimes give `()`, which is rison for
// an empty object, where `!()` was meant.
const LIST_STATE_FIELDS = ['libs', 'overrides', 'runtimeTools'];

function isPlainObject(value: unknown): value is Record<string, unknown> {
    return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function hasListsWhereExpected(componentState: unknown): boolean {
    if (!isPlainObject(componentState)) return true;
    return LIST_STATE_FIELDS.every(field => componentState[field] == null || Array.isArray(componentState[field]));
}

// Storage is only ever written by layout.toConfig(), which gives every row, column and stack its content. Links shared
// before compiler-explorer/golden-layout#22 can lack it, and removeEmptyLayoutItems drops those items before loading.
function isValidItemConfig(item: unknown, layoutItemsNeedContent: boolean): boolean {
    if (!isPlainObject(item)) return false;
    if (typeof item.type !== 'string' || !ITEM_TYPES.has(item.type)) return false;
    if (item.type === 'component' && typeof item.componentName !== 'string') return false;
    if (item.type === 'component' && !hasListsWhereExpected(item.componentState)) return false;
    if (item.content === undefined) return item.type === 'component' || !layoutItemsNeedContent;
    return Array.isArray(item.content) && item.content.every(child => isValidItemConfig(child, layoutItemsNeedContent));
}

function isValidUrlLayout(config: unknown): boolean {
    if (!isPlainObject(config)) return false;
    if (config.content === undefined) return true;
    return Array.isArray(config.content) && config.content.every(item => isValidItemConfig(item, false));
}

/**
 * Parses a layout previously saved to local/session storage. Storage contents are untrusted: they may have been
 * truncated, edited by hand, or written by an older version of the site, so anything that doesn't look like a
 * GoldenLayout config yields null instead of throwing.
 */
export function parseSavedLayoutState(savedState: string): GoldenLayoutConfig | null {
    let parsed: unknown;
    try {
        parsed = JSON.parse(savedState);
    } catch {
        return null;
    }
    if (!isPlainObject(parsed) || !Array.isArray(parsed.content)) return null;
    if (!parsed.content.every(item => isValidItemConfig(item, true))) return null;
    return parsed as GoldenLayoutConfig;
}

/**
 * Links shared before compiler-explorer/golden-layout#22 could contain empty panes, this workaround lets them load.
 * Such old layouts could contain a row, column or stack with nothing in it (#6980). Such an item leaves a blank slice
 * of the screen, and if its `content` is missing altogether, dragging a splitter next to it throws.
 * This utility removes those items, and any left empty by their removal; golden-layout scales their siblings up to
 * fill the space.
 */
export function removeEmptyLayoutItems(config: {content?: ItemConfig[]}): void {
    if (!config.content) return;
    for (const item of config.content) {
        if (isLayoutItem(item)) removeEmptyLayoutItems(item);
    }
    config.content = config.content.filter(item => !isLayoutItem(item) || !_.isEmpty(item.content));
}

export function convertOldState(state: any): any {
    const sc = state.compilers[0];
    if (!sc) throw new Error('Unable to determine compiler from old state');
    // TODO: Restrict type once Components has been tsfied
    const content: any[] = [];
    let source;
    if (sc.sourcez) {
        source = lzstring.decompressFromBase64(sc.sourcez);
    } else {
        source = sc.source;
    }
    const options = {
        compileOnChange: true,
        colouriseAsm: state.filterAsm.colouriseAsm,
    };
    const filters = _.clone(state.filterAsm);
    delete filters.colouriseAsm;
    // TODO(junlarsen): find the missing language field here
    // @ts-expect-error: this is missing the language field, which was never noticed because the import was untyped
    content.push(Components.getEditorWith(1, source, options));
    content.push(Components.getCompilerWith(1, filters, sc.options, sc.compiler));
    return {version: 4, content: [{type: 'row', content: content}]};
}

export function loadState(state: any): any {
    if (!state || state.version === undefined) return false;
    switch (state.version) {
        case 1:
            state.filterAsm = {};
            state.version = 2;
        /* falls through */
        case 2:
            state.compilers = [state];
            state.version = 3;
        /* falls through */
        case 3:
            state = convertOldState(state);
            break; // no fall through
        case 4:
            state = urlSerialization.unminifyConfig(state);
            break;
        default:
            throw new Error("Invalid version '" + state.version + "'");
    }
    return state;
}

/**
 * Throws if the URL can't be decoded, or decodes to something GoldenLayout couldn't build a layout from: callers treat
 * both as a bad link.
 */
export function deserialiseState(stateText: string): any {
    let state;
    let exception;
    try {
        state = urlSerialization.unrisonify(stateText);
        if (state?.z) {
            const data = lzstring.decompressFromBase64(state.z);
            // If lzstring fails to decompress this it'll return an empty string rather than throwing an error
            if (data === '') {
                throw new Error('lzstring decompress error, url is corrupted');
            }
            state = urlSerialization.unrisonify(data);
        }
    } catch (ex) {
        exception = ex;
    }

    // This handles prehistoric urls, assumes rison fails with an error
    if (!state) {
        try {
            state = JSON.parse(decodeURIComponent(stateText));
            exception = null;
        } catch (ex) {
            if (!exception) exception = ex;
        }
    }
    if (exception) throw exception;
    const config = loadState(state);
    if (config && !isValidUrlLayout(config)) throw new Error('URL state is not a valid layout');
    return config;
}
