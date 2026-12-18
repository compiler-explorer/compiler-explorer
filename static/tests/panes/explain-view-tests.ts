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

import $ from 'jquery';
import {afterEach, describe, expect, it, vi} from 'vitest';

import {ExplainView} from '../../panes/explain-view.js';

describe('ExplainView options', () => {
    afterEach(() => {
        vi.unstubAllGlobals();
    });

    it('does not fetch anything when no endpoint is configured', async () => {
        const fetch = vi.fn();
        vi.stubGlobal('fetch', fetch);
        const view = Object.create(ExplainView.prototype) as ExplainView;
        const showExplainUnavailable = vi.fn();
        Object.assign(view, {explainApiEndpoint: '', isInitializing: true, showExplainUnavailable});

        await (view as any).initializeOptions();

        expect(fetch).not.toHaveBeenCalled();
        expect(showExplainUnavailable).toHaveBeenCalledOnce();
        expect((view as any).isInitializing).toBe(false);
    });

    it('ignores compilation results when no endpoint is configured', () => {
        const view = Object.create(ExplainView.prototype) as ExplainView;
        const showConsentUI = vi.fn();
        const contentElement = $('<div>').text('unavailable');
        Object.assign(view, {explainApiEndpoint: '', isInitializing: false, showConsentUI, contentElement});

        (view as any).handleCompilationResult({code: 0}, 'int main() {}');

        expect(showConsentUI).not.toHaveBeenCalled();
        expect(contentElement.text()).toBe('unavailable');
    });
});

describe('ExplainView explanation requests', () => {
    it('keeps the newest explanation when an older request finishes last', async () => {
        const view = Object.create(ExplainView.prototype) as ExplainView;
        const contentElement = $('<div>');
        let audience = 'first';
        const responses: Record<string, (value: unknown) => void> = {};
        Object.assign(view, {
            contentElement,
            explanationGeneration: 0,
            getExplainContext: () => ({
                lastResult: {code: 0, asm: []},
                source: 'int main() {}',
                compiler: {lang: 'c++', name: 'gcc'},
                selectedAudience: audience,
                selectedExplanation: 'assembly',
                explainApiEndpoint: 'https://example.com',
                consentGiven: true,
                availableOptions: {},
            }),
            fetchFromAPI: (payload: {audience: string}) =>
                new Promise(resolve => {
                    responses[payload.audience] = resolve;
                }),
            showLoading: vi.fn(),
            hideLoading: vi.fn(),
            showSuccess: vi.fn(),
            showError: vi.fn(),
            showBottomBar: vi.fn(),
            renderMarkdown: (markdown: string) => contentElement.text(markdown),
        });
        (ExplainView as any).cache = new Map();

        const first = (view as any).fetchExplanation();
        audience = 'second';
        const second = (view as any).fetchExplanation();
        responses.second({status: 'success', explanation: 'newer'});
        await second;
        responses.first({status: 'success', explanation: 'older'});
        await first;

        expect(contentElement.text()).toBe('newer');
    });
});
