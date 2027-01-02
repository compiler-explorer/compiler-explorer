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

import {afterEach, beforeEach, describe, expect, it, vi} from 'vitest';

import {trackDevicePixel} from '../device-pixel.js';

describe('trackDevicePixel', () => {
    const queries = new Map<string, EventTarget>();
    const onChange = vi.fn();

    function changeRatioTo(ratio: number) {
        vi.stubGlobal('devicePixelRatio', ratio);
    }

    function notify(query: string) {
        queries.get(query)!.dispatchEvent(new Event('change'));
    }

    function devicePixel() {
        return document.documentElement.style.getPropertyValue('--device-pixel');
    }

    beforeEach(() => {
        queries.clear();
        onChange.mockReset();
        vi.spyOn(window, 'matchMedia').mockImplementation(text => {
            const query = queries.get(text) ?? new EventTarget();
            queries.set(text, query);
            return query as MediaQueryList;
        });
        changeRatioTo(2);
        vi.spyOn(window, 'addEventListener');
        trackDevicePixel(onChange);
    });

    afterEach(() => {
        for (const [type, listener] of vi.mocked(window.addEventListener).mock.calls) {
            window.removeEventListener(type, listener);
        }
        vi.unstubAllGlobals();
        vi.restoreAllMocks();
        document.documentElement.style.removeProperty('--device-pixel');
    });

    it('sets the size of a device pixel', () => {
        expect(devicePixel()).toBe('0.5px');
        expect(onChange).not.toHaveBeenCalled();
    });

    it('follows each change of the ratio, such as moving to another screen and back', () => {
        const seen: string[] = [];
        onChange.mockImplementation(() => seen.push(devicePixel()));
        changeRatioTo(1.25);
        notify('(resolution: 2dppx)');
        changeRatioTo(2);
        notify('(resolution: 1.25dppx)');
        changeRatioTo(1.25);
        notify('(resolution: 2dppx)');
        expect(seen).toEqual(['0.8px', '0.5px', '0.8px']);
    });

    it('has followed a zoom by the time that others learn of the resize', () => {
        const seen: string[] = [];
        const measure = () => seen.push(devicePixel());
        window.addEventListener('resize', measure);
        for (const ratio of [2.5, 1.25]) {
            changeRatioTo(ratio);
            window.dispatchEvent(new Event('resize'));
        }
        window.removeEventListener('resize', measure);
        expect(seen).toEqual(['0.4px', '0.8px']);
    });

    it('still follows a change after printing, which changes the resolution but not the ratio', () => {
        notify('(resolution: 2dppx)');
        expect(devicePixel()).toBe('0.5px');
        expect(onChange).not.toHaveBeenCalled();

        changeRatioTo(1.25);
        notify('(resolution: 2dppx)');
        expect(devicePixel()).toBe('0.8px');
    });
});
