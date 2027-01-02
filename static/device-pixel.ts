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

function setDevicePixel() {
    document.documentElement.style.setProperty('--device-pixel', `${1 / window.devicePixelRatio}px`);
}

function followRatio(onChange: () => void) {
    setDevicePixel();
    const ratio = window.devicePixelRatio;
    // A query can't ask for any change of the ratio, only for a change from this one.
    const query = window.matchMedia(`(resolution: ${ratio}dppx)`);
    query.addEventListener(
        'change',
        () => {
            followRatio(onChange);
            // Printing changes the resolution, but not the ratio.
            if (window.devicePixelRatio !== ratio) onChange();
        },
        {once: true},
    );
}

/**
 * Keeps `--device-pixel` on the page root at the length of one device pixel. CSS has no unit for that, and needs it to
 * round lengths to whole ones. Call this before anything that measures text when the window is resized.
 *
 * A window that moves to a screen of another scale can keep its size, though its text changes width. `onChange` is for
 * telling whatever measures text.
 */
export function trackDevicePixel(onChange: () => void) {
    followRatio(onChange);
    // When the page is zoomed, the window is resized before the query changes. In Safari the query never does.
    window.addEventListener('resize', setDevicePixel);
}
