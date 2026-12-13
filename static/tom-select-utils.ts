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

import TomSelect from 'tom-select';
import type {TomClearFilter, TomOption} from 'tom-select/dist/esm/types/core.js';

/**
 * Replace a picker's entire option set and repaint the drop-down.
 *
 * `clearOptions()` and `addOption()` only mark the rendered content stale; neither they nor
 * a later `open()` repaint it. Only tom-select's focus and input handlers call
 * `refreshOptions()`, so a drop-down that is open, or that is reopened without first losing
 * focus, keeps showing the previous option list until something forces a re-render.
 *
 * `refreshOptions(false)` is what forces it: tom-select gates both its open and its close
 * branch on that argument, so passing `false` re-renders the list while leaving the
 * drop-down's open/closed state alone.
 *
 * @param picker the tom-select instance to update
 * @param options the new option set
 * @param clearFilter passed through to `clearOptions()`. Return true to keep an option.
 *   Pass `() => false` to drop every option, including those belonging to the current
 *   selection, which tom-select's default filter would otherwise keep.
 */
export function replaceOptions(picker: TomSelect, options: TomOption[], clearFilter?: TomClearFilter): void {
    picker.clearOptions(clearFilter);
    picker.addOptions(options);
    picker.refreshOptions(false);
    highlightBestMatch(picker);
}

/**
 * Make a search highlight its best match, so that typing part of a name and pressing Enter picks it.
 *
 * While the current selection still matches the search, tom-select keeps it highlighted, so Enter
 * just reselects it: with C++ selected, typing "C" and pressing Enter leaves C++ selected. This
 * highlights the shown option with the highest search score instead. It goes by score rather than
 * by position because some pickers (the compiler picker, for one) list options by group and their
 * own order ahead of score. Ties go to the option shown first.
 *
 * tom-select waits `refreshThrottle` (300ms by default) after a keystroke before it refreshes the
 * list, so an Enter typed straight after the query would still pick the old highlight. Enter
 * therefore refreshes the list first when it is behind the query.
 *
 * @param picker the tom-select instance to update
 */
export function highlightBestMatchOnSearch(picker: TomSelect): void {
    picker.on('type', () => highlightBestMatch(picker));
    picker.focus_node.addEventListener(
        'keydown',
        (event: KeyboardEvent) => {
            if (event.key !== 'Enter' || !picker.isOpen || picker.inputValue() === picker.currentResults?.query) return;
            picker.refreshOptions(false);
            highlightBestMatch(picker);
        },
        {capture: true},
    );
}

/**
 * Highlight the shown option with the highest score for the current search, if there is a search.
 *
 * `replaceOptions` calls this too, since repainting the list resets the highlight.
 */
export function highlightBestMatch(picker: TomSelect): void {
    if (!picker.inputValue() || !picker.currentResults) return;
    const scores = new Map(picker.currentResults.items.map(item => [String(item.id), item.score]));
    let best: HTMLElement | undefined;
    let bestScore = Number.NEGATIVE_INFINITY;
    for (const option of picker.selectable()) {
        const score = scores.get((option as HTMLElement).dataset.value ?? '') ?? Number.NEGATIVE_INFINITY;
        if (score > bestScore) {
            best = option as HTMLElement;
            bestScore = score;
        }
    }
    if (best) picker.setActiveOption(best);
}
