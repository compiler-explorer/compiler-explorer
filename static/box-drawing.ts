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

// Draws the box drawing and block element characters in output (U+2500 to U+259F) in place of the font's glyphs for
// them. A font draws them to fit its own line height, and often lacks some, so glyphs don't meet from row to row or
// match each other. As terminals do, this fills the whole of each character's cell and puts every edge on a whole
// device pixel, so that a line runs on into the next cell.
//
// The character stays in the page as text, for copying, and is hidden behind the drawing. The positions
// that drawings use, such as `--x-light-start`, are set in box-drawing.css.

// The positions of lines (in box-drawing.css), how they join in the middle of a cell (`lineEnd` and `lineAreas`) and
// the gaps in dashed lines (`fillDashes`) are adapted from `linesChar` and `dashHorizontal` in Ghostty
// (https://github.com/ghostty-org/ghostty), which has this licence:
//
// MIT License
//
// Copyright (c) 2024 Mitchell Hashimoto, Ghostty contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

const firstCharacter = 0x2500;
const firstBlockElement = 0x2580;
const lastCharacter = 0x259f;

const none = 0;
const heavy = 2;
const double = 3;

// The weights of the lines from the middle of each character from U+2500 to the top, right, bottom and left of its
// cell, with 1 for a light line. Dashed lines and rounded corners have the lines they are variants of, and diagonals
// have none.
const lines = (
    '0101 0202 1010 2020 0101 0202 1010 2020 0101 0202 1010 2020 0110 0210 0120 0220 ' +
    '0011 0012 0021 0022 1100 1200 2100 2200 1001 1002 2001 2002 1110 1210 2110 1120 ' +
    '2120 2210 1220 2220 1011 1012 2011 1021 2021 2012 1022 2022 0111 0112 0211 0212 ' +
    '0121 0122 0221 0222 1101 1102 1201 1202 2101 2102 2201 2202 1111 1112 1211 1212 ' +
    '2111 1121 2121 2112 2211 1122 1221 2212 1222 2122 2221 2222 0101 0202 1010 2020 ' +
    '0303 3030 0310 0130 0330 0013 0031 0033 1300 3100 3300 1003 3001 3003 1310 3130 ' +
    '3330 1013 3031 3033 0313 0131 0333 1303 3101 3303 1313 3131 3333 0110 0011 1001 ' +
    '1100 0000 0000 0000 0001 1000 0100 0010 0002 2000 0200 0020 0201 1020 0102 2010'
)
    .split(' ')
    .map(weights => [...weights].map(Number));

/** An area of a cell: the positions of its left, top, right and bottom. */
type Area = [left: string, top: string, right: string, bottom: string];

/**
 * How far a line from the edge of the cell goes past the lines that cross it: across them where it has to form a corner
 * or carry on, but only up to them where going further would show, as in the gap of a double line.
 */
function lineEnd(axis: 'x' | 'y', from: 'start' | 'end', weight: number, opposite: number, crossing: number[]): string {
    const far = from === 'start' ? 'end' : 'start';
    if (crossing.includes(heavy)) return `${axis}-heavy-${far}`;
    if (crossing[0] !== crossing[1] || weight === opposite) {
        return `${axis}-${crossing.includes(double) ? 'double' : 'light'}-${far}`;
    }
    return `${axis}-light-${crossing[0] === none ? far : from}`;
}

/** The areas that make up the lines of a character from U+2500. */
function lineAreas(codePoint: number): Area[] {
    const [up, right, down, left] = lines[codePoint - firstCharacter];
    const areas: Area[] = [];

    // `before` and `after` are the crossing lines on the side of a double line's first and second stroke.
    function addLine(
        axis: 'x' | 'y',
        from: 'start' | 'end',
        weight: number,
        opposite: number,
        before: number,
        after: number,
    ) {
        if (weight === none) return;
        const across = axis === 'x' ? 'y' : 'x';
        const end = lineEnd(axis, from, weight, opposite, [before, after]);

        function addStroke(start: string, finish: string, strokeEnd: string) {
            const [first, last] = from === 'start' ? [`${axis}-start`, strokeEnd] : [strokeEnd, `${axis}-end`];
            areas.push(axis === 'x' ? [first, start, last, finish] : [start, first, finish, last]);
        }

        if (weight === double) {
            // Two double lines meet stroke to stroke, leaving the gaps between their strokes joined up.
            const inner = `${axis}-light-${from}`;
            addStroke(`${across}-double-start`, `${across}-light-start`, before === double ? inner : end);
            addStroke(`${across}-light-end`, `${across}-double-end`, after === double ? inner : end);
        } else {
            const name = weight === heavy ? 'heavy' : 'light';
            addStroke(`${across}-${name}-start`, `${across}-${name}-end`, end);
        }
    }

    addLine('y', 'start', up, down, left, right);
    addLine('x', 'end', right, left, up, down);
    addLine('y', 'end', down, up, left, right);
    addLine('x', 'start', left, right, up, down);
    return areas;
}

/** The areas that make up a block element, other than the shades. */
function blockAreas(codePoint: number): Area[] {
    const lower = (eighths: number): Area => ['x-start', `y-eighth-${8 - eighths}`, 'x-end', 'y-end'];
    const leftmost = (eighths: number): Area => ['x-start', 'y-start', `x-eighth-${eighths}`, 'y-end'];
    if (codePoint === 0x2580) return [['x-start', 'y-start', 'x-end', 'y-eighth-4']];
    if (codePoint < 0x2588) return [lower(codePoint - 0x2580)];
    if (codePoint === 0x2588) return [['x-start', 'y-start', 'x-end', 'y-end']];
    if (codePoint < 0x2590) return [leftmost(0x2590 - codePoint)];
    if (codePoint === 0x2590) return [['x-eighth-4', 'y-start', 'x-end', 'y-end']];
    if (codePoint === 0x2594) return [['x-start', 'y-start', 'x-end', 'y-eighth-1']];
    if (codePoint === 0x2595) return [['x-eighth-7', 'y-start', 'x-end', 'y-end']];

    const upperLeft: Area = ['x-start', 'y-start', 'x-eighth-4', 'y-eighth-4'];
    const upperRight: Area = ['x-eighth-4', 'y-start', 'x-end', 'y-eighth-4'];
    const lowerLeft: Area = ['x-start', 'y-eighth-4', 'x-eighth-4', 'y-end'];
    const lowerRight: Area = ['x-eighth-4', 'y-eighth-4', 'x-end', 'y-end'];
    return [
        [lowerLeft],
        [lowerRight],
        [upperLeft],
        [upperLeft, lowerLeft, lowerRight],
        [upperLeft, lowerRight],
        [upperLeft, upperRight, lowerLeft],
        [upperLeft, upperRight, lowerRight],
        [upperRight],
        [upperRight, lowerLeft],
        [upperRight, lowerLeft, lowerRight],
    ][codePoint - 0x2596];
}

function fill(left: string, top: string, width: string, height: string): string {
    return `linear-gradient(currentcolor 0 0) ${left} ${top} / ${width} ${height} no-repeat`;
}

function fillAreas(areas: Area[]): string {
    const position = (name: string) => `var(--${name})`;
    const distance = (from: string, to: string) => `calc(${position(to)} - ${position(from)})`;
    return areas
        .map(([left, top, right, bottom]) =>
            fill(position(left), position(top), distance(left, right), distance(top, bottom)),
        )
        .join(', ');
}

/** A line of dashes with half a gap at each end of the cell, so that the dashes carry on evenly into the next one. */
function fillDashes(count: number, [up, right]: number[]): string {
    const isVertical = up !== none;
    const [axis, across] = isVertical ? ['y', 'x'] : ['x', 'y'];
    const weight = (up || right) === heavy ? 'heavy' : 'light';
    const thickness = `calc(var(--${across}-${weight}-end) - var(--${across}-${weight}-start))`;
    const toPixel = (length: string) => `round(down, ${length} + var(--tolerance), var(--device-pixel))`;
    // Without room for whole pixels this is 0, which leaves a solid line.
    const gap = toPixel(`min(var(--${axis}-end) / ${2 * count}, 2 * var(--stroke))`);
    const dashes: string[] = [];
    for (let i = 0; i < count; i++) {
        const start = toPixel(`var(--${axis}-end) * ${i} / ${count}`);
        const next = toPixel(`var(--${axis}-end) * ${i + 1} / ${count}`);
        const position = `calc(${start} + ${toPixel(`${gap} / 2`)})`;
        const length = `calc(${next} - ${start} - ${gap})`;
        dashes.push(
            isVertical
                ? fill(`var(--${across}-${weight}-start)`, position, thickness, length)
                : fill(position, `var(--${across}-${weight}-start)`, length, thickness),
        );
    }
    return dashes.join(', ');
}

/** The size and place of a drawing with its sides this far inside those of the cell. */
function inset(top: string, right: string, bottom: string, left: string): string {
    return (
        `width: calc(var(--x-end) - ${left} - ${right}); height: calc(var(--y-end) - ${top} - ${bottom}); ` +
        `margin: ${top} ${right} 0 calc(${left} - var(--x-end))`
    );
}

function fillDiagonal(towards: 'top left' | 'top right'): string {
    const edge = (side: '-' | '+', softness: '-' | '+') =>
        `calc(50% ${side} var(--stroke) / 2 ${softness} var(--device-pixel) / 2)`;
    return (
        `linear-gradient(to ${towards}, transparent ${edge('-', '-')}, currentcolor ${edge('-', '+')} ` +
        `${edge('+', '-')}, transparent ${edge('+', '+')})`
    );
}

/**
 * Lines from corner to corner. They go on past the sides of the cell, as half of the width of their ends is there. A
 * gradient three cells wide and high has the same slope as one that fills the cell.
 */
function fillDiagonals(...towards: ('top left' | 'top right')[]): string {
    const fills = towards.map(
        corner => `${fillDiagonal(corner)} center / calc(3 * var(--x-end)) calc(3 * var(--y-end)) no-repeat`,
    );
    const past = 'calc(-1 * var(--stroke))';
    return `${inset('0px', past, '0px', past)}; background: ${fills.join(', ')}`;
}

/** A quarter circle, with ends that run straight on to the edges of the cell. */
function roundedCorner([up, right]: number[]): string {
    const vertical = up === none ? 'top' : 'bottom';
    const horizontal = right === none ? 'right' : 'left';
    // Firefox draws the ends of a border faintly, so they go a pixel past the edges of the cell.
    const past = 'calc(-1 * var(--device-pixel))';
    const top = up === none ? 'var(--y-light-start)' : past;
    const bottom = up === none ? past : 'calc(var(--y-end) - var(--y-light-end))';
    const left = right === none ? past : 'var(--x-light-start)';
    const rightInset = right === none ? 'calc(var(--x-end) - var(--x-light-end))' : past;
    return (
        `${inset(top, rightInset, bottom, left)}; ` +
        `border-${vertical}: var(--stroke) solid; border-${horizontal}: var(--stroke) solid; ` +
        `border-${vertical}-${horizontal}-radius: calc(min(var(--x-light-start), var(--y-light-start)) + var(--stroke))`
    );
}

function dashCount(codePoint: number): number {
    if (codePoint >= 0x2504 && codePoint <= 0x2507) return 3;
    if (codePoint >= 0x2508 && codePoint <= 0x250b) return 4;
    if (codePoint >= 0x254c && codePoint <= 0x254f) return 2;
    return 0;
}

function drawingFor(codePoint: number): string {
    const weights = lines[codePoint - firstCharacter];
    if (codePoint >= 0x256d && codePoint <= 0x2570) return roundedCorner(weights);
    if (codePoint === 0x2571) return fillDiagonals('top left');
    if (codePoint === 0x2572) return fillDiagonals('top right');
    if (codePoint === 0x2573) return fillDiagonals('top left', 'top right');
    if (codePoint >= 0x2591 && codePoint <= 0x2593) {
        // The Dark Reader extension works out a `color-mix` without a variable by itself, and gets another colour.
        const shade = `${(codePoint - 0x2590) * 25}%`;
        return `--shade: ${shade}; background: color-mix(in srgb, currentcolor var(--shade), transparent)`;
    }
    if (codePoint >= firstBlockElement) return `background: ${fillAreas(blockAreas(codePoint))}`;
    const dashes = dashCount(codePoint);
    return `background: ${dashes > 0 ? fillDashes(dashes, weights) : fillAreas(lineAreas(codePoint))}`;
}

function classFor(codePoint: number): string {
    return `box-${codePoint.toString(16)}`;
}

/** The style rules for the drawing of each character. */
export function boxDrawingStyles(): string {
    const rules: string[] = [];
    for (let codePoint = firstCharacter; codePoint <= lastCharacter; codePoint++) {
        rules.push(`.${classFor(codePoint)}::after { ${drawingFor(codePoint)}; }`);
    }
    return rules.join('\n');
}

export function addBoxDrawingStyles() {
    const sheet = new CSSStyleSheet();
    sheet.replaceSync(boxDrawingStyles());
    document.adoptedStyleSheets.push(sheet);
}

/** Marks up the characters to draw in some text, which may already have its HTML special characters escaped. */
export function markUpBoxDrawing(text: string): string {
    return text.replace(
        /[\u2500-\u259f]/g,
        character => `<span class="box-drawing ${classFor(character.charCodeAt(0))}">${character}</span>`,
    );
}
