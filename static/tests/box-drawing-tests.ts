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

import fs from 'node:fs';
import path from 'node:path';

import {describe, expect, it} from 'vitest';

import {boxDrawingStyles, markUpBoxDrawing} from '../box-drawing.js';

/** The size of a cell and of a light line, in device pixels. */
type Cell = {width: number; height: number; stroke: number; lineHeight?: number};
type Side = 'top' | 'right' | 'bottom' | 'left';

const styles = fs.readFileSync(path.join(import.meta.dirname, '../styles/box-drawing.css'), 'utf8');
const properties = Object.fromEntries(
    [...styles.matchAll(/--([\w-]+): (.+);/g)].map(([, name, value]) => [name, value]),
);
const rules = boxDrawingStyles().split('\n');

function ruleFor(character: string): string {
    return rules[character.charCodeAt(0) - 0x2500];
}

/** Works out a CSS length in a cell, in device pixels. */
function evaluate(length: string, cell: Cell): number {
    // As at a scale of 150%.
    const devicePixel = 1 / 1.5;
    const scope = {
        ch: (cell.width - 0.4) * devicePixel,
        em: (cell.stroke / 0.07) * devicePixel,
        // A fraction of a pixel less than the drawing, as when Firefox zooms only text.
        lh: (cell.lineHeight ?? cell.height - 0.9) * devicePixel,
        px: 1,
        calc: (value: number) => value,
        down: Math.floor,
        up: Math.ceil,
        max: Math.max,
        min: Math.min,
        property: (name: string) => (name === 'device-pixel' ? devicePixel : compute(properties[name])),
        round: (...args: [number, number] | [typeof Math.floor, number, number]) => {
            const [strategy, value, step] = args.length === 3 ? args : [Math.round, ...args];
            // As in a browser, a whole or half number of device pixels can come out as slightly less.
            return strategy(value / step - 0.01) * step;
        },
    };
    function compute(css: string): number {
        const expression = css
            .replace(/var\(--([\w-]+)\)/g, (_match, name) => `property('${name}')`)
            .replace(/([\d.]+)(ch|em|lh|px)/g, '($1 * $2)');
        return new Function(...Object.keys(scope), `return ${expression}`)(...Object.values(scope));
    }
    return Number((compute(length) / devicePixel).toFixed(3));
}

/** Splits a CSS value at the spaces outside its brackets. */
function splitValue(value: string): string[] {
    const parts = [''];
    let depth = 0;
    for (const character of value) {
        if (character === '(') depth++;
        if (character === ')') depth--;
        if (character === ' ' && depth === 0) parts.push('');
        else parts[parts.length - 1] += character;
    }
    return parts;
}

/** The rows of a cell with a character drawn from its style rule, with # for each filled pixel. */
function paintCharacter(character: string, cell: Cell): string[] {
    const pixels = Array.from({length: cell.height}, () => new Array(cell.width).fill('.'));
    const [start, ...fills] = ruleFor(character).split('linear-gradient(currentcolor 0 0) ');
    expect(start).toMatch(/^\.box-\w+::after \{ background: $/);
    for (const fill of fills) {
        expect(fill, 'drawn once').toMatch(/ no-repeat(, |; }$)/);
        const [left, top, , width, height] = splitValue(fill).map(value =>
            value.includes('(') ? evaluate(value, cell) : Number.NaN,
        );
        expect(Math.min(width, height), fill).toBeGreaterThan(0);
        for (let y = top; y < top + height; y++) {
            for (let x = left; x < left + width; x++) pixels[y][x] = '#';
        }
    }
    return pixels.map(row => row.join(''));
}

function declarations(character: string): Record<string, string> {
    return Object.fromEntries(
        [...ruleFor(character).matchAll(/([\w-]+): (.+?);/g)].map(([, name, value]) => [name, value]),
    );
}

/** How far the top, right, bottom and left of a drawing are inside those of its cell. */
function insets(character: string, cell: Cell): number[] {
    const {width, height, margin} = declarations(character);
    const [top, right, , marginLeft] = splitValue(margin).map(value => evaluate(value, cell));
    const size = {width: evaluate(width, cell), height: evaluate(height, cell)};
    // Takes up no room beside the text, so that its right side is what aligns with that of the cell.
    expect(marginLeft + size.width + right).toBe(0);
    return [top, right, cell.height - size.height - top, cell.width - size.width - right];
}

function side(rows: string[], which: Side): string {
    if (which === 'top') return rows[0];
    if (which === 'bottom') return rows[rows.length - 1];
    return rows.map(row => row[which === 'left' ? 0 : row.length - 1]).join('');
}

const cells: Cell[] = [
    {width: 7, height: 12, stroke: 1},
    {width: 8, height: 21, stroke: 1},
    {width: 13, height: 31, stroke: 2},
    {width: 17, height: 42, stroke: 2},
    {width: 25, height: 64, stroke: 3},
];

// Each solid character, then its lines to the top, right, bottom and left: a space for none, or the plain line of that
// weight. From the characters' names in Unicode.
const solidLines = (
    '─ ─ ─,━ ━ ━,││ │ ,┃┃ ┃ ,┌ ─│ ,┍ ━│ ,┎ ─┃ ,┏ ━┃ ,┐  │─,┑  │━,┒  ┃─,┓  ┃━,' +
    '└│─  ,┕│━  ,┖┃─  ,┗┃━  ,┘│  ─,┙│  ━,┚┃  ─,┛┃  ━,├│─│ ,┝│━│ ,┞┃─│ ,┟│─┃ ,' +
    '┠┃─┃ ,┡┃━│ ,┢│━┃ ,┣┃━┃ ,┤│ │─,┥│ │━,┦┃ │─,┧│ ┃─,┨┃ ┃─,┩┃ │━,┪│ ┃━,┫┃ ┃━,' +
    '┬ ─│─,┭ ─│━,┮ ━│─,┯ ━│━,┰ ─┃─,┱ ─┃━,┲ ━┃─,┳ ━┃━,┴│─ ─,┵│─ ━,┶│━ ─,┷│━ ━,' +
    '┸┃─ ─,┹┃─ ━,┺┃━ ─,┻┃━ ━,┼│─│─,┽│─│━,┾│━│─,┿│━│━,╀┃─│─,╁│─┃─,╂┃─┃─,╃┃─│━,' +
    '╄┃━│─,╅│─┃━,╆│━┃─,╇┃━│━,╈│━┃━,╉┃─┃━,╊┃━┃─,╋┃━┃━,═ ═ ═,║║ ║ ,╒ ═│ ,╓ ─║ ,' +
    '╔ ═║ ,╕  │═,╖  ║─,╗  ║═,╘│═  ,╙║─  ,╚║═  ,╛│  ═,╜║  ─,╝║  ═,╞│═│ ,╟║─║ ,' +
    '╠║═║ ,╡│ │═,╢║ ║─,╣║ ║═,╤ ═│═,╥ ─║─,╦ ═║═,╧│═ ═,╨║─ ─,╩║═ ═,╪│═│═,╫║─║─,' +
    '╬║═║═,╴   ─,╵│   ,╶ ─  ,╷  │ ,╸   ━,╹┃   ,╺ ━  ,╻  ┃ ,╼ ━ ─,╽│ ┃ ,╾ ─ ━,' +
    '╿┃ │ '
).split(',');

describe('Box drawing lines', () => {
    it('is no taller than a row whose height came out slightly above whole device pixels', () => {
        expect(evaluate('var(--y-end)', {width: 8, height: 21, stroke: 1, lineHeight: 21.03})).toBe(21);
    });

    it('is one stroke for a light line, two for a heavy one, and two with a gap between them for a double one', () => {
        for (const cell of cells) {
            const stroke = '#'.repeat(cell.stroke);
            const gap = '.'.repeat(cell.stroke);
            const expected = [stroke, stroke + stroke, stroke + gap + stroke];
            const trim = (slice: string) => slice.replace(/^\.+|\.+$/g, '');
            expect(['│', '┃', '║'].map(line => trim(side(paintCharacter(line, cell), 'top')))).toEqual(expected);
            expect(['─', '━', '═'].map(line => trim(side(paintCharacter(line, cell), 'left')))).toEqual(expected);
        }
    });

    it.each(solidLines.map(([character, ...neighbours]) => ({character, neighbours})))(
        '$character meets the plain lines on each side of it',
        ({character, neighbours}) => {
            for (const cell of cells) {
                const rows = paintCharacter(character, cell);
                const sides: Side[] = ['top', 'right', 'bottom', 'left'];
                for (const [i, which] of sides.entries()) {
                    const expected =
                        neighbours[i] === ' '
                            ? '.'.repeat(i % 2 === 0 ? cell.width : cell.height)
                            : side(paintCharacter(neighbours[i], cell), which);
                    expect(side(rows, which), `${which} at ${cell.width}x${cell.height}`).toBe(expected);
                }
            }
        },
    );

    it.each([
        ['╌', '─', 2],
        ['╍', '━', 2],
        ['╎', '│', 2],
        ['╏', '┃', 2],
        ['┄', '─', 3],
        ['┅', '━', 3],
        ['┆', '│', 3],
        ['┇', '┃', 3],
        ['┈', '─', 4],
        ['┉', '━', 4],
        ['┊', '│', 4],
        ['┋', '┃', 4],
    ])('%s is %s in %d dashes, spaced evenly from cell to cell', (character, plain, count) => {
        for (const cell of cells) {
            // The slices of the cell along the line.
            const slices = (rows: string[]) =>
                '│┃'.includes(plain) ? rows : Array.from(rows[0], (_, x) => rows.map(row => row[x]).join(''));
            const solid = slices(paintCharacter(plain, cell));
            const dashed = slices(paintCharacter(character, cell));
            for (const [i, slice] of dashed.entries()) if (slice.includes('#')) expect(slice).toBe(solid[i]);

            const line = dashed.map(slice => (slice.includes('#') ? '#' : '.')).join('');
            if (line.length < 2 * count) {
                expect(line).not.toContain('.');
                continue;
            }
            const [, ...gaps] = `${line}${line}`.replace(/\.*$/, '').split(/#+/);
            const dashes = line.split(/\.+/).filter(Boolean);
            expect(dashes, line).toHaveLength(count);
            const gap = Math.min(Math.floor(line.length / (2 * count)), 2 * cell.stroke);
            expect([...new Set(gaps.filter(Boolean))], line).toEqual(['.'.repeat(gap)]);
            expect(Math.max(...dashes.map(dash => dash.length)), line).toBeLessThanOrEqual(
                Math.min(...dashes.map(dash => dash.length)) + 1,
            );
        }
    });

    it.each([
        ['┘', '...#... ...#... ...#... ####... ....... ....... .......'],
        ['┼', '...#... ...#... ...#... ####### ...#... ...#... ...#...'],
        ['╼', '....... ....... ...#### ####### ....... ....... .......'],
        ['┏', '....... ....... ..##### ..##### ..##... ..##... ..##...'],
        ['┡', '..##... ..##... ..##### ..##### ...#... ...#... ...#...'],
        ['╔', '....... ....... ..##### ..#.... ..#.### ..#.#.. ..#.#..'],
        ['╝', '..#.#.. ..#.#.. ###.#.. ....#.. #####.. ....... .......'],
        ['╧', '...#... ...#... ####### ....... ####### ....... .......'],
        ['╬', '..#.#.. ..#.#.. ###.### ....... ###.### ..#.#.. ..#.#..'],
        // In a cell of an even size, light and heavy lines end at different pixels.
        ['┘', '...#.... ...#.... ...#.... ####.... ........ ........ ........ ........'],
        ['━', '........ ........ ........ ######## ######## ........ ........ ........'],
        ['┃', '...##... ...##... ...##... ...##... ...##... ...##... ...##... ...##...'],
    ])('joins the lines of %s in the middle of the cell', (character, rows) => {
        const size = rows.indexOf(' ');
        expect(paintCharacter(character, {width: size, height: size, stroke: 1}).join(' ')).toBe(rows);
    });
});

describe('Box drawing curves and diagonals', () => {
    it.each([
        ['╭', 'top', 'left'],
        ['╮', 'top', 'right'],
        ['╯', 'bottom', 'right'],
        ['╰', 'bottom', 'left'],
    ])('%s curves round the %s %s, along the lines it meets', (character, vertical, horizontal) => {
        const {width: _width, height: _height, margin: _margin, ...borders} = declarations(character);
        expect(Object.keys(borders).sort()).toEqual(
            [`border-${vertical}`, `border-${horizontal}`, `border-${vertical}-${horizontal}-radius`].sort(),
        );
        expect(borders[`border-${vertical}`]).toBe('var(--stroke) solid');
        expect(borders[`border-${horizontal}`]).toBe('var(--stroke) solid');
        for (const cell of cells) {
            const {width, height, stroke} = cell;
            const [top, right, bottom, left] = insets(character, cell);
            const light = {x: Math.floor((width - stroke) / 2), y: Math.floor((height - stroke) / 2)};
            expect([top, bottom]).toEqual(vertical === 'top' ? [light.y, -1] : [-1, height - light.y - stroke]);
            expect([left, right]).toEqual(horizontal === 'left' ? [light.x, -1] : [-1, width - light.x - stroke]);
            const radius = evaluate(borders[`border-${vertical}-${horizontal}-radius`], cell);
            expect(radius).toBe(Math.min(light.x, light.y) + stroke);
        }
    });

    it('leans diagonals the right way', () => {
        // A gradient towards a corner has its middle along the diagonal between the two corners next to it.
        const directions = (character: string) => ruleFor(character).match(/(?<=gradient\(to )[\w ]+/g);
        expect(directions('╱')).toEqual(['top left']);
        expect(directions('╲')).toEqual(['top right']);
        expect(directions('╳')).toEqual(['top left', 'top right']);
        const colours = ruleFor('╱').match(/transparent|currentcolor/g);
        expect(colours).toEqual(['transparent', 'currentcolor', 'transparent']);
    });

    it.each(['╱', '╲', '╳'])('%s meets the corners of the cell at its full width', character => {
        const {background} = declarations(character);
        const sizes = [...background.matchAll(/ center \/ (.+?) no-repeat/g)].map(([, size]) => size);
        expect(sizes).toHaveLength(character === '╳' ? 2 : 1);
        const gradients = background.split(/ no-repeat(?:, |$)/).filter(Boolean);
        expect(gradients).toHaveLength(sizes.length);
        for (const cell of cells) {
            const {width, height, stroke} = cell;
            for (const gradient of gradients) {
                // As thick as a light line, and soft over a pixel at each side.
                const stops = [...gradient.matchAll(/calc\(50% (.+?\/ 2 . .+?\/ 2)\)/g)].map(([, stop]) =>
                    evaluate(`0 ${stop}`, cell),
                );
                const half = stroke / 2;
                expect(stops).toEqual([-half - 0.5, -half + 0.5, half - 0.5, half + 0.5]);
            }
            expect(insets(character, cell)).toEqual([0, -stroke, 0, -stroke]);
            // The same shape as the cell, so the same slope.
            for (const size of sizes) {
                expect(splitValue(size).map(value => evaluate(value, cell))).toEqual([3 * width, 3 * height]);
            }
        }
    });
});

describe('Block elements', () => {
    it.each([
        ['▀', '▄'],
        ['▌', '▐'],
        ['▔', '▇'],
        ['▉', '▕'],
        ['▚', '▞'],
        ['▘', '▟'],
        ['▝', '▙'],
        ['▖', '▜'],
        ['▗', '▛'],
    ])('%s and %s fill the cell without overlapping', (a, b) => {
        for (const cell of cells) {
            const inverse = paintCharacter(b, cell).map(row => row.replace(/[.#]/g, c => (c === '.' ? '#' : '.')));
            expect(paintCharacter(a, cell)).toEqual(inverse);
        }
    });

    it.each([1, 2, 3, 4, 5, 6, 7])('%d eighths of a cell are rounded to the nearest pixel, and up from half', n => {
        for (let size = 1; size <= 16; size++) {
            const cell = {width: size, height: size, stroke: 1};
            const eighths = ['x', 'y'].map(axis => evaluate(`var(--${axis}-eighth-${n})`, cell));
            const expected = Math.floor((n * size) / 8 + 0.5);
            expect(eighths).toEqual([expected, expected]);
        }
    });

    it('█ fills the cell', () => {
        expect(paintCharacter('█', {width: 3, height: 2, stroke: 1})).toEqual(['###', '###']);
    });

    it.each([
        ['▁', 1],
        ['▂', 2],
        ['▃', 3],
        ['▄', 4],
        ['▅', 5],
        ['▆', 6],
        ['▇', 7],
    ])('%s fills %d eighths from the bottom, and its counterpart as many from the left', (character, eighths) => {
        const cell = {width: 16, height: 24, stroke: 1};
        const empty = '.'.repeat(16);
        const full = '#'.repeat(16);
        const lower = Array.from({length: 24}, (_, y) => (y < 24 - 3 * eighths ? empty : full));
        expect(paintCharacter(character, cell)).toEqual(lower);
        const leftmost = String.fromCharCode(0x2590 - eighths);
        const row = '#'.repeat(2 * eighths) + '.'.repeat(16 - 2 * eighths);
        expect(paintCharacter(leftmost, cell)).toEqual(new Array(24).fill(row));
    });

    it('draws each quadrant in its place', () => {
        const cell = {width: 2, height: 2, stroke: 1};
        const drawn = Object.fromEntries([...'▖▗▘▙▚▛▜▝▞▟'].map(c => [c, paintCharacter(c, cell).join('/')]));
        expect(drawn).toEqual({
            '▖': '../#.',
            '▗': '../.#',
            '▘': '#./..',
            '▙': '#./##',
            '▚': '#./.#',
            '▛': '##/#.',
            '▜': '##/.#',
            '▝': '.#/..',
            '▞': '.#/#.',
            '▟': '.#/##',
        });
    });

    it.each([
        ['░', 25],
        ['▒', 50],
        ['▓', 75],
    ])('%s is a shade of %d percent', (character, percentage) => {
        expect(ruleFor(character)).toContain(
            `{ --shade: ${percentage}%; background: color-mix(in srgb, currentcolor var(--shade), transparent); }`,
        );
    });
});

describe('A light line', () => {
    it.each([
        [0.4, 1],
        [1.4, 1],
        [1.6, 2],
    ])('that should be %d device pixels wide is %d', (stroke, width) => {
        expect(evaluate('var(--stroke)', {width: 8, height: 21, stroke})).toEqual(width);
    });
});

describe('markUpBoxDrawing', () => {
    it('keeps the characters as text, and leaves everything else alone', () => {
        expect(markUpBoxDrawing('a &lt;─▟&gt; é→')).toBe(
            'a &lt;<span class="box-drawing box-2500">─</span><span class="box-drawing box-259f">▟</span>&gt; é→',
        );
    });
});
