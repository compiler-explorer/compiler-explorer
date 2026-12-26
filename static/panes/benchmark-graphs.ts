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
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

import $ from 'jquery';

import {
    boxLabel,
    callGraph,
    flameBoxes,
    graphTree,
    shortName,
    stacksOf,
    UNKNOWN_CALLERS_LABEL,
    UNKNOWN_CALLERS_TITLE,
} from '../../shared/benchmark-call-stacks.js';
import {UNNAMED_LABEL, UNNAMED_TITLE} from '../../shared/benchmark-perf-functions.js';
import {formatNs} from '../../shared/benchmark-results.js';
import {GraphLayoutCore} from '../graph-layout-core.js';
import {basicBlocks, blockRows, briefly, foldBlocks, type ShownBlock} from './benchmark-blocks.js';
import {formatPercent, heatLevel, type PerfFunction} from './quick-bench-perf.js';

// Draws the benchmark pane's flame graph, call graph and block graph.

type Stacks = NonNullable<ReturnType<typeof stacksOf>>;
type Named = {dso: string; name: string; own: boolean; inlined?: boolean};

export type GraphOptions = {
    stacks: Stacks;
    // Whether to show what a library calls within itself.
    internals: boolean;
    // The benchmark's CPU time per iteration, to give times rather than shares.
    cpuNs?: number;
    // The function whose assembly is on show, by perf's name for it.
    shown?: string;
    // In pixels.
    fontSize: number;
    // Where to describe what is pointed at.
    detail: JQuery;
    // Called with the function of the program whose assembly has the code that is clicked on.
    onFunction: (name: string) => void;
    // Called with the line of the source that what is pointed at belongs to, if any, and with nothing afterwards.
    onLine: (line?: number) => void;
    // The box whose details stay, whatever is pointed at, by its data-box. Picking another one draws the graph again.
    pinned?: string;
    onPin: (box?: string) => void;
    // Called as that box is drawn, with its label and the function that has its assembly, if any.
    onPinned: (label: string, symbol?: string) => void;
};

type Costs = Named & {total: number; self: number; folded?: boolean; line?: number};

const EMPTY_TEXT = 'No call stack matches the filter.';
const SMALL_TEXT = 'What matches the filter is too small to draw here. The table and the flame graph have it.';
const FLAME_HINT = 'Point at a box for its cost. Click to zoom in and pin it.';
const GRAPH_HINT = 'Point at a function for its cost and calls. Click to pin it, drag to move, Ctrl+scroll to zoom.';

function describe(fn: Named): {label: string; name: string} {
    if (fn.name) return {label: shortName(fn.name), name: fn.name};
    return fn.dso
        ? {label: `${fn.dso} ${UNNAMED_LABEL}`, name: UNNAMED_TITLE}
        : {label: UNKNOWN_CALLERS_LABEL, name: UNKNOWN_CALLERS_TITLE};
}

// For a box: a library whose functions have no names goes by its own, without the version.
function shortLabel(fn: Named): string {
    return !fn.name && fn.dso ? fn.dso.replace(/\.so(?:\..*)?$/, '') : describe(fn).label;
}

function kindOf(fn: Named): string {
    if (!fn.own && !fn.dso) return 'benchmark-unknown';
    return `${fn.own ? 'benchmark-own' : 'benchmark-library'}${fn.inlined ? ' benchmark-inlined' : ''}`;
}

function shareOf(samples: number, {stacks}: GraphOptions): string {
    const percent = (100 * samples) / stacks.samples;
    return `${percent.toFixed(percent < 9.95 ? 1 : 0)}%`;
}

function amounts(samples: number, graph: GraphOptions): {short: string; long: string} {
    const share = `${((100 * samples) / graph.stacks.samples).toFixed(1)}%`;
    if (graph.cpuNs === undefined) return {short: share, long: share};
    const time = formatNs((samples / graph.stacks.samples) * graph.cpuNs);
    return {short: time, long: `${share}, ${time} per iteration`};
}

function costsText(costs: Costs, graph: GraphOptions): string {
    const where = costs.inlined ? 'inlined' : costs.own ? 'in this program' : `in ${costs.dso || 'unknown code'}`;
    const parts = [
        amounts(costs.total, graph).long,
        `${shareOf(costs.self, graph)} in its own code${costs.folded ? ' and library internals' : ''}`,
        `${costs.total.toLocaleString('en-US')} samples`,
        where,
    ];
    if (costs.line) parts.push(`line ${costs.line}`);
    return parts.join(' · ');
}

/** A name in bold with text after it. They come from the program that ran, so neither may be taken as HTML. */
export function namedText(name: string, text: string): (JQuery | Text)[] {
    return [$('<strong/>').text(name), document.createTextNode(text)];
}

function showDetail(detail: JQuery, hint: string, costs?: Costs, graph?: GraphOptions): void {
    detail.empty();
    if (!costs || !graph) {
        detail.append($('<div class="benchmark-graph-hint"/>').text(hint));
        return;
    }
    const {label, name} = describe(costs);
    detail.append(
        $('<div/>').append(...namedText(label, ` ${costsText(costs, graph)}`)),
        $('<div class="benchmark-graph-full-name"/>').attr('title', name).text(name),
    );
}

// The details of a clicked box: all of them, to read or copy, until they are let go.
function pinDetail(root: JQuery, graph: GraphOptions, costs: Costs): void {
    showDetail(graph.detail, '', costs, graph);
    graph.detail
        .addClass('benchmark-graph-pinned-detail')
        .children()
        .first()
        .append(
            $('<button type="button" class="btn btn-link btn-sm" title="Show what the mouse points at again"/>')
                .text('Unpin')
                .on('click', () => {
                    graph.onPin();
                    // The button is gone, so the focus goes to what it was about.
                    focusBox(root, graph.pinned);
                }),
        );
}

// Tells what is pointed at, or has the keyboard's focus, as soon as it is.
function onPointing(element: JQuery, start: () => void, end: () => void): void {
    element.on('mouseenter focus', start).on('mouseleave blur', end);
}

/** Gives the keyboard's focus to a box, by its data-box. */
export function focusBox(root: JQuery, id?: string): void {
    const box = root.find('button').filter((_, button) => $(button).attr('data-box') === id)[0];
    // With too many blocks to draw there is only the button to show fewer.
    (box ?? root.find('.benchmark-blocks-note button')[0])?.focus({preventScroll: true});
}

/** Gives the keyboard's focus to the first box that stands for several. */
export function focusFolded(root: JQuery): void {
    root.find('button[data-box^="folded "]')[0]?.focus({preventScroll: true});
}

// Drawing again replaces the boxes, which should not take the keyboard's focus away. Returns what gives it back.
function keepFocus(root: JQuery): () => void {
    const focused = root[0].contains(document.activeElement) ? $(document.activeElement!).attr('data-box') : undefined;
    return () => {
        if (focused === undefined) return;
        focusBox(root, focused);
    };
}

let measuring: CanvasRenderingContext2D | null | undefined;

function widthIn(font: string): (text: string) => number {
    if (measuring === undefined) measuring = document.createElement('canvas').getContext('2d');
    const context = measuring;
    if (!context) return text => text.length * 7;
    context.font = font;
    return text => context.measureText(text).width;
}

export function renderFlameGraph(
    root: JQuery,
    graph: GraphOptions & {zoom: string; onZoom: (path: string, pinned?: string) => void},
): {zoomed: boolean} {
    const {functions} = graph.stacks;
    graph.detail.removeClass('benchmark-graph-pinned-detail');
    const giveFocusBack = keepFocus(root);
    const boxes = flameBoxes(graphTree(graph.stacks.roots, functions, graph.internals), graph.zoom);
    if (boxes.length === 0) {
        root.empty().append($('<div class="benchmark-graph-empty"/>').text(EMPTY_TEXT));
        graph.detail.empty();
        return {zoomed: false};
    }
    const rowHeight = Math.round(graph.fontSize * 1.8);
    const width = root[0].clientWidth;
    const widthOf = widthIn(`600 ${graph.fontSize}px ${getComputedStyle(root[0]).fontFamily}`);
    const zoomed = boxes.some(box => box.path === graph.zoom);
    const isPinned = boxes.some(box => box.path === graph.pinned);
    const depth = Math.max(...boxes.map(box => box.depth)) + 1;
    const area = $('<div class="benchmark-flame"/>').css({
        height: `${depth * rowHeight}px`,
        fontSize: `${graph.fontSize}px`,
        '--benchmark-row': `${rowHeight - 1}px`,
    });
    const alike = new Map<string, HTMLElement[]>();
    for (const box of boxes) {
        const fn = functions[box.fn];
        const symbol = box.symbol === undefined ? undefined : functions[box.symbol].name;
        const costs = {...fn, total: box.samples, self: box.self, folded: box.folded, line: box.line};
        // Without the padding, the border and the gap to the next box.
        const text = boxLabel(shortLabel(fn), shareOf(box.samples, graph), (width * box.width) / 100 - 11, widthOf);
        const shown = fn.own && (fn.inlined ? box.folded && symbol === graph.shown : fn.name === graph.shown);
        const button = $('<button type="button"/>')
            .addClass(kindOf(fn))
            .toggleClass('benchmark-flame-outside', !!box.outside)
            .toggleClass('benchmark-graph-pinned', box.path === graph.pinned)
            .toggleClass('benchmark-graph-shown', shown)
            .toggleClass('benchmark-flame-narrow', text === '')
            .css({left: `${box.left}%`, width: `calc(${box.width}% - 1px)`, top: `${box.depth * rowHeight}px`})
            .attr({'aria-label': `${describe(fn).label}, ${costsText(costs, graph)}`, 'data-box': box.path})
            .text(text)
            .on('click', () => {
                // The box that takes the whole width already goes back to the whole graph.
                if (zoomed && box.path === graph.zoom) graph.onZoom('');
                else graph.onZoom(box.path, box.path);
                if (symbol !== undefined) graph.onFunction(symbol);
            });
        const key = `${fn.dso}\t${fn.name}`;
        const same = alike.get(key) ?? [];
        same.push(button[0]);
        alike.set(key, same);
        onPointing(
            button,
            () => {
                $(same).addClass('benchmark-graph-same');
                if (isPinned) return;
                showDetail(graph.detail, FLAME_HINT, costs, graph);
                graph.onLine(box.line);
            },
            () => {
                $(same).removeClass('benchmark-graph-same');
                if (isPinned) return;
                showDetail(graph.detail, FLAME_HINT);
                graph.onLine();
            },
        );
        area.append(button);
        if (box.path === graph.pinned) {
            pinDetail(root, graph, costs);
            graph.onLine(box.line);
            graph.onPinned(shortLabel(fn), symbol);
        }
    }
    // The call graph's place is not this one's.
    root.empty().removeData('drawing').append(area).scrollLeft(0);
    if (!isPinned) showDetail(graph.detail, FLAME_HINT);
    giveFocusBack();
    return {zoomed};
}

const SVG = 'http://www.w3.org/2000/svg';
const ARROW = 7;
// In pixels. Smaller than this the text is hard to read, so the graph starts bigger than the room it has and scrolls.
const MIN_FIT_FONT = 9.5;
// Bigger only wastes the room.
const MAX_FIT = 1.3;
const MIN_SCALE = 0.3;
const MAX_SCALE = 3;

export type CallGraphScale = number | 'all';

export type CallGraphView = {
    zoomBy: (factor: number) => void;
    fit: () => void;
};

/**
 * Draws the call graph as big as fits in `room` while its text can be read, or at the `scale` that the user picked, which
 * `onScale` tells: `all` is whatever shows the whole graph.
 */
export function renderCallGraph(
    root: JQuery,
    graph: GraphOptions & {room: () => number; scale?: CallGraphScale; onScale: (scale: CallGraphScale) => void},
): CallGraphView | undefined {
    const {functions, samples} = graph.stacks;
    graph.detail.removeClass('benchmark-graph-pinned-detail');
    const tree = graphTree(graph.stacks.roots, functions, graph.internals);
    const {nodes, edges} = callGraph(tree, functions, samples, !graph.internals);
    // Choosing a function draws the graph again, which should not move it.
    const drawing = JSON.stringify(nodes.map(node => node.id));
    const before = root.children().length > 0 && root.data('drawing') === drawing;
    const giveFocusBack = keepFocus(root);
    const [left, top] = [root.scrollLeft() ?? 0, root.scrollTop() ?? 0];
    root.empty().data('drawing', drawing);
    if (nodes.length === 0) {
        root.append(
            $('<div class="benchmark-graph-empty"/>').text(graph.stacks.roots.length > 0 ? SMALL_TEXT : EMPTY_TEXT),
        );
        graph.detail.empty();
        return undefined;
    }
    const area = $('<div class="benchmark-call-graph"/>').css('font-size', `${graph.fontSize}px`).appendTo(root);
    const elements = new Map<string, JQuery>();
    const isPinned = nodes.some(node => node.id === graph.pinned);
    let markPinned = () => {};
    for (const node of nodes) {
        const symbol = node.symbol === undefined ? undefined : functions[node.symbol].name;
        const costs =
            node.samples === node.total
                ? amounts(node.total, graph).short
                : `${amounts(node.total, graph).short} (${amounts(node.samples, graph).short} self)`;
        const all = {...node, self: node.samples, line: node.at};
        const button = $('<button type="button"/>')
            .addClass(kindOf(node))
            .toggleClass('benchmark-graph-shown', node.own && (node.inlined ? symbol : node.name) === graph.shown)
            .css('--benchmark-strength', String(0.12 + 0.63 * Math.min(1, node.total / samples)))
            .attr({'aria-label': `${describe(node).label}, ${costsText(all, graph)}`, 'data-box': node.id})
            .append($('<div class="benchmark-graph-name"/>').text(shortLabel(node)), $('<div/>').text(costs))
            .on('click', () => {
                graph.onPin(node.id === graph.pinned ? undefined : node.id);
                if (symbol !== undefined) graph.onFunction(symbol);
            })
            .appendTo(area);
        const mark = () => {
            area.addClass('benchmark-graph-pointing');
            button.addClass('benchmark-graph-linked');
            for (const {from, to} of edges) {
                if (from === node.id) elements.get(to)?.addClass('benchmark-graph-linked');
                if (to === node.id) elements.get(from)?.addClass('benchmark-graph-linked');
            }
            for (const {call, parts} of calls) {
                if (call.from === node.id || call.to === node.id) $(parts).addClass('benchmark-graph-linked');
            }
            graph.onLine(node.at);
        };
        if (node.id === graph.pinned) {
            button.addClass('benchmark-graph-pinned');
            markPinned = () => {
                mark();
                pinDetail(root, graph, all);
                graph.onPinned(shortLabel(node), symbol);
            };
        }
        // The calls of a pinned function stay marked too.
        if (!isPinned)
            onPointing(
                button,
                () => {
                    mark();
                    showDetail(graph.detail, GRAPH_HINT, all, graph);
                },
                () => {
                    area.removeClass('benchmark-graph-pointing');
                    area.find('.benchmark-graph-linked').removeClass('benchmark-graph-linked');
                    showDetail(graph.detail, GRAPH_HINT);
                    graph.onLine();
                },
            );
        elements.set(node.id, button);
    }
    // The layout needs the sizes, which the browser knows once they are on the page.
    const layout = new GraphLayoutCore(
        {
            nodes: nodes.map(({id}) => {
                const element = elements.get(id)![0];
                return {id, label: id, width: element.offsetWidth, height: element.offsetHeight};
            }),
            edges: edges.map(({from, to}) => ({from, to, arrows: 'to', color: 'grey'})),
        },
        true,
        false,
    );
    const width = layout.getWidth();
    const height = layout.getHeight();
    const svg = svgOf({width, height});
    const callOf = new Map(edges.map(edge => [`${edge.from}\n${edge.to}`, edge]));
    const calls: {call: (typeof edges)[number]; parts: Element[]}[] = [];
    // Where the calls of each function come in, from left to right.
    const arrivals = new Map<number, number[]>();
    for (const {dest, path} of layout.blocks.flatMap(block => block.edges)) {
        if (path.length > 0) arrivals.set(dest, [...(arrivals.get(dest) ?? []), path[path.length - 1].end.x]);
    }
    for (const block of layout.blocks) {
        elements.get(block.data.id)!.css({left: `${block.coordinates.x}px`, top: `${block.coordinates.y}px`});
        for (const edge of block.edges) {
            const call = callOf.get(`${block.data.id}\n${layout.blocks[edge.dest].data.id}`);
            if (edge.path.length === 0 || !call) continue;
            const end = edge.path[edge.path.length - 1].end;
            const [line, arrow] = arrowAlong(edge.path);
            line.setAttribute('stroke-width', String(1 + (5 * call.samples) / samples));
            const title = document.createElementNS(SVG, 'title');
            title.textContent = amounts(call.samples, graph).long;
            line.append(title);
            const parts: Element[] = [line, arrow];
            calls.push({call, parts});
            // There is room for a label on either side of the arrows into a function; the others have the tooltip.
            const arriving = arrivals.get(edge.dest) ?? [];
            const last = end.x === Math.max(...arriving);
            if (last || end.x === Math.min(...arriving)) {
                const label = document.createElementNS(SVG, 'text');
                label.setAttribute('x', String(last ? end.x + 7 : end.x - 7));
                label.setAttribute('y', String(end.y - 5));
                if (!last) label.setAttribute('text-anchor', 'end');
                label.textContent = amounts(call.samples, graph).short;
                parts.push(label);
            }
            svg.append(...parts);
        }
    }
    area.prepend(svg);
    if (isPinned) markPinned();
    else showDetail(graph.detail, GRAPH_HINT);

    // Starts at the function everything else is called from, or as near to it as shows the biggest one that is called.
    const goToTop = (scale: number) => {
        const first = layout.blocks.reduce((a, b) => (b.coordinates.y < a.coordinates.y ? b : a));
        const middle = first.coordinates.x + first.data.width / 2;
        const room = root[0].clientWidth;
        let at = middle * scale - room / 2;
        const called = nodes.find(node => edges.some(({from, to}) => to === node.id && from !== to));
        const biggest = layout.blocks.find(block => block.data.id === called?.id);
        if (biggest) {
            const start = biggest.coordinates.x * scale;
            const end = start + biggest.data.width * scale;
            at = Math.min(Math.max(at, end + 8 - room), start - 8);
        }
        root.scrollTop(0).scrollLeft(at);
    };
    const view = zoomable(root, area, {width, height}, graph, before ? {left, top} : undefined, goToTop);
    giveFocusBack();
    return view;
}

type Size = {width: number; height: number};
type Point = {x: number; y: number};

function svgOf({width, height}: Size): SVGSVGElement {
    const svg = document.createElementNS(SVG, 'svg');
    svg.setAttribute('width', String(width));
    svg.setAttribute('height', String(height));
    return svg;
}

function arrowAlong(path: {start: Point; end: Point}[]): [SVGPolylineElement, SVGPolygonElement] {
    const {end} = path[path.length - 1];
    const points = [path[0].start, ...path.slice(0, -1).map(segment => segment.end), {x: end.x, y: end.y - ARROW + 1}];
    const line = document.createElementNS(SVG, 'polyline');
    line.setAttribute('points', points.map(({x, y}) => `${x},${y}`).join(' '));
    const arrow = document.createElementNS(SVG, 'polygon');
    arrow.setAttribute(
        'points',
        `${end.x - ARROW / 2 - 1},${end.y - ARROW} ${end.x + ARROW / 2 + 1},${end.y - ARROW} ${end.x},${end.y}`,
    );
    return [line, arrow];
}

// Lets a drawing be bigger or smaller than its own size, and scrolls to where it was or else to where it starts.
function zoomable(
    root: JQuery,
    area: JQuery,
    {width, height}: Size,
    options: {fontSize: number; room: () => number; scale?: CallGraphScale; onScale: (scale: CallGraphScale) => void},
    place: {left: number; top: number} | undefined,
    goToStart: (scale: number) => void,
): CallGraphView {
    area.css({width: `${width}px`, height: `${height}px`});
    const wrapper = area.wrap('<div class="benchmark-graph-fit"/>').parent();
    let scale = 1;
    const show = (wanted: number) => {
        scale = wanted;
        area.css('transform', `scale(${scale})`);
        wrapper.css({width: `${width * scale}px`, height: `${height * scale}px`});
    };
    const showingAll = () => Math.min(MAX_FIT, (root[0].clientWidth - 1) / width, (options.room() - 2) / height);
    const readable = () => Math.max(Math.min(1, MIN_FIT_FONT / options.fontSize), showingAll());
    show(options.scale === 'all' ? showingAll() : (options.scale ?? readable()));
    if (place) root.scrollLeft(place.left).scrollTop(place.top);
    else goToStart(scale);
    return {
        zoomBy: factor => {
            const {clientWidth, clientHeight, scrollLeft, scrollTop} = root[0];
            const old = scale;
            show(Math.min(MAX_SCALE, Math.max(Math.min(MIN_SCALE, old), scale * factor)));
            // What is in the middle stays there.
            root.scrollLeft(((scrollLeft + clientWidth / 2) * scale) / old - clientWidth / 2);
            root.scrollTop(((scrollTop + clientHeight / 2) * scale) / old - clientHeight / 2);
            options.onScale(scale);
        },
        fit: () => {
            show(showingAll());
            goToStart(scale);
            options.onScale('all');
        },
    };
}

// Text cut to fit a box: templates' arguments are what makes an operand long.
const MOST_COLUMNS = 44;

export type BlockGraphOptions = {
    fn: PerfFunction;
    // Whether to show every block, or else the ones to show whatever is folded.
    all: boolean;
    opened: ReadonlySet<string>;
    fontSize: number;
    fontFamily: string;
    // The height there is, in pixels.
    room: () => number;
    scale?: CallGraphScale;
    onScale: (scale: CallGraphScale) => void;
    // Called with the lines of the listing that a block that is clicked on has, by index.
    onBlock: (first: number, last: number) => void;
    // Called with the blocks of a folded box that is clicked on.
    onOpen: (ids: string[]) => void;
    // Goes back to the graph without most of the cold blocks.
    onFold: () => void;
};

function percentText(percent: number): string {
    // perf rounds each instruction's, so the sum of many can be more than there is.
    return percent > 0 && percent < 0.1 ? '<0.1%' : `${Math.min(100, percent).toFixed(1)}%`;
}

function countOf(count: number, thing: string): string {
    return `${count} ${thing}${count === 1 ? '' : 's'}`;
}

function blockButton(node: ShownBlock): JQuery {
    const button = $('<button type="button"/>').addClass(`benchmark-block-${node.kind}`).attr('data-box', node.id);
    const heading = $('<div class="benchmark-block-heading"/>').appendTo(button);
    if (node.kind === 'folded') {
        const text = countOf(node.blocks.length, node.cold ? 'cold block' : 'smaller block');
        heading.append(document.createTextNode(text), $('<span/>').text(percentText(node.percent)));
        return button.attr({
            title: 'Click to show them',
            'aria-label': `${text}, ${percentText(node.percent)}. Show them`,
        });
    }
    const {id, instructions, percent, computedJump} = node.block;
    const size = countOf(instructions.length, 'instruction');
    button.attr({title: 'Click to see it in the listing', 'aria-label': `${id}, ${percentText(percent)}, ${size}`});
    heading.append(document.createTextNode(id));
    if (node.kind === 'cold') {
        heading.append($('<span/>').text(percent > 0 ? percentText(percent) : size));
        return button;
    }
    heading.append($('<span/>').text(percentText(percent)));
    for (const row of blockRows(node.block)) {
        if ('skipped' in row) {
            $('<div class="benchmark-block-skipped"/>').text(`${row.skipped} more at 0%`).appendTo(button);
            continue;
        }
        const text = briefly(row.text);
        $('<div/>')
            .addClass(row.percent > 0 ? `benchmark-perf-heat-${heatLevel(row.percent)}` : '')
            .append(
                $('<span class="benchmark-perf-percent"/>').text(formatPercent(row.percent)),
                document.createTextNode(text.length > MOST_COLUMNS ? `${text.slice(0, MOST_COLUMNS - 1)}…` : text),
            )
            .appendTo(button);
    }
    if (computedJump) $('<div class="benchmark-block-skipped"/>').text('jumps to a computed address').appendTo(button);
    return button;
}

// The layout takes too long for more, and goes as deep as there are blocks one after another.
export const MOST_BLOCKS = 500;

/**
 * Draws a function's blocks and the jumps between them, starting at the one with the most samples. `foldable` tells
 * whether some of them can be left out.
 */
export function renderBlockGraph(root: JQuery, options: BlockGraphOptions): {view?: CallGraphView; foldable: boolean} {
    const {nodes, edges, foldable} = foldBlocks(basicBlocks(options.fn), options.all, options.opened);
    const drawing = JSON.stringify(nodes.map(({id}) => id));
    const before = root.children().length > 0 && root.data('drawing') === drawing;
    const giveFocusBack = keepFocus(root);
    const [left, top] = [root.scrollLeft() ?? 0, root.scrollTop() ?? 0];
    root.empty().data('drawing', drawing);
    if (nodes.length === 0) return {foldable};
    if (nodes.length > MOST_BLOCKS) {
        const note = $('<div class="benchmark-blocks-note"/>')
            .text(`${nodes.length} blocks are too many to draw. The listing has all of the function's code. `)
            .appendTo(root);
        if (options.all || options.opened.size > 0) {
            $('<button type="button" class="btn btn-sm btn-light"/>')
                .text('Show fewer')
                .on('click', () => options.onFold())
                .appendTo(note);
        }
        return {foldable};
    }
    const area = $('<div class="benchmark-block-graph"/>')
        .css({fontSize: `${options.fontSize}px`, fontFamily: options.fontFamily})
        .appendTo(root);
    const elements = new Map<string, HTMLElement>();
    for (const node of nodes) {
        const button = blockButton(node).appendTo(area);
        button.on('click', () => {
            if (node.kind === 'folded') return options.onOpen(node.blocks.map(({id}) => id));
            const {instructions} = node.block;
            options.onBlock(instructions[0].index, instructions[instructions.length - 1].index);
        });
        elements.set(node.id, button[0]);
    }
    const layout = new GraphLayoutCore(
        {
            nodes: nodes.map(({id}) => {
                const {offsetWidth, offsetHeight} = elements.get(id)!;
                return {id, label: id, width: offsetWidth, height: offsetHeight};
            }),
            edges: edges.map(({from, to}) => ({from, to, arrows: 'to', color: 'grey'})),
        },
        true,
        false,
    );
    const kinds = new Map(edges.map(({from, to, kind}) => [`${from}\n${to}`, kind]));
    const size = {width: layout.getWidth(), height: layout.getHeight()};
    const svg = svgOf(size);
    for (const block of layout.blocks) {
        const {x, y} = block.coordinates;
        $(elements.get(block.data.id)!).css({left: `${x}px`, top: `${y}px`});
        for (const edge of block.edges) {
            if (edge.path.length === 0) continue;
            const parts = arrowAlong(edge.path);
            for (const part of parts) {
                part.classList.add(
                    `benchmark-jump-${kinds.get(`${block.data.id}\n${layout.blocks[edge.dest].data.id}`)}`,
                );
            }
            svg.append(...parts);
        }
    }
    area.prepend(svg);
    const hottest = nodes.reduce((a, b) => (shareIn(b) > shareIn(a) ? b : a));
    const {coordinates, data} = layout.blocks.find(block => block.data.id === hottest.id)!;
    const goToHottest = (scale: number) => {
        const {clientWidth, clientHeight} = root[0];
        root.scrollLeft((coordinates.x + data.width / 2) * scale - clientWidth / 2);
        // A block higher than the view starts at its top.
        root.scrollTop(coordinates.y * scale - Math.max(16, (clientHeight - data.height * scale) / 2));
    };
    const view = zoomable(root, area, size, options, before ? {left, top} : undefined, goToHottest);
    giveFocusBack();
    return {view, foldable};
}

function shareIn(node: ShownBlock): number {
    return node.kind === 'folded' ? 0 : node.block.percent;
}

/** The color behind an element, which each theme gives another of its ancestors. */
export function backgroundBehind(element: HTMLElement): string {
    for (let e: HTMLElement | null = element; e; e = e.parentElement) {
        const {backgroundColor} = getComputedStyle(e);
        if (/^rgb\(/.test(backgroundColor)) return backgroundColor;
    }
    return '';
}

/** Lets the mouse drag what is in a scrolling element, and tells when Ctrl and the wheel ask for a zoom. */
export function dragToScroll(root: JQuery, onWheelZoom: (factor: number) => boolean): void {
    let from: {x: number; y: number; left: number; top: number} | undefined;
    let dragged = false;
    const move = (e: PointerEvent) => {
        if (!from) return;
        const [x, y] = [e.clientX - from.x, e.clientY - from.y];
        // A click can move a little.
        if (!dragged && Math.hypot(x, y) < 5) return;
        dragged = true;
        root.addClass('benchmark-graph-dragging');
        root.scrollLeft(from.left - x).scrollTop(from.top - y);
    };
    const stop = () => {
        from = undefined;
        root.removeClass('benchmark-graph-dragging');
        window.removeEventListener('pointermove', move);
        window.removeEventListener('pointerup', stop);
        window.removeEventListener('pointercancel', stop);
    };
    root[0].addEventListener('pointerdown', e => {
        dragged = false;
        // A touch scrolls by itself.
        if (e.button !== 0 || e.pointerType !== 'mouse') return;
        from = {x: e.clientX, y: e.clientY, left: root[0].scrollLeft, top: root[0].scrollTop};
        window.addEventListener('pointermove', move);
        window.addEventListener('pointerup', stop);
        window.addEventListener('pointercancel', stop);
    });
    // The end of a drag is no click on what is under it.
    root[0].addEventListener(
        'click',
        e => {
            if (dragged) e.stopPropagation();
            dragged = false;
        },
        true,
    );
    root[0].addEventListener(
        'wheel',
        e => {
            if (!e.ctrlKey && !e.metaKey) return;
            // Firefox can count in lines, three to a notch of the wheel, where others have about 100 pixels.
            const pixels = e.deltaMode === WheelEvent.DOM_DELTA_LINE ? e.deltaY * 33 : e.deltaY;
            if (onWheelZoom(Math.exp(-pixels / 400))) e.preventDefault();
        },
        {passive: false},
    );
}
