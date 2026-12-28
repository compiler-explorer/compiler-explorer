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

import type {
    BenchmarkFunctions,
    LineSamples,
    PerfFunctionRow,
    PerfFunctionsBlock,
    StackFunction,
    StackNode,
} from '../types/execution/perf-functions.interfaces.js';
import {fingerprint} from './benchmark-results.js';

// What the call stacks of a run add to its functions and lines, and the flame graph and call graph drawn from them. The
// server works out the totals from the whole trees (addStackCosts) but sends only their biggest nodes. The browser draws
// the graphs from those, and works out the costs again from them when there is a filter, so that it needs no new run.

/**
 * Text to look for in the names of functions and libraries. Empty for no filter. `among` has the functions of all the runs
 * that go through it, if there are several: which names are shown whole depends on what else there is, and one function
 * has to match alike in each.
 */
export type StackFilter = {focus: string; ignore: string; among?: StackFunction[]};

export const FOCUS_TITLE =
    'Show only functions whose name, as it is shown here, or library matches, and what they call.';
export const IGNORE_TITLE = 'Hide functions whose name, as it is shown here, or library matches, and what they call.';
export const UNKNOWN_CALLERS_LABEL = '(callers unknown)';
export const UNKNOWN_CALLERS_TITLE = 'perf cut these stacks short, so their outer callers are missing.';

export type CallNode = {
    fn: number;
    line: number;
    samples: number;
    self: number;
    children: CallNode[];
    // What graphTree adds. Whether the cost of other functions is counted here because they aren't shown.
    folded?: boolean;
    // The functions of the program that the node's own samples have their assembly in, by index.
    code?: ReadonlyMap<number, number>;
    // The lines of the source that the node's samples were on, or were called from.
    at?: ReadonlyMap<number, number>;
};

/** The tree, by its roots, that the server listed the nodes of. Nodes that refer to nothing are left out. */
export function callTree(nodes: StackNode[], functions: StackFunction[]): CallNode[] {
    const roots: CallNode[] = [];
    const made: (CallNode | undefined)[] = [];
    for (const [caller, fn, line, samples, self] of nodes) {
        const siblings = caller === -1 ? roots : made[caller]?.children;
        const node = functions[fn] && siblings ? {fn, line, samples, self, children: []} : undefined;
        made.push(node);
        if (node) siblings!.push(node);
    }
    return roots;
}

// Plain text rather than a pattern: C++ names are full of brackets, and a filter can come from somebody else's link.
function matcher(text: string, functions: StackFunction[]): ((fn: StackFunction) => boolean) | undefined {
    const wanted = text.trim().toLowerCase();
    if (!wanted) return undefined;
    // Names go by what is shown of them. The rest, such as `std::string` among a function's template arguments, would match
    // nearly everything, and is only looked at for what could only be there.
    const whole = /[<(]/.test(wanted);
    const labels = distinctLabels(functions.map(({name}) => name));
    const known = new Map<StackFunction, boolean>();
    return fn => {
        let matches = known.get(fn);
        if (matches === undefined) {
            const {name, dso, own} = fn;
            matches = [labels.get(name) ?? shortName(name), own ? '' : dso, whole ? name : ''].some(text =>
                text.toLowerCase().includes(wanted),
            );
            known.set(fn, matches);
        }
        return matches;
    };
}

/** A filter from saved state, which can hold anything. */
export function savedFilter(saved: unknown): StackFilter {
    const {focus, ignore} = (saved ?? {}) as Record<string, unknown>;
    const textOf = (value: unknown) => (typeof value === 'string' ? value : '');
    return {focus: textOf(focus), ignore: textOf(ignore)};
}

export function isFiltering(filter: StackFilter): boolean {
    return filter.focus.trim() !== '' || filter.ignore.trim() !== '';
}

/** The tree of only those samples whose stack has a function that `focus` matches and none that `ignore` does. */
export function filterTree(roots: CallNode[], functions: StackFunction[], filter: StackFilter): CallNode[] {
    const among = filter.among ?? functions;
    const focus = matcher(filter.focus, among);
    const ignore = matcher(filter.ignore, among);
    if (!focus && !ignore) return roots;
    const keep = (nodes: CallNode[], focused: boolean): CallNode[] =>
        nodes.flatMap(node => {
            const fn = functions[node.fn];
            if (ignore?.(fn)) return [];
            const inFocus = focused || !!focus?.(fn);
            const children = keep(node.children, inFocus);
            const kept = children.reduce((sum, child) => sum + child.samples, 0);
            // Its own samples, and those the server left out under it as too few.
            const rest = node.samples - node.children.reduce((sum, child) => sum + child.samples, 0);
            const samples = kept + (inFocus ? rest : 0);
            return samples > 0 ? [{...node, samples, self: inFocus ? node.self : 0, children}] : [];
        });
    return keep(roots, !focus);
}

function samplesOf(nodes: CallNode[]): number {
    return nodes.reduce((sum, node) => sum + node.samples, 0);
}

/**
 * The samples in each function's own code, and with what it calls. Code inlined into a function is its own, as in the
 * list perf makes. A function that is in a stack more than once, as a recursive one is, still counts once for it.
 */
export function functionCosts(roots: CallNode[], functions: StackFunction[]): PerfFunctionRow[] {
    const rows = new Map<string, PerfFunctionRow & {total: number}>();
    const active = new Set<string>();
    const walk = (nodes: CallNode[], within?: PerfFunctionRow) => {
        for (const node of nodes) {
            const {dso, name, own, inlined} = functions[node.fn];
            if (inlined && within) {
                within.samples += node.self;
                walk(node.children, within);
                continue;
            }
            const key = `${dso}\t${name}`;
            let row = rows.get(key);
            if (!row) {
                row = {dso, name, own, samples: 0, total: 0};
                rows.set(key, row);
            }
            row.samples += node.self;
            const outermost = !active.has(key);
            if (outermost) {
                row.total += node.samples;
                active.add(key);
            }
            walk(node.children, row);
            if (outermost) active.delete(key);
        }
    };
    walk(roots);
    return [...rows.values()]
        .filter(row => row.dso !== '' || row.name !== '')
        .sort((a, b) => b.samples - a.samples || b.total - a.total || a.name.localeCompare(b.name));
}

/**
 * The samples in the code of each line of the source, and with what the line calls, and how many have any line in their
 * stack. Library code inlined into a line is the line's own.
 */
export function lineCosts(roots: CallNode[], functions: StackFunction[]): {lines: LineSamples[]; covered: number} {
    const lines = new Map<number, Required<LineSamples>>();
    let covered = 0;
    const lineAt = (line: number) => {
        let entry = lines.get(line);
        if (!entry) {
            entry = {line, samples: 0, total: 0};
            lines.set(line, entry);
        }
        return entry;
    };
    const active = new Set<number>();
    // `own` is the line that code is for: its own, or else that of what it is inlined into.
    const walk = (nodes: CallNode[], outerLine: number) => {
        for (const node of nodes) {
            const own = node.line || (functions[node.fn].inlined ? outerLine : 0);
            if (own) lineAt(own).samples += node.self;
            const first = node.line !== 0 && !active.has(node.line);
            if (first) {
                if (active.size === 0) covered += node.samples;
                lineAt(node.line).total += node.samples;
                active.add(node.line);
            }
            walk(node.children, own);
            if (first) active.delete(node.line);
        }
    };
    walk(roots, 0);
    return {lines: [...lines.values()].sort((a, b) => a.line - b.line), covered};
}

// Of the run's or the benchmark's samples: functions that only call others are listed from this share, up to a number.
const MIN_TOTAL_SHARE = 0.005;
const MAX_TOTAL_ROWS = 50;

function linesKnown(roots: CallNode[]): boolean {
    return roots.some(node => node.line > 0 || linesKnown(node.children));
}

/** Adds the totals of the functions and lines to a run or a benchmark, from all of its tree. */
export function addStackCosts<T extends PerfFunctionsBlock | BenchmarkFunctions>(
    part: T,
    roots: CallNode[],
    functions: StackFunction[],
): T {
    const costs = functionCosts(roots, functions);
    const keyOf = (row: PerfFunctionRow) => `${row.dso}\t${row.name}`;
    const totals = new Map(costs.map(row => [keyOf(row), row.total!]));
    const had = new Set(part.functions.map(keyOf));
    const added = costs.filter(row => !had.has(keyOf(row)) && row.total! >= part.samples * MIN_TOTAL_SHARE);
    return {
        ...part,
        functions: [
            ...part.functions.map(row => ({...row, total: Math.max(row.samples, totals.get(keyOf(row)) ?? 0)})),
            ...added.slice(0, MAX_TOTAL_ROWS),
        ],
        ...(linesKnown(roots) && lineCosts(roots, functions)),
    };
}

// Samples that count for a function in the tree, but whose further calls were too rare to be sent.
function unclearIn(nodes: CallNode[]): number {
    return nodes.reduce(
        (sum, node) => sum + node.samples - node.self - samplesOf(node.children) + unclearIn(node.children),
        0,
    );
}

function filtered<T extends PerfFunctionsBlock | BenchmarkFunctions>(
    part: T,
    functions: StackFunction[],
    filter: StackFilter,
): T {
    if (!part.stacks) return part;
    const all = callTree(part.stacks, functions);
    const roots = filterTree(all, functions, filter);
    const listed = functionCosts(roots, functions).filter(row => row.total! >= part.samples * MIN_TOTAL_SHARE);
    return {
        ...part,
        functions: listed.slice(0, 2 * MAX_TOTAL_ROWS),
        ...(part.lines && lineCosts(roots, functions)),
        kept: samplesOf(roots),
        unclear: part.samples - samplesOf(all) + unclearIn(all),
    };
}

/** A run and its benchmarks with only the samples that the filter keeps, where the stacks are known. */
export function applyFilter(block: PerfFunctionsBlock, filter: StackFilter): PerfFunctionsBlock {
    const functions = block.stackFunctions;
    if (!functions || !isFiltering(filter)) return block;
    return {
        ...filtered(block, functions, filter),
        ...(block.benchmarks && {benchmarks: block.benchmarks.map(entry => filtered(entry, functions, filter))}),
    };
}

// Above this share of a benchmark's samples in calls too rare to be listed, a filter says little about it.
const MAX_UNCLEAR_SHARE = 0.1;

/** Whether a filter can look into enough of a benchmark for its figures to be compared. */
export function filterSees({samples, unclear = 0}: BenchmarkFunctions): boolean {
    return unclear <= samples * MAX_UNCLEAR_SHARE;
}

// Below this share, what the filter can't look into makes no difference to the figures.
export const MIN_UNCLEAR_SHARE = 0.005;

/**
 * Whether the filter went through both or neither, as it can't go through one whose stacks aren't known. What it can't
 * look into also has to be little beside what it keeps, or that alone could be the difference between the two.
 */
export function filteredAlike(a: BenchmarkFunctions, b: BenchmarkFunctions): boolean {
    if ((a.kept === undefined) !== (b.kept === undefined)) return false;
    const share = (count: number | undefined, {samples}: BenchmarkFunctions) => (count ?? 0) / samples;
    const most = Math.max(MIN_UNCLEAR_SHARE, Math.max(share(a.kept, a), share(b.kept, b)) / 4);
    return [a, b].every(part => filterSees(part) && share(part.unclear, part) <= most);
}

/** The kept tree of a benchmark, or of the whole run, and all the samples taken in it. */
export function stacksOf(
    block: PerfFunctionsBlock,
    benchmark: string | undefined,
    filter: StackFilter,
): {roots: CallNode[]; functions: StackFunction[]; samples: number} | undefined {
    const part = benchmark === undefined ? block : block.benchmarks?.find(entry => entry.name === benchmark);
    const functions = block.stackFunctions;
    if (!part?.stacks || !functions) return undefined;
    return {roots: filterTree(callTree(part.stacks, functions), functions, filter), functions, samples: part.samples};
}

function addTo(counts: Map<number, number>, key: number, samples: number): void {
    counts.set(key, (counts.get(key) ?? 0) + samples);
}

function addAll(counts: Map<number, number>, more: ReadonlyMap<number, number> = new Map()): Map<number, number> {
    for (const [key, samples] of more) addTo(counts, key, samples);
    return counts;
}

function mostOf(counts: ReadonlyMap<number, number>): number | undefined {
    let most: [number, number] | undefined;
    for (const entry of counts) if (!most || entry[1] > most[1]) most = entry;
    return most?.[0];
}

// The library that a function is from: the standard library, wherever its code ended up, or the file of another one.
function libraryOf({dso, name, own}: StackFunction): string | undefined {
    if (!name) return dso || undefined;
    const short = shortName(name);
    if (/^(?:std|__gnu_cxx|__cxxabiv1)::/.test(short) || (own && short.startsWith('__'))) return 'std';
    return own ? undefined : dso;
}

/**
 * The tree to draw. Without `internals`, a library's function shows only where the library was entered: what it calls
 * within the library counts as its own code, and so does a function's calls of itself. The program's own functions
 * always show, also those that a library calls.
 */
export function graphTree(roots: CallNode[], functions: StackFunction[], internals: boolean): CallNode[] {
    type Made = CallNode & {code: Map<number, number>; at: Map<number, number>};
    const libraries = functions.map(libraryOf);
    const names = functions.map(({dso, name}) => `${dso}\t${name}`);
    const walk = (nodes: CallNode[], shown: CallNode[], into?: Made, symbol?: number, calledFrom = 0) => {
        for (const node of nodes) {
            const {own, inlined} = functions[node.fn];
            const inSymbol = own ? (inlined ? symbol : node.fn) : undefined;
            const line = node.line || calledFrom;
            const isInternal =
                !internals &&
                into !== undefined &&
                (names[node.fn] === names[into.fn] ||
                    (libraries[node.fn] !== undefined && libraries[node.fn] === libraries[into.fn]));
            let made: Made;
            if (isInternal) {
                made = into;
                made.folded = true;
                made.self += node.self;
            } else {
                const {fn, samples, self} = node;
                made = {fn, line: node.line, samples, self, children: [], code: new Map(), at: new Map()};
                if (line > 0) addTo(made.at, line, samples);
                (into?.children ?? shown).push(made);
            }
            if (inSymbol !== undefined) addTo(made.code, inSymbol, node.self);
            walk(node.children, shown, made, inSymbol, line);
        }
    };
    const shown: CallNode[] = [];
    walk(roots, shown);
    return shown;
}

export type FlameBox = {
    // The functions from the root down to this one, by index. It names the box.
    path: string;
    fn: number;
    depth: number;
    // In percent of the graph's width.
    left: number;
    width: number;
    samples: number;
    self: number;
    // As in CallNode, and the function and the line that have the most of its samples.
    folded: boolean;
    symbol?: number;
    line?: number;
    // Above the box that is zoomed in on, so its width doesn't stand for its samples.
    outside?: boolean;
};

type MergedCalls = {
    fn: number;
    samples: number;
    self: number;
    children: CallNode[];
    folded: boolean;
    code: Map<number, number>;
    at: Map<number, number>;
};

/** The calls with those of one function from different lines of its caller together, the biggest first. */
export function mergeCalls(nodes: CallNode[]): MergedCalls[] {
    const byFunction = new Map<number, MergedCalls>();
    for (const {fn, samples, self, children, folded = false, code, at} of nodes) {
        const same = byFunction.get(fn);
        if (same) {
            same.samples += samples;
            same.self += self;
            same.children.push(...children);
            same.folded ||= folded;
            addAll(same.code, code);
            addAll(same.at, at);
        } else {
            byFunction.set(fn, {
                fn,
                samples,
                self,
                children: [...children],
                folded,
                code: addAll(new Map(), code),
                at: addAll(new Map(), at),
            });
        }
    }
    return [...byFunction.values()].sort((a, b) => b.samples - a.samples || a.fn - b.fn);
}

// Narrower than this can't be seen or pointed at.
const MIN_BOX_PERCENT = 0.2;

/**
 * Lays the tree out with callers above what they call, each as wide as its share of the samples. Calls of one function
 * from different lines of its caller share a box. With `zoom`, the path of a box, that box takes the whole width.
 */
export function flameBoxes(roots: CallNode[], zoom = ''): FlameBox[] {
    const boxOf = ({fn, samples, self, folded, code, at}: MergedCalls) => ({
        fn,
        samples,
        self,
        folded,
        symbol: mostOf(code),
        line: mostOf(at),
    });
    const boxes: FlameBox[] = [];
    const lay = (nodes: CallNode[], depth: number, above: string, start: number, whole: number) => {
        let left = start;
        for (const merged of mergeCalls(nodes)) {
            const {fn, samples, children} = merged;
            const width = (100 * samples) / whole;
            const path = above ? `${above}/${fn}` : String(fn);
            if (width >= MIN_BOX_PERCENT) {
                boxes.push({...boxOf(merged), path, depth, left, width});
                lay(children, depth + 1, path, left, whole);
            }
            left += width;
        }
    };
    if (zoom) {
        let nodes = roots;
        const outside: FlameBox[] = [];
        for (const [depth, step] of zoom.split('/').entries()) {
            const found = mergeCalls(nodes).find(({fn}) => fn === Number(step));
            // The filter took it out, or it is from another run.
            if (!found) return flameBoxes(roots);
            const path = zoom.split('/', depth + 1).join('/');
            outside.push({...boxOf(found), path, depth, left: 0, width: 100, ...(path !== zoom && {outside: true})});
            nodes = found.children;
        }
        boxes.push(...outside);
        lay(nodes, outside.length, zoom, 0, outside[outside.length - 1].samples);
        return boxes;
    }
    lay(roots, 0, '', 0, samplesOf(roots) || 1);
    return boxes;
}

export type CallGraph = {
    nodes: (PerfFunctionRow & {
        id: string;
        total: number;
        // Wherever it is called, it is inlined.
        inlined?: boolean;
        // The function and the line that have the most of its samples.
        symbol?: number;
        at?: number;
    })[];
    // Samples with this call in their stack.
    edges: {from: string; to: string; samples: number}[];
};

const MIN_GRAPH_SHARE = 0.005;
// Smaller calls would only be lines that cross the others.
const MIN_CALL_SHARE = 0.02;
const MAX_GRAPH_NODES = 30;

/**
 * Each function once, with the calls between them. Code inlined into a function is part of it, unless `separate` asks for
 * the inlined functions too, which are few once graphTree has left out what is internal to a library.
 */
export function callGraph(
    roots: CallNode[],
    allFunctions: StackFunction[],
    samples: number,
    separate = false,
): CallGraph {
    const functions = separate ? allFunctions.map(({dso, name, own}) => ({dso, name, own})) : allFunctions;
    const idOf = ({dso, name}: {dso: string; name: string}) => `${dso}\t${name}`;
    const called = new Set(allFunctions.filter(fn => !fn.inlined).map(idOf));
    const code = new Map<string, Map<number, number>>();
    const at = new Map<string, Map<number, number>>();
    const nodes: CallGraph['nodes'] = functionCosts(roots, functions)
        .map(row => ({...row, id: idOf(row), total: row.total!, ...(!called.has(idOf(row)) && {inlined: true})}))
        .filter(node => node.total >= samples * MIN_GRAPH_SHARE)
        .sort((a, b) => b.total - a.total || b.samples - a.samples)
        .slice(0, MAX_GRAPH_NODES);
    const shown = new Set(nodes.map(node => node.id));
    const edges = new Map<string, {from: string; to: string; samples: number}>();
    const active = new Set<string>();
    const walk = (list: CallNode[], from?: string) => {
        for (const node of list) {
            const fn: StackFunction = functions[node.fn];
            const inlined = !!fn.inlined;
            const to = inlined && from !== undefined ? from : idOf(fn);
            if (!code.has(to)) code.set(to, new Map());
            if (!at.has(to)) at.set(to, new Map());
            addAll(code.get(to)!, node.code);
            if (to === idOf(fn)) addAll(at.get(to)!, node.at);
            const key = `${from}\n${to}`;
            const first = !inlined && from !== undefined && !active.has(key);
            if (first) {
                active.add(key);
                const edge = edges.get(key);
                if (edge) edge.samples += node.samples;
                else edges.set(key, {from, to, samples: node.samples});
            }
            walk(node.children, to);
            if (first) active.delete(key);
        }
    };
    walk(roots);
    // Small calls are left out, but not the biggest one into a function, which would be left with no caller.
    const hasCaller = new Set<string>();
    const calls = [...edges.values()]
        .filter(edge => shown.has(edge.from) && shown.has(edge.to))
        .sort((a, b) => b.samples - a.samples)
        .filter(edge => {
            const biggest = edge.from !== edge.to && !hasCaller.has(edge.to);
            if (biggest) hasCaller.add(edge.to);
            return biggest || edge.samples >= samples * MIN_CALL_SHARE;
        });
    for (const node of nodes) {
        const symbol = mostOf(code.get(node.id) ?? new Map());
        const line = mostOf(at.get(node.id) ?? new Map());
        if (symbol !== undefined) node.symbol = symbol;
        if (line !== undefined) node.at = line;
    }
    return {nodes, edges: calls};
}

// Swaps the brackets that are part of an operator's name, and those of the unnamed namespace, for characters that aren't
// brackets. The name stays as long as it was.
const NOT_BRACKETS = /\boperator(\(\)|\[\]|<=>|<<=?|>>=?|->\*?|<=?|>=?)|\(anonymous namespace\)/g;

function guardBrackets(name: string): string {
    const guard = (text: string) =>
        text.replace(/[<>()[\]-]/g, c => String.fromCharCode(c.charCodeAt(0) + 0xe000)).replaceAll(' ', '\ue020');
    return name.replace(NOT_BRACKETS, guard);
}

function unguard(text: string): string {
    return text.replace(/[\ue020-\ue07f]/g, c => String.fromCharCode(c.charCodeAt(0) - 0xe000));
}

// The brackets of one, as they are guarded.
const ENDS_IN_OPERATOR = /[\ue020-\ue07f]$/;

function depthOf(text: string): number {
    let depth = 0;
    for (const c of text) {
        if (c === '<' || c === '(' || c === '[') depth++;
        else if (c === '>' || c === ')' || c === ']') depth = Math.max(0, depth - 1);
    }
    return depth;
}

/**
 * A C++ function's name cut down to fit a small box: without its return type, its arguments and its template arguments.
 */
export function shortName(name: string): string {
    const guarded = guardBrackets(name);
    let depth = 0;
    let out = '';
    for (const c of guarded) {
        if (c === '<' || c === '(' || c === '[') {
            // What follows the arguments is only qualifiers and clone suffixes.
            if (c === '(' && depth === 0 && out !== '') break;
            depth++;
        } else if (c === '>' || c === ')' || c === ']') depth = Math.max(0, depth - 1);
        else if (depth === 0) out += c;
    }
    out = out.trim();
    // `operator new` and conversion operators have a space in the name itself.
    const operator = out.search(/\boperator\b/);
    const space = out.lastIndexOf(' ', operator < 0 ? undefined : operator);
    if (space >= 0) out = out.slice(space + 1);
    // The stub that a call into a library goes through is not the function itself.
    return out ? `${unguard(out)}${name.endsWith('@plt') && !out.endsWith('@plt') ? '@plt' : ''}` : name;
}

const MAX_NAME = 1000;
// Of that, for the suffixes of clones.
const MAX_SUFFIX = MAX_NAME / 10;
// The most brackets that are made up for a part that is cut out.
const MAX_BRACKETS = MAX_NAME / 25;

// What a part of a name has to leave behind so that the short name stays what it was: the brackets it closes, what is
// outside of all of them, and those it opens. `depth` is how many are open where it starts.
function outline(part: string, depth: number): string {
    let lowest = depth;
    let now = depth;
    let outside = '';
    // Which brackets are open that opened here. The one before a function's arguments ends its short name.
    const opened: string[] = [];
    for (const c of part) {
        if (c === '<' || c === '(' || c === '[') {
            if (now++ === 0) outside += c;
            opened.push(c);
        } else if (c === '>' || c === ')' || c === ']') {
            opened.pop();
            if (now === 1 && lowest === 0) outside += c;
            now = Math.max(0, now - 1);
            lowest = Math.min(lowest, now);
        } else if (now === 0) outside += c;
    }
    // The last of these brackets is still open.
    if (lowest === 0 && now > 0) outside = outside.slice(0, -1);
    // Apart from an operator, which would be another one with a bracket after it.
    const gap = opened.length > 0 && ENDS_IN_OPERATOR.test(outside) ? ' ' : '';
    return `${'>'.repeat(depth - lowest)}${outside.slice(-2 * MAX_BRACKETS)}${gap}${opened.join('')}`;
}

// How much of the start of a text, up to a length, can stay without leaving more brackets open than can be made up for.
function keepable(chars: Iterable<string>, open: string, close: string): number {
    let [kept, length, depth] = [0, 0, 0];
    for (const c of chars) {
        length++;
        if (open.includes(c)) depth++;
        else if (close.includes(c)) depth = Math.max(0, depth - 1);
        if (depth <= MAX_BRACKETS) kept = length;
    }
    return kept;
}

/**
 * A function's name without the middle of a very long one, which no one reads and everything has to carry. A fingerprint
 * stands in for the middle, as functions are known by their names and two can differ in nothing else.
 */
export function cappedName(name: string): string {
    // Two compilers' clones of a function are matched by what comes before the suffix, so that has to stay the same.
    const suffix = /(?: \[clone [^\]]*\])+$/.exec(name.slice(-MAX_SUFFIX))?.[0] ?? '';
    const base = name.slice(0, name.length - suffix.length);
    if (base.length <= MAX_NAME - MAX_SUFFIX) return name;
    const half = Math.floor(MAX_NAME * 0.35);
    const guarded = guardBrackets(base);
    // What is only whole with its brackets isn't cut in two.
    const around = (at: number) =>
        [...base.matchAll(NOT_BRACKETS)].find(({index, 0: whole}) => index < at && at < index + whole.length)?.index ??
        at;
    const start = around(keepable(guarded.slice(0, half), '<([', '>)]'));
    const end = around(base.length - keepable([...guarded.slice(-half)].reverse(), '>)]', '<(['));
    const depth = depthOf(guarded.slice(0, start));
    const left = unguard(outline(guarded.slice(start, end), depth));
    // Outside of all brackets it would be part of the short name.
    const [open, close] = depth > 0 ? ['', ''] : [ENDS_IN_OPERATOR.test(guarded.slice(0, start)) ? ' <' : '<', '>'];
    const middle = `${open}…${fingerprint(base)}…${close}${left}`;
    return `${base.slice(0, start)}${middle}${base.slice(end)}${suffix}`;
}

/**
 * A label for each function's name: its short name, with the whole of it after that where another function in the list
 * is cut down to the same.
 */
export function distinctLabels(names: string[]): Map<string, string> {
    const labels = new Map(names.map(name => [name, shortName(name)]));
    const uses = new Map<string, number>();
    for (const short of labels.values()) uses.set(short, (uses.get(short) ?? 0) + 1);
    for (const [name, short] of labels) {
        if (uses.get(short)! > 1 && short !== name) labels.set(name, `${short} · ${name}`);
    }
    return labels;
}

/**
 * What fits in a box of the flame graph: the name and the cost if there is room, with as few of the name's outer scopes
 * left out as it takes, then the name without the cost, and at last the start of it. `widthOf` measures a text.
 */
export function boxLabel(name: string, cost: string, room: number, widthOf: (text: string) => number): string {
    const names = [name];
    // The scopes of the type that a conversion operator is named after are not the function's.
    const operator = name.search(/\boperator\b/);
    const scopes = operator < 0 ? name.length : operator;
    for (let i = name.indexOf('::'); i >= 0 && i < scopes; i = name.indexOf('::', i + 2)) names.push(name.slice(i + 2));
    // The first of some texts, each shorter than the one before, that fits. A name can have thousands of scopes.
    const firstFitting = (count: number, textAt: (index: number) => string): string | undefined => {
        let low = 0;
        let high = count;
        while (low < high) {
            const middle = (low + high) >> 1;
            if (widthOf(textAt(middle)) <= room) high = middle;
            else low = middle + 1;
        }
        return low < count ? textAt(low) : undefined;
    };
    const last = names[names.length - 1];
    return (
        firstFitting(names.length, i => `${names[i]} ${cost}`) ??
        firstFitting(names.length, i => names[i]) ??
        firstFitting(last.length - 3, i => `${last.slice(0, last.length - 1 - i)}…`) ??
        ''
    );
}
