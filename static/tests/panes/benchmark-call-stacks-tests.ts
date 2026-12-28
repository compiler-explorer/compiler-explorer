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

import {describe, expect, it} from 'vitest';

import {
    addStackCosts,
    applyFilter,
    boxLabel,
    callGraph,
    callTree,
    cappedName,
    distinctLabels,
    filteredAlike,
    filterTree,
    flameBoxes,
    functionCosts,
    graphTree,
    lineCosts,
    type StackFilter,
    savedFilter,
    shortName,
    stacksOf,
} from '../../../shared/benchmark-call-stacks.js';
import {
    functionTableRows,
    parsePerfFunctions,
    sourceLineCosts,
    stacksNote,
} from '../../../shared/benchmark-perf-functions.js';
import type {PerfFunctionsBlock, StackFunction, StackNode} from '../../../types/execution/perf-functions.interfaces.js';

const NONE = {focus: '', ignore: ''};
const functions: StackFunction[] = [
    {dso: 'bench', name: 'BM_Sort(benchmark::State&)', own: true},
    {dso: 'bench', name: 'void std::sort<int*>(int*, int*)', own: true, inlined: true},
    {dso: 'bench', name: 'void std::__introsort_loop<int*>(int*, int*)', own: true},
    {dso: 'libc.so.6', name: 'malloc', own: false},
];
// BM_Sort calls the sort, which is inlined on line 40 and recurses, and malloc on line 38.
const stacks: StackNode[] = [
    [-1, 0, 40, 80, 0],
    [0, 1, 0, 80, 10],
    [1, 2, 0, 70, 30],
    [2, 2, 0, 40, 40],
    [-1, 0, 38, 20, 5],
    [4, 3, 0, 15, 15],
];
const BLOCK: PerfFunctionsBlock = {
    event: 'cpu-clock:u',
    samples: 100,
    functions: [
        {dso: 'bench', name: functions[2].name, samples: 70, own: true},
        {dso: 'libc.so.6', name: 'malloc', samples: 15, own: false},
        {dso: 'bench', name: functions[0].name, samples: 15, own: true},
    ],
    lines: [
        {line: 38, samples: 5},
        {line: 40, samples: 10},
    ],
    stackFunctions: functions,
    stacks,
};
const roots = callTree(stacks, functions);
// As the server sends it.
const SENT = addStackCosts(BLOCK, roots, functions);

describe('What the call stacks of a run tell', () => {
    it('counts a function once for each stack it is in, and inlined code for the function it is in', () => {
        expect(functionCosts(roots, functions).map(row => [row.name || row.dso, row.samples, row.total])).toEqual([
            [functions[2].name, 70, 70],
            [functions[0].name, 15, 100],
            ['malloc', 15, 15],
        ]);
    });

    it('counts what a line calls for the line', () => {
        expect(lineCosts(roots, functions)).toEqual({
            lines: [
                {line: 38, samples: 5, total: 20},
                {line: 40, samples: 10, total: 80},
            ],
            covered: 100,
        });
        const costs = sourceLineCosts(SENT)!;
        expect(costs.lines.map(({line, percent, amount, detail}) => [line, percent, amount, detail])).toEqual([
            [38, 20, '20.0%', '5.0% self'],
            [40, 80, '80.0%', '10.0% self'],
        ]);
        expect(costs.lines[1].title).toBe('80.0% of the whole run: 10.0% self, 70.0% in calls');
        expect(costs.summary).toBe(
            'The lines of the source, with what they call, account for 100.0% of the whole run.',
        );
    });

    it('counts a line once when it is in a stack twice', () => {
        // f calls itself from line 7.
        const recursive = callTree(
            [
                [-1, 0, 7, 10, 0],
                [0, 0, 7, 10, 4],
                [1, 0, 6, 6, 6],
            ],
            functions,
        );
        expect(lineCosts(recursive, functions)).toEqual({
            lines: [
                {line: 6, samples: 6, total: 6},
                {line: 7, samples: 4, total: 10},
            ],
            covered: 10,
        });
        expect(functionCosts(recursive, functions)[0]).toMatchObject({samples: 10, total: 10});
    });

    it('keeps the stacks that the focus matches, and drops those that ignore does', () => {
        const rows = (focus: string, ignore = '') =>
            functionTableRows(applyFilter(SENT, {focus, ignore}), []).map(row => [
                row.label,
                row.samples,
                row.total ?? '',
            ]);
        const sorting = [
            [functions[2].name, '70', '70.0%'],
            [functions[0].name, '10', '80.0%'],
            ['(left out by Focus or Ignore)', '20', ''],
        ];
        // An inlined function can be asked for as well.
        expect(rows('std::sort')).toEqual(sorting);
        expect(rows('sort<int*>(')).toEqual(sorting);
        expect(rows('', 'LIBC')).toEqual([
            [functions[2].name, '70', '70.0%'],
            [functions[0].name, '15', '85.0%'],
            ['(left out by Focus or Ignore)', '15', ''],
        ]);
        expect(rows('introsort', 'libc')[0]).toEqual([functions[2].name, '70', '70.0%']);
        expect(rows('nothing like it')).toEqual([['(left out by Focus or Ignore)', '100', '']]);
        expect(rows('')).toEqual([
            [functions[2].name, '70', '70.0%'],
            ['malloc', '15', '15.0%'],
            [functions[0].name, '15', '100.0%'],
        ]);
    });

    it('counts a function that is spread over many small calls', () => {
        // 400 callers of malloc, each too small to be sent.
        const callers = Array.from({length: 400}, (_, i) => ({dso: 'bench', name: `f${i}()`, own: true}));
        const all = callers.flatMap((_, i): StackNode[] => [
            [-1, i, 0, 8, 0],
            [2 * i, 400, 0, 8, 8],
        ]);
        const fns = [...callers, functions[3]];
        const part: PerfFunctionsBlock = {
            event: 'cycles:u',
            samples: 3200,
            functions: [{...functions[3], samples: 3200}],
        };
        const tree = callTree(all, fns);
        const sent = {...addStackCosts(part, tree, fns), stackFunctions: fns, stacks: all.slice(0, 200)};
        expect(sent.functions[0]).toMatchObject({name: 'malloc', samples: 3200, total: 3200});
        expect(stacksNote(sent)).toBeUndefined();
        expect(stacksNote(applyFilter(sent, {focus: 'malloc', ignore: ''}))).toBe(
            "The filter keeps 25.0% of the whole run. It can't look into 75.0%, whose call stacks are too rare to be listed.",
        );
    });

    it('says what the filter keeps, and when there are no stacks', () => {
        expect(stacksNote(applyFilter(SENT, {focus: 'introsort', ignore: ''}))).toBe(
            'The filter keeps 70.0% of the whole run.',
        );
        expect(stacksNote({...BLOCK, stacksMissing: true})).toContain('could not be read');
        expect(stacksNote({...BLOCK, splitMissing: true})).toContain('one by one');
        expect(stacksNote({...BLOCK, lines: undefined, splitMissing: true, stacksMissing: true})).toMatch(
            /source lines is missing.*call stacks could not be read/,
        );
    });

    it('takes only text for a filter from a link', () => {
        expect(savedFilter({focus: 5, ignore: 'x'})).toEqual({focus: '', ignore: 'x'});
        expect(savedFilter(undefined)).toEqual(NONE);
        expect(savedFilter('x')).toEqual(NONE);
    });

    it('lays out the flame graph with the calls from different lines together', () => {
        const boxes = flameBoxes(roots).map(box => [box.path, box.depth, box.left, box.width]);
        expect(boxes).toEqual([
            ['0', 0, 0, 100],
            ['0/1', 1, 0, 80],
            ['0/1/2', 2, 0, 70],
            ['0/1/2/2', 3, 0, 40],
            ['0/3', 1, 80, 15],
        ]);
        const zoomed = flameBoxes(roots, '0/1/2').map(box => [box.path, box.width, !!box.outside]);
        expect(zoomed).toEqual([
            ['0', 100, true],
            ['0/1', 100, true],
            ['0/1/2', 100, false],
            ['0/1/2/2', (100 * 40) / 70, false],
        ]);
        // A box of another run, or one that is filtered out.
        expect(flameBoxes(roots, '0/9')).toEqual(flameBoxes(roots));
        expect(flameBoxes([])).toEqual([]);
    });

    it('joins the functions by their calls', () => {
        const {nodes, edges} = callGraph(roots, functions, 100);
        expect(nodes.map(node => [node.name, node.total, node.samples])).toEqual([
            [functions[0].name, 100, 15],
            [functions[2].name, 70, 70],
            ['malloc', 15, 15],
        ]);
        const [bm, loop, malloc] = nodes.map(node => node.id);
        expect(edges).toEqual([
            {from: bm, to: loop, samples: 70},
            {from: loop, to: loop, samples: 40},
            {from: bm, to: malloc, samples: 15},
        ]);
    });

    it('leaves no called function without a caller, however small its calls', () => {
        const nodes: StackNode[] = [
            [-1, 0, 0, 600, 594],
            [0, 3, 0, 6, 6],
            [-1, 2, 0, 400, 396],
            [2, 3, 0, 4, 4],
        ];
        const {edges} = callGraph(callTree(nodes, functions), functions, 1300);
        expect(edges.map(edge => edge.samples)).toEqual([6]);
    });

    describe('with what is internal to a library left out', () => {
        // BM_Sort sorts with a function of its own, which the library calls, and which allocates.
        const all: StackFunction[] = [
            ...functions,
            {dso: 'bench', name: 'less(int, int)', own: true},
            {dso: 'libc.so.6', name: '_int_malloc', own: false},
        ];
        const tree = callTree(
            [
                [-1, 0, 40, 90, 0],
                [0, 1, 0, 90, 10],
                [1, 2, 0, 80, 20],
                [2, 2, 0, 60, 30],
                [3, 4, 12, 30, 10],
                [4, 3, 0, 20, 5],
                [5, 5, 0, 15, 15],
            ],
            all,
        );

        it('shows a library where it is entered, and what it calls of the program', () => {
            const boxes = flameBoxes(graphTree(tree, all, false)).map(box => [
                shortName(all[box.fn].name),
                box.samples,
                box.self,
                box.folded,
            ]);
            expect(boxes).toEqual([
                ['BM_Sort', 90, 0, false],
                ['std::sort', 90, 60, true],
                ['less', 30, 10, false],
                ['malloc', 20, 20, true],
            ]);
            expect(flameBoxes(graphTree(tree, all, true))).toHaveLength(7);
        });

        it('knows the assembly and the source line of a box', () => {
            const [bm, sort, less, malloc] = flameBoxes(graphTree(tree, all, false));
            // The sort itself is inlined, and most of its time is in the loop that it calls.
            expect([bm.symbol, sort.symbol, less.symbol, malloc.symbol]).toEqual([0, 2, 4, undefined]);
            expect([bm.line, sort.line, less.line, malloc.line]).toEqual([40, 40, 12, 12]);
        });

        it('counts a function that calls itself once', () => {
            const recursive = callTree(
                [
                    [-1, 4, 0, 10, 1],
                    [0, 4, 0, 9, 4],
                    [1, 4, 0, 5, 5],
                ],
                all,
            );
            const boxes = flameBoxes(graphTree(recursive, all, false));
            expect(boxes.map(box => [box.samples, box.self])).toEqual([[10, 10]]);
        });

        it('keeps an inlined function in the call graph', () => {
            const {nodes, edges} = callGraph(graphTree(tree, all, false), all, 90, true);
            expect(nodes.map(node => [shortName(node.name), node.total, node.samples, !!node.inlined])).toEqual([
                ['std::sort', 90, 60, true],
                ['BM_Sort', 90, 0, false],
                ['less', 30, 10, false],
                ['malloc', 20, 20, false],
            ]);
            expect(nodes.map(node => [node.symbol, node.at])).toEqual([
                [2, 40],
                [0, 40],
                [4, 12],
                [undefined, 12],
            ]);
            expect(edges.map(edge => edge.samples)).toEqual([90, 30, 20]);
        });
    });

    it('puts as much on a box as there is room for', () => {
        const label = (room: number, name = 'std::vector::push_back') =>
            boxLabel(name, '39%', room, text => text.length);
        expect(label(26)).toBe('std::vector::push_back 39%');
        expect(label(25)).toBe('vector::push_back 39%');
        expect(label(13)).toBe('push_back 39%');
        expect(label(12)).toBe('push_back');
        expect(label(6)).toBe('push_…');
        expect(label(3)).toBe('');
        expect(label(23, 'Text::operator std::string')).toBe('operator std::string');
        // However long the name is, it is measured only a few times.
        let measured = 0;
        const count = (text: string) => {
            measured++;
            return text.length;
        };
        expect(boxLabel(`${'ns::'.repeat(20000)}f`, '39%', 9, count)).toBe('ns::f 39%');
        expect(boxLabel('x'.repeat(100000), '39%', 6, count)).toBe('xxxxx…');
        expect(measured).toBeLessThan(100);
    });

    it('goes without where the server sent no stacks, or ones that make no sense', () => {
        const {stackFunctions, stacks: _, ...plain} = BLOCK;
        expect(applyFilter(plain, {focus: 'x', ignore: ''})).toBe(plain);
        expect(stacksOf(plain, undefined, NONE)).toBeUndefined();
        expect(parsePerfFunctions(JSON.stringify(SENT))).toEqual(SENT);
        expect(parsePerfFunctions(JSON.stringify({...BLOCK, stacks: [[-1, 0]]}))?.stacks).toBeUndefined();
        expect(parsePerfFunctions(JSON.stringify({...BLOCK, stackFunctions: 'x'}))).toEqual(plain);
        // A node of a caller or function that isn't there.
        expect(
            callTree(
                [
                    [5, 0, 0, 1, 1],
                    [-1, 9, 0, 1, 1],
                ],
                functions,
            ),
        ).toEqual([]);
    });

    it('compares a benchmark without stacks only when there is no filter', () => {
        const samples = {samples: 10, functions: []};
        const block = {
            ...BLOCK,
            benchmarks: [
                {name: 'A', stacks: BLOCK.stacks, ...samples},
                {name: 'B', ...samples},
            ],
        };
        const alike = (filter: StackFilter) => {
            const [a, b] = applyFilter(block, filter).benchmarks!;
            return [filteredAlike(a, a), filteredAlike(a, b)];
        };
        expect(alike(NONE)).toEqual([true, true]);
        expect(alike({focus: 'x', ignore: ''})).toEqual([true, false]);
    });

    it('does not compare what the filter can hardly look into', () => {
        // Everything is in the same function, but only one of them has its calls listed.
        const entry = {name: 'A', samples: 100, functions: []};
        const [seen, unseen, mostly] = [0, 100, 5].map(unclear => ({...entry, kept: 100, unclear}));
        expect(filteredAlike(seen, unseen)).toBe(false);
        expect(filteredAlike(unseen, seen)).toBe(false);
        expect(filteredAlike(seen, mostly)).toBe(true);
        // The rare calls of the one can be all that the filter keeps of the other.
        const [some, none] = [
            {...entry, kept: 8, unclear: 0},
            {...entry, kept: 0, unclear: 8},
        ];
        expect(filteredAlike(some, none)).toBe(false);
        expect(filteredAlike(some, {...none, unclear: 1})).toBe(true);
        expect(filteredAlike(some, {...none, unclear: 0})).toBe(true);
    });

    it('shortens names', () => {
        const cases = [
            ['BM_Sort(benchmark::State&)', 'BM_Sort'],
            ['void std::__introsort_loop<int*, long>(int*, int*, long)', 'std::__introsort_loop'],
            ['split[abi:cxx11](std::basic_string_view<char>)', 'split'],
            ['std::vector<int, std::allocator<int> >::operator[](unsigned long)', 'std::vector::operator[]'],
            ['Less::operator()(int, int) const', 'Less::operator()'],
            ['bool operator< <char>(A<char> const&, A<char> const&)', 'operator<'],
            ['operator new(unsigned long)', 'operator new'],
            ['(anonymous namespace)::run(int) [clone .cold]', '(anonymous namespace)::run'],
            ['void apply_operator<short>(unsigned)', 'apply_operator'],
            ['main', 'main'],
            ['memchr@plt', 'memchr@plt'],
            ['std::ios_base::_M_init()@plt', 'std::ios_base::_M_init@plt'],
        ];
        for (const [name, short] of cases) expect(shortName(name)).toBe(short);
    });
});

describe('distinctLabels', () => {
    it('shortens names, and keeps apart those that would look the same', () => {
        const insert = 'void std::vector<int>::insert(int)';
        const other = 'void std::vector<long>::insert(long)';
        const labels = distinctLabels([
            'void sum<int>(std::vector<int> const&)',
            insert,
            other,
            'hot',
            'hot [clone .cold]',
        ]);
        expect([...labels.values()]).toEqual([
            'sum',
            `std::vector::insert · ${insert}`,
            `std::vector::insert · ${other}`,
            'hot',
            'hot · hot [clone .cold]',
        ]);
    });

    it('counts a function that is listed twice once', () => {
        expect(distinctLabels(['int f(int)', 'int f(int)']).get('int f(int)')).toBe('f');
    });
});

describe('The filter', () => {
    it('goes by the names that are shown, and by the rest only for what is in brackets', () => {
        const name = 'std::istream& std::getline<char>(std::istream&, std::basic_string<char>&)';
        const functions = [{dso: 'libstdc++.so.6', name, own: false}];
        const roots = [{fn: 0, line: 0, samples: 10, self: 10, children: []}];
        const keeps = (focus: string) => filterTree(roots, functions, {focus, ignore: ''}).length === 1;
        expect(['std::getline', 'GETLINE', 'libstdc++', 'getline<char>', '(std::istream&'].map(keeps)).toEqual(
            Array(5).fill(true),
        );
        expect(['basic_string', 'std::istream'].map(keeps)).toEqual([false, false]);
        // What the program's own file is called isn't shown, and can differ between two that are compared.
        const own = [{dso: 'mybench', name: 'work()', own: true}];
        expect(filterTree(roots, own, {focus: 'bench', ignore: ''})).toEqual([]);
    });

    it('goes by the whole name where that is shown to tell two functions apart', () => {
        const functions = ['int work<int>(int)', 'long work<long>(long)', 'long other(long)'].map(name => ({
            dso: 'a.out',
            name,
            own: true,
        }));
        const roots = functions.map((_, fn) => ({fn, line: 0, samples: 10, self: 10, children: []}));
        expect(filterTree(roots, functions, {focus: 'long', ignore: ''}).map(({fn}) => fn)).toEqual([1]);
    });
});

describe('cappedName', () => {
    const long = (middle: string) => `f<${'a'.repeat(1500)}${middle}${'z'.repeat(1500)}>()`;

    it('cuts the middle out of a very long name only, and only once', () => {
        expect(cappedName('f<int>()')).toBe('f<int>()');
        const capped = cappedName(long('int'));
        expect(capped.length).toBeLessThanOrEqual(1000);
        expect(capped).toMatch(/^f<a+…[0-9a-f]{8}…z+>\(\)$/);
        expect(cappedName(capped)).toBe(capped);
    });

    it('keeps two functions apart that differ only in what is cut out', () => {
        expect(cappedName(long('int'))).not.toBe(cappedName(long('char')));
    });

    it('leaves the short name what it was, whatever brackets are cut out', () => {
        const args = (n: number, open: string, close: string) => `${open.repeat(n)}int${close.repeat(n)}`;
        const names = [
            `void lib::Deep<${args(20, 'Pair<', '>')}, ${'x'.repeat(2000)}>::run<${args(9, 'P<', '>')}>(int)`,
            `Deep<${'x'.repeat(600)}>::run(${args(400, 'P<', '>')}, ${'y'.repeat(900)})`,
            `Deep<${'x'.repeat(400)}, ${args(30, 'Pair<', '>')}${', int'.repeat(300)}>::operator()(int) const`,
            `lib::Deep<${'x, '.repeat(200)}int>::(anonymous namespace)::run<${args(9, 'P<', '>')}>(${'y'.repeat(900)})`,
            `Deep<${'P<'.repeat(50)}long${', int'.repeat(250)}${'> '.repeat(50)}>::run(${'double, '.repeat(90)}int)`,
            `Holder<std::tuple<${'L<1000>, '.repeat(70)}int>>::run(std::tuple<${'L<1000>, '.repeat(70)}int> const&) const`,
            `bool Box<${'int, '.repeat(100)}int>::operator<(${'int, '.repeat(200)}int) const`,
            `run(${'P<'.repeat(300)}int${'>'.repeat(300)})`,
            `Deep<${'x, '.repeat(200)}&f::operator< <int>, ${'y, '.repeat(300)}int>::operator->()`,
        ];
        for (const name of names) {
            const capped = cappedName(name);
            expect(capped.length).toBeLessThanOrEqual(1000);
            expect(shortName(capped)).toBe(shortName(name));
            expect(cappedName(capped)).toBe(capped);
        }
    });

    it('leaves the suffix of a clone, without which two of a function are the same', () => {
        const [whole, first, second] = ['', ' [clone .isra.0]', ' [clone .part.0] [clone .cold]'].map(suffix =>
            cappedName(`${long('int')}${suffix}`),
        );
        expect(first).toBe(`${whole} [clone .isra.0]`);
        expect(second).toBe(`${whole} [clone .part.0] [clone .cold]`);
        expect(cappedName(second)).toBe(second);
    });

    it('cuts a name the same whether or not its clone suffix is what makes it too long', () => {
        for (const length of [880, 890, 900, 983, 1000]) {
            const base = `sort<${'x'.repeat(length - 8)}>()`;
            const clone = cappedName(`${base} [clone .isra.0]`);
            expect(clone).toBe(`${cappedName(base)} [clone .isra.0]`);
            expect(clone.length).toBeLessThanOrEqual(1000);
        }
    });
});
