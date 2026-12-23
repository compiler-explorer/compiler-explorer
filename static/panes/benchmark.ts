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

import {Chart, ChartConfiguration, ChartDataset, Plugin} from 'chart.js';

import type {Language} from '../../types/languages.interfaces.js';
import 'chart.js/auto';

import fileSaver from 'file-saver';
import $ from 'jquery';
import * as monaco from 'monaco-editor';

import {
    applyFilter,
    distinctLabels,
    FOCUS_TITLE,
    filteredAlike,
    filterSees,
    IGNORE_TITLE,
    isFiltering,
    type StackFilter,
    savedFilter,
    shortName,
    stacksOf,
} from '../../shared/benchmark-call-stacks.js';
import {hostWarning, type PaneDescription, pairRows, paneLabels} from '../../shared/benchmark-compare.js';
import {
    CHANGE_TITLE,
    COMPARE_NONE_LABEL,
    COMPARE_TITLE,
    functionCompareRows,
    functionTableRows,
    parsePerfFunctions,
    SCOPE_NOTE,
    SHARE_TITLE_BENCHMARK,
    SHARE_TITLE_RUN,
    sourceLineCosts,
    stacksNote,
    TIME_TITLE,
    TOTAL_COST_TITLE,
    TOTAL_COST_TITLE_RUN,
    UNLISTED_TIME,
    UNLISTED_TITLE,
    unclearNote,
} from '../../shared/benchmark-perf-functions.js';
import {pprofFile} from '../../shared/benchmark-pprof.js';
import {
    ArchivedBenchmarks,
    BenchmarkRow,
    DEFAULT_BENCHMARK_ARGS,
    DEFAULT_BENCHMARK_LIB,
    describeArchive,
    describeRatio,
    divisorFor,
    findNoop,
    formatNs,
    formatNumber,
    HARDWARE_GROUP_TITLE,
    hardwareCell,
    hardwareNote,
    isNoop,
    linkedDebugLibrary,
    looksOptimised,
    looksOptimisedAway,
    Normalisation,
    offeredPerfEvent,
    ParsedBenchmarks,
    parseArchivedQuickBench,
    parseBenchmarkJson,
    perfEventLabel,
    pickTimeUnit,
    resultsNotice,
    sameSource,
    shortRatio,
    sourceFingerprint,
    stddevOf,
    suitsLineChart,
    TimeMetric,
    timeOf,
    useLogArgAxis,
} from '../../shared/benchmark-results.js';
import {speedscopeFile} from '../../shared/benchmark-speedscope.js';
import {
    CompilationRequest,
    CompilationRequestOptions,
    CompilationResult,
} from '../../types/compilation/compilation.interfaces.js';
import type {CompilerInfo} from '../../types/compiler.interfaces.js';
import {PerfEventOptionName, RuntimeToolType} from '../../types/execution/execution.interfaces.js';
import type {PerfFunctionsBlock} from '../../types/execution/perf-functions.interfaces.js';
import {Artifact, ArtifactType} from '../../types/tool.interfaces.js';
import {getQuickBenchArchive, getQuickBenchPerf} from '../api/api.js';
import type {StatusWording} from '../compiler-service.js';
import type {SourceCostLine} from '../event-map.js';
import {extendConfig} from '../monaco-config.js';
import {options} from '../options.js';
import {openInPerfetto} from '../perfetto.js';
import type {SiteSettings} from '../settings.js';
import {speedscopeJsonUrl} from '../speedscope.js';
import type {Theme} from '../themes.js';
import {gzipped} from '../utils.js';
import {
    backgroundBehind,
    type CallGraphScale,
    type CallGraphView,
    dragToScroll,
    focusBox,
    focusFolded,
    namedText,
    renderBlockGraph,
    renderCallGraph,
    renderFlameGraph,
} from './benchmark-graphs.js';
import {ExecutorState} from './executor.interfaces.js';
import {Executor} from './executor.js';
import {PaneState} from './pane.interfaces.js';
import {
    describePerfFunction,
    formatPercent,
    functionOnShow,
    heatLevel,
    inBenchmark,
    lineOfInstruction,
    PerfFunction,
    parsePerfAnnotation,
} from './quick-bench-perf.js';

export type ChartMode = 'auto' | 'bar';

type PerfView = 'table' | 'flame' | 'graph';

export type BenchmarkState = ExecutorState & {
    chartMode?: ChartMode;
    normalisation?: Normalisation;
    baseline?: string;
    showNoop?: boolean;
    showCounters?: boolean;
    timeMetric?: TimeMetric;
    // The event the perf annotation is sampled on, if the user picked one; the host's own event otherwise.
    perfEvent?: string;
    // The benchmark pane these results are shown beside, by its id.
    comparePane?: number;
    // Whether the editor's lines are coloured by their time while the annotation is on show.
    showSourceCosts?: boolean;
    // How the functions are shown, where the call stacks are known, and which stacks are left out.
    perfView?: PerfView;
    perfFilter?: StackFilter;
    // Whether the graphs show what a library calls within itself.
    perfInternals?: boolean;
    // Whether the assembly is shown as a graph of its blocks.
    perfBlocks?: boolean;
    // A Quick Bench id whose original results the pane can show alongside its own runs. /qb/ links set it, and the pane
    // saves it only while the editor still holds that link's code, along with the compiler and options the link loaded
    // with, which is what Quick Bench ran.
    archived?: string;
    archivedCompiler?: string;
    archivedOptions?: string;
    // A fingerprint of the code Quick Bench ran. Saved state can lag an edit by the editor's change delay, so a restored
    // pane checks its code against this rather than trusting that the two were saved together.
    archivedCode?: string;
};

type ResultSource = 'archive' | 'live';
type ResultView = 'chart' | 'perf';

// Quick Bench's perf annotation for an archived link, fetched the first time someone asks to see it.
type ArchivedPerf =
    | {id: string; state: 'loading'}
    | {id: string; state: 'loaded'; functions: PerfFunction[]}
    | {id: string; state: 'error'};

// Another benchmark pane, as far as its events have told: what it is, and its latest run.
type RanWith = {compiler: string; options: string};

type OtherPane = PaneDescription & {result?: CompilationResult; ranWith?: RanWith; run?: LiveRun};

// What a run on Compiler Explorer left behind.
type LiveRun = {
    parsed?: ParsedBenchmarks;
    perf?: PerfFunction[];
    functions?: PerfFunctionsBlock;
};

// The other pane's results, while they are shown beside this pane's.
type Comparison = {label: string; parsed: ParsedBenchmarks; functions?: PerfFunctionsBlock};

const RUN_ADVICE = 'Compare results within one run, not across runs.';
const COMPARE_ADVICE =
    'The two sets of results are separate runs, so a small difference may be no more than the variation between runs.';

type TableColumn = {
    title: string;
    cell: (row: BenchmarkRow) => string;
    // Hardware counter columns: the counter's description for the header, and each cell's working for its tooltip.
    hardware?: boolean;
    hint?: string;
    cellHint?: (row: BenchmarkRow) => string | undefined;
    unavailable?: (row: BenchmarkRow) => boolean;
};

const PALETTE = ['#4e79a7', '#f28e2b', '#e15759', '#76b7b2', '#59a14f', '#edc948', '#b07aa1', '#ff9da7', '#9c755f'];
const NOOP_COLOUR = '#888888';

// Draws a stddev whisker on each bar or point; chart.js has no error bars of its own.
function errorBarPlugin(getStddev: (datasetIndex: number, index: number) => number | undefined): Plugin {
    return {
        id: 'ceErrorBars',
        afterDatasetsDraw(chart) {
            const ctx = chart.ctx;
            const yScale = chart.scales.y;
            ctx.save();
            ctx.strokeStyle = (chart.options.color as string) || '#000';
            ctx.lineWidth = 1;
            chart.data.datasets.forEach((dataset, di) => {
                const meta = chart.getDatasetMeta(di);
                if (meta.hidden) return;
                meta.data.forEach((element, i) => {
                    const sd = getStddev(di, i);
                    const raw = dataset.data[i] as number | {x: number; y: number} | null;
                    const value = typeof raw === 'number' ? raw : raw?.y;
                    if (sd === undefined || value === undefined || !(sd > 0)) return;
                    const x = element.x;
                    const top = yScale.getPixelForValue(value + sd);
                    const bottom = yScale.getPixelForValue(Math.max(value - sd, yScale.min));
                    ctx.beginPath();
                    ctx.moveTo(x, top);
                    ctx.lineTo(x, bottom);
                    ctx.moveTo(x - 4, top);
                    ctx.lineTo(x + 4, top);
                    ctx.moveTo(x - 4, bottom);
                    ctx.lineTo(x + 4, bottom);
                    ctx.stroke();
                });
            });
            ctx.restore();
        },
    };
}

// Labels only the 1, 2 and 5 ticks of a log axis; labelling every minor tick makes them overlap.
function logTickLabel(value: number): string {
    if (!(value > 0)) return '';
    const mantissa = Math.round(value / 10 ** Math.floor(Math.log10(value)));
    return [1, 2, 5].includes(mantissa) ? formatNumber(value) : '';
}

const NO_FILTER: StackFilter = {focus: '', ignore: ''};

export class Benchmark extends Executor {
    private chartMode: ChartMode = 'auto';
    private normalisation: Normalisation = 'absolute';
    private baseline?: string;
    private showNoop = false;
    private showCounters = true;
    private timeMetric: TimeMetric = 'cpu';
    private perfEvent?: string;
    private parsed?: ParsedBenchmarks;
    private resultsRoot: JQuery<HTMLElement>;
    private chart?: Chart;
    private cached = false;
    private notice?: string;
    private unoptimised = false;
    private archived?: string;
    private archive?: ArchivedBenchmarks;
    private resultSource: ResultSource = 'archive';
    private closed = false;
    private liveRuns = 0;
    // What the pane loaded with from the /qb/ link, which is what the archived results are for.
    private archiveSource?: string;
    private archiveCompilerId?: string;
    private archiveOptions?: string;
    private archiveApplied = false;
    private archiveSaved = false;
    private archiveFingerprint?: string;
    private view: ResultView = 'chart';
    private perf?: ArchivedPerf;
    // perf's annotation of this pane's latest run, from hosts that record one.
    private livePerf?: PerfFunction[];
    // Where that run's samples were taken, by function, libraries included.
    private liveFunctions?: PerfFunctionsBlock;
    // The benchmark whose samples the table counts, by name; the whole run's if not set.
    private perfScope?: string;
    // Whether the whole run was picked, rather than nothing yet.
    private perfWholeRun = false;
    // The line that the box pointed at or pinned in a graph is for.
    private graphLine?: number;
    private scopedPerf?: {all: PerfFunction[]; instructions: [number, number][]; functions: PerfFunction[]};
    // What the benchmark in perfScope is compared with, function by function: another benchmark of the run, with
    // THIS_RUN before its name, one of the compared pane's, with OTHER_RUN, or '' for nothing. If not set, the same benchmark in the
    // compared pane, if there is one.
    private perfCompare?: string;
    // Why some benchmarks aren't offered to compare with, if a filter is the reason.
    private unseenNote?: string;
    private static readonly THIS_RUN = 'run:';
    private static readonly OTHER_RUN = 'pane:';
    // The other panes that run programs, by id. Only those with benchmark results can be compared with.
    private otherPanes = new Map<number, OtherPane>();
    private comparePane?: number;
    private showSourceCosts = true;
    private perfView: PerfView = 'table';
    private perfFilter: StackFilter = {focus: '', ignore: ''};
    // The box of the flame graph that takes the whole width, if any.
    private flameZoom = '';
    private perfInternals = false;
    // The box of the graph whose details stay on show, if any.
    private graphPin?: string;
    // What that box is called, and the function that has its assembly, if any.
    private pinnedCode?: {label: string; symbol?: string};
    // What is on show, which is the table when there are no stacks to draw.
    private perfViewShown: PerfView = 'table';
    // How big the user made the call graph; it fits the pane if not set.
    private callGraphScale?: CallGraphScale;
    private callGraphView?: CallGraphView;
    // The part of the pane's height that the user gave the graph; it takes what it needs, up to a limit, if not set.
    private graphShare?: number;
    // The same for the table of functions.
    private tableShare?: number;
    // Whether the graph has the whole pane, without the disassembly.
    private graphExpanded = false;
    // The line of the editor that is marked for what is pointed at in the graph, or -1.
    private linkedLine = -1;
    // The size that the graph was last drawn for.
    private graphDrawnFor = '';
    // The code of the latest run, whose lines the costs are of, and what the editor was last told.
    private ranSource?: string;
    private sentCosts = '[]';
    private perfFunction = 0;
    // The name of the function that the user picked, if any, which is then the one on show in every run that has it.
    private perfPicked?: string;
    // The benchmark it was picked in, which shows it even without samples.
    private perfPickedIn?: string;
    // The functions that the table and the graphs number.
    private perfChoices: PerfFunction[] = [];
    private perfEditor?: monaco.editor.IStandaloneCodeEditor;
    private perfDecorations?: monaco.editor.IEditorDecorationsCollection;
    // What the editor holds, so a redraw only replaces it when the function to show has changed.
    private perfShown?: PerfFunction;
    private perfListed?: PerfFunction[];
    private perfListedOf = '';
    // Whether the assembly is a graph of the function's blocks, all of them or without most of the cold ones.
    private perfBlocks = false;
    private allBlocks = false;
    // The cold blocks that the user asked for, by address, in the function whose blocks were last drawn.
    private openedBlocks = new Set<string>();
    private blocksOf?: PerfFunction;
    // What was last drawn, so that a redraw of the pane leaves it as it is.
    private blocksDrawnFor = '';
    private blocksScale?: CallGraphScale;
    private blocksView?: CallGraphView;

    override initialize(state: PaneState & BenchmarkState): void {
        // A new pane links Google Benchmark and runs repetitions; a restored one keeps whatever the user chose.
        const withDefaults: PaneState & BenchmarkState = {
            ...state,
            libs: state.libs ?? [DEFAULT_BENCHMARK_LIB],
            execArgs: state.execArgs ?? DEFAULT_BENCHMARK_ARGS,
        };
        this.chartMode = state.chartMode ?? 'auto';
        this.normalisation = state.normalisation ?? 'absolute';
        this.baseline = state.baseline;
        this.showNoop = state.showNoop ?? false;
        this.showCounters = state.showCounters ?? true;
        this.timeMetric = state.timeMetric ?? 'cpu';
        this.perfEvent = offeredPerfEvent(state.perfEvent, options.benchmarkPerfEvents);
        this.comparePane = state.comparePane;
        this.showSourceCosts = state.showSourceCosts ?? true;
        this.perfView = state.perfView === 'flame' || state.perfView === 'graph' ? state.perfView : 'table';
        this.perfFilter = savedFilter(state.perfFilter);
        this.perfInternals = state.perfInternals === true;
        this.perfBlocks = state.perfBlocks === true;
        this.archived = state.archived;
        if (this.archived) {
            this.archiveSaved = true;
            this.archiveFingerprint = state.archivedCode;
            this.archiveCompilerId = state.archivedCompiler ?? state.compiler;
            this.archiveOptions = state.archivedOptions ?? state.options ?? '';
        }
        super.initialize(withDefaults);
        this.eventHub.on('executor', this.onOtherPane, this);
        this.eventHub.on('executeResult', this.onOtherResult, this);
        this.eventHub.on('executorClose', this.onOtherClose, this);
        // Which doesn't say what the new name is.
        this.eventHub.on('renamePane', () => this.eventHub.emit('findExecutors'));
        // Panes that were here first say who they are, and are then asked for their results.
        this.eventHub.emit('findExecutors');
        if (this.archived) void this.loadArchive(this.archived);
    }

    private onOtherPane(
        id: number,
        compiler: CompilerInfo | null,
        compilerOptions: string,
        _editorId: number,
        _treeId: number,
        _sourceName?: string,
        paneName?: string,
    ): void {
        if (id === this.id || this.closed) return;
        const known = this.otherPanes.get(id);
        const label = {compiler: compiler?.name, options: compilerOptions, paneName};
        if (known) {
            if (known.compiler === label.compiler && known.options === label.options && known.paneName === paneName) {
                return;
            }
            Object.assign(known, label);
        } else {
            this.otherPanes.set(id, {id, ...label});
            this.eventHub.emit('resendExecution', id);
        }
        if (this.otherPanes.get(id)?.result) this.redraw();
    }

    private onOtherResult(
        id: number,
        _compiler: CompilerInfo | null,
        result: CompilationResult,
        _language: Language,
        ranWith?: RanWith,
    ): void {
        if (id === this.id || this.closed) return;
        // One that isn't known has closed before its run finished, or is about to say what it is.
        const pane = this.otherPanes.get(id);
        // Panes that start later ask for results again, and everyone hears the answer.
        if (!pane || pane.result === result) return;
        const offered = Benchmark.hasResults(pane.result) || Benchmark.hasResults(result);
        pane.result = result;
        pane.ranWith = ranWith;
        pane.run = undefined;
        if (offered) this.redraw();
    }

    private onOtherClose(id: number): void {
        if (id === this.id || this.closed || !this.otherPanes.delete(id)) return;
        if (this.comparePane === id) {
            this.comparePane = undefined;
            this.updateState();
        }
        this.redraw();
    }

    private static executionOf(result: CompilationResult | undefined): CompilationResult | undefined {
        // A project build nests the execution under execResult; an execution-only compile returns it directly. Neither
        // is there if the build failed.
        return result?.execResult ?? (result?.didExecute ? result : undefined);
    }

    private static hasResults(result: CompilationResult | undefined): boolean {
        return !!Benchmark.executionOf(result)?.artifacts?.some(a => a.type === ArtifactType.googlebenchmarkjson);
    }

    private static readRun(exec: CompilationResult | undefined): LiveRun {
        const textOf = (type: ArtifactType) => {
            const artifact = exec?.artifacts?.find(a => a.type === type);
            return artifact && Benchmark.decode(artifact);
        };
        const json = textOf(ArtifactType.googlebenchmarkjson);
        const annotation = textOf(ArtifactType.perfannotation);
        const perf = annotation ? parsePerfAnnotation(annotation) : [];
        const functions = textOf(ArtifactType.perffunctions);
        return {
            parsed: json === undefined ? undefined : parseBenchmarkJson(json),
            perf: perf.length > 0 ? perf : undefined,
            functions: functions === undefined ? undefined : parsePerfFunctions(functions),
        };
    }

    // The results shown beside this pane's own. Quick Bench's archived ones are from other machines, so they stay alone.
    private comparison(): Comparison | undefined {
        if (this.comparePane === undefined || this.showingArchive() || !this.parsed?.rows.length) return undefined;
        const pane = this.otherPanes.get(this.comparePane);
        if (!pane?.result) return undefined;
        pane.run ??= Benchmark.readRun(Benchmark.executionOf(pane.result));
        const {parsed, functions} = pane.run;
        if (!parsed?.rows.length) return undefined;
        return {label: this.paneLabel(pane.id), parsed, functions};
    }

    // A pane with results is called by what they are of, not by what has been picked for its next run.
    private paneLabel(id: number): string {
        const self: PaneDescription = {
            id: this.id,
            compiler: this.compiler?.name,
            options: this.options,
            paneName: this.paneName,
            ...this.ranWith,
        };
        const others = [...this.otherPanes.values()].map(pane => ({...pane, ...pane.ranWith}));
        return paneLabels([self, ...others]).get(id) ?? `#${id}`;
    }

    private async loadArchive(id: string): Promise<void> {
        try {
            const response = await getQuickBenchArchive(id);
            if (!response.ok) return;
            const archive = parseArchivedQuickBench(await response.json());
            // The pane may have dropped the archive meanwhile, finding its code isn't what Quick Bench ran.
            if (this.archived !== id) return;
            this.archive = archive;
        } catch {
            return;
        }
        if (!this.closed) this.redraw();
    }

    override getInitialHTML(): string {
        // The executor's layout, with the results area at the top of the scrolling output so the program's own
        // output (and any compile errors) stay underneath it.
        const root = $('<div/>').html($('#executor').html());
        root.find('pre.content').prepend($('#benchmark-results').html());
        return root.html();
    }

    override initializeStateDependentProperties(state: PaneState & BenchmarkState): void {
        super.initializeStateDependentProperties(state);
        this.resultsRoot = this.domRoot.find('.benchmark-results');
        const menu = this.resultsRoot.find('.benchmark-chart-menu');
        menu.find('[data-chart-mode]').on('click', e => {
            this.chartMode = $(e.currentTarget).data('chart-mode') as ChartMode;
            this.onUserChange();
        });
        menu.find('[data-normalisation]').on('click', e => {
            this.normalisation = $(e.currentTarget).data('normalisation') as Normalisation;
            this.onUserChange();
        });
        menu.find('[data-time-metric]').on('click', e => {
            this.timeMetric = $(e.currentTarget).data('time-metric') as TimeMetric;
            this.onUserChange();
        });
        menu.find('.benchmark-show-noop').on('click', () => {
            this.showNoop = !this.showNoop;
            this.onUserChange();
        });
        menu.find('.benchmark-show-counters').on('click', () => {
            this.showCounters = !this.showCounters;
            this.onUserChange();
        });
        this.resultsRoot.find('.benchmark-download').on('click', () => this.downloadChart());
        this.resultsRoot.find('.benchmark-source button').on('click', e => {
            this.resultSource = $(e.currentTarget).data('source') as ResultSource;
            // Each run has its own annotation, if any, so a run without one shows its chart.
            if (!this.perfOffered()) this.view = 'chart';
            this.loadArchivedPerfIfShown();
            this.redraw();
        });
        this.resultsRoot.find('.benchmark-view button').on('click', e => {
            this.view = $(e.currentTarget).data('view') as ResultView;
            // The source asked for may be one that no longer applies, so start from the one on show.
            this.resultSource = this.showingArchive() ? 'archive' : 'live';
            // Asking for an annotation the shown run doesn't have shows the run that has one.
            if (this.view === 'perf' && !this.perfOffered()) {
                this.resultSource = this.showingArchive() ? 'live' : 'archive';
            }
            this.loadArchivedPerfIfShown();
            this.redraw();
        });
        this.resultsRoot.find('.benchmark-perf-scope').on('change', e => {
            const before = this.perfScope;
            this.perfScope = String($(e.target).val()) || undefined;
            this.perfWholeRun = this.perfScope === undefined;
            // Going over to the one it was compared with turns the comparison around.
            if (before && this.perfCompare === `${Benchmark.THIS_RUN}${this.perfScope}`) {
                this.perfCompare = `${Benchmark.THIS_RUN}${before}`;
            }
            this.flameZoom = '';
            this.renderPerf();
        });
        this.resultsRoot.find('.benchmark-compare-pane').on('change', e => {
            const id = String($(e.target).val());
            this.comparePane = id ? Number(id) : undefined;
            this.perfCompare = undefined;
            this.onUserChange();
        });
        this.resultsRoot.find('.benchmark-perf-view button').on('click', e => {
            this.perfView = $(e.currentTarget).data('perf-view') as PerfView;
            this.onUserChange();
        });
        for (const which of ['focus', 'ignore'] as const) {
            const input = this.resultsRoot.find(`.benchmark-perf-${which}`);
            input.val(this.perfFilter[which]);
            input.closest('label').attr('title', which === 'focus' ? FOCUS_TITLE : IGNORE_TITLE);
            input.on('input', () => {
                this.perfFilter = {...this.perfFilter, [which]: String(input.val())};
                this.renderPerf();
            });
            // Saved once the text is finished.
            input.on('change', () => this.onUserChange());
        }
        this.resultsRoot
            .find('.benchmark-graph-internals')
            .prop('checked', this.perfInternals)
            .on('change', e => {
                this.perfInternals = $(e.target).prop('checked') === true;
                this.flameZoom = '';
                this.onUserChange();
            });
        this.setUpGraphSize();
        this.setUpBlocks();
        this.resultsRoot.find('.benchmark-speedscope').on('click', () => this.openInSpeedscope());
        this.resultsRoot.find('.benchmark-perfetto').on('click', () =>
            this.withPprof((name, content) => {
                if (!openInPerfetto(name, content)) this.exportFailed('The browser blocked the new tab for Perfetto.');
            }),
        );
        this.resultsRoot.find('.benchmark-pprof').on('click', () =>
            this.withPprof(async (name, content) => {
                // The format is compressed when it is in a file.
                fileSaver.saveAs(await gzipped(content), `${name}.gz`);
            }),
        );
        this.resultsRoot.find('.benchmark-flame-reset').on('click', () => {
            this.flameZoom = '';
            this.renderPerf();
        });
        this.resultsRoot.find('.benchmark-perf-clear-filter').on('click', () => {
            this.perfFilter = {focus: '', ignore: ''};
            this.resultsRoot.find('.benchmark-perf-focus, .benchmark-perf-ignore').val('');
            this.onUserChange();
        });
        this.resultsRoot.find('.benchmark-source-costs').on('click', () => {
            this.showSourceCosts = !this.showSourceCosts;
            this.onUserChange();
        });
        this.resultsRoot.find('.benchmark-perf-compare').on('change', e => {
            const choice = String($(e.target).val());
            // The same benchmark in the other pane is what is shown anyway, and then follows the benchmark picked.
            this.perfCompare = choice === `${Benchmark.OTHER_RUN}${this.perfScope}` ? undefined : choice;
            this.renderPerf();
        });
        // Anywhere in the row, unless that was to select its text. The button is for the keyboard.
        this.resultsRoot.find('.benchmark-perf-functions').on('click', 'tbody tr', e => {
            const index = $(e.currentTarget).find('button[data-function]').attr('data-function');
            const selection = document.getSelection();
            // The keyboard's clicks count as none.
            const selecting =
                (e.originalEvent as MouseEvent).detail > 0 &&
                selection?.isCollapsed === false &&
                e.currentTarget.contains(selection.anchorNode);
            if (index !== undefined && !selecting) this.pickFunction(Number(index));
        });
        this.resultsRoot.find('.benchmark-perf-function').on('change', e => {
            this.pickFunction(Number($(e.target).val()));
        });
        const perfEvents = this.resultsRoot.find('.benchmark-perf-event');
        // The first is the default, which a request asks for by naming no event; one event alone is no choice.
        const [defaultEvent, ...otherEvents] = options.benchmarkPerfEvents;
        if (otherEvents.length > 0) {
            perfEvents.append($('<option/>').val('').text(perfEventLabel(defaultEvent, true)));
            for (const event of otherEvents) {
                perfEvents.append($('<option/>').val(event).text(perfEventLabel(event, false)));
            }
            perfEvents.val(this.perfEvent ?? '').removeClass('d-none');
        }
        // Unlike the chart's options this changes what runs, so the benchmark runs again.
        perfEvents.on('change', e => {
            this.perfEvent = offeredPerfEvent($(e.target).val(), options.benchmarkPerfEvents);
            this.updateState();
            this.compile();
        });
        this.resultsRoot.find('.benchmark-banner .benchmark-note-text').text(options.benchmarkWarning);
        this.redraw();
    }

    // A failed fetch is tried again each time the annotation is asked for, never from a redraw, which a fetch's own
    // completion triggers.
    private loadArchivedPerfIfShown(): void {
        if (
            this.view === 'perf' &&
            this.showingArchive() &&
            this.archived &&
            (this.perf?.id !== this.archived || this.perf.state === 'error')
        )
            void this.loadPerf(this.archived);
    }

    private async loadPerf(id: string): Promise<void> {
        this.perf = {id, state: 'loading'};
        let perf: ArchivedPerf;
        try {
            const response = await getQuickBenchPerf(id);
            if (response.ok) {
                const functions = parsePerfAnnotation(await response.text());
                perf = functions.length > 0 ? {id, state: 'loaded', functions} : {id, state: 'error'};
            } else {
                perf = {id, state: 'error'};
            }
        } catch {
            perf = {id, state: 'error'};
        }
        // Another fetch may have started since. renderPerf ignores an annotation that isn't for the pane's archive.
        if (this.perf?.id !== id || this.perf.state !== 'loading') return;
        this.perf = perf;
        if (!this.closed) this.redraw();
    }

    protected override paneTypeName(): string {
        return 'Benchmark';
    }

    protected override adjustCompileOptions(request: CompilationRequestOptions): void {
        request.executeParameters.runtimeTools = [
            ...(request.executeParameters.runtimeTools ?? []),
            {
                name: RuntimeToolType.googlebenchmark,
                // Sent only when chosen, so every other request, and its cached result, is as it was.
                options: this.perfEvent ? [{name: PerfEventOptionName, value: this.perfEvent}] : [],
            },
        ];
        // Benchmarks want the library built optimised (#9673); other libraries keep the default.
        for (const lib of request.libraries) {
            if (lib.id === DEFAULT_BENCHMARK_LIB.name) lib.buildType = 'Release';
        }
    }

    protected override statusWording(): StatusWording {
        return {host: 'a benchmark host', run: 'benchmark'};
    }

    override handleCompileRequestAndResponse(
        request: CompilationRequest,
        result: CompilationResult,
        cached: boolean,
        wasRealReply: boolean,
        timeTaken: number,
    ): void {
        // The pane can close while its run is still going.
        if (this.closed) return;
        super.handleCompileRequestAndResponse(request, result, cached, wasRealReply, timeTaken);
        this.ranSource = this.madeFrom.get(request)?.source ?? request.source;
        const exec = Benchmark.executionOf(result);
        const run = Benchmark.readRun(exec);
        this.parsed = run.parsed;
        this.livePerf = run.perf;
        this.liveFunctions = run.functions;
        // Boxes are known by their functions' numbers, which are others in each run.
        this.flameZoom = '';
        this.graphPin = undefined;
        // A run that failed says nothing about what to show of the next.
        if (this.liveFunctions && !this.liveFunctions.benchmarks?.some(entry => entry.name === this.perfScope)) {
            this.perfScope = this.perfWholeRun ? undefined : this.slowestBenchmark();
        }
        this.cached = cached || !!exec?.retreivedFromCache;
        this.notice = exec
            ? resultsNotice(exec, Benchmark.hasResults(result), this.parsed?.rows.length ?? 0)
            : undefined;
        // A project build takes its optimisation from its build type (e.g. CMAKE_BUILD_TYPE), not the compiler options.
        const projectBuild = request.options.compilerOptions.cmakeArgs !== undefined;
        this.unoptimised = !!exec && !projectBuild && !looksOptimised(request.options.userArguments);
        // A Quick Bench link opens on its archived results. With compile-on-change the first run is the automatic one on
        // load; any other run is the user's own, which they'll want to see.
        if (++this.liveRuns > this.automaticRuns()) {
            this.resultSource = 'live';
            if (!this.liveProfiled()) this.view = 'chart';
        }
        this.redraw();
    }

    private static decode(artifact: Artifact): string {
        const binary = atob(artifact.content);
        const bytes = Uint8Array.from(binary, c => c.charCodeAt(0));
        return new TextDecoder().decode(bytes);
    }

    override getCurrentState(): BenchmarkState & PaneState {
        return {
            ...super.getCurrentState(),
            chartMode: this.chartMode,
            normalisation: this.normalisation,
            baseline: this.baseline,
            showNoop: this.showNoop,
            showCounters: this.showCounters,
            timeMetric: this.timeMetric,
            perfEvent: this.perfEvent,
            comparePane: this.comparePane,
            showSourceCosts: this.showSourceCosts,
            perfView: this.perfView,
            perfFilter: this.perfFilter,
            perfInternals: this.perfInternals,
            perfBlocks: this.perfBlocks,
            ...(this.archiveStillMatches()
                ? {
                      archived: this.archived,
                      archivedCompiler: this.archiveCompilerId,
                      archivedOptions: this.archiveOptions,
                      archivedCode: this.archiveFingerprint,
                  }
                : {}),
        };
    }

    private forgetArchive(): void {
        this.archived = undefined;
        this.archive = undefined;
        this.archiveSaved = false;
        this.updateState();
        this.redraw();
    }

    // Before the editor's first broadcast there's nothing to compare, and the pane still holds what it loaded with.
    private archiveStillMatches(): boolean {
        if (!this.archived) return false;
        return this.archiveSource === undefined || sameSource(this.source ?? '', this.archiveSource);
    }

    override onThemeChange(newTheme: Theme | null): void {
        super.onThemeChange(newTheme);
        this.resultsRoot.find('.benchmark-perf-functions').trigger('scroll');
        this.redraw();
    }

    override onFontScale(): void {
        super.onFontScale();
        this.perfEditor?.updateOptions({fontSize: this.fontScale.scale});
        this.redrawGraph();
        this.redrawBlocks();
    }

    override onSettingsChange(newSettings: SiteSettings): void {
        super.onSettingsChange(newSettings);
        // The executor calls this before the pane's own fields are set up, hence the optional chain.
        this.perfEditor?.updateOptions({
            fontFamily: this.settings.editorsFFont,
            fontLigatures: this.settings.editorsFLigatures,
        });
    }

    override resize(): void {
        super.resize();
        this.chart?.resize();
        if (this.showingPerf()) this.perfEditor?.layout();
        this.redrawGraph();
        this.redrawBlocks();
    }

    override close(): void {
        this.closed = true;
        this.sendSourceCosts([]);
        this.linkSourceLine();
        this.chart?.destroy();
        this.chart = undefined;
        this.perfEditor?.dispose();
        this.perfEditor = undefined;
        super.close();
    }

    private emptyLiveText(): string {
        if (!this.archive) return '';
        if (this.liveRuns > 0) return 'No results from this run.';
        return this.automaticRuns() > 0
            ? "This run hasn't finished yet."
            : 'Run the benchmark to see its results here.';
    }

    private automaticRuns(): number {
        return this.settings.compileOnChange ? 1 : 0;
    }

    override onEditorChange(editor: number, source: string, langId: string, compilerId?: number): void {
        super.onEditorChange(editor, source, langId, compilerId);
        // The costs are of the code that ran, so an edit takes them away until it runs again or is undone.
        this.renderSourceCosts();
        if (!this.archived) return;
        // The editor's first broadcast is the code the link converted to.
        if (this.archiveSource === undefined && this.source) {
            // A /qb/ page's code comes straight from the conversion; restored code must match what was saved with it.
            if (this.archiveFingerprint !== undefined && sourceFingerprint(this.source) !== this.archiveFingerprint) {
                this.forgetArchive();
                return;
            }
            this.archiveSource = this.source;
            const saveFingerprint = this.archiveFingerprint === undefined;
            this.archiveFingerprint = sourceFingerprint(this.source);
            // The pane saved its state before this broadcast; save again so a share made now carries the fingerprint.
            if (saveFingerprint) this.updateState();
        }
        // Saved state and the chart only change when the code starts or stops matching; updateState redraws as needed.
        const matches = this.archiveStillMatches();
        if (matches !== this.archiveSaved) {
            this.archiveSaved = matches;
            this.updateState();
        } else if (this.archive && this.archiveApplies() !== this.archiveApplied) {
            this.redraw();
        }
    }

    override updateState(): void {
        super.updateState();
        // Compiler and option changes land here, and only change what the archive's notes say.
        if (!this.archive || !this.resultsRoot) return;
        if (this.archiveApplies() !== this.archiveApplied) this.redraw();
        else this.renderArchiveNotes();
    }

    // The archived results describe the code Quick Bench ran, so they're on offer only while the editor still holds it;
    // undoing an edit brings them back.
    private archiveApplies(): boolean {
        return !!this.archive && this.archiveSource !== undefined && this.archiveStillMatches();
    }

    private showingArchive(): boolean {
        return this.resultSource === 'archive' && this.archiveApplies();
    }

    private renderArchiveNotes(): void {
        const applies = this.archiveApplies();
        const showing = this.showingArchive();
        const archive = this.archive;
        const source = this.resultsRoot.find('.benchmark-source').toggleClass('d-none', !applies);
        const ranOn = archive?.date ? ` on ${archive.date}` : '';
        const archiveButton = source.find('[data-source=archive]');
        archiveButton.find('.benchmark-label').text(archive?.year ? `Quick Bench ${archive.year}` : 'Quick Bench');
        archiveButton.attr(
            'title',
            `The results quick-bench.com recorded when it last ran this exact code${ranOn}, on its own machine, ` +
                "before it closed. They're kept for reference: Compiler Explorer's machines differ, so compare the " +
                'shape of the chart (which benchmark is faster, and by roughly how much), not the times.',
        );
        const shownSource = this.showingArchive() ? 'archive' : 'live';
        source.find('button').each((_, button) => {
            const on = $(button).data('source') === shownSource;
            $(button).toggleClass('active', on).attr('aria-pressed', String(on));
        });
        this.note(
            '.benchmark-provenance',
            showing && archive ? describeArchive(archive, this.archiveOptions ?? '') : '',
        );
        const differs =
            showing &&
            (this.compiler?.id !== this.archiveCompilerId ||
                (this.options ?? '').trim() !== this.archiveOptions?.trim());
        const now = [this.compiler?.name ?? 'another compiler', (this.options ?? '').trim()].filter(Boolean).join(' ');
        this.note(
            '.benchmark-archive-differs',
            differs
                ? `This pane uses ${now}, not Quick Bench's setup: compare the shapes of the charts, not the times.`
                : '',
        );
        const when = archive?.year ? ` ${archive.year}` : '';
        this.note(
            '.benchmark-archive-hidden',
            archive && !applies && this.archiveSource !== undefined
                ? `Quick Bench's${when} results were for the code before your edits. Undo them to see those results again.`
                : '',
        );
    }

    // Shows one of the notes above the results with the given text, or hides it if there's none.
    private note(selector: string, text: string): void {
        const note = this.resultsRoot.find(selector).toggleClass('d-none', !text);
        note.find('.benchmark-note-text').text(text);
    }

    // Each annotation is of its own run, so it's on offer only alongside that run's results.
    private perfOffered(): boolean {
        return this.showingArchive() ? !!this.archive?.hasPerf : this.liveProfiled();
    }

    // A run can have the table of its functions and no annotation, when all its time went into libraries.
    private liveProfiled(): boolean {
        return !!this.livePerf || !!this.liveFunctions;
    }

    private showingPerf(): boolean {
        return this.view === 'perf' && this.perfOffered();
    }

    private shown(): ParsedBenchmarks | undefined {
        return this.showingArchive() ? this.archive?.parsed : this.parsed;
    }

    private visibleRows(): BenchmarkRow[] {
        return this.withoutHiddenNoop(this.shown()?.rows ?? []);
    }

    private withoutHiddenNoop(rows: BenchmarkRow[]): BenchmarkRow[] {
        return this.showNoop ? rows : rows.filter(r => !isNoop(r));
    }

    private onUserChange(): void {
        this.updateState();
        this.redraw();
    }

    private redraw(): void {
        const rows = this.shown()?.rows ?? [];
        const noop = findNoop(rows);
        const banner = !!options.benchmarkWarning;
        // The notices describe this pane's own run, so they don't apply to archived results.
        const live = !this.showingArchive();
        const notice = live ? this.notice : undefined;
        const unoptimised = live && this.unoptimised;
        // A run of an event the host won't sample on has no results, and the picker has to be there to change it.
        const pickerNeeded = this.perfEvent !== undefined;
        this.resultsRoot.toggleClass(
            'd-none',
            rows.length === 0 &&
                !notice &&
                !banner &&
                !unoptimised &&
                !this.archive &&
                !pickerNeeded &&
                !this.liveProfiled(),
        );
        this.resultsRoot.find('.benchmark-banner').toggleClass('d-none', !banner);
        this.resultsRoot.find('.benchmark-unoptimised').toggleClass('d-none', !unoptimised);
        this.note('.benchmark-notice', notice ?? '');
        this.resultsRoot
            .find('.benchmark-debug-library')
            .toggleClass('d-none', !live || rows.length === 0 || !linkedDebugLibrary(this.parsed?.context ?? {}));
        this.archiveApplied = this.archiveApplies();
        this.renderArchiveNotes();
        // The toolbar has the switches to the archive and to the profile, so it stays while there is either, even if this
        // run has no results.
        this.resultsRoot
            .find('.benchmark-toolbar')
            .toggleClass(
                'd-none',
                rows.length === 0 && !this.archiveApplies() && !pickerNeeded && !this.liveProfiled(),
            );
        const perf = this.showingPerf();
        // Offered whenever either run has an annotation, whichever results are shown, so the toolbar keeps its shape.
        const view = this.resultsRoot
            .find('.benchmark-view')
            .toggleClass('d-none', !(this.archiveApplies() && this.archive?.hasPerf) && !this.liveProfiled());
        view.find('button').each((_, button) => {
            const on = $(button).data('view') === (perf ? 'perf' : 'chart');
            $(button).toggleClass('active', on).attr('aria-pressed', String(on));
        });
        this.resultsRoot.find('.benchmark-chart-control').toggleClass('d-none', perf || rows.length === 0);
        this.resultsRoot.find('.benchmark-chart-view').toggleClass('d-none', perf || rows.length === 0);
        this.resultsRoot.find('.benchmark-perf').toggleClass('d-none', !perf);
        if (!perf) this.resultsRoot.find('.benchmark-perf-function').addClass('d-none');
        this.renderComparePicker(live && rows.length > 0);
        const hardware = this.shown()?.hardware;
        this.renderChartMenu(!!noop, !!hardware);
        this.note('.benchmark-counters-note', this.showCounters ? (hardwareNote(hardware) ?? '') : '');
        this.resultsRoot.find('.benchmark-cached').toggleClass('d-none', !this.cached || !live || rows.length === 0);
        const empty = rows.length > 0 || notice ? '' : this.emptyLiveText();
        this.resultsRoot.find('.benchmark-empty').toggleClass('d-none', !empty).text(empty);
        if (!perf) {
            this.renderSourceCosts();
            this.linkSourceLine();
        }
        if (rows.length === 0 || perf) {
            this.chart?.destroy();
            this.chart = undefined;
        }
        // A run can have a profile and no results.
        if (perf) {
            this.renderPerf();
            return;
        }
        if (rows.length === 0) return;
        this.renderHost();
        this.renderChart();
        this.renderTable();
    }

    private renderComparePicker(live: boolean): void {
        const offered = [...this.otherPanes.values()].filter(
            pane => pane.id === this.comparePane || Benchmark.hasResults(pane.result),
        );
        const comparison = this.comparison();
        const picker = this.resultsRoot
            .find('.benchmark-compare-pane')
            .toggleClass('d-none', !live || offered.length === 0)
            .empty()
            .append($('<option/>').val('').text('Compare with pane: none'))
            .append(
                offered.map(pane =>
                    $('<option/>')
                        .val(String(pane.id))
                        .text(`vs ${this.paneLabel(pane.id)}`),
                ),
            );
        picker.val(offered.some(pane => pane.id === this.comparePane) ? String(this.comparePane) : '');
        let note = '';
        if (live && comparison) note = hostWarning(this.parsed?.context ?? {}, comparison.parsed.context) ?? '';
        else if (live && this.comparePane !== undefined && this.otherPanes.has(this.comparePane)) {
            note = `${this.paneLabel(this.comparePane)} has no results to compare with yet.`;
        }
        this.note('.benchmark-compare-note', note);
        this.resultsRoot.find('.benchmark-run-advice').text(comparison ? COMPARE_ADVICE : RUN_ADVICE);
    }

    private renderChartMenu(hasNoop: boolean, hasCounters: boolean): void {
        const menu = this.resultsRoot.find('.benchmark-chart-menu');
        const check = (attr: string, value: string) =>
            menu.find(`[${attr}]`).each((_, item) => {
                $(item).attr('aria-checked', String($(item).attr(attr) === value));
            });
        check('data-chart-mode', this.chartMode);
        check('data-normalisation', this.normalisation);
        check('data-time-metric', this.timeMetric);
        menu.find('[data-normalisation=noop]').prop('disabled', !hasNoop);
        menu.find('.benchmark-noop-controls').toggleClass('d-none', !hasNoop);
        menu.find('.benchmark-show-noop').attr('aria-checked', String(this.showNoop));
        menu.find('.benchmark-counter-controls').toggleClass('d-none', !hasCounters);
        menu.find('.benchmark-show-counters').attr('aria-checked', String(this.showCounters));
    }

    private pickFunction(index: number): void {
        this.perfPicked = this.perfChoices[index]?.name;
        this.perfPickedIn = this.perfScope;
        this.perfFunction = index;
        this.renderPerf();
    }

    private renderPerf(): void {
        const root = this.resultsRoot.find('.benchmark-perf');
        let functions: PerfFunction[];
        let status: string;
        if (this.showingArchive()) {
            const perf = this.perf?.id === this.archived ? this.perf : undefined;
            functions = perf?.state === 'loaded' ? perf.functions : [];
            this.perfChoices = functions;
            status = {
                loading: 'Loading the annotation...',
                error: "Couldn't load Quick Bench's annotation of this run.",
                loaded: "Sample percentages are of the samples taken in each function, from Quick Bench's own run.",
            }[perf?.state ?? 'loading'];
        } else {
            const onShow = this.perfOnShow();
            // As when all of a benchmark's time went into libraries.
            const pickedHere = this.perfPickedIn === this.perfScope && onShow.some(fn => fn.name === this.perfPicked);
            const unsampled = !pickedHere && onShow !== this.livePerf && onShow.every(fn => fn.samples === 0);
            this.perfChoices = onShow;
            functions = unsampled ? [] : onShow;
            // The host chooses the event, and perf samples task-clock rather than cycles on a machine without hardware
            // counters, so say which it was.
            const event = functions[0]?.event ?? this.liveFunctions?.event;
            const sampled = event ? ` (perf sampled ${event}).` : '.';
            status =
                functions.length > 0
                    ? `Sample percentages are of the samples taken in each function, from this run${sampled}`
                    : unsampled
                      ? `No samples of ${this.perfScope} are in functions with a disassembly${sampled}`
                      : `No disassembly for this run${sampled}`;
        }
        root.find('.benchmark-perf-status').text(status);
        const select = this.resultsRoot.find('.benchmark-perf-function').toggleClass('d-none', functions.length === 0);
        const editorRoot = root
            .find('.benchmark-perf-editor')
            .toggleClass('d-none', functions.length === 0 || this.perfBlocks);
        this.perfFunction =
            functions.length === 0
                ? -1
                : functionOnShow(functions, this.perfFunction, this.perfPicked, this.perfPickedIn === this.perfScope);
        const live = this.showingArchive() ? undefined : this.liveFunctions;
        const keepPlace = this.tablePlace();
        this.renderPerfFunctions(live && applyFilter(live, this.perfFilter), this.perfChoices);
        keepPlace();
        const ofSeveral = !this.perfScope && (live?.benchmarks?.length ?? 0) > 1;
        const notes = [
            status,
            ofSeveral && SCOPE_NOTE,
            this.stacksNote(),
            this.renderSourceCosts(),
            this.functionCompareWarning(),
            this.unseenNote,
            this.sharedNameNote(),
        ].filter(Boolean);
        root.find('.benchmark-perf-status').text(notes.join(' '));
        const labels = distinctLabels(functions.map(fn => fn.name));
        this.renderAssemblyHeading(functions);
        if (functions.length === 0) return;

        // Where the benchmark's own aren't known, the assembly's samples are the whole run's.
        const of = live && this.perfScope && functions === this.livePerf ? ' in the whole run' : '';
        const isListed = () => select.find('option').is((_, option) => $(option).val() === String(this.perfFunction));
        if (this.perfListed !== functions || this.perfListedOf !== of || !isListed()) {
            select.empty();
            select.append(
                functions.flatMap((fn, i) =>
                    fn.samples === 0 && i !== this.perfFunction
                        ? []
                        : [
                              $('<option/>')
                                  .val(String(i))
                                  .attr('title', fn.name)
                                  .text(describePerfFunction(fn, labels.get(fn.name), of)),
                          ],
                ),
            );
            this.perfListed = functions;
            this.perfListedOf = of;
        }
        select.val(String(this.perfFunction));
        // The picker shrinks with the pane, cutting its text short.
        select.attr('title', describePerfFunction(functions[this.perfFunction], undefined, of));

        const fn = functions[this.perfFunction];
        this.renderBlocks(fn);
        if (this.perfBlocks) return;
        if (!this.perfEditor) {
            this.perfEditor = monaco.editor.create(
                editorRoot[0],
                extendConfig(
                    {
                        language: 'asm',
                        readOnly: true,
                        // Numbered with each line's address, as perf does.
                        lineNumbers: (line: number) => this.perfShown?.lines[line - 1]?.address ?? '',
                        lineNumbersMinChars: 6,
                        minimap: {enabled: false},
                        folding: false,
                        glyphMargin: false,
                        scrollBeyondLastLine: false,
                        renderLineHighlight: 'none',
                        ariaLabel: 'perf annotation',
                        // The pane's font size control scales pre.content, not this.
                        fontSize: this.fontScale.scale,
                    },
                    this.settings,
                ),
            );
            this.perfDecorations = this.perfEditor.createDecorationsCollection();
            this.linkListing(this.perfEditor);
        }
        // The editor was hidden until now, or the pane changed size while it was.
        this.perfEditor.layout();
        if (this.perfShown === fn) return;
        // Another benchmark's shares of the same code can be compared best if it stays where it is.
        const sameCode = Benchmark.sameCode(this.perfShown, fn);
        this.perfShown = fn;
        if (!sameCode) this.perfEditor.setValue(fn.lines.map(line => line.text).join('\n'));
        this.perfDecorations?.set(Benchmark.perfDecorations(fn));
        if (!sameCode && fn.hottest !== undefined) this.perfEditor.revealLineInCenter(fn.hottest + 1);
        // Monaco can leave the column of addresses where it was, some pixels off the text.
        if (!sameCode) this.perfEditor.render(true);
    }

    private setUpBlocks(): void {
        const root = this.resultsRoot.find('.benchmark-blocks');
        dragToScroll(root, factor => {
            this.blocksView?.zoomBy(factor);
            return this.blocksView !== undefined;
        });
        this.resultsRoot.find('.benchmark-asm-view button').on('click', e => {
            this.perfBlocks = $(e.currentTarget).data('asm-view') === 'blocks';
            this.onUserChange();
        });
        this.resultsRoot.find('.benchmark-blocks-all').on('change', e => {
            this.allBlocks = $(e.target).prop('checked') === true;
            this.openedBlocks.clear();
            this.renderPerf();
        });
        this.resultsRoot.find('.benchmark-blocks-zoom button').on('click', e => {
            const zoom = $(e.currentTarget).data('zoom');
            if (zoom === 'fit') this.blocksView?.fit();
            else this.blocksView?.zoomBy(zoom === 'in' ? 1.25 : 0.8);
        });
    }

    private static sameCode(a: PerfFunction | undefined, b: PerfFunction): boolean {
        const same = (i: number) => a?.lines[i].address === b.lines[i].address && a?.lines[i].text === b.lines[i].text;
        return a?.lines.length === b.lines.length && b.lines.every((_, i) => same(i));
    }

    /** Draws the function's blocks in place of the listing, if that is what is picked. */
    private renderBlocks(fn: PerfFunction): void {
        this.resultsRoot.find('.benchmark-asm-view button').each((_, button) => {
            const on = ($(button).data('asm-view') === 'blocks') === this.perfBlocks;
            $(button).toggleClass('active', on).attr('aria-pressed', String(on));
        });
        this.resultsRoot.find('.benchmark-blocks-tools').toggleClass('d-none', !this.perfBlocks);
        const root = this.resultsRoot.find('.benchmark-blocks').toggleClass('d-none', !this.perfBlocks);
        if (!this.perfBlocks) return;
        if (this.blocksOf !== fn) {
            // What was opened of the same code stays open for another benchmark.
            if (!Benchmark.sameCode(this.blocksOf, fn)) this.openedBlocks.clear();
            this.blocksOf = fn;
            this.blocksDrawnFor = '';
        }
        const key = `${this.fontScale.scale} ${this.settings.editorsFFont} ${this.allBlocks} ${[...this.openedBlocks].join()}`;
        // Without a size, as when another tab hides the pane, there is nothing to lay out by.
        if (root[0].clientWidth === 0 || this.blocksDrawnFor === key) return;
        this.blocksDrawnFor = key;
        const {view, foldable} = renderBlockGraph(root, {
            fn,
            all: this.allBlocks,
            opened: this.openedBlocks,
            fontSize: Math.max(9, Math.round((this.fontScale.scale * 12) / 14)),
            fontFamily: this.settings.editorsFFont,
            room: () => root[0].clientHeight,
            scale: this.blocksScale,
            onScale: scale => {
                this.blocksScale = scale;
            },
            onOpen: ids => {
                for (const id of ids) this.openedBlocks.add(id);
                this.renderPerf();
                focusBox(root, ids[0]);
            },
            onFold: () => {
                this.allBlocks = false;
                this.openedBlocks.clear();
                this.renderPerf();
                focusFolded(root);
            },
            onBlock: (first, last) => {
                this.perfBlocks = false;
                this.onUserChange();
                const end = this.perfEditor?.getModel()?.getLineMaxColumn(last + 1) ?? 1;
                this.perfEditor?.setSelection(new monaco.Range(first + 1, 1, last + 1, end));
                this.perfEditor?.revealLinesInCenterIfOutsideViewport(first + 1, last + 1);
                this.perfEditor?.focus();
            },
        });
        this.blocksView = view;
        this.resultsRoot.find('.benchmark-blocks-all-label').toggleClass('d-none', !foldable);
        this.resultsRoot.find('.benchmark-blocks-all').prop('checked', this.allBlocks);
    }

    // Draws the blocks again at another font size, or for the first time if the pane was hidden until now.
    private redrawBlocks(): void {
        // The base class can call this before the pane's own fields are set up.
        if (this.blocksOf && this.perfBlocks && this.showingPerf()) this.renderBlocks(this.blocksOf);
    }

    private sendSourceCosts(lines: SourceCostLine[]): void {
        const sent = JSON.stringify(lines);
        if (this.sourceEditorId === null || sent === this.sentCosts) return;
        this.sentCosts = sent;
        this.eventHub.emit('sourceCosts', this.sourceEditorId, this.id, lines);
    }

    // Colours the editor's lines by their time while this pane's annotation is on show. Returns what to say about them.
    private renderSourceCosts(): string | undefined {
        const showing = this.showingPerf() && !this.showingArchive() && this.sourceEditorId !== null;
        const block = showing ? this.liveFunctions : undefined;
        const cpuNs = this.perfScope === undefined ? undefined : this.cpuNsOf(this.perfScope);
        const costs =
            block &&
            sourceLineCosts(
                applyFilter(block, this.perfFilter),
                this.perfScope ? {name: this.perfScope, cpuNs} : undefined,
            );
        this.resultsRoot
            .find('.benchmark-source-costs')
            .toggleClass('d-none', !costs)
            .toggleClass('active', this.showSourceCosts)
            .attr('aria-pressed', String(this.showSourceCosts));
        const current = this.ranSource !== undefined && sameSource(this.source, this.ranSource);
        if (!costs || !this.showSourceCosts || !current) {
            this.sendSourceCosts([]);
            return undefined;
        }
        this.sendSourceCosts(
            costs.lines.map(({line, percent, amount, detail, title}) => ({
                line,
                heat: heatLevel(percent),
                amount,
                detail,
                // Another pane's costs can take their place.
                title: this.otherPanes.size > 0 ? `${title} (${this.paneLabel(this.id)})` : title,
            })),
        );
        return costs.summary;
    }

    /** Draws the flame graph or the call graph in place of the table, if that is what is picked and there are stacks. */
    private renderPerfGraph(annotated: PerfFunction[]): void {
        const block = this.showingArchive() ? undefined : this.liveFunctions;
        const stacks = block && stacksOf(block, this.perfScope, this.perfFilter);
        const view = stacks ? this.perfView : 'table';
        this.perfViewShown = view;
        this.pinnedCode = undefined;
        this.resultsRoot.find('.benchmark-perf-view button').each((_, button) => {
            const on = $(button).data('perf-view') === view;
            $(button).toggleClass('active', on).attr('aria-pressed', String(on));
        });
        this.resultsRoot.find('.benchmark-perf-function-table').toggleClass('d-none', view !== 'table');
        this.resultsRoot.find('.benchmark-graph-only').toggleClass('d-none', view === 'table');
        this.resultsRoot.find('.benchmark-graph-zoom').toggleClass('d-none', view !== 'graph');
        this.resultsRoot.find('.benchmark-flame-reset').addClass('d-none');
        this.resultsRoot
            .find('.benchmark-perf')
            .toggleClass('benchmark-graph-full', this.graphExpanded && view !== 'table');
        this.callGraphView = undefined;
        this.graphDrawnFor = '';
        // What was pointed at is about to go.
        this.graphLine = undefined;
        this.linkSourceLine();
        this.resultsRoot.find('.benchmark-legend-inlined').toggleClass('d-none', view !== 'flame');
        this.resultsRoot.find('.benchmark-graph-divider').toggleClass('d-none', !block);
        const root = this.resultsRoot.find('.benchmark-graph').toggleClass('d-none', view === 'table');
        if (!stacks || view === 'table') {
            root.empty();
            if (block) {
                this.sizeTable();
                this.graphDrawnFor = this.graphSizeKey();
            }
            return;
        }
        const options = {
            stacks,
            cpuNs: this.perfScope ? this.cpuNsOf(this.perfScope) : undefined,
            shown: annotated[this.perfFunction]?.name,
            internals: this.perfInternals,
            // In step with the pane's font size, of which 14 is the default.
            fontSize: Math.max(9, Math.round((this.fontScale.scale * 12) / 14)),
            detail: this.resultsRoot.find('.benchmark-graph-detail'),
            onLine: (line?: number) => {
                this.graphLine = line;
                this.linkSourceLine(line);
            },
            pinned: this.graphPin,
            onPin: (box?: string) => {
                this.graphPin = box;
                this.renderPerf();
                if (box !== undefined) this.revealLinkedLine();
            },
            onPinned: (label: string, symbol?: string) => {
                this.pinnedCode = {label, symbol};
            },
            onFunction: (name: string) => {
                const index = annotated.findIndex(fn => fn.name === name && fn.samples !== 0);
                const any = index >= 0 ? index : annotated.findIndex(fn => fn.name === name);
                if (any >= 0) this.pickFunction(any);
            },
        };
        this.sizeGraph();
        if (view === 'graph') {
            const onScale = (scale: CallGraphScale) => {
                this.callGraphScale = scale;
            };
            this.callGraphView = renderCallGraph(root, {
                ...options,
                room: () => this.sizeGraph(),
                scale: this.callGraphScale,
                onScale,
            });
        } else {
            const onZoom = (path: string, pinned?: string) => {
                this.flameZoom = path;
                this.graphPin = pinned;
                this.renderPerf();
                if (pinned !== undefined) this.revealLinkedLine();
            };
            const {zoomed} = renderFlameGraph(root, {...options, zoom: this.flameZoom, onZoom});
            this.resultsRoot.find('.benchmark-flame-reset').toggleClass('d-none', !zoomed);
        }
        // Details that stay take more room.
        if (this.graphExpanded) this.sizeGraph();
        this.graphDrawnFor = this.graphSizeKey();
    }

    // What a profile opens on. In the shares of a whole run the benchmarks count by how long each was run for.
    private slowestBenchmark(): string | undefined {
        const names = (this.liveFunctions?.benchmarks ?? []).map(({name}) => name);
        const timeOf = (name: string) => this.cpuNsOf(name) ?? 0;
        return names.length === 0 ? undefined : names.reduce((a, b) => (timeOf(b) > timeOf(a) ? b : a));
    }

    // The run's annotated functions, with only the samples of the benchmark that is shown if those are known.
    private perfOnShow(): PerfFunction[] {
        const all = this.livePerf ?? [];
        const instructions = this.liveFunctions?.benchmarks?.find(({name}) => name === this.perfScope)?.instructions;
        if (!instructions) return all;
        if (this.scopedPerf?.all !== all || this.scopedPerf.instructions !== instructions) {
            this.scopedPerf = {all, instructions, functions: inBenchmark(all, instructions)};
        }
        return this.scopedPerf.functions;
    }

    // The samples of two benchmarks with one name can't be told apart, so no one time is that of them all.
    private cpuNsOf(benchmark: string, rows = this.parsed?.rows ?? []): number | undefined {
        const named = rows.filter(row => row.name === benchmark);
        return named.length === 1 && !named[0].sharedName ? named[0].cpuTime : undefined;
    }

    private sharedNameNote(): string | undefined {
        if (this.showingArchive() || !this.liveFunctions || this.perfScope === undefined) return undefined;
        if (!this.parsed?.rows.some(row => row.name === this.perfScope && row.sharedName)) return undefined;
        return `Several benchmarks are called ${this.perfScope}. Their samples are counted together, so there is no time per iteration.`;
    }

    // Opens the stacks of the run on the benchmark that is shown, or only that one's if there are too many.
    private openInSpeedscope(): void {
        const block = this.liveFunctions;
        if (!block) return;
        for (const alone of [false, true]) {
            const file = speedscopeFile(block, this.perfScope, this.perfFilter, name => this.cpuNsOf(name), alone);
            if (!file) return;
            const url = speedscopeJsonUrl('benchmark.speedscope.json', file);
            if (url) {
                if (!window.open(url)) this.exportFailed('The browser blocked the new tab for Speedscope.');
                return;
            }
        }
        this.exportFailed('These call stacks are too big to open in Speedscope.');
    }

    // Hands over what is shown as a pprof file, with a name for it.
    private withPprof(use: (name: string, content: Uint8Array<ArrayBuffer>) => void): void {
        const content = this.liveFunctions && pprofFile(this.liveFunctions, this.perfScope, this.perfFilter);
        if (content) use(`${(this.perfScope ?? 'benchmark').replace(/[^\w.-]+/g, '_').slice(0, 100)}.pb`, content);
    }

    private exportFailed(message: string): void {
        this.alertSystem.notify(message, {group: 'benchmark-export', dismissTime: 5000});
    }

    // Marks a line of the source in its editor, if that still has the code that ran.
    private linkSourceLine(line?: number): void {
        if (this.sourceEditorId === null) return;
        const current = this.ranSource !== undefined && sameSource(this.source, this.ranSource);
        const linked = current && line ? line : -1;
        // The editor may have dropped a mark since, so only taking it away twice is for nothing.
        if (linked === -1 && this.linkedLine === -1) return;
        this.linkedLine = linked;
        this.eventHub.emit('editorLinkLine', this.sourceEditorId, linked, -1, -1, false);
    }

    // Marks the line of the source that the instruction under the mouse, or the one the cursor is put on, is for.
    private linkListing(editor: monaco.editor.IStandaloneCodeEditor): void {
        const sourceLineAt = (row: number) => {
            const address = this.perfShown?.lines[row - 1]?.address;
            const lines = this.showingArchive() ? undefined : this.liveFunctions?.instructionLines;
            return address === undefined || !lines ? undefined : lineOfInstruction(lines, address);
        };
        editor.onMouseMove(e =>
            this.linkSourceLine(
                e.target.position && this.settings.hoverShowSource
                    ? sourceLineAt(e.target.position.lineNumber)
                    : this.graphLine,
            ),
        );
        editor.onMouseLeave(() => this.linkSourceLine(this.graphLine));
        editor.onDidChangeCursorPosition(e => {
            // Not when the text was replaced.
            if (e.reason !== monaco.editor.CursorChangeReason.Explicit) return;
            this.linkSourceLine(sourceLineAt(e.position.lineNumber));
            this.revealLinkedLine();
        });
    }

    private revealLinkedLine(): void {
        if (this.sourceEditorId === null || this.linkedLine < 1) return;
        this.eventHub.emit('revealSourceLine', this.sourceEditorId, this.linkedLine);
    }

    // Says whose assembly is below, which can be another function's than the box that was clicked.
    private renderAssemblyHeading(functions: PerfFunction[]): void {
        const heading = this.resultsRoot.find('.benchmark-perf-asm-heading').empty();
        this.resultsRoot.find('.benchmark-perf-asm-row').toggleClass('d-none', functions.length === 0);
        if (functions.length === 0) {
            // A change of the pane's size would draw them again.
            this.blocksOf = undefined;
            this.blocksView = undefined;
            this.resultsRoot.find('.benchmark-blocks').addClass('d-none').empty();
            return;
        }
        const {name, samples} = functions[this.perfFunction];
        const sampled = samples !== 0;
        const live = this.showingArchive() ? undefined : this.liveFunctions;
        const scoped = live && functions !== this.livePerf;
        const where = scoped ? ` in ${this.perfScope}` : live ? ' in the whole run' : '';
        const parts = [sampled ? ` · % of its own samples${where}` : ` · no samples of its own${where}`];
        const scope = live && applyFilter(live, NO_FILTER).benchmarks?.find(entry => entry.name === this.perfScope);
        if (scope && !scoped && !scope.functions.some(row => row.own && row.name === name)) {
            parts.push(`few or none of them in ${scope.name}`);
        }
        if (this.pinnedCode) {
            const {label, symbol} = this.pinnedCode;
            if (symbol === undefined || !functions.some(fn => fn.name === symbol)) {
                parts.push(`no assembly for ${label} in this run`);
            } else if (sampled && symbol === name && label !== shortName(name)) {
                parts.push(`the largest share of ${label}'s own time is here`);
            }
        }
        if (sampled) parts.push("a slow instruction's time often shows on the next one");
        heading.attr('title', name).append(...namedText(shortName(name), parts.join(' · ')));
    }

    private graphSizeKey(): string {
        const root = this.resultsRoot.find('.benchmark-graph')[0];
        return `${root.clientWidth} ${this.paneHeight()} ${this.fontScale.scale}`;
    }

    private paneHeight(): number {
        return this.resultsRoot.parent()[0].clientHeight;
    }

    // Draws the graph again if the pane has another size than it was drawn for.
    private redrawGraph(): void {
        // The base class can call this before the pane's own fields are set up.
        if (!this.graphDrawnFor || !this.showingPerf() || this.graphDrawnFor === this.graphSizeKey()) return;
        // Hidden behind another tab.
        if (this.paneHeight() === 0) return;
        this.renderPerfGraph(this.perfOnShow());
    }

    // Sets how high the graph is, or can be, and returns it.
    private sizeGraph(): number {
        const height = this.graphHeight();
        this.tellHeight(height);
        return height;
    }

    // Tells a screen reader where the divider is, as a percentage of the pane's height.
    private tellHeight(height: number): void {
        const percent = Math.round((100 * height) / Math.max(1, this.paneHeight()));
        this.resultsRoot.find('.benchmark-graph-divider').attr('aria-valuenow', Math.min(100, percent));
    }

    private graphHeight(): number {
        const root = this.resultsRoot.find('.benchmark-graph');
        const pane = this.paneHeight();
        if (this.graphExpanded) {
            const above = root[0].getBoundingClientRect().top - this.resultsRoot[0].getBoundingClientRect().top;
            const height = Math.max(200, pane - above - 24);
            root.css({height: `${height}px`, maxHeight: ''});
            return height;
        }
        if (this.graphShare !== undefined) {
            const height = Math.round(this.graphShare * pane);
            root.css({height: `${height}px`, maxHeight: ''});
            return height;
        }
        const height = Math.max(200, Math.round(0.45 * pane));
        root.css({height: '', maxHeight: `${height}px`});
        return height;
    }

    // Sets how high the table can be. One with fewer rows is as high as they are.
    private sizeTable(): void {
        const pane = this.paneHeight();
        const height = this.tableShare === undefined ? Math.max(200, 0.4 * pane) : this.tableShare * pane;
        this.resultsRoot.find('.benchmark-perf-functions').css('max-height', `${Math.round(height)}px`);
        this.tellHeight(height);
    }

    private setUpGraphSize(): void {
        const root = this.resultsRoot.find('.benchmark-graph');
        const table = this.resultsRoot.find('.benchmark-perf-functions');
        // The headings stay while the rows scroll under them, so they need the theme's own background.
        table.on('scroll', () => {
            table.css('--benchmark-behind', backgroundBehind(table[0]));
        });
        const heightNow = () => (this.perfViewShown === 'table' ? table : root)[0].offsetHeight;
        dragToScroll(root, factor => {
            this.callGraphView?.zoomBy(factor);
            return this.callGraphView !== undefined;
        });
        this.resultsRoot.find('.benchmark-graph-zoom button').on('click', e => {
            const zoom = $(e.currentTarget).data('zoom');
            if (zoom === 'fit') this.callGraphView?.fit();
            else this.callGraphView?.zoomBy(zoom === 'in' ? 1.25 : 0.8);
        });
        const expand = this.resultsRoot.find('.benchmark-graph-expand').on('click', () => {
            this.graphExpanded = !this.graphExpanded;
            expand.toggleClass('active', this.graphExpanded).attr('aria-pressed', String(this.graphExpanded));
            this.renderPerf();
            if (this.graphExpanded) this.resultsRoot.parent().scrollTop(0);
        });
        const setHeight = (height?: number) => {
            const pane = this.paneHeight();
            // Leaves some of the disassembly to be seen.
            const shareOf = (most: number) =>
                height === undefined ? undefined : Math.min(0.85, Math.max(100, Math.min(most, height)) / pane);
            if (this.perfViewShown === 'table') {
                this.tableShare = shareOf(table[0].scrollHeight);
                this.sizeTable();
            } else {
                this.graphShare = shareOf(Number.POSITIVE_INFINITY);
                this.sizeGraph();
            }
        };
        const divider = this.resultsRoot.find('.benchmark-graph-divider');
        divider.on('dblclick', () => {
            setHeight();
            this.renderPerf();
        });
        divider.on('keydown', e => {
            const step = {ArrowUp: -24, ArrowDown: 24}[e.key];
            if (step === undefined) return;
            e.preventDefault();
            setHeight(heightNow() + step);
        });
        divider[0].addEventListener('pointerdown', e => {
            if (e.button !== 0) return;
            const from = heightNow() - e.clientY;
            const move = (moved: PointerEvent) => setHeight(from + moved.clientY);
            const stop = () => {
                divider[0].removeEventListener('pointermove', move);
                // A call graph that fits the pane fits its new height.
                this.renderPerf();
            };
            divider[0].setPointerCapture(e.pointerId);
            divider[0].addEventListener('pointermove', move);
            divider[0].addEventListener('lostpointercapture', stop, {once: true});
        });
    }

    /** The filter, if this run has the stacks that it needs. Without them its controls aren't there. */
    private stackFilter(): StackFilter {
        return this.liveFunctions?.stackFunctions ? this.perfFilter : NO_FILTER;
    }

    // A filter that only one side of a comparison goes through would show differences that aren't there.
    private onlyThisFiltered(other: PerfFunctionsBlock | undefined): boolean {
        return !!other && !other.stackFunctions && isFiltering(this.stackFilter());
    }

    private stacksNote(): string | undefined {
        if (this.showingArchive() || !this.liveFunctions) return undefined;
        return stacksNote(applyFilter(this.liveFunctions, this.perfFilter), this.perfScope);
    }

    // Why the compared pane's functions are missing or are not quite like for like, if they are.
    private functionCompareWarning(): string | undefined {
        const comparison = this.comparison();
        if (!comparison || !this.liveFunctions || this.perfViewShown !== 'table') return undefined;
        if (!comparison.functions?.benchmarks) {
            return `The samples of ${comparison.label} couldn't be told apart by benchmark, so its functions can't be compared.`;
        }
        if (this.onlyThisFiltered(comparison.functions)) {
            return `The call stacks of ${comparison.label} aren't known, so it can't be compared with a filter on.`;
        }
        if (!this.perfScope)
            return `Pick a benchmark in place of the whole run to compare its functions with ${comparison.label}.`;
        const {event} = comparison.functions;
        if (event === this.liveFunctions.event) return undefined;
        return `${comparison.label} sampled ${event}, which can share the time out differently.`;
    }

    // The table is made again at every change. Returns what scrolls it back to where it was and gives the keyboard's focus
    // back to the function that had it.
    private tablePlace(): () => void {
        const table = this.resultsRoot.find('.benchmark-perf-functions');
        const {scrollLeft, scrollTop} = table[0];
        const focused = table[0].contains(document.activeElement)
            ? $(document.activeElement!).attr('data-function')
            : undefined;
        return () => {
            table.scrollLeft(scrollLeft).scrollTop(scrollTop);
            if (focused === undefined) return;
            table.find(`button[data-function="${focused}"]`)[0]?.focus({preventScroll: true});
        };
    }

    // The table of where the samples were taken. A function the annotation has is a button that shows its disassembly.
    private renderPerfFunctions(block: PerfFunctionsBlock | undefined, annotated: PerfFunction[]): void {
        const root = this.resultsRoot.find('.benchmark-perf-functions').toggleClass('d-none', !block);
        const body = root.find('tbody').empty();
        this.renderPerfGraph(annotated);
        this.unseenNote = undefined;
        // Offered only when the server could tell the samples apart for some benchmark.
        const benchmarks = block?.benchmarks ?? [];
        this.resultsRoot
            .find('.benchmark-perf-controls')
            .toggleClass('d-none', benchmarks.length === 0 && !block?.lines && !block?.stacks);
        const scope = benchmarks.find(entry => entry.name === this.perfScope);
        const shown = scope ?? block;
        this.resultsRoot.find('.benchmark-stacks-only').toggleClass('d-none', !shown?.stacks);
        this.resultsRoot.find('.benchmark-perf-filtered').toggleClass('d-none', shown?.kept === undefined);
        if (!block) return;
        this.resultsRoot
            .find('.benchmark-perf-scope')
            .toggleClass('d-none', benchmarks.length === 0)
            .attr('title', `The whole run, or one benchmark's timing loops. ${SCOPE_NOTE}`)
            .empty()
            .append($('<option/>').val('').text('Whole run'))
            .append(benchmarks.map(entry => $('<option/>').val(entry.name).text(entry.name)))
            .val(this.perfScope ?? '');
        const cpuNs = scope && this.cpuNsOf(scope.name);
        const {kept, samples} = scope ?? block;
        this.resultsRoot
            .find('.benchmark-perf-filtered-text')
            .text(`Showing ${((100 * (kept ?? 0)) / samples).toFixed(1)}% of ${scope?.name ?? 'the run'}`);
        // One benchmark's times can be put beside another's, of this run or of the compared pane's: any whose samples and
        // CPU time are known too.
        type Choice = {value: string; name: string; cpuNs: number; block: PerfFunctionsBlock; title: string};
        const comparison = this.comparison();
        const unseen: string[] = scope && !filterSees(scope) ? [scope.name] : [];
        const choicesOf = (from: PerfFunctionsBlock | undefined, rows: BenchmarkRow[], label?: string): Choice[] =>
            (from?.benchmarks ?? []).flatMap(entry => {
                const {name} = entry;
                const time = this.cpuNsOf(name, rows);
                if (!from || time === undefined || (!label && name === scope?.name)) return [];
                if (!scope || !filteredAlike(scope, entry)) {
                    if (entry.kept !== undefined && scope?.kept !== undefined) unseen.push(name);
                    return [];
                }
                const value = `${label ? Benchmark.OTHER_RUN : Benchmark.THIS_RUN}${name}`;
                return [{value, name, cpuNs: time, block: from, title: label ? `${name} in ${label}` : name}];
            });
        const canCompare = scope && cpuNs !== undefined;
        const inThisRun = canCompare ? choicesOf(block, this.parsed?.rows ?? []) : [];
        const inOtherRun =
            canCompare && comparison && !this.onlyThisFiltered(comparison.functions)
                ? choicesOf(
                      comparison.functions && applyFilter(comparison.functions, this.stackFilter()),
                      comparison.parsed.rows,
                      comparison.label,
                  )
                : [];
        const comparable = [...inThisRun, ...inOtherRun];
        this.unseenNote =
            canCompare && unseen.length > 0 && this.perfViewShown === 'table'
                ? `With this filter on, ${[...new Set(unseen)].join(', ')} can't be compared: too many of the call stacks are too rare to be listed.`
                : undefined;
        const chosen = (value: string) => comparable.find(choice => choice.value === value);
        const other =
            this.perfCompare === ''
                ? undefined
                : (chosen(this.perfCompare ?? '') ?? chosen(`${Benchmark.OTHER_RUN}${scope?.name}`));
        const otherPart = other?.block.benchmarks?.find(entry => entry.name === other.name);
        if (other && otherPart?.kept !== undefined && this.perfViewShown === 'table') {
            this.unseenNote ??= unclearNote(otherPart, 'The filter', ` of ${other.title}`);
        }
        const optionsOf = (choices: Choice[]) =>
            choices.map(choice => $('<option/>').val(choice.value).text(`vs ${choice.name}`));
        this.resultsRoot
            .find('.benchmark-perf-compare')
            // Only the table can show it.
            .toggleClass('d-none', comparable.length === 0 || this.perfViewShown !== 'table')
            .attr('title', COMPARE_TITLE)
            .empty()
            .append($('<option/>').val('').text(COMPARE_NONE_LABEL))
            .append(
                inOtherRun.length === 0
                    ? optionsOf(inThisRun)
                    : [
                          ...(inThisRun.length > 0
                              ? [$('<optgroup label="This run"/>').append(optionsOf(inThisRun))]
                              : []),
                          $('<optgroup/>')
                              .attr('label', comparison?.label ?? '')
                              .append(optionsOf(inOtherRun)),
                      ],
            )
            .val(other?.value ?? '');
        const compared =
            scope && other
                ? functionCompareRows(
                      block,
                      annotated,
                      {name: scope.name, cpuNs},
                      {name: other.name, cpuNs: other.cpuNs},
                      other.block,
                  )
                : undefined;
        const hasTotals = (scope ?? block).functions.some(row => row.total !== undefined);
        root.find('.benchmark-perf-share')
            .toggleClass('d-none', !!compared)
            .attr('title', scope ? SHARE_TITLE_BENCHMARK : SHARE_TITLE_RUN);
        root.find('.benchmark-perf-samples').toggleClass('d-none', !!compared);
        root.find('.benchmark-perf-time')
            .toggleClass('d-none', cpuNs === undefined)
            .text(compared && scope ? scope.name : 'Self time')
            .attr('title', compared && scope ? `${scope.name}: ${TIME_TITLE}` : TIME_TITLE);
        root.find('.benchmark-perf-with-calls')
            .toggleClass('d-none', !!compared || !hasTotals)
            .attr('title', scope ? TOTAL_COST_TITLE : TOTAL_COST_TITLE_RUN);
        root.find('.benchmark-perf-other')
            .toggleClass('d-none', !compared)
            .text(other?.title ?? '')
            .attr('title', other ? `${other.title}: ${TIME_TITLE}` : '');
        root.find('.benchmark-perf-change')
            .toggleClass('d-none', !compared)
            .text('Change in self time')
            .attr('title', other ? `Change from ${other.title}: ${CHANGE_TITLE}` : '');
        const number = (text: string) => $('<td class="benchmark-perf-number"/>').text(text);
        let labels = new Map<string, string>();
        // The rows with nothing in the column before are totals and the rest, not functions.
        const labelFunctions = (rows: {where: string; label: string}[]) => {
            labels = distinctLabels(rows.filter(row => row.where !== '').map(row => row.label));
        };
        const nameCell = (row: {label: string; title: string; annotated?: number}) => {
            // The name is cut short, so the whole of it is in the tooltip.
            const name = $('<td/>').attr('title', row.title);
            const label = labels.get(row.label) ?? row.label;
            if (row.annotated === undefined) return name.text(label);
            return name.append(
                $('<button type="button" class="btn btn-link"/>')
                    .attr('data-function', String(row.annotated))
                    .text(label),
            );
        };
        const add = (
            row: {where: string; label: string; title: string; annotated?: number; total?: true | string},
            numbers: JQuery[],
        ) => {
            const tr = $('<tr/>').append(nameCell(row), ...numbers, $('<td/>').text(row.where));
            tr.toggleClass('benchmark-perf-total', row.total === true);
            if (row.annotated !== undefined && row.annotated === this.perfFunction) {
                tr.addClass('benchmark-perf-function-shown');
            }
            body.append(tr);
        };
        if (compared) {
            labelFunctions(compared);
            for (const row of compared) {
                const unlisted = (text: string) =>
                    number(text).attr('title', text === UNLISTED_TIME ? UNLISTED_TITLE : '');
                add(row, [unlisted(row.time), unlisted(row.otherTime), number(row.change)]);
            }
            return;
        }
        const rows = functionTableRows(block, annotated, scope && {name: scope.name, cpuNs});
        labelFunctions(rows);
        for (const row of rows) {
            const total = hasTotals ? [number(row.total ?? '')] : [];
            const time = row.time === undefined ? [] : [number(row.time)];
            add(row, [number(row.share), ...time, ...total, number(row.samples)]);
        }
    }

    private static perfDecorations(fn: PerfFunction): monaco.editor.IModelDeltaDecoration[] {
        return fn.lines.flatMap((line, i): monaco.editor.IModelDeltaDecoration[] => {
            if (line.address === undefined) return [];
            // Spans the line's first character: Monaco draws no injected text for an empty range.
            const range = new monaco.Range(i + 1, 1, i + 1, 2);
            // Shown, not part of the text, so copying the assembly doesn't pick up the percentages.
            const percent = {
                range,
                options: {
                    before: {content: `${formatPercent(line.percent)}  `, inlineClassName: 'benchmark-perf-percent'},
                },
            };
            const heat = heatLevel(line.percent);
            if (heat === 0) return [percent];
            return [
                percent,
                {
                    range,
                    options: {
                        isWholeLine: true,
                        className: `benchmark-perf-heat-${heat}`,
                        linesDecorationsClassName: 'benchmark-perf-sampled',
                        overviewRuler:
                            heat >= 3
                                ? {color: 'rgba(230, 120, 30, 0.8)', position: monaco.editor.OverviewRulerLane.Center}
                                : undefined,
                    },
                },
            ];
        });
    }

    private renderHost(): void {
        const ctx = this.shown()?.context;
        const parts: string[] = [];
        parts.push(`CPU: ${ctx?.cpuModel ?? (this.showingArchive() ? "Quick Bench's, not recorded" : 'unknown')}`);
        if (ctx?.numCpus) parts.push(ctx.numCpus === 1 ? '1 CPU' : `${ctx.numCpus} CPUs`);
        if (ctx?.libraryBuildType) parts.push(`library built ${ctx.libraryBuildType}`);
        this.resultsRoot.find('.benchmark-host').text(`${parts.join(' · ')}.`);
    }

    private effectiveChartMode(rows: BenchmarkRow[]): 'bar' | 'line' {
        return this.chartMode === 'auto' && suitsLineChart(rows) ? 'line' : 'bar';
    }

    private renderChart(): void {
        const rows = this.visibleRows();
        const all = this.shown()?.rows ?? [];
        const metric = this.timeMetric;
        const comparison = this.comparison();
        const theirRows = comparison ? this.withoutHiddenNoop(comparison.parsed.rows) : [];
        const pairs = pairRows(rows, theirRows);
        const time = (row: BenchmarkRow) => timeOf(row, metric);
        const norm = divisorFor(all, this.normalisation, this.baseline, metric);
        // Two runs of several families each would be too many lines to tell apart.
        const mode = comparison ? 'bar' : this.effectiveChartMode(rows);
        const plotted = mode === 'line' ? rows.filter(r => r.arg !== undefined || isNoop(r)) : rows;
        const maxNs = Math.max(...[...plotted, ...theirRows].map(time));
        const {unit, scale} = norm.mode === 'absolute' ? pickTimeUnit(maxNs) : {unit: '', scale: norm.divisor};
        const label = metric === 'real' ? 'Real time' : 'CPU time';
        const yTitle =
            norm.mode === 'absolute' ? `${label} (${unit}), lower is faster` : `${label} / ${norm.against} ${label}`;
        const spread = (row: BenchmarkRow) => {
            const sd = stddevOf(row, metric);
            return sd === undefined ? undefined : sd / scale;
        };
        // The results area inherits the theme's text colour; the pane root doesn't always.
        const colour = getComputedStyle(this.resultsRoot[0]).color || '#000';
        const grid = 'rgba(128, 128, 128, 0.25)';
        const stddevs: (number | undefined)[][] = [];

        let config: ChartConfiguration;
        if (mode === 'line') {
            const families = [...new Set(rows.filter(r => r.arg !== undefined).map(r => r.family))];
            const args = [...new Set(rows.filter(r => r.arg !== undefined).map(r => r.arg!))].sort((a, b) => a - b);
            const logArgs = useLogArgAxis(args);
            const datasets: ChartDataset<'line', {x: number; y: number}[]>[] = families.map((family, i) => {
                const members = rows
                    .filter(r => r.family === family && r.arg !== undefined)
                    .sort((a, b) => a.arg! - b.arg!);
                stddevs.push(members.map(spread));
                return {
                    label: family,
                    data: members.map(r => ({x: r.arg!, y: time(r) / scale})),
                    borderColor: isNoop(members[0]) ? NOOP_COLOUR : PALETTE[i % PALETTE.length],
                    backgroundColor: isNoop(members[0]) ? NOOP_COLOUR : PALETTE[i % PALETTE.length],
                };
            });
            // An empty loop doesn't depend on the argument, so a Noop without one is drawn flat across the whole chart.
            // Each Noop without an argument, whether or not another Noop has some.
            const flatNoops = rows.filter(r => isNoop(r) && r.arg === undefined);
            for (const flatNoop of flatNoops) {
                stddevs.push([]);
                datasets.push({
                    label: flatNoop.name,
                    data: [
                        {x: args[0], y: time(flatNoop) / scale},
                        {x: args[args.length - 1], y: time(flatNoop) / scale},
                    ],
                    borderColor: NOOP_COLOUR,
                    backgroundColor: NOOP_COLOUR,
                    pointRadius: 0,
                });
            }
            config = {
                type: 'line',
                data: {datasets: datasets as ChartDataset[]},
                options: {
                    animation: false,
                    maintainAspectRatio: false,
                    color: colour,
                    scales: {
                        x: {
                            type: logArgs ? 'logarithmic' : 'linear',
                            // On a log axis, ticks at the benchmark arguments themselves, rather than chart.js's 1-2-5
                            // log ticks. A linear axis picks its own round ones.
                            afterBuildTicks: axis => {
                                if (logArgs) axis.ticks = args.map(value => ({value}));
                            },
                            title: {display: true, text: 'argument', color: colour},
                            // The log scale's default formatter blanks anything that isn't 1, 2 or 5 times a power of 10.
                            ticks: {color: colour, callback: value => formatNumber(Number(value))},
                            grid: {color: grid},
                        },
                        y: {
                            type: 'logarithmic',
                            title: {display: true, text: yTitle, color: colour},
                            ticks: {color: colour, callback: value => logTickLabel(Number(value))},
                            grid: {color: grid},
                        },
                    },
                    plugins: {legend: {labels: {color: colour}}},
                },
            };
        } else if (comparison) {
            const sides = [
                {label: this.paneLabel(this.id), rows: pairs.map(pair => pair.mine)},
                {label: comparison.label, rows: pairs.map(pair => pair.theirs)},
            ];
            for (const side of sides) stddevs.push(side.rows.map(row => row && spread(row)));
            config = {
                type: 'bar',
                data: {
                    labels: pairs.map(pair => pair.name),
                    datasets: sides.map((side, i) => ({
                        label: side.label,
                        data: side.rows.map(row => (row ? time(row) / scale : null)),
                        backgroundColor: PALETTE[i],
                    })),
                },
                options: {
                    animation: false,
                    maintainAspectRatio: false,
                    color: colour,
                    onClick: (_event, elements) => {
                        // The baseline is one of this pane's own benchmarks, which both runs are then divided by.
                        const mine = elements.length > 0 ? pairs[elements[0].index].mine : undefined;
                        if (!mine) return;
                        this.baseline = mine.name;
                        this.normalisation = 'baseline';
                        this.onUserChange();
                    },
                    scales: {
                        x: {ticks: {color: colour}, grid: {color: grid}},
                        y: {
                            beginAtZero: true,
                            title: {display: true, text: yTitle, color: colour},
                            ticks: {color: colour},
                            grid: {color: grid},
                        },
                    },
                    plugins: {
                        legend: {labels: {color: colour}},
                        tooltip: {
                            callbacks: {
                                label: item => {
                                    const row = sides[item.datasetIndex].rows[item.dataIndex];
                                    return row ? `${sides[item.datasetIndex].label}: ${formatNs(time(row))}` : '';
                                },
                                afterBody: items => {
                                    const {datasetIndex, dataIndex} = items[0];
                                    const row = sides[datasetIndex].rows[dataIndex];
                                    const other = sides[1 - datasetIndex];
                                    const otherRow = other.rows[dataIndex];
                                    return row && otherRow ? describeRatio(time(row), time(otherRow), other.label) : '';
                                },
                            },
                        },
                    },
                },
            };
        } else {
            const colours = rows.map((r, i) => (isNoop(r) ? NOOP_COLOUR : PALETTE[i % PALETTE.length]));
            stddevs.push(rows.map(spread));
            config = {
                type: 'bar',
                data: {
                    labels: rows.map(r => r.name),
                    datasets: [{label, data: rows.map(r => time(r) / scale), backgroundColor: colours}],
                },
                options: {
                    animation: false,
                    maintainAspectRatio: false,
                    color: colour,
                    onClick: (_event, elements) => {
                        if (elements.length === 0) return;
                        this.baseline = rows[elements[0].index].name;
                        this.normalisation = 'baseline';
                        this.onUserChange();
                    },
                    scales: {
                        x: {ticks: {color: colour}, grid: {color: grid}},
                        y: {
                            beginAtZero: true,
                            title: {display: true, text: yTitle, color: colour},
                            ticks: {color: colour},
                            grid: {color: grid},
                        },
                    },
                    plugins: {
                        legend: {display: false},
                        tooltip: {
                            callbacks: {
                                label: item => formatNs(time(rows[item.dataIndex])),
                                afterBody: items => {
                                    const row = rows[items[0].dataIndex];
                                    return rows
                                        .filter(other => other !== row)
                                        .map(other => describeRatio(time(row), time(other), other.name));
                                },
                            },
                        },
                    },
                },
            };
        }
        config.plugins = [errorBarPlugin((di, i) => stddevs[di]?.[i])];

        this.chart?.destroy();
        const canvas = this.resultsRoot.find('canvas.benchmark-chart')[0] as HTMLCanvasElement;
        this.chart = new Chart(canvas, config);
    }

    // Both runs' times for each benchmark, and how they compare. The other columns are in each pane's own table.
    private renderCompareTable(comparison: Comparison): void {
        const metric = this.timeMetric;
        const title = metric === 'real' ? 'Real time' : 'CPU time';
        const table = this.resultsRoot.find('table.benchmark-table');
        const group = (text: string) =>
            $('<th colspan="2" class="benchmark-hw-first benchmark-hw-group"/>').text(text).attr('title', text);
        const headings = () => [$('<th class="benchmark-hw-first"/>').text(title), $('<th/>').text('\u00b1 stddev')];
        table
            .find('thead')
            .empty()
            .append(
                $('<tr/>').append(
                    $('<th/>'),
                    group(this.paneLabel(this.id)),
                    group(comparison.label),
                    $('<th class="benchmark-hw-first"/>'),
                ),
                $('<tr/>').append(
                    $('<th/>').text('Benchmark'),
                    ...headings(),
                    ...headings(),
                    $('<th class="benchmark-hw-first"/>')
                        .text('This pane is')
                        .attr('title', `${this.paneLabel(this.id)} against ${comparison.label}`),
                ),
            );
        const cells = (row: BenchmarkRow | undefined) => {
            const sd = row && stddevOf(row, metric);
            return [
                $('<td class="benchmark-hw-first"/>').text(row ? formatNs(timeOf(row, metric)) : '\u2013'),
                $('<td/>').text(sd === undefined ? '' : formatNs(sd)),
            ];
        };
        const body = table.find('tbody').empty();
        for (const {name, mine, theirs} of pairRows(
            this.visibleRows(),
            this.withoutHiddenNoop(comparison.parsed.rows),
        )) {
            const ratio = mine && theirs ? shortRatio(timeOf(mine, metric), timeOf(theirs, metric)) : '';
            body.append(
                $('<tr/>').append(
                    $('<td/>').text(name),
                    ...cells(mine),
                    ...cells(theirs),
                    $('<td class="benchmark-hw-first"/>').text(ratio),
                ),
            );
        }
    }

    private renderTable(): void {
        const comparison = this.comparison();
        if (comparison) {
            this.renderCompareTable(comparison);
            return;
        }
        const all = this.shown()?.rows ?? [];
        const rows = this.visibleRows();
        const metric = this.timeMetric;
        const norm = divisorFor(all, this.normalisation, this.baseline, metric);
        const noop = findNoop(all);
        const counterNames = [...new Set(rows.flatMap(r => Object.keys(r.counters)))];
        const table = this.resultsRoot.find('table.benchmark-table');
        const fmt = (ns: number | undefined) => (ns === undefined ? '' : formatNs(ns));
        const hardware = this.showCounters ? this.shown()?.hardware : undefined;
        // Leave out columns that would be empty for every row, except the hardware ones, which say why they are.
        const candidates: TableColumn[] = [
            // The charted time first, with its spread.
            ...(metric === 'real'
                ? [
                      {title: 'Real time', cell: (row: BenchmarkRow) => fmt(row.realTime)},
                      {title: '± stddev', cell: (row: BenchmarkRow) => fmt(row.realStddev)},
                      {title: 'CPU time', cell: (row: BenchmarkRow) => fmt(row.cpuTime)},
                  ]
                : [
                      {title: 'CPU time', cell: (row: BenchmarkRow) => fmt(row.cpuTime)},
                      {title: '± stddev', cell: (row: BenchmarkRow) => fmt(row.cpuStddev)},
                      {title: 'Real time', cell: (row: BenchmarkRow) => fmt(row.realTime)},
                  ]),
            {title: 'Iterations', cell: row => row.iterations?.toLocaleString() ?? ''},
            {
                title: norm.against ? `Ratio to ${norm.against}` : 'Ratio',
                cell: row => (norm.mode === 'absolute' ? '' : formatNumber(timeOf(row, metric) / norm.divisor)),
            },
            ...(hardware && !hardware.unavailable
                ? hardware.counters.map(counter => ({
                      title: counter.name,
                      hint: counter.description,
                      hardware: true,
                      cell: (row: BenchmarkRow) => hardwareCell(row, counter)?.text ?? '',
                      cellHint: (row: BenchmarkRow) => hardwareCell(row, counter)?.title,
                      unavailable: (row: BenchmarkRow) => hardwareCell(row, counter)?.unavailable === true,
                  }))
                : []),
            ...counterNames.map(c => ({
                title: c,
                cell: (row: BenchmarkRow) => (row.counters[c] === undefined ? '' : formatNumber(row.counters[c])),
            })),
        ];
        const columns = candidates.filter(col => col.hardware || rows.some(row => col.cell(row) !== ''));
        const firstHardware = columns.findIndex(col => col.hardware);
        const thead = table.find('thead').empty();
        if (firstHardware >= 0) {
            // One header over all the hardware columns, saying what their numbers are.
            const hardwareColumns = columns.filter(col => col.hardware).length;
            thead.append(
                $('<tr/>').append(
                    $('<th/>').attr('colspan', firstHardware + 1),
                    $('<th class="benchmark-hw-first benchmark-hw-group"/>')
                        .attr('colspan', hardwareColumns)
                        .attr('title', HARDWARE_GROUP_TITLE)
                        .text('Hardware counters, per iteration'),
                ),
            );
        }
        const headRow = $('<tr/>').append($('<th/>').text('Benchmark'));
        columns.forEach((col, i) => {
            const th = $('<th/>').text(col.title);
            if (col.hint) th.attr('title', col.hint);
            if (i === firstHardware) th.addClass('benchmark-hw-first');
            headRow.append(th);
        });
        thead.append(headRow);
        const body = table.find('tbody').empty();
        for (const row of rows) {
            const name = $('<td/>').text(row.name);
            if (looksOptimisedAway(row, noop)) {
                name.append(
                    $('<span class="benchmark-warning"/>')
                        .text(' ⚠')
                        .attr('title', 'Within a few cycles of Noop: possibly optimised away'),
                );
            }
            const tr = $('<tr/>').append(name);
            columns.forEach((col, i) => {
                const td = $('<td/>').text(col.cell(row));
                if (i === firstHardware) td.addClass('benchmark-hw-first');
                if (col.unavailable?.(row)) td.addClass('benchmark-hw-na');
                const hint = col.cellHint?.(row);
                if (hint) td.attr('title', hint);
                tr.append(td);
            });
            body.append(tr);
        }
    }

    private downloadChart(): void {
        if (!this.chart) return;
        const link = document.createElement('a');
        link.href = this.chart.toBase64Image();
        link.download = 'benchmark.png';
        link.click();
    }
}
