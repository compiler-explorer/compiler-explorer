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

import {Chart, ChartConfiguration, Plugin} from 'chart.js';
import 'chart.js/auto';

import $ from 'jquery';

import {
    CompilationRequest,
    CompilationRequestOptions,
    CompilationResult,
} from '../../types/compilation/compilation.interfaces.js';
import {RuntimeToolType} from '../../types/execution/execution.interfaces.js';
import {Artifact, ArtifactType} from '../../types/tool.interfaces.js';
import {getQuickBenchArchive} from '../api/api.js';
import type {Theme} from '../themes.js';
import {
    ArchivedBenchmarks,
    BenchmarkRow,
    describeRatio,
    divisorFor,
    findNoop,
    formatNs,
    formatNumber,
    looksOptimisedAway,
    Normalisation,
    ParsedBenchmarks,
    parseArchivedQuickBench,
    parseBenchmarkJson,
    pickTimeUnit,
    suitsLineChart,
    whyNoResults,
} from './benchmark-results.js';
import {ExecutorState} from './executor.interfaces.js';
import {Executor} from './executor.js';
import {PaneState} from './pane.interfaces.js';

export type ChartMode = 'auto' | 'bar';

export type BenchmarkState = ExecutorState & {
    chartMode?: ChartMode;
    normalisation?: Normalisation;
    baseline?: string;
    showNoop?: boolean;
    // A Quick Bench id whose original results the pane can show alongside its own runs.
    archived?: string;
};

type ResultSource = 'archive' | 'live';

export const BENCHMARK_LIBRARY = 'benchmark';
// Google Benchmark's defaults run each benchmark once for ~0.5s. Several shorter repetitions give a median and a
// spread in about the same time. They're ordinary execution arguments, visible and editable in the Arguments panel.
export const DEFAULT_BENCHMARK_ARGS =
    '--benchmark_repetitions=5 --benchmark_min_time=0.1 --benchmark_report_aggregates_only=true';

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

export class Benchmark extends Executor {
    private chartMode: ChartMode = 'auto';
    private normalisation: Normalisation = 'absolute';
    private baseline?: string;
    private showNoop = false;
    private parsed?: ParsedBenchmarks;
    private resultsRoot: JQuery<HTMLElement>;
    private chart?: Chart;
    private cached = false;
    private noResultsReason?: string;
    private archived?: string;
    private archive?: ArchivedBenchmarks;
    private resultSource: ResultSource = 'archive';
    private closed = false;
    private liveRuns = 0;

    override initialize(state: PaneState & BenchmarkState): void {
        // A new pane links Google Benchmark and runs repetitions; a restored one keeps whatever the user chose.
        const withDefaults: PaneState & BenchmarkState = {
            ...state,
            libs: state.libs ?? [{name: BENCHMARK_LIBRARY, ver: '162'}],
            execArgs: state.execArgs ?? DEFAULT_BENCHMARK_ARGS,
        };
        this.chartMode = state.chartMode ?? 'auto';
        this.normalisation = state.normalisation ?? 'absolute';
        this.baseline = state.baseline;
        this.showNoop = state.showNoop ?? false;
        this.archived = state.archived;
        super.initialize(withDefaults);
        if (this.archived) void this.loadArchive(this.archived);
    }

    private async loadArchive(id: string): Promise<void> {
        try {
            const response = await getQuickBenchArchive(id);
            if (!response.ok) return;
            this.archive = parseArchivedQuickBench(await response.json());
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
        this.resultsRoot.find('.benchmark-chart-mode').on('change', e => {
            this.chartMode = $(e.target).val() as ChartMode;
            this.onUserChange();
        });
        this.resultsRoot.find('.benchmark-normalisation').on('change', e => {
            this.normalisation = $(e.target).val() as Normalisation;
            this.onUserChange();
        });
        this.resultsRoot.find('.benchmark-show-noop').on('change', e => {
            this.showNoop = $(e.target).prop('checked');
            this.onUserChange();
        });
        this.resultsRoot.find('.benchmark-download').on('click', () => this.downloadChart());
        this.resultsRoot.find('.benchmark-source').on('change', e => {
            this.resultSource = $(e.target).val() as ResultSource;
            this.redraw();
        });
    }

    protected override paneTypeName(): string {
        return 'Benchmark';
    }

    protected override adjustCompileOptions(options: CompilationRequestOptions): void {
        options.executeParameters.runtimeTools = [
            ...(options.executeParameters.runtimeTools ?? []),
            {name: RuntimeToolType.googlebenchmark, options: []},
        ];
        // Benchmarks want the library built optimised (#9673); other libraries keep the default.
        for (const lib of options.libraries) {
            if (lib.id === BENCHMARK_LIBRARY) lib.buildType = 'Release';
        }
    }

    override onCompileResponse(request: CompilationRequest, result: CompilationResult, cached: boolean): void {
        super.onCompileResponse(request, result, cached);
        const artifact = Benchmark.findArtifact(result);
        this.parsed = artifact ? parseBenchmarkJson(Benchmark.decode(artifact)) : undefined;
        this.cached = cached || !!result.retreivedFromCache;
        this.noResultsReason = this.parsed?.rows.length ? undefined : whyNoResults(result, !!artifact);
        // A Quick Bench link opens on its archived results, but the first run is the automatic one on load: anything
        // after that is the user running their own changes, which they'll want to see.
        if (++this.liveRuns > 1) this.resultSource = 'live';
        this.redraw();
    }

    private static findArtifact(result: CompilationResult): Artifact | undefined {
        return result.artifacts?.find(a => a.type === ArtifactType.googlebenchmarkjson);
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
            archived: this.archived,
        };
    }

    override onThemeChange(newTheme: Theme | null): void {
        super.onThemeChange(newTheme);
        this.redraw();
    }

    override resize(): void {
        super.resize();
        this.chart?.resize();
    }

    override close(): void {
        this.closed = true;
        this.chart?.destroy();
        this.chart = undefined;
        super.close();
    }

    private showingArchive(): boolean {
        return this.resultSource === 'archive' && !!this.archive;
    }

    private shown(): ParsedBenchmarks | undefined {
        return this.showingArchive() ? this.archive?.parsed : this.parsed;
    }

    private emptyLiveText(): string {
        if (!this.archive) return '';
        return this.liveRuns === 0 ? "This run hasn't finished yet." : 'No results from this run.';
    }

    private visibleRows(): BenchmarkRow[] {
        const rows = this.shown()?.rows ?? [];
        return this.showNoop ? rows : rows.filter(r => r.name !== 'Noop');
    }

    private onUserChange(): void {
        this.updateState();
        this.redraw();
    }

    private redraw(): void {
        const rows = this.shown()?.rows ?? [];
        const noop = findNoop(rows);
        const noResultsReason = this.showingArchive() ? undefined : this.noResultsReason;
        this.resultsRoot.toggleClass('d-none', rows.length === 0 && !noResultsReason && !this.archive);
        this.resultsRoot
            .find('.benchmark-no-results')
            .toggleClass('d-none', rows.length > 0)
            .text(noResultsReason ?? this.emptyLiveText());
        this.resultsRoot.find('.benchmark-source').toggleClass('d-none', !this.archive).val(this.resultSource);
        // The source picker lives in the controls, so they stay visible while an archive exists even if this run has none.
        this.resultsRoot.find('.benchmark-has-results').toggleClass('d-none', rows.length === 0 && !this.archive);
        this.resultsRoot
            .find('.benchmark-chart-container, table.benchmark-table, .benchmark-host, .benchmark-disclaimer')
            .toggleClass('d-none', rows.length === 0);
        this.resultsRoot.find('.benchmark-noop-controls').toggleClass('d-none', !noop);
        this.resultsRoot.find('.benchmark-normalisation option[value=noop]').prop('disabled', !noop);
        this.resultsRoot.find('.benchmark-chart-mode').val(this.chartMode);
        this.resultsRoot.find('.benchmark-normalisation').val(this.normalisation);
        this.resultsRoot.find('.benchmark-show-noop').prop('checked', this.showNoop);
        if (rows.length === 0) {
            this.chart?.destroy();
            this.chart = undefined;
            return;
        }
        this.renderHost();
        this.renderChart();
        this.renderTable();
    }

    private renderHost(): void {
        const ctx = this.shown()?.context;
        const parts: string[] = [];
        if (this.showingArchive() && this.archive) parts.push(this.archive.label);
        if (ctx?.cpuModel) parts.push(ctx.cpuModel);
        if (ctx?.numCpus) parts.push(`${ctx.numCpus} CPUs`);
        if (ctx?.libraryBuildType) parts.push(`library built ${ctx.libraryBuildType}`);
        if (this.cached && !this.showingArchive()) parts.push('cached result: use the redo button to run again');
        this.resultsRoot.find('.benchmark-host').text(parts.join(' · '));
    }

    private effectiveChartMode(rows: BenchmarkRow[]): 'bar' | 'line' {
        return this.chartMode === 'auto' && suitsLineChart(rows) ? 'line' : 'bar';
    }

    private renderChart(): void {
        const rows = this.visibleRows();
        const all = this.shown()?.rows ?? [];
        const norm = divisorFor(all, this.normalisation, this.baseline);
        const mode = this.effectiveChartMode(rows);
        const maxNs = Math.max(...rows.map(r => r.cpuTime));
        const {unit, scale} = norm.mode === 'absolute' ? pickTimeUnit(maxNs) : {unit: '', scale: norm.divisor};
        const yTitle =
            norm.mode === 'absolute' ? `CPU time (${unit}), lower is faster` : `CPU time / ${norm.against} CPU time`;
        // The results area inherits the theme's text colour; the pane root doesn't always.
        const colour = getComputedStyle(this.resultsRoot[0]).color || '#000';
        const grid = 'rgba(128, 128, 128, 0.25)';
        const stddevs: (number | undefined)[][] = [];

        let config: ChartConfiguration;
        if (mode === 'line') {
            const families = [...new Set(rows.filter(r => r.arg !== undefined).map(r => r.family))];
            const args = new Set(rows.filter(r => r.arg !== undefined).map(r => r.arg!));
            const datasets = families.map((family, i) => {
                const members = rows.filter(r => r.family === family && r.arg !== undefined);
                stddevs.push(members.map(r => (r.cpuStddev === undefined ? undefined : r.cpuStddev / scale)));
                return {
                    label: family,
                    data: members.map(r => ({x: r.arg!, y: r.cpuTime / scale})),
                    borderColor: PALETTE[i % PALETTE.length],
                    backgroundColor: PALETTE[i % PALETTE.length],
                };
            });
            config = {
                type: 'line',
                data: {datasets},
                options: {
                    animation: false,
                    maintainAspectRatio: false,
                    color: colour,
                    scales: {
                        x: {
                            type: 'logarithmic',
                            // Ticks at the benchmark arguments themselves, rather than chart.js's 1-2-5 log ticks.
                            afterBuildTicks: axis => {
                                axis.ticks = [...args].map(value => ({value}));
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
        } else {
            const colours = rows.map((r, i) => (r.name === 'Noop' ? NOOP_COLOUR : PALETTE[i % PALETTE.length]));
            stddevs.push(rows.map(r => (r.cpuStddev === undefined ? undefined : r.cpuStddev / scale)));
            config = {
                type: 'bar',
                data: {
                    labels: rows.map(r => r.name),
                    datasets: [{label: 'CPU time', data: rows.map(r => r.cpuTime / scale), backgroundColor: colours}],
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
                                label: item => formatNs(rows[item.dataIndex].cpuTime),
                                afterBody: items => {
                                    const row = rows[items[0].dataIndex];
                                    return rows
                                        .filter(other => other !== row)
                                        .map(other => describeRatio(row.cpuTime, other.cpuTime, other.name));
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

    private renderTable(): void {
        const all = this.shown()?.rows ?? [];
        const rows = this.visibleRows();
        const norm = divisorFor(all, this.normalisation, this.baseline);
        const noop = findNoop(all);
        const counterNames = [...new Set(rows.flatMap(r => Object.keys(r.counters)))];
        const table = this.resultsRoot.find('table.benchmark-table');
        const fmt = (ns: number | undefined) => (ns === undefined ? '' : formatNs(ns));
        // Leave out columns that would be empty for every row.
        const columns: {title: string; cell: (row: BenchmarkRow) => string}[] = [
            {title: 'CPU time', cell: row => fmt(row.cpuTime)},
            {title: '± stddev', cell: row => fmt(row.cpuStddev)},
            {title: 'Real time', cell: row => fmt(row.realTime)},
            {title: 'Iterations', cell: row => row.iterations?.toLocaleString() ?? ''},
            {
                title: norm.against ? `Ratio to ${norm.against}` : 'Ratio',
                cell: row => (norm.mode === 'absolute' ? '' : formatNumber(row.cpuTime / norm.divisor)),
            },
            ...counterNames.map(c => ({
                title: c,
                cell: (row: BenchmarkRow) => (row.counters[c] === undefined ? '' : formatNumber(row.counters[c])),
            })),
        ].filter(col => rows.some(row => col.cell(row) !== ''));
        const headRow = $('<tr/>').append($('<th/>').text('Benchmark'));
        for (const col of columns) headRow.append($('<th/>').text(col.title));
        table.find('thead').empty().append(headRow);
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
            for (const col of columns) tr.append($('<td/>').text(col.cell(row)));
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
