# Adopting Quick Bench into Compiler Explorer

Research and plan for taking over [Quick Bench](https://quick-bench.com) and its saved links. Tracked in [#9724](https://github.com/compiler-explorer/compiler-explorer/issues/9724), which is the plan of record: the order of work and the decisions live there. This document is the research record behind it, with a status summary in section 0.

Status: written as exploratory research on 2026-11-27, updated 2026-11-30. Section 0 is the current state. The rest is the original proposal, with a note in place wherever it has been overtaken.

## 0. Status and tracking (updated 2026-12-01)

**Tracking:** master issue [#9724](https://github.com/compiler-explorer/compiler-explorer/issues/9724), with sub-issues:

| Issue | What | State |
|---|---|---|
| [#9725](https://github.com/compiler-explorer/compiler-explorer/issues/9725) | Benchmark view pane | Merged ([#9812](https://github.com/compiler-explorer/compiler-explorer/pull/9812), [#9815](https://github.com/compiler-explorer/compiler-explorer/pull/9815), [#9824](https://github.com/compiler-explorer/compiler-explorer/pull/9824), [#9825](https://github.com/compiler-explorer/compiler-explorer/pull/9825)); follow-ups listed on the issue |
| [#9726](https://github.com/compiler-explorer/compiler-explorer/issues/9726) | Return Google Benchmark results as structured data | Done in [#9812](https://github.com/compiler-explorer/compiler-explorer/pull/9812): a runtime tool writes the JSON to a file (`lib/runtime-tools/google-benchmark.ts`) |
| [#9727](https://github.com/compiler-explorer/compiler-explorer/issues/9727) | Make Google Benchmark link on every compiler QB offered | Done except clang 3.8 (section 11) |
| [#9728](https://github.com/compiler-explorer/compiler-explorer/issues/9728) | Import existing Quick Bench links and results | Imported 2026-11-30 into `storage.godbolt.org/bench/qb/` (section 4) |
| [#9729](https://github.com/compiler-explorer/compiler-explorer/issues/9729) | Serve migrated links (`/qb/:id`, `#fragment`) | Merged ([#9669](https://github.com/compiler-explorer/compiler-explorer/pull/9669), [#9817](https://github.com/compiler-explorer/compiler-explorer/pull/9817)), with archived results in the pane |
| [#9730](https://github.com/compiler-explorer/compiler-explorer/issues/9730) | Redirect server for quick-bench.com | Built and running on the test host `qb.compiler-explorer.com` (section 5); waiting on quick-bench.com's DNS |
| [#9731](https://github.com/compiler-explorer/compiler-explorer/issues/9731) | v2: dedicated single-tenant benchmark hosts | Later |
| [#9733](https://github.com/compiler-explorer/compiler-explorer/issues/9733) | Perf annotations: archived for migrated links, live for new runs | Archived annotations are served at `/api/qb/:id/perf`; the pane doesn't show them yet. Live needs exploration |
| [#9734](https://github.com/compiler-explorer/compiler-explorer/issues/9734) | Docs, privacy policy and announcement | Privacy policy merged with Fred's consent ([#9816](https://github.com/compiler-explorer/compiler-explorer/pull/9816)); announcement not yet |

**Rollout:** the pane and `/qb/` ship dark: deployed, but nothing links to `/qb/` until quick-bench.com's DNS points at the redirector, which is the real go-live. Before that, a sample of real public Quick Bench links gets checked on `/qb/` (the go-live check on [#9725](https://github.com/compiler-explorer/compiler-explorer/issues/9725)).

**Done earlier:**
- The dead "Quick-bench" editor button is gone ([#9634](https://github.com/compiler-explorer/compiler-explorer/pull/9634)).
- Google Benchmark Release packages: [infra#2615](https://github.com/compiler-explorer/infra/pull/2615) and [infra#2624](https://github.com/compiler-explorer/infra/pull/2624) build Release alongside Debug, and [#9673](https://github.com/compiler-explorer/compiler-explorer/pull/9673) lets a compile request ask for `buildType: "Release"` per library. Deployed on prod and verified: the run reports `library_build_type: release` (section 11).
- Release coverage for every QB compiler on benchmark 1.6.1, except clang 3.8 (section 11, [#9727](https://github.com/compiler-explorer/compiler-explorer/issues/9727)). clang 11.1.0, 14.0.6 and 15.0.7 were added to CE so every QB image maps to its exact release ([#9677](https://github.com/compiler-explorer/compiler-explorer/pull/9677)).
- Fred's dump was surveyed ([#9728](https://github.com/compiler-explorer/compiler-explorer/issues/9728)): 1,786,486 ids, but only 948,832 have a result (`.out`), and only those were ever loadable links. No Build Bench data, no request logs.
- [infra#2648](https://github.com/compiler-explorer/infra/pull/2648) made the library builder honour `needsMulti`, so gcc 6.3, 7.1 and 7.2 can build compiled libraries. Their benchmark packages are rebuilt, and gcc 7.2 links with Release on prod. (Their 32-bit builds still fail, as 32-bit code does on prod with these compilers, for lack of a 32-bit libstdc++.)
- The domain is `quick-bench.com` (with a hyphen). It's registered at IONOS until 2027-02-26, with DNS currently in Fred's Route53 pointing at an HTTP-only S3 "Quick Bench is down" page.

**Decided so far:**
- v1 makes no promise about which host type a run lands on; disclaimer plus the CPU model on every result (Matt, 2026-11-27).
- Perf annotations are wanted both archived (migrated links) and live (new runs); live needs exploration (Matt, 2026-11-29, [#9733](https://github.com/compiler-explorer/compiler-explorer/issues/9733)).
- Storage for the import and for CE's own benchmark annotations: per-id gzipped objects in `storage.godbolt.org` under `bench/qb/` (permanent) and `bench/ce/` (perf only, expiring after about a month); see section 4 (Matt, 2026-11-30, [#9728](https://github.com/compiler-explorer/compiler-explorer/issues/9728)).
- Normalisation: absolute CPU time by default; ratio to a chosen baseline, or to `Noop` when one exists, are options. Migrated links open in ratio-to-Noop mode (2026-11-30, [#9725](https://github.com/compiler-explorer/compiler-explorer/issues/9725)).

**Fred's suggestions so far (on the issues):** drop the Noop handling to keep things simpler ([#9725](https://github.com/compiler-explorer/compiler-explorer/issues/9725)), and parsing the console output may not be so bad ([#9726](https://github.com/compiler-explorer/compiler-explorer/issues/9726); Matt prefers redirecting the JSON to a file so it's unambiguous).

**Gates for going live:**
- The domain expires on 2027-02-26. That's the one hard date in the plan. A registrar transfer takes days and needs Fred's action, and if the registration lapses the links are gone whatever state the CE work is in. Settle transfer vs DNS delegation well before then.

**Still open:**
- The v1 execution time budget. Section 11 shows how quickly the 20 s limit bites, and section 6 lists what each option costs.
- The `bench/ce/` lifecycle rule (expire after about a month) isn't in Terraform yet. Nothing may write to `bench/ce/` until it is (section 4).
- clang 3.5 to 3.8.1, and the other questions for Fred in section 8.

## TL;DR

- Quick Bench (QB) was small: a ~250-line Express backend, a React front end, and one Docker image per compiler. All three repos are BSD-2 licensed and still on GitHub, so nearly everything below comes from reading the source rather than guessing. The Wayback Machine wasn't reachable during the research, so there are no screenshots here and no copy of any shutdown notice.
- A QB short link is **base64url(sha1(code + options))** with the padding dropped: 27 characters, e.g. `/q/Yw05jL2OjJ12vT_xft47d6vkMC4`. It's a content hash, not a database key. The "database" is a flat directory, `/data/<first 2 hex chars>/<sha1>.{cpp,opt,out,perf,func}`, and it holds the code, the options and the **Google Benchmark JSON result**. So a migration can bring back the original numbers, not just the code.
- CE already has nearly all the parts: Google Benchmark 1.6.1 (the exact version QB used), range-v3 0.3.0 (which QB pre-installed), chart.js 4 (the charting library QB used), an execution pipeline with caching, remote execution over SQS with "execution specialties", and a precedent for adopting a dead shortener's links (`/g/:id` for goo.gl, backed by DynamoDB).
- Recommendation: a **new "Benchmark" pane that subclasses the Executor**, a `/qb/:id` route in CE that rebuilds state from imported QB data and shows the archived result next to a re-run, and a **CloudFront Function redirector** on quick-bench.com. That last part matters: QB's "open with this code" links put the state in the URL `#fragment`, which never reaches a server, but browsers carry it across a 301.
- *(Mostly addressed since; see section 0.)* Two things block v1 today, both verified against live CE: (1) CE's prebuilt Google Benchmark library is a **Debug build** (every run prints `***WARNING*** Library was built as DEBUG`), and (2) the library **fails to link on old compilers** such as clang 3.8, which QB offered and which old links will name.
- A rigour point: QB normalised every result by a `Noop` benchmark that takes about one cycle. In four test runs on prod on 2026-11-27, Noop's CPU time ranged from 0.146 ns to 0.657 ns depending on the host. Dividing by a denominator that noisy amplifies noise. Keep "ratio to Noop" as a display mode for continuity, not as the only view.
- *(Done: removed in [#9634](https://github.com/compiler-explorer/compiler-explorer/pull/9634).)* Quick win, independent of Fred: CE's C++ editor still shows a **"Quick-bench" button** linking to the dead site (`views/templates/panes/codeEditor.pug:29`, `static/panes/editor.ts:871`).

---

## 1. What Quick Bench was and did

Sources: `FredTingaud/quick-bench-front-end` (last commit 2023-11-22), `quick-bench-back-end` (last commit 2025-09-21, a dependency bump), `quick-bench-docker` (compiler images), `bench-runner` (run QB locally in Docker). All BSD-2-Clause, (c) 2017 Fred Tingaud.

### 1.1 UI

A single page split 50/50:

- **Left:** a Monaco editor holding only the benchmark functions. The `#include <benchmark/benchmark.h>` and `BENCHMARK_MAIN();` are hidden from the user and added by the server.
- **Right, top:** a config card with dropdowns for `compiler = Clang 16.0`, `std = c++20`, `optim = O3`, `STL = libstdc++(GNU) | libc++(LLVM)` (disabled for GCC), and "Other flags" (a whitelist of experimental flags per compiler, e.g. `-fcoroutines`, `-fexperimental-library`). Under those sit the **Run Benchmark** button, a **Disassembly = None / AT&T / Intel** dropdown, a "Clear cached results" checkbox, and buttons to open the code in CE, C++ Insights and Build Bench.
- **Right, below:** a progress bar while a run is going, then tabs for **Charts** and **Assembly** (the latter only when perf annotation was requested). Errors show in a terminal-style ANSI output box. When idle there's a faded QB logo watermark.
- Menus: "About Quick Bench" and "How to write my benchmarks" (a link to google/benchmark). The header MOTD linked "Run Quick Bench locally" to bench-runner. There was a Patreon link and a GDPR-style privacy policy.

The default code was the familiar `StringCreation` vs `StringCopy` pair.

### 1.2 Charts (`QuickChart.js`, `TimeChart.js`, chart.js)

- **Bar chart**, one bar per benchmark, y-axis titled "ratio (CPU time / Noop time)" with the subtitle "Lower is faster". The backend divides each `cpu_time` by the Noop benchmark's `cpu_time`.
- The Noop bar is hidden by default, with a "Show Noop bar" checkbox. Colours come from a 12-colour palette, and Noop is drawn in black.
- The tooltip compares each bar against the others in words: "2.3 times slower than StringCopy", or "equivalent to X" when within 1%.
- **Line chart** for parametrised benchmarks (`BM_foo/8`, `BM_foo/64`, ...). It's detected by name pattern, and a Bar/Line selector appears. X is the numeric argument and Y the ratio. Non-parametrised benchmarks are drawn as horizontal lines across the range.
- A "Download chart" button saves the chart as PNG, named after the link id.
- The About dialog explains the ratio: the machines were shared AWS boxes of unknown load, so absolute times were "meaningless", and a benchmark as fast as Noop "probably got optimised away".

### 1.3 Execution model (`run-docker`)

- One `docker create` per run from `fredtingaud/quick-bench:<compiler>` (e.g. `clang-16.0`, `gcc-13.2`; 48 images from clang 3.8 and gcc 5.5 upwards). Inside: `$CXX <-Ox> -std=<v> <flags> bench-file.cpp -o bench libbenchmark.a -lpthread`, then `./bench --benchmark_format=json --benchmark_out=bench.out`.
- **Limits:** `--memory=500m --cpu-period=100000 --cpu-quota=25000`, so **a quarter of one CPU**. There was a 20,000 character code limit, a 100 KB POST limit and a 60 to 120 s timeout. No isolation beyond Docker, and runs were concurrent.
- Inside the images: Google Benchmark **v1.6.1 built Release with LTO** (plus a libc++ variant for clang), **range-v3 0.3.0** in `/usr/include`, perf from Linux 5.6, and vmtouch. No Boost.
- Runs were serialised per hash with `lockfile` (procmail). Results were cached on disk forever. "Clear cached results" set `force` and deleted the `.out` file.
- **Disassembly/perf:** a custom seccomp profile allowed `perf_event_open`, and the host set `kernel.perf_event_paranoid=1`. The run was wrapped in `perf record -g`, then `perf annotate -M<att|intel> --stdio <fn>` was run for each `BENCHMARK(fn)` name, found by regex in the source. The output was concatenated with `----------- <fn>` separators into a `.perf` file. The front end shows one Monaco tab per benchmark function: per-instruction sample % in the gutter, coloured to match that benchmark's bar.

### 1.4 Short links and storage (`libquick.js`, `tools.js`)

- `id = sha1(code + compiler + optim + cppVersion + disassemblyOption + protocolVersion + lib + flags.join(' '))` for protocol v5. Protocols v1 to v4 hashed fewer fields. The hash is the storage key, so identical requests dedupe.
- The public id is `base64(sha1 bytes)` with `/`→`-` and `+`→`_` and the trailing `=` dropped: 27 characters. (`decodeName` maps `_` to `"+ "` with a stray space, which Node's base64 decoder ignores. A reimplementation should map `_`→`+` and `-`→`/` and re-pad.)
- Files per id under `/data/xx/`:
  - `.cpp` is the full wrapped source. It may carry the v1 wrapper (`#include <benchmark/benchmark_api.h>`, `while (state.KeepRunning())`, `BENCHMARK_MAIN()` without a semicolon) or the v2+ wrapper. `unwrapCode` strips any of them.
  - `.opt` is the options JSON. v1 looked like `{"protocolVersion":1,"compiler":"clang++-3.8","optim":"1","cppVersion":"17"}`. v5 looks like `{"protocolVersion":5,"compiler":"clang-17.0","optim":"3","cppVersion":"c++17","lib":"llvm","flags":["-fexperimental-library"],"disassemblyOption":"att"}`. `optim` is one of `0 1 2 3 S G F` (F = `-Ofast`).
  - `.out` is the raw Google Benchmark JSON (`context` plus a `benchmarks[]` array of name, iterations, real_time, cpu_time and time_unit). Normalisation by Noop happened on read, so the raw times survive.
  - `.perf` is the annotation text, if requested. `.func` lists the benchmark names.
  - A failed or killed run leaves `.cpp/.func/.opt` without `.out`. A link was only handed out on success, but "Clear cached results" followed by a failure could orphan an old link. *(Overtaken, see [#9728](https://github.com/compiler-explorer/compiler-explorer/issues/9728): QB's `reload()` needs `.out`, so an id without one never loaded, orphaned or not. Import only ids with a non-empty `.out`.)*
- Privacy policy: "every benchmark that succeeds might be kept for an unlimited duration. Any person with the permalink... can access both the code and the result". Request logs were kept for at most a month. That's helpful: the code and results were public by design. The logs we should not take.

### 1.5 Inbound URL shapes a redirector must handle

| Shape | Origin | Note |
|---|---|---|
| `quick-bench.com/q/<id>` | QB permalinks | The main case |
| `quick-bench.com/<id>` | Older or bare links; the server 302'd these to `/q/<id>` | |
| `quick-bench.com/#<base64 JSON>` | "Open in QB" from **CE itself** (`editor.ts:871`, removed in [#9634](https://github.com/compiler-explorer/compiler-explorer/pull/9634)), C++ Insights and Build Bench | Fragment only, so it never reaches the server. Payload: `{text, compiler, optim, cppVersion, lib, flags}`, or an array of them |
| `quick-bench.com/quick/<id>` (GET), `/quick-env` | JSON API | Probably only QB's own front end used these. Ask Fred |
| `build-bench.com/b/<id>` | Build Bench, the sister site for compile-time benchmarking | Out of scope unless Fred wants it adopted too |

### 1.6 QB's own compiler mapping to CE is wrong in places

QB's "Open in CE" button maps `clang-X.Y` to `clangXY0` and `gcc-X.Y` to `gXY`. That breaks for some versions: `clang-11.1` becomes `clang1110` and `gcc-5.5` becomes `g55`, and neither id exists in CE. The migration needs a real table. `quick-bench-docker/containers.json` lists each image's exact release tag (e.g. `clang-11.1` → `llvmorg-11.1.0`), so the table can be generated by matching those against CE semvers, falling back to the nearest available.

## 2. What CE has today

- **Executor pane** (`static/panes/executor.ts`, 1,315 lines): compiler picker, options, libraries, args, stdin, runtime tools (`env`, `heaptrack`, `libsegfault`), a compiler output toggle, and stdout/stderr panels. It emits `executeResult` on the event hub, which the diff view and editor already consume.
- **Execution backend:** `BaseCompiler.doExecution` → `handleExecution` (cached on `{key, executeParameters}`, with `bypassCache` supported). Running is sandboxed by nsjail (`etc/nsjail/user-execution.cfg`: 200 MiB, 14 pids, **`cgroup_cpu_ms_per_sec: 500`, i.e. half a CPU**). The prod `binaryExecTimeoutMs` is 20 s.
- **Remote execution:** when the build's execution triple doesn't match the host, the executable package goes to S3 and a message goes to SQS `<execqueue>-<isa>-<os>-<specialty>.fifo`. A worker (`lib/execution/sqs-execution-queue.ts`, **2 concurrent executions** per worker) runs it and replies over the events websocket. `ExecutionSpecialty` is currently `cpu | nvgpu | amdgpu`. This is the obvious hook for v2.
- **Artifacts:** a run can return files (`addArtifactToResult`). Heaptrack's flamegraph comes back this way and `static/artifact-handler.ts` offers it in Speedscope. This is the pattern for returning benchmark JSON cleanly.
- **Libraries:** `benchmark` versions 1.2.0 to 1.6.2 plus trunk (`c++.amazon.properties:6132`), and `rangesv3` 0.3.0 among others.
- **chart.js 4.6** is already a dependency, used by `static/widgets/timing-info-widget.ts`.
- **A goo.gl precedent:** `/g/:id` → `LegacyGoogleUrlHandler` → DynamoDB lookup → 301 (`lib/app/url-handlers.ts`, `lib/shortener/google.ts`).
- **A redirect-domain precedent:** `infra/terraform/modules/domain_redirect`, an S3 website, CloudFront and ACM setup used for `bbc.godbolt.org` and friends. Its S3 `redirect_all_requests_to` keeps the path, so it can't rewrite `/q/<id>` to `/qb/<id>`. It would need a CloudFront Function variant.
- **Prod hardware:** a spot fleet of 16 different `.large` types (m5, m5a, m5zn, m6a, m6i, m7i, m7i-flex, r6a, i3, i4i, ...), each with 2 vCPUs, mixing Intel and AMD generations (`prod-blue-green.tf:45-65`).

### 2.1 Live checks (CE API, `-O3`, Google Benchmark 1.6.1)

| Compiler | Result | Noop CPU time | Host as reported |
|---|---|---|---|
| g132 (QB default code + Noop) | OK | 0.146 ns (real time 0.646 ns) | 2 × 3515 MHz |
| g75 | OK | 0.617 ns | 2 × 3500 MHz |
| clang900 | OK | 0.657 ns | 2 × 2301 MHz |
| clang1600 `-stdlib=libc++` | OK | 0.425 ns | 2 × 3503 MHz |
| clang380 (QB's oldest) | **Link failure**: undefined `std::thread::_State`. The library was built against a newer libstdc++ than the gcc-5.5 toolchain clang 3.8 links with | |

Every successful run printed `***WARNING*** Library was built as DEBUG. Timings may be affected.` The cause is that `infra/bin/lib/library_builder.py:1869` builds Linux C++ libraries as `Debug` only. The fix has a precedent: `libassert` adds `-DCMAKE_BUILD_TYPE=Release` to `extra_cmake_arg` (`libraries.yaml:1352`). QB also built with `-DBENCHMARK_ENABLE_LTO=true`.

That's four runs, not a study. But Noop varying about 4x, and CPU time running well under wall time on one host, is exactly the noise QB's About box was apologising for.

## 3. The benchmark view

### 3.1 Where it lives: new pane vs executor tab vs child view

| Option | For | Against |
|---|---|---|
| **A. New `benchmark` pane, subclassing `Executor`** | One pane maps cleanly to one QB link. It can force the library, args and result capture without surprising Executor users. Clear entry in the "Add new..." menu. Reuses ~all executor plumbing. | New component name, clientstate type and normaliser case. Executor needs some protected hooks for the output area. |
| B. Tab or toggle inside Executor | Least code | The Executor UI is already busy. Auto-adding a library and exec args there is implicit magic. A QB redirect would have to set a mode flag on a generic pane. |
| C. Child view attached to an executor (like opt-view attaches to a compiler) | Decoupled. Works with any executor via `executeResult`. | Two panes for one concept. The executor still has to be told to emit JSON. Awkward for redirects. |

**Recommendation: A.** `BenchmarkPane extends Executor`, component name `benchmark`, with state = `ExecutorState` plus `{chartMode, showNoop, baseline, archived?}`. Opening one on a C++ editor:

- Auto-selects the `benchmark` library (pinned to 1.6.1 for migrated links, latest otherwise). The user can still see and change it in the libs widget.
  - *(Added 2026-11-29.)* It should ask for the Release package, and that needs front-end work nobody owns yet. `buildType` exists only in the compile API ([#9673](https://github.com/compiler-explorer/compiler-explorer/pull/9673)): the libs widget's state and saved libs are `{name, ver}`, `ClientStateCompiler.libs` is a `StateLib[]` with no build type, and [#9669](https://github.com/compiler-explorer/compiler-explorer/pull/9669)'s converter emits no build type. So the pane needs `buildType` threaded through its state, the libs widget (or a pane-level override), the request, and the `/z/` link it shares. [#9678](https://github.com/compiler-explorer/compiler-explorer/issues/9678) is related but is about a user-facing choice.
  - A Release request leaves the library out, with a "not available for this compiler" line in the output, where there's no Release package (`CeConan.buildTypesToTry`, `lib/buildenvsetup/ceconan.ts`), except on MSVC, which falls back to Debug.
- Adds the result capture (see 3.2) and runs.
- Output area: chart on top. Below it, a table with name, iterations, real time, CPU time, ratio vs the baseline, and any user counters (`items_per_second` and so on, which QB never showed). A collapsed "raw output" section and the build output.
- A footer that's honest about where it ran: the CPU model from `/proc/cpuinfo` or the benchmark context, the instance class, "shared host, ½ CPU quota" in v1 or "dedicated benchmark host" in v2, and "cached result from <time>" with a re-run button that bypasses the cache.

**Source policy:** CE shows exactly what's compiled, so the pane shouldn't copy QB's hidden prefix and suffix. New benchmark panes start from a template that visibly includes `#include <benchmark/benchmark.h>`, a `Noop`, and `BENCHMARK_MAIN();`. Migrated QB links get the wrapper materialised into the source. The original links' hashes covered the unwrapped code anyway, so nothing depends on the wrapper being hidden.

### 3.2 Getting the JSON out

- **Prototype path, no backend change:** pass `--benchmark_format=json` as exec args and parse stdout, tolerating user prints before or after the JSON object. This loses the console table, but the pane renders its own.
- **Proper path:** a `google-benchmark` runtime tool, modelled on `HeaptrackWrapper`. It appends `--benchmark_out=<dir>/benchmark.json --benchmark_out_format=json`, so stdout stays the normal console output, and returns the file as `ArtifactType.benchmarkjson` via `addArtifactToResult`. Because runtime tools run inside the execution environment, this works unchanged under remote execution, which v2 needs.

### 3.3 Normalisation (the Noop question)

QB divided everything by Noop. On the evidence above, Noop is about one cycle and its measured time swings about 4x across the prod fleet, so a ratio to Noop inherits that swing for every bar. The ratios *between* user benchmarks in the same run are much more stable, since both numerator and denominator are real work.

Proposal: default display = **relative to a chosen baseline benchmark** (the first by default, click a bar to change it), plus absolute CPU time in the table. Keep "ratio to Noop" as a mode, and use it automatically for migrated QB links so their charts look as they did. Keep Noop's real job: flagging any benchmark within, say, 2x of Noop as "possibly optimised away".

**Update after the noise experiment (section 10):** the data backs not dividing by Noop by default, more strongly than expected. It also says to default to short repetitions reported as medians.

### 3.4 Charts

Port QB's behaviour onto chart.js: bars, line mode for `name/N` families, a Noop toggle, "N times faster/slower than X" tooltips, PNG download, and the same palette idea (follow CE's light and dark themes). Worth adding cheaply: log-scale Y for line mode (`Range(8, 8<<10)` families span decades), and error bars when the user asks for repetitions (`--benchmark_repetitions=N --benchmark_report_aggregates_only`). Google Benchmark computes mean, median and stddev itself.

### 3.5 Disassembly / perf

**Update 2026-11-29 ([#9733](https://github.com/compiler-explorer/compiler-explorer/issues/9733)):** the dump shows 86% of QB results have an annotation, because QB's front end defaulted to AT&T disassembly. So annotations are wanted twice over: a read-only archived tab for migrated links (a port of QB's `AssemblyEditor.js`, loaded lazily), and live annotations for new runs. The live half needs exploration: where it can run, which instance types expose PMU events, the time overhead, and how to show it. The original reasoning below is kept as background for that exploration.

Original text: v1 should skip it. It needs `perf_event_open` inside nsjail's seccomp policy and a host `perf_event_paranoid` change. On non-metal, non-full-socket EC2 there's no hardware PMU, so you'd only get `cpu-clock` sampling. And `perf_event_open` widens the kernel attack surface from the user-execution sandbox, which is a question for ce-security on its own merits. For v2 on dedicated hosts it becomes viable. Mapping samples onto CE's existing asm pane is tempting but tricky: the asm pane comes from a separate `-S` compile, not the executable that ran. QB's per-function annotated tabs are the simpler port.

## 4. Data migration

1. *(Done: received; findings on [#9728](https://github.com/compiler-explorer/compiler-explorer/issues/9728).)* **Get a dump** from Fred: a tarball of `/data`, or rsync from the box if it still exists. Also ask for build-bench data separately if it's in the same tree. Explicitly *not* the request logs.
2. *(Added 2026-11-29, from [#9728](https://github.com/compiler-explorer/compiler-explorer/issues/9728).)* **What to import:** only ids with a non-empty `.out` (about 949k of 1.79M), since only those were ever loadable. Skip the `.cont`, `.cid` and `.lock` runner leftovers, NFS silly-rename and temp files, empty files, and the two ids whose `.out`/`.perf` are empty directories. Treat an empty `.perf` as missing. The dump is held privately by the maintainers, so a contributor can write the importer but can't run it; ask on [#9728](https://github.com/compiler-explorer/compiler-explorer/issues/9728).
   **Storage** *(decided 2026-11-30; the measurements and the options weighed are on [#9728](https://github.com/compiler-explorer/compiler-explorer/issues/9728)).* The same place holds CE's own benchmark annotations, not only the import.
   - The dump is a single xz block, so it can't be read in place: the import is one streaming pass that writes the objects below.
   - One pair of objects per id, not packed shards. The whole loadable set is about 3.7 GB gzipped (core about 1.3 KB per id, perf about 3 KB on average), so costs are negligible either way: about $9 of PUTs once and $0.09 a month. Per-id objects keep reads to one plain GET, make a takedown a delete, and let CE write new objects at runtime, which packs can't.
   - Bucket: `storage.godbolt.org`. It's private and unversioned, and the CE instance role can already read and write it, so reading and writing it needs no Terraform change (only the `bench/ce/` expiry does, below). Not the `compiler-explorer` bucket: its policy allows anonymous listing, which would publish every QB id.
   - Layout:
     ```
     bench/qb/<sha1hex>.json.gz    imported core: {protocolVersion, options (raw .opt), code (unwrapped), result (raw GB JSON), func?, ranAt, migratedAt}; permanent
     bench/qb/<sha1hex>.perf.gz    imported perf annotation, when non-empty; permanent
     bench/qb/manifest.json        counts from the import (plain JSON, not gzipped)
     bench/ce/<key>.perf.gz        perf annotation from a CE run; expires
     ```
     `ranAt` is the `.out` file's mtime in the dump, the closest thing QB kept to a run date. The id objects are stored gzipped with `ContentEncoding: gzip`, so CE can pass them straight through to the browser.
   - `bench/ce/` holds only perf data. This half is provisional: live annotations still need exploring ([#9733](https://github.com/compiler-explorer/compiler-explorer/issues/9733)), and this only fixes where they'd go. A CE run's result already reaches the pane in the execution response, and a share copies it into the short-link state. Perf is the part too large to carry in state, so it alone is stored. `<key>` is a random id chosen when the run writes its annotation; the run's response returns it, and a share carries it in the pane state. Short links themselves are permanent. After expiry, a shared link still shows its numbers. When the state has a key but the object is gone, the annotation view says it has expired and offers a re-run; with no key, there was never an annotation. *(TODO, not yet in Terraform: a lifecycle rule expiring `bench/ce/` after about a month. Nothing should write there until it exists.)*
   - Sharing from a migrated link stores only the QB id, and the pane re-fetches the archived result. The archive is permanent, and the archived numbers always come from our copy, never from link state. (A crafted link can still pair a real id with different code, so the pane should say when the editor's code no longer matches the archived code.)

   **Configuration** *(Matt, 2026-11-30)*. Benchmarking has to work on a local machine with no S3 and no QB data:
   - QB support (the `/qb/:id` route, `/api/qb/...` and reading `bench/qb/`) is behind a property and **off by default**. godbolt.org turns it on in its `amazon` properties.
   - Where CE's own benchmark data (the `bench/ce/` perf objects) goes is a pluggable backend, like the short-link storage (`storageSolution=local|s3`, `localStorageFolder`). The default is files in a local subdirectory, and godbolt.org configures S3 with the layout above. A local backend doesn't expire anything, which is fine for a dev machine.

   **Reads:** nobody types or shares a `/qb/:id` link. It's only where the quick-bench.com redirector sends old `quick-bench.com/q/<id>` links ([#9730](https://github.com/compiler-explorer/compiler-explorer/issues/9730)); the redirector stays a plain 301 (a CloudFront Function can't read S3, and the converter is CE code that should live in one place). `/qb/:id` works like `/z/:id` (`storedStateHandler` in `lib/handlers/route-api.ts`): one GET of the core object on the server, convert, then render through the same path, so link unfurls get the usual Open Graph source preview. It's the only new top-level route. Sharing from there produces an ordinary `/z/` link, and a pane restored from one fetches the archived result as JSON from `GET /api/qb/:id`. The annotation comes from a separate `GET /api/qb/:id/perf` (and a matching route for `bench/ce/`), fetched only when it's opened. Cache both for about a day (`Cache-Control: public, max-age=86400`) rather than marking them immutable: a takedown deletes the objects, and a year-long CDN or browser cache would outlive the delete. Treat only `NoSuchKey` as a miss, and never cache an S3 error as a 404.

   **Import** with an infra script (`ce quickbench import`): stream-decompress the tar once, buffering one `data/<xx>/` directory at a time (the tar keeps each directory together); write the objects above with bounded concurrency (about 1.76M PUTs); write the manifest last. Keys are deterministic, so re-running just overwrites. The key is the sha1, so the 27-character id decodes straight to it and no index table is needed.
3. **Convert at read time, not import time.** `GET /qb/:id` decodes the id, fetches the object, and builds a CE client state:
   - one C++ editor with the re-wrapped source;
   - a Benchmark pane with the mapped compiler id, options `-std=<v> -O<x> [-stdlib=libc++] <flags>`, libs `benchmark` 1.6.1 (plus `rangesv3` 0.3.0 when the code includes `range/v3`), chart mode `noop-ratio`, and `archived` set to the QB id (the pane fetches the original result and `ranAt` from `/api/qb/:id`; see step 2).
   - It then renders that page through the existing unstored-state path (as `/clientstate/` does). No CE short link is minted, so page views don't write to storage. Sharing from there produces a normal `/z/` link.

   Keeping the conversion in CE, as a pure function with tests, means the compiler mapping can be fixed later without re-importing.
4. **Archived vs live.** The pane shows the **original QB result** (labelled "Quick Bench, <date>, <compiler>") and its own fresh run side by side. That preserves the meaning of the thousands of Stack Overflow answers saying "see this QB link, A is 3x faster", even where CE's compiler or hardware disagrees. The configurations can differ too: from protocol 5, QB passed the `lib` choice and the flags as one argument, so a benchmark with flags actually ran with libstdc++ and lost its first flag. CE re-runs what the user chose (see `quickBenchCompilerOptions` in [#9669](https://github.com/compiler-explorer/compiler-explorer/pull/9669)), so the pane should note the difference on affected links.
5. **Old-API code:** v1-era snippets use `benchmark_api.h` and `while (state.KeepRunning())`. `KeepRunning` still exists in 1.6.1. The include is handled by the re-wrap. Anything else that no longer compiles stays broken, with the archived result still visible, which is honest.
6. **The compiler table:** generate it from `containers.json` tags against CE semvers, with nearest-version fallback, and log every fallback. Old compilers need the ABI-mismatched library builds fixed first (section 6), or a fallback to the oldest compiler that links, with a visible note.

## 5. Redirector on quick-bench.com

- *(2026-11-29: `quick-bench.com` is registered at IONOS until 2027-02-26; its DNS is in Fred's Route53, serving an HTTP-only S3 page. Matt expects to adopt the DNS record, with a temporary interstitial first: [#9730](https://github.com/compiler-explorer/compiler-explorer/issues/9730).)* DNS: either Fred transfers the domain, or he points it at a CloudFront distribution we own. Prefer transfer, so renewal doesn't depend on someone else's card.
- A CloudFront distribution with a **CloudFront Function** (viewer request) and no origin needed:
  - `/q/<id>` and `/<id>` (27-character base64url) → `301 https://godbolt.org/qb/<id>`
  - `/` serves a small page. A `quick-bench.com/#<state>` link's fragment never reaches a server, so the page's script reads it and auto-submits it as a form `POST` to `https://godbolt.org/qb/` (field `state`). CE decodes QB's hash JSON and renders the same state as above, with no archived result, and nothing is stored. A POST rather than a 301 keeps the code out of URLs and logs ([infra#2684](https://github.com/compiler-explorer/infra/pull/2684)).
  - A leading `/staging` or `/beta` is kept, so `qb.compiler-explorer.com/staging/q/<id>` goes to `godbolt.org/staging/qb/<id>` ([infra#2687](https://github.com/compiler-explorer/infra/pull/2687)).
  - Built as [infra#2681](https://github.com/compiler-explorer/infra/pull/2681) (`terraform/modules/quick_bench_redirect`, documented in infra's `docs/quick_bench_redirect.md`), on the test host `qb.compiler-explorer.com` until quick-bench.com's DNS is ours.
  - `/quick/<id>` → either 410, or a small JSON shim if Fred knows of API consumers.
- Terraform: a sibling of `modules/domain_redirect` (ACM, CloudFront, Route53) with a function association instead of the S3 website origin. Done the same way, `build-bench.com` would be a second instance.
- Metrics: count hits per shape and misses (a missing id, an unmappable compiler). The goo.gl handler has Prometheus counters to copy.

## 6. v1: no special isolation

Matches QB's posture, which was a quarter of a CPU in shared Docker on AWS.

Must fix first:
1. *(Done, differently: Release packages are built alongside Debug for every library, and requests opt in with `buildType: "Release"`; [infra#2615](https://github.com/compiler-explorer/infra/pull/2615), [infra#2624](https://github.com/compiler-explorer/infra/pull/2624), [#9673](https://github.com/compiler-explorer/compiler-explorer/pull/9673). No LTO.)* **Build `benchmark` Release** (and probably LTO, to match QB): add `-DCMAKE_BUILD_TYPE=Release` to its `extra_cmake_arg`, then rebuild the 1.6.1 and trunk packages.
2. *(Mostly done; see section 11 and [#9727](https://github.com/compiler-explorer/compiler-explorer/issues/9727). Left: clang 3.5 to 3.8.1, whose packages predate the toolchain change in [#5276](https://github.com/compiler-explorer/compiler-explorer/issues/5276).)* **Old-compiler link failures:** check which compilers can actually link `benchmark` 1.6.1. clang 3.8 can't today. Fix the library builds, or define the fallback policy.
3. *(Still open, [#9725](https://github.com/compiler-explorer/compiler-explorer/issues/9725). Section 11: 14 benchmarks at 5 × 0.1 s were killed at 20 s on 15 of 20 runs.)* **Execution time budget:** Google Benchmark's default minimum is 0.5 s of CPU per benchmark, plus estimation runs. At a ½-CPU quota, wall time is roughly double, so the prod 20 s `binaryExecTimeoutMs` allows somewhere around 10 to 15 simple benchmarks, fewer with parametrised families. Options: a higher timeout for benchmark mode only (QB allowed 60 to 120 s), passing a lower `--benchmark_min_time` by default, or both. A longer timeout ties up a prod worker longer, so it wants a rate limit.

   The two options don't cost the same. There's no per-request execution timeout today: `binaryExecTimeoutMs` is read once when the execution environment is built (`lib/execution/base-execution-env.ts`) and becomes nsjail's `--time_limit`. A benchmark-mode timeout needs a field on the execution parameters, a server-side cap so a client can't ask for ten minutes, plumbing into the SQS message so remote workers honour it too (they run `executor.execute(msg.params)` with their own properties), and the rate limit, which doesn't exist for executions yet. A smaller `--benchmark_min_time` needs none of that.

Ship order: *(Superseded.)* The order is kept in [#9724](https://github.com/compiler-explorer/compiler-explorer/issues/9724): [#9727](https://github.com/compiler-explorer/compiler-explorer/issues/9727) and [#9726](https://github.com/compiler-explorer/compiler-explorer/issues/9726) first, then [#9725](https://github.com/compiler-explorer/compiler-explorer/issues/9725), with [#9728](https://github.com/compiler-explorer/compiler-explorer/issues/9728) and [#9730](https://github.com/compiler-explorer/compiler-explorer/issues/9730)'s interstitial in parallel, and [#9729](https://github.com/compiler-explorer/compiler-explorer/issues/9729) and the redirect last, after [#9734](https://github.com/compiler-explorer/compiler-explorer/issues/9734). The original list here put the pane before the result capture ([#9726](https://github.com/compiler-explorer/compiler-explorer/issues/9726)), which would build the pane twice: once against stdout, once against a file. With the file route preferred on [#9726](https://github.com/compiler-explorer/compiler-explorer/issues/9726), the capture comes first.

Known v1 caveats to say in the UI: shared host, mixed CPU models (results aren't comparable across runs, only within a run), CPU-quota throttling, and cache by default. The mixed-host caveat is an accepted v1 limitation (Matt, 2026-11-27). It gets a disclaimer plus the CPU model on each result, not a fix.

## 7. v2: dedicated single-tenant benchmark servers

- **Routing:** add `ExecutionSpecialty.benchmark`, giving triple `amd64-linux-benchmark` and queue `<env>-execqueue-amd64-linux-benchmark.fifo`. A benchmark-pane request sets a flag the backend turns into that triple. **Compilation stays on the normal fleet** (fast, cached). Only execution goes remote, over the existing S3 package plus SQS plus events-websocket path. ce-router needs no change, because it routes compilation requests by compiler, not executions.
- **Workers:** the same CE binary in worker mode with `execqueue.is_worker=true`, but **one** execution thread instead of two. That's a constant today (`startExecutionWorkerThread`), so it would become a property.
- **Hosts:** one fixed instance type, on-demand rather than spot, so results are comparable over time and the CPU model can be printed on every result. The cheapest meaningful option is a small compute-optimised instance (a 4 to 8 vCPU c7i/c7a) with the run pinned to one core via cpuset, plus no other CE work on the box. A noisy neighbour at the hypervisor level is still possible. Better: a full-socket or `.metal` size, which gives control of C-states/P-states and access to the hardware PMU (which perf annotations want), at several dollars an hour. A middle ground is to scale to zero when the queue is empty and accept a cold start, though "Run" taking minutes would sting.
- **Run hygiene on those hosts:** a fixed core and its SMT sibling idle, a raised or no CPU quota for the single job (the nsjail `cgroup_cpu_ms_per_sec` override), `--benchmark_repetitions` with aggregates by default, and recorded load and frequency in the context.
- **Optional:** perf annotations, as in 3.5.
- **Abuse:** a dedicated, metered resource needs per-IP rate limiting, and a queue-depth display in the pane ("2 benchmarks ahead of you").

## 8. Open questions for Fred

1. *(Answered by the dump: see section 0 and [#9728](https://github.com/compiler-explorer/compiler-explorer/issues/9728).)* **Data:** roughly how many ids and how many GB is `/data`? Does any of it date back to protocol v1 (2017)? Is it all on one box, or are there backups (e.g. S3)? Is the machine still up, so we could take a final dump? Can we get it *without* logs?
2. **Rights and privacy:** is he comfortable transferring the stored code and results to CE under CE's privacy policy, given QB's policy said permalinks are public? Any GDPR concerns on his side as data controller (he's in France and CE runs in the US)? Is anyone known to have asked for deletion?
3. **Domains:** will he transfer `quick-bench.com` (and `build-bench.com`?) to us, or keep it and point DNS at us? *(`quick-bench.com` expires 2027-02-26; `build-bench.com` DNS doesn't currently resolve.)*
4. **Branding and attribution:** may we use the Quick Bench name and logo ("Quick Bench, now part of Compiler Explorer")? How does he want to be credited? Would he like to be involved, as reviewer or co-maintainer of the view?
5. **Build Bench:** does he want that adopted too, or just retired? Its links are `/b/<id>`. *(The dump has no Build Bench data.)*
6. **API consumers:** does anyone besides QB's own front end call `/quick`, `/quick/<id>` or `/quick-env`? Which sites generate `quick-bench.com/#...` links? We know of CE, C++ Insights and Build Bench.
7. **Operational history:** what hardware did it run on, and at what cost? How busy was it (runs per day, peak concurrency)? Was there abuse (mining, fork bombs, huge outputs)? Did the 25% CPU quota or the Noop normalisation draw complaints about noisy results?
8. **Images:** anything in the compiler images beyond Google Benchmark 1.6.1 (Release + LTO) and range-v3 0.3.0 that users relied on? Any reason old protocol entries can't be read with the current `unwrapCode`?
9. **Shutdown:** when exactly did it go dark, and was there a public notice we should link to from the redirect landing page?
10. **Patreon:** any obligations to patrons that should carry over or be wound down?

## 9. Decisions

*(Superseded.)* Decisions are recorded on [#9724](https://github.com/compiler-explorer/compiler-explorer/issues/9724) and its sub-issues. What has been decided and what's still open is summarised in section 0. The original list was: pane vs tab vs child view (a new pane, [#9725](https://github.com/compiler-explorer/compiler-explorer/issues/9725)), the default normalisation, the v1 time budget, whether migrated links show the archived result and auto-run, how to handle old compilers that can't link Google Benchmark, and how much to spend on v2 hardware.

## 10. Noise experiment on the prod fleet (2026-11-27)

**Setup.** gcc 13.2 `-O3 -std=c++20`, Google Benchmark 1.6.1 (CE's Debug build), via the public compile API with `bypassCache: 2`: the compile is cached and the execution is re-run every time. The benchmarks are StringCreation and StringCopy (QB's defaults), VectorSum (summing 4,096 ints, about 300 to 600 ns), and Noop. A custom `main` prints the host's `/proc/cpuinfo` model. There were two batches of 30 sequential runs:

- **A:** a single run per benchmark at the default 0.5 s min time (QB's setting).
- **B:** `--benchmark_repetitions=5 --benchmark_min_time=0.1 --benchmark_report_aggregates_only=true`, using the median.

Hosts landed on: Ice Lake 8375C (19 runs in A, 21 in B), Sapphire Rapids 8488C (5 in A, 4 in B), Broadwell E5-2686 v4 (3 in A, 4 in B), EPYC 7R13 (3 in A, 1 in B).

**Run-to-run coefficient of variation (CV), all hosts:**

| Metric | A: single 0.5 s | B: median of 5 × 0.1 s |
|---|---|---|
| StringCopy CPU time | 22.1% | 13.9% |
| VectorSum CPU time | 23.5% | 21.7% |
| Noop CPU time | 31.2% | 28.1% |
| VectorSum / Noop | 21.8% | 16.7% |
| StringCopy / Noop | 27.3% | 19.2% |
| VectorSum / StringCopy | 23.4% | 18.1% |
| real time / CPU time (StringCopy) | 2.04 mean | 1.03 mean |
| execTime, 4 benchmarks | 5.8 s (4.5 to 7.0) | 5.3 s (3.7 to 6.1) |

**Same host type only (Ice Lake 8375C):**

| Metric | A | B |
|---|---|---|
| VectorSum CPU time | 12.1% | **1.5%** |
| VectorSum / Noop | 16.7% | 14.6% |
| Noop CPU time | 31.1% | 22.7% |

**What it says:**

1. **Dividing by Noop adds noise.** In batch B on one host type, VectorSum's raw CPU time had a CV of 1.5%. Divided by Noop, it rose to 14.6%. Noop measures about 0.15 ns, roughly half a cycle; that's loop overhead and timer noise, not a meaningful unit. QB's normalisation therefore bakes Noop's 20 to 30% jitter into every bar. It also doesn't cancel host differences: VectorSum/Noop averaged about 2,000 on Sapphire Rapids against about 2,900 on Ice Lake.
2. **Short repetitions with a median are better within the same time budget.** Execution time was the same or lower, the CV was lower across the board, and on a single host type the difference was dramatic. As a side effect, real time ≈ CPU time in batch B but ≈ 2× in batch A, which is consistent with 0.5 s stretches running into nsjail's half-CPU cgroup quota. That mechanism is an inference, not verified.
3. **Differences between host types are now the dominant effect, and they are real.** VectorSum's median was 291 to 315 ns on Sapphire Rapids, about 440 ns on Ice Lake, and about 600 ns on Broadwell. Vectorised, memory-touching code genuinely runs differently on different microarchitectures, so this is a property of the code, not measurement error. **Decided (Matt, 2026-11-27):** v1 makes no promise about which host a run lands on. That's a known limitation, covered by a disclaimer in the pane, and the CPU model should be shown on every result so the disclaimer has something concrete to point at. Only comparisons within a single run are meaningful in v1. Choosing or pinning the host is a v2 question.
4. **Time budget:** about 1.3 to 1.5 s of wall time per benchmark in either mode. The prod 20 s exec timeout therefore allows roughly 12 simple benchmarks. Parametrised families need either a larger timeout or a smaller per-repetition time.
5. **Sub-nanosecond benchmarks are noise everywhere.** StringCreation (about 1 ns) had a CV of 22 to 28% even with medians. The pane could warn when a result is within a few cycles of Noop. That's Noop's useful job.

**Recommendations, revised:** default to `--benchmark_repetitions=5 --benchmark_min_time=0.1` with medians, plus min and max or stddev as error bars. Show absolute CPU time and ratios between user benchmarks. Offer ratio to Noop only as a QB-compatibility mode. Keep using Noop to spot code that was optimised away.

**Caveats:** 30 runs per batch, one compiler, sequential requests from one client, a slightly different host mix in each batch, and the Debug-built library.

## 11. Release Google Benchmark on prod (2026-11-29)

1. **Release works end to end.** With `buildType: "Release"` the GB JSON context reports `library_build_type: release`, and the DEBUG warning is gone.
2. **It barely changes the numbers.** GB's per-iteration loop is inline in the header, so it gets the user's flags either way. On EPYC 7R13 (gcc 13.2, 6 Debug and 9 Release runs), everything matched to within 1% except a benchmark calling `PauseTiming`/`ResumeTiming` every iteration, which was about 3% faster with Release. Release is still right: it's what QB used.
3. **Coverage.** benchmark 1.6.1 now has x86-64 Release packages for every compiler QB offered except clang 3.8 (and the 3.5 to 3.8.1 range generally). Filling the gaps took per-compiler `lin-lib-build` runs. An "all compilers" run builds Release for hundreds of compilers and couldn't reach 1.6.1 within its 12-hour limit. gcc 6.3, 7.1 and 7.2 (`needsMulti=true`) couldn't build any compiled library because the builder didn't set the multiarch paths CE does. [infra#2648](https://github.com/compiler-explorer/infra/pull/2648) fixed that, and their benchmark packages have been rebuilt.
4. **The 20 s timeout bites quickly.** A QB-sized program (14 benchmarks, including two `Range(8, 8<<10)` families) at 5 × 0.1 s was killed on 15 of 20 runs. 7 benchmarks took 8 to 12 s. That confirms the ~1.4 s per benchmark estimate in section 10.
5. **Bimodal results on one CPU model.** On EPYC 7R13, StringCreation came out at either 0.86 ns or 1.96 ns per run, nothing between, with both Debug and Release builds; other benchmarks in the same runs didn't move. Cause not established (code alignment or an SMT sibling are guesses). Another reason to say "compare within one run".
6. **CPU model.** GB 1.6.1's JSON has no CPU model (`host_name` is "ce"). Reading `/proc/cpuinfo` from inside the sandbox works, so the pane can get it that way ([#9725](https://github.com/compiler-explorer/compiler-explorer/issues/9725), [#9726](https://github.com/compiler-explorer/compiler-explorer/issues/9726)).

## 12. Memory-bound code on the profile hosts (2026-12-17)

For [#9892](https://github.com/compiler-explorer/compiler-explorer/issues/9892): the profile hosts' steadiness had only been measured with a loop that stays in L1.

**Setup.** 30 sequential runs on prod over 12 minutes, through the public compile API with `bypassCache: 2`, gcc 13.2 `-O3 -std=c++20 -march=x86-64-v3`, the Release build of Google Benchmark 1.6.1 and the pane's default arguments (median of 5 × 0.1 s). Each run was three requests, one per kind of benchmark, and all 90 landed on the same host, a Xeon 6975P-C. The benchmarks are a pointer chase through randomly ordered cache lines, a sum of `int`s, and a `memcpy` (its size is both buffers together).

**Which size is in which cache.** The guest is told L3 is 480 MiB, more than the sandbox's 200 MiB memory limit, but a benchmark gets far less. A chase that visits each page's lines together, so that TLB misses hardly count, took 18 ns a load up to 32 MiB and 50 ns at 64 MiB. A random chase over 128 MiB took the same time (155 ns) as one whose lines had all been flushed to memory first (161 ns). So 8 MiB is L3, 128 MiB is mostly memory, and 32 MiB is near the edge.

**CV of CPU time between runs, and the median CV between the repetitions within a run:**

| Size | Chase: between | within | Sum: between | within | Memcpy: between | within |
|---|---|---|---|---|---|---|
| 16 KiB (L1) | 0.07% | 0.14% | 0.07% | 0.11% | 0.07% | 0.06% |
| 8 MiB (L3) | 0.9% | 0.2% | 0.2% | 0.4% | 0.2% | 0.4% |
| 32 MiB (edge of L3) | **29%** | 18% | 0.4% | 0.3% | 0.2% | 0.3% |
| 128 MiB (memory) | **8.3%** | 2.4% | **10%** | 5.2% | 2.5% | 2.3% |

**What it says:**

1. **L1 and L3 are steady**, within the 1% the test box showed.
2. **Past L3 is much noisier.** The 32 MiB chase ranged from 42% below its median to 56% above, and the 128 MiB sum from 23% below to 16% above. The 128 MiB chase was mostly within 2%, but 4 of the 30 runs were 11 to 34% faster.
3. **More repetitions wouldn't fix it.** If the repetitions were independent, the median of 5 would vary between runs by about half the CV within a run. For the 32 MiB chase and the 128 MiB chase and sum it varied by 1.7 to 3.4 times that CV, so most of the noise is fixed for the life of the process. A likely cause is which physical pages the buffer gets, and so how much of it L3 can hold; that's an inference, not verified. The default stays at 5.
4. **The pane's ± stddev understates it**, because it only sees the repetitions within a run. The pane's footer now says so.

**Caveats:** one host and one 12-minute window, so this doesn't show differences between profile hosts or busier neighbours at other times of day.

## Sources

- Code read: `FredTingaud/quick-bench-back-end` (`src/libquick.js`, `src/tools.js`, `app-quick.js`, `run-docker`, `deploy`, `seccomp.js`, `test/`), `FredTingaud/quick-bench-front-end` (`quick-bench/src/QuickBenchmark.js`, `QuickChart.js`, `AssemblyEditor.js`, `components/TimeChart.js`, `CompileConfig.js`, `HashParser.js`, `CEButton.js`, dialogs), `FredTingaud/quick-bench-docker` (`containers.json`, `dockerfiles/`, `commands/`), `FredTingaud/bench-runner`.
- CE: `static/panes/executor.ts`, `static/panes/editor.ts:871` (before [#9634](https://github.com/compiler-explorer/compiler-explorer/pull/9634)), `lib/base-compiler.ts:2391-2560`, `lib/execution/*`, `lib/runtime-tools/heaptrack-wrapper.ts`, `lib/artifact-utils.ts`, `lib/app/url-handlers.ts`, `lib/shortener/google.ts`, `etc/nsjail/user-execution.cfg`, `etc/config/compiler-explorer.amazon.properties`, `etc/config/c++.amazon.properties:6132`.
- Infra: `terraform/prod-blue-green.tf`, `terraform/modules/domain_redirect`, `terraform/route53.tf`, `bin/yaml/libraries.yaml`, `bin/lib/library_builder.py`.
- Not reachable during the research: web.archive.org, Patreon (403), Reddit. quick-bench.com returned 503 on 2026-11-27. Web searches found no public shutdown announcement.
