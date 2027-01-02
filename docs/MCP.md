# MCP endpoint

Compiler Explorer ships a built-in [Model Context Protocol](https://modelcontextprotocol.io)
server that lets LLM clients drive CE the same way the web UI does: list languages and
compilers, compile (and optionally execute) source, look up assembly instruction docs,
and round-trip short URLs.

The endpoint is unauthenticated and lives alongside the public REST API on every CE
deployment.

## Connection details

- URL: `https://godbolt.org/mcp` (or `<your-ce-host>/mcp` for self-hosted).
- Transport: [Streamable HTTP](https://modelcontextprotocol.io/specification/2025-03-26/basic/transports#streamable-http),
  stateless (one JSON-RPC POST per call, no session id).
- Methods accepted: `POST` for tool calls; `OPTIONS` for CORS preflight. `GET` and
  `DELETE` return `405 Method Not Allowed`.
- Auth: none.

## Using it from a Claude client

In Claude Desktop or Claude Code, add a custom HTTP MCP server pointing at
`https://godbolt.org/mcp`. No credentials required.

For Claude Code on the command line:

```sh
claude mcp add --transport http compiler-explorer https://godbolt.org/mcp
```

## Registry listing

The server is listed in the [official MCP Registry](https://registry.modelcontextprotocol.io)
as `io.github.compiler-explorer/compiler-explorer`. The registry stores *metadata* only — it
records where the endpoint lives, not what is running behind it — so publishing is deliberately
not part of a deploy. Nothing here changes when the site updates.

The published record is [`server.json`](../server.json) in the repository root. Re-publish only
when that file changes:

1. Edit `server.json` and bump its `version`. Published versions are immutable and the registry
   rejects a repeat of one that already exists. It versions the metadata record, and has nothing
   to do with CE's `gh-NNNNN` build numbers.
2. Install [`mcp-publisher`](https://github.com/modelcontextprotocol/registry/releases) and run:

   ```sh
   mcp-publisher login github   # requires Owner/admin on the compiler-explorer org
   mcp-publisher validate
   mcp-publisher publish
   ```

The `io.github.compiler-explorer/*` namespace is granted by GitHub org ownership, so no DNS
records or domain proofs are involved.

## Tools

Successful responses are JSON in a single `text` content block. Error responses set
`isError: true` and put a plain-text human-readable message in the same block (not
a JSON envelope) — e.g. `Short link "abc" not found`, `Compilation error: ...`.

### `list_languages`

Returns every supported language, with its default compiler id and the number of
compilers that target it. Read-only.

### `list_compilers`

List compilers, optionally filtered by `language`, `instructionSet`, or a free-text
`match`. The `latestPerMajor` flag reduces the firehose to "newest stable per
(language, arch, semver major), all nightly + prerelease, no experimentals" — the
right default when an LLM is picking a compiler. `lean: true` drops everything but
id and name. Read-only.

### `list_libraries`

List libraries available for a given language, with the same `match`/`maxResults`/`lean`
controls as `list_compilers`. Read-only.

### `list_tools`

List the tools (clang-tidy, include-what-you-use, llvm-mca, readelf, ...) that a compiler, by default the
language's, can run alongside a compile. `takesStdin` says whether each reads standard input, and
`compileOnly` marks those `build_project` can't run. Read-only.

### `compile`

Compile a source string with a chosen `compiler` and `options`, optionally linking
`libraries` and optionally executing the result. With `execute: true` the program
runs in CE's ephemeral sandbox; runtime output appears at the top level and the
compile diagnostics move to `buildResult`. Output is line-capped (defaults: 500 asm,
100 stdout, 100 stderr) — raise the `maxAsmLines` / `maxStdoutLines` / `maxStderrLines`
caps to retrieve more. Read-only from the connector's point of view; sandbox effects
do not escape the call. `files` (`{filename, contents}`) puts other files, such as headers,
beside the source.

With `benchmark: true` the program runs under Google Benchmark on the dedicated benchmark
hosts, as the Benchmark pane does: Google Benchmark is linked as a Release build, the pane's
default arguments are used unless `executeArgs` replaces them, and the parsed results come
back in `benchmark` (CPU model, then per benchmark the CPU and real time in nanoseconds per
iteration, the spread over repetitions, user counters and any hardware counts). `warnings`
carries what the pane would warn about: an unoptimised build, a Debug library, a run that
timed out with partial results, no results at all, or a benchmark that was optimised away.
Use this rather than `execute` with a hand-rolled timer. Only languages with Google
Benchmark (C++) have it. `executeArgs` passes arguments to any executed program, not only
benchmarks; without `execute` or `benchmark` it is an error.

A compiler with a `handoffLanguage` in `list_compilers` (cppfront's C++, Nim's C, ...), or with
`handoffFromOptions` and options that pick the language (gcc's and clang's `-E`, clang's `-emit-llvm`, or neither for a WASI SDK clang's WebAssembly), can
have its output compiled by a second compiler: give that one as `downstream`
(`{compiler, options, libraries}`, all optional; the options and libraries default to the
ones the hand-off needs). `execute`, `benchmark`, `stdin`, `executeArgs`, `filters` and the
caps then apply to the second compile, whose result is returned. If the first compile
fails, its errors are returned instead.

A compile can take longer than a minute, a benchmark for instance. The response is an
event stream that the server keeps alive while it works, and a client that sends a
`progressToken` gets a progress notification every ten seconds saying what the request
is waiting for, so that a client which resets its timeout on progress waits it out.

`tools` (`{id, args, stdin}`, with ids from `list_tools`) runs tools along with the compile, on the
second compiler if there is a `downstream`. Each one's exit code and output come back in `tools`, with
`newSource` if it changed the source, as clang-tidy's `--fix` does. Tools that read an object file or
executable, such as readelf, need `filters.binary` or `filters.binaryObject`, while llvm-mca needs neither
set. Tools can't be combined with `execute` or `benchmark`.

### `build_project`

Build a multi-file project with a build system: `cmake`, `cargo`, `maven` or `make`, as the REST API's
[`build` endpoint](API.md) does. `files` holds the whole project as `{filename, contents}`, including the
build system's manifest (`CMakeLists.txt`, `Cargo.toml`, `pom.xml` or `Makefile`) at the top level.
`options` are the compiler's flags and `buildSystemArgs` the build system's own. Each language's build
systems are in the tool's description.

The result has each step's exit code and output in `steps`, and the disassembly of what was built in
`asm`. With `execute: true` the program is run instead of disassembled, with `stdin` and `executeArgs`,
and its output is in `execResult`. CMake and make projects must either build a file called
`output.s`, or name the file they do build in `outputFilename`, relative to the build directory for
CMake (and without Windows' `.exe`) or the project directory for make. The output is
capped as `compile`'s is, for each step
separately, and long builds report progress in the same way. `tools` runs tools on what was built, as in
`compile`, but not those marked `compileOnly` in `list_tools`, such as clang-tidy.
A project build always makes a binary, so readelf needs no filter, and llvm-mca doesn't work. Builds have no network access. Read-only.

### `lookup_asm_instruction`

Retrieve documentation for an assembly mnemonic in a given instruction set
(`amd64`, `aarch64`, `riscv64`, …). Read-only.

### `generate_short_url`

Persist a Compiler Explorer short URL that captures source, language, compiler, options,
and libraries, and return its `https://godbolt.org/z/...` form. Additive only — repeat
calls with the same payload return the same URL (the storage layer dedupes by config
hash). Marked as a write tool with `idempotentHint: true`.
With `benchmark: true` the link opens a Benchmark pane instead of a compiler, with
`executeArgs` as its arguments. Otherwise `tools` opens tool panes beside the compiler, and
`filters` sets its `binary` or `binaryObject` filter.

To share a project, give `buildSystem`, `files`, `buildSystemArgs` and `outputFilename` as
`build_project` takes them, and no `source`. Without a `buildSystem`, `files` are put beside the
`source`, as `compile` puts them. Either way the link opens in a Tree pane.

### `get_shortlink_info`

Resolve an `https://godbolt.org/z/<id>` URL (or just the id) back into source plus
compiler config. The returned compiler entries use the same shape `compile` accepts
(`{compiler, options, libraries:[{id, version}], filters, tools}`), so a shortlink can be re-compiled
without translation. A compiler whose output other compilers compile lists them as its
`downstream`, in the shape `compile`'s `downstream` takes, except that `compile` takes the
downstream compiler's `filters` and `tools` as its own. Benchmark panes come back in
`benchmarks`, each with its `executeArgs`, ready for `compile` with `benchmark: true`.

Projects with a build system come back in `projects`, each with its `compilers` and `executors`, and
otherwise in the shape `build_project` takes. Their `benchmarks` can only be run on the site. A multi-file session without a build system has its other
files in `files`, as `compile` takes them, and no `source` if none of them has the name the site
compiles, such as `example.cpp`. Anything else (executors outside projects, conformance views,
filters other than `binary` and `binaryObject`) is left out. Read-only.

## Notes for tool authors

- All tools carry MCP `annotations` (`title`, `readOnlyHint`, `destructiveHint: false`,
  `openWorldHint: false`); see `lib/mcp/tools/*.ts`. Set `destructiveHint` explicitly
  even on read-only tools: the spec default is `true`, and some clients and app
  directories read each hint on its own.
- The server uses `StreamableHTTPServerTransport` in stateless mode
  (`sessionIdGenerator: undefined`). Each POST is a complete request/response cycle.
- Tool implementations live in `lib/mcp/tools/` and are wired up in
  `lib/mcp/index.ts`. Tests live in `test/mcp/`.

## Reporting issues

File MCP-specific bugs at <https://github.com/compiler-explorer/compiler-explorer/issues>.
