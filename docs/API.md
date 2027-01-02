# RESTful API

There's a simple restful API that can be used to do compiles to asm and to list compilers. In general all handlers live
in `/api/*` endpoints, will accept JSON or text in POSTs, and will return text or JSON responses depending on the
request's `Accept` header. To receive JSON responses, include `Accept: application/json` in your request headers; 
otherwise responses will be returned in plain text format.

At a later date there may be some form of rate-limiting: currently, requests will be queued and dealt with in the same
way interactive requests are done for the main site. Authentication might be required at some point in the future (for
the main **Compiler Explorer** site anyway).

## Endpoints

### `GET /api/languages` - return a list of languages

Returns a list of the currently supported languages, as pairs of languages IDs and their names.

In JSON, each language has these fields by default: `['id', 'name', 'extensions', 'monaco', 'defaultCompiler']`.
`defaultCompiler` is the ID of the compiler the site picks for a new pane in that language, or an empty string if
the language has no default compiler configured.

Request `?fields=id,defaultOptions` to include the configured default compiler options for each language. The optional
`defaultOptions` field comes from the language's `defaultOptions` configuration property and is used when initializing a
compiler pane without saved options. Use `?fields=all` to see every available field.

### `GET /api/compilers` - return a list of compilers

Returns a list of compilers. In text form, there's a simple formatting of the ID of the compiler and its description.
In JSON, all the information is returned as an array of compilers, with the `id` key being the primary
identifier of each compiler.

Due to the amount of compilers and information available through this api call, by default you will only get these
fields per compiler: `['id', 'name', 'lang', 'compilerType', 'semver', 'extensions', 'monaco', 'instructionSet']`

If you require different fields, you can specify them by adding `?fields=field1,field2,field3` to your query. Repeating
the parameter (`?fields=field1&fields=field2`) works too.

To see all the available fields, you can use `?fields=all`. It is not recommended using this by default.

One useful optional field is `releaseTrack`, which categorises each compiler as `stable`, `nightly`, `prerelease`, or
`experimental`. See [AddingACompiler.md](AddingACompiler.md#release-track) for the categorisation rules and how to
override them.

### `GET /api/compilers/<language-id>` - return a list of compilers with matching language

Returns a list of compilers for the provided language id. In text form, there's a simple formatting of the ID of the
compiler and its description. In JSON, all the information is returned as an array of compilers, with
the `id` key being the primary identifier of each compiler.

The same field restrictions apply as with `GET /api/compilers`

### `GET /api/libraries/<language-id>` - return a list of libraries available with for a language

Returns a list of libraries and library versions available for the provided language id. This request only returns data
in JSON.

You can use the given include paths to supply in the userArguments for compilation. _(deprecated)_

You will need the library id's, and the version id's to supply to **compile** if you want to include libraries during
compilation.

### `GET /api/tools/<language-id>` - return a list of tools available for a language

Returns a list of tools available for the provided language id. This request only returns data in JSON.

The response contains an array of tool objects, each with:
- `id`: Tool identifier
- `name`: Human-readable tool name  
- `type`: Tool type, either `independent` or `postcompilation`
- `languageId`: Language the tool supports
- `allowStdin`: Boolean indicating if the tool accepts stdin input

You can use the tool id's in the `tools` array when making compilation requests.

### `GET /api/shortlinkinfo/<linkid>` - return information about a given link

Returns information like Sourcecode, Compiler settings and libraries for a given link id. This request only returns data
in JSON.

### `POST /api/compiler/<compiler-id>/compile` - perform a compilation

To specify a compilation request as a JSON document, post it as the appropriate type.  Using the networking tab from your
browser is a good way to see specific details like how to get AST or LLVM ir.   Configure your page to have all the
information you want, open the network tab, hit the recompile button, and look at the captured `compile` target.

A simple example:

```JSON
{
    "source": "<Source-to-compile>",
    "options": {
        "userArguments": "<Compiler-flags>",
        "compilerOptions": {
              "skipAsm": false,
              "executorRequest": false,
              "overrides": []
        },
        "filters": {
             "binary": false,
             "binaryObject": false,
             "commentOnly": true,
             "demangle": true,
             "directives": true,
             "execute": false,
             "intel": true,
             "labels": true,
             "libraryCode": false,
             "trim": false,
             "debugCalls": false
        },
        "tools": [
             {"id":"clangtidytrunk", "args":"-checks=*"}
        ],
        "libraries": [
             {"id": "range-v3", "version": "trunk"},
             {"id": "fmt", "version": "400"}
        ],
        "executeParameters": {
            "args": [],
            "stdin": "",
            "runtimeTools": []
        }
    },
    "lang": "<lang-id (Optional)>",
    "allowStoreCodeDebug": true,
    "files": [
        {
            "filename": "myheader.h",
            "contents": "#define MY_CONSTANT 42"
        }
    ]
}
```

Execution Only request example:

```JSON
{
    "source": "int main () { return 1; }",
    "compiler": "g82",
    "options": {
        "userArguments": "-O3",
        "executeParameters": {
            "args": ["arg1", "arg2"],
            "stdin": "hello, world!",
            "runtimeTools": [
              {
                "name": "env",
                "options": [
                  {
                    "name": "MYENV",
                    "value": "123"
                  }
                ]
              }
            ]
        },
        "compilerOptions": {
            "executorRequest": true
        },
        "filters": {
            "execute": true
        },
        "tools": [],
        "libraries": [
            {"id": "openssl", "version": "111c"}
        ]
    },
    "lang": "c++",
    "allowStoreCodeDebug": true
}
```

A `googlebenchmark` runtime tool runs a program built with Google Benchmark, which the request has to link
(for example `{"id": "benchmark", "version": "162"}` in `libraries`). The server appends `--benchmark_out=benchmark.json
--benchmark_out_format=json` to the program's arguments, after any given in `args`. The result's `artifacts` (for an
execution-only request) or `execResult.artifacts` (otherwise) then holds an entry with `type` `googlebenchmarkjson` and
the Google Benchmark JSON, base64 encoded, in `content`. Its `context` has an extra `ce_cpu_model` field naming the CPU
it ran on. There is no artifact if the program wrote no valid results. Where the host records benchmarks with perf, a
`perfEvent` option (for example `{"name": "perfEvent", "value": "cpu-clock"}`) names the event the annotation is sampled
on, in place of the host's default. A host that doesn't offer the event fails the execution and names those it offers.

The filters are a JSON object with `true`/`false` values. If not supplied, defaults are used. If supplied, the provided
filters override their default values. The `compilerOptions` is used to pass extra arguments to the back end, and is
probably not useful for most REST users.

`compilerOptions` must be an object, or `null` for none. Keys the back end does not recognise are ignored, and a
recognised key with a value of the wrong type (for example `"skipAsm": "true"` rather than `true`) fails the request. That
is a 400 response, or, where the request is handled through a compilation queue, a result with `code` -1 and the reason
in `stderr`.

Set `compilerOptions.darkBackgroundColours` to `true` when the output will be shown on a dark background. A compiler
whose `supportsDarkBackgroundColours` is set then colours its output to suit one, and colours it for a light background
otherwise. Other compilers ignore it.

Set `compilerOptions.produceHandoff` to `true` (experimental: this and the `handoff` it gives may change) to get the
compiler's intermediate output, for another compiler to take as its input. Only a compiler with a `handoffLanguage`
(e.g. cppfront; ask for it with `/api/compilers?fields=id,handoffLanguage,handoffFromOptions,handoffLibraries,handoffOptions`)
has one, or one with `handoffFromOptions` given options that pick its language (gcc's and clang's `-E`, clang's
`-emit-llvm`; with neither, a WASI SDK clang hands on its WebAssembly as WAT). The
result then has `handoff`: either `{"error": "..."}` (including when its files add up to more than the server's
`handoffMaxSize`), or `{"lang": "<language id>", "mainFile": "...", "files": [...], "lineSources": {"file": "...",
"lines": [...]}}`. `files` holds the intermediate as the compiler wrote it, with its working directory taken out of
paths, and unaffected by `filters`. To compile it, send a request to a compiler of that language with an empty `source`,
with `compilerOptions.upstream` set to the upstream compile's own request (its `compiler`, `source` and `options`, and
its `lang` and `files` if it has them), and with the upstream compiler's `handoffLibraries` (such as cppfront's, for its
`cpp2util.h`) as `libraries` and its `handoffOptions` (such as `-std=c++20`) in `userArguments`. The server compiles the
upstream again (usually a cache hit, and never running it) and compiles its hand-off: the main file in place of
`source`, and any other files after the request's own `files`. If there's no hand-off, or it isn't in the downstream
compiler's language, the result says why. `upstream` can itself name an `upstream`, up to 8 deep. A project build can't
take one. The upstream compiler must be one this server compiles with itself (not one on another environment, such as
Windows). The downstream one needn't be: this server resolves the upstream and sends that environment the result.
`lineSources`, where present, gives for each line of the main file the line of the original source it came from, or
`null`; `file` is the name the main file gives that source (in cppfront's `#line` directives), which is how a compiler
of the main file reports its lines. A hand-off may also have `extraUnits`, naming files that are translation units of
their own (such as nim's C for each standard library module). They can be hundreds of KB, so the server keeps them:
`files` leaves them out, `extraUnitsDigest` changes when they do, and the server adds them to a compile naming this one
as its `upstream`, which it links with the main file.

To analyse a compile's assembly rather than recompile it (for instance with llvm-mca, in the `analysis` language), set
`output` to `"displayed"` in `upstream`. The source is then the upstream's `asm` as its own request shows it, with its
`filters` applied except `demangle` (demangled names aren't labels an assembler can read): any compiler's output will
do, and there's no hand-off. Filtered assembly usually doesn't
reassemble, so a downstream that compiles the code should take the hand-off.

Set `compilerOptions.extraUnits` (experimental, like the hand-off) to names of `files` to compile as translation units
of their own and link with the source, when the compilation links (with `filters.binary`, or to execute). A
compilation to assembly or an object file compiles the source alone.

To force a cache bypass, `bypassCache` can be set. This accepts an enum value according to:

```ts
export enum BypassCache {
  None = 0,
  Compilation = 1,
  Execution = 2,
}
```

If bypass compile cache is specified and an execution is to happen, the execution cache will also be bypassed.

Note: `bypassCache` previously accepted a boolean. The enum values have been carefully chosen for backwards
compatibility.

Filters include `binary`, `binaryObject`, `labels`, `intel`, `directives`, `demangle`, `commentOnly`, `execute`, `libraryCode`, `trim`, and `debugCalls`, which correspond to the UI buttons on the HTML version.

With the tools array you can ask CE to execute certain tools available for the current compiler, and also supply
arguments for this tool.

Libraries can be marked to have their directories available when including their header files. The can be listed by
supplying the library ids and versions in an array. The id's to supply can be found with the
`/api/libraries/<language-id>`

Each library entry may also set `buildType` to `"Debug"` (the default) or `"Release"`, choosing which prebuilt package
is linked. Release packages are the library's own release build plus `-g`; if a library has no Release package for the compiler, the
library is not linked and the output says it is not available for the compiler (MSVC is the exception, see below). Leave `buildType` out unless you need Release: requests without it behave, and cache, exactly as before. MSVC
compilers always prefer Release packages, whatever is requested, and use the Debug one if there is no Release. For example:
`{"id": "benchmark", "version": "161", "buildType": "Release"}`

The `files` array allows you to provide additional source files for multi-file compilation. Each file is an object with:
- `filename`: The name of the file (e.g., "myheader.h", "utils.cpp")
- `contents`: The source code contents of the file

Note that using external header files of the type:

```
#include <https://some-url.to/a-file.h>
```

is not supported for this endpoint for security reasons.

The feature for the site is handled client-side, as the compilation nodes have no internet access.

### `POST /api/compiler/<compiler-id>/cmake` - perform a CMake compilation

This endpoint allows you to compile CMake projects. The request must be a JSON document with the following structure:

```JSON
{
    "source": "cmake_minimum_required(VERSION 3.10)\nproject(MyProject)\nadd_executable(main main.cpp)",
    "files": [
        {
            "filename": "main.cpp",
            "contents": "#include <iostream>\nint main() { std::cout << \"Hello, World!\" << std::endl; return 0; }"
        }
    ],
    "options": {
        "userArguments": "<Compiler-flags>",
        "compilerOptions": {
            "executorRequest": false,
            "cmakeArgs": "<CMake-specific-arguments>",
            "customOutputFilename": "<custom-output-name>"
        },
        "filters": {
            "binary": false,
            "execute": false,
            // ... other filters
        },
        "tools": [],
        "libraries": []
    },
    "bypassCache": 0
}
```

The `source` field contains the contents of your `CMakeLists.txt` file. The `files` array contains all additional source files for your CMake project. Each file must have:
- `filename`: The name of the file
- `contents`: The source code contents of the file

Important parameters:
- `userArguments`: Compiler flags passed to the C++ compiler (not CMake)
- `compilerOptions.buildSystemArgs`: Arguments passed directly to the build system (e.g., "-DCMAKE_BUILD_TYPE=Release")
- `compilerOptions.cmakeArgs`: The original name for `buildSystemArgs`. Still supported; used if `buildSystemArgs` is absent
- `compilerOptions.customOutputFilename`: Custom name for the output executable

The response will include the compilation results similar to the regular compile endpoint.

### `POST /api/compiler/<compiler-id>/build/<build-system>` - build a project with a build system

The same as the CMake endpoint above, but with the build system named in the URL rather than implied by it. The
build systems are `cmake`, `cargo`, `maven` and `make`, and `source` is the text of the build system's manifest
(`CMakeLists.txt`, `Cargo.toml`, `pom.xml` or `Makefile`). `POST /api/compiler/<compiler-id>/build/cmake` is equivalent to
`POST /api/compiler/<compiler-id>/cmake`. Requesting an unknown build system returns a 404.

The request and response bodies are identical to the CMake endpoint's. Prefer `compilerOptions.buildSystemArgs` over
`compilerOptions.cmakeArgs` here.

### Asynchronous compiles and builds

A compile or build request may take longer than you want to hold a connection open for, and some proxies cut requests
off at 60 seconds. Send the standard (RFC 7240) `Prefer: respond-async` header with any of the compile or build `POST`s
above, optionally with `wait=N` to say how many seconds you're prepared to wait first. The server caps the wait.

- If the work finishes within the wait, the response is exactly what it would have been without the header.
- If not, the response is a `202 Accepted` with a `Location` header pointing at `/api/job/<job-id>`, a `Retry-After`
  header, and a JSON body of `{"jobId": "<job-id>", "state": "pending"}`.

The server may ignore the header and always answer synchronously. Clients must handle both. A single instance keeps jobs
in memory; if you run several instances behind a load balancer, set `asyncRequests=false` so that a poll never reaches
an instance that doesn't know the job. A request for a compiler hosted on another instance (a "remote" compiler) carries
the header on to that instance, and polls for the job it hands out are passed on to it in turn.

```bash
curl -i -H 'Prefer: respond-async, wait=5' -H 'Content-Type: application/json' \
  -d '{"source": "int main() {}"}' https://godbolt.org/api/compiler/g151/compile
```

### `GET /api/job/<job-id>` - collect the result of an asynchronous request

Answers `202` with the same body as above while the work goes on, and then the response the original request would have
had (formatted for its `Accept` header and options). The `202` body may also say how the request is going, in a
`status` field: `{"state": "queued", "queueDepth": 3}` while it waits for a compiler, then `{"state": "compiling"}`,
and for a run on another machine `{"state": "waiting-for-host", "queueDepth": 1}` then `{"state": "running"}`.
`queueDepth`, where present, is how many others were already waiting when the request joined that queue.
Ignore states you don't recognise. Results are kept for a while after they finish; an unknown or
expired id gives a `404`, and the two can't be told apart. Poll no faster than `Retry-After` asks.

### `DELETE /api/job/<job-id>` - cancel an asynchronous request

Answers `204`, or `404` for an unknown or expired id. The job is forgotten, so polling it afterwards gives a `404`. Work
that hasn't started is dropped, and a run on another machine is no longer waited for, but a compile that is already
running may finish. Anyone who knows the job's id can cancel it. Not every server supports this: one that doesn't
answers with another error status, and the job goes on.

### `GET /api/formats` - return available code formatters

Returns a list of code formatters. The API returns an array of formatter objects which have the following object
structure:

```JSON
{
    "exe": "/opt/compiler-explorer/rustfmt-1.4.36/rustfmt",
    "version": "rustfmt 1.4.36-nightly (7de6968 2021-02-07)",
    "name": "rustfmt",
    "styles": [],
    "type": "rustfmt"
}
```

Formatters with styles backed by a style file on the server also have a `styleFiles` object, mapping each such style
name to its file path.

The `<formatter>` when requesting `POST /api/format/<formatter>` is the formatter's key in the `formatters` property, which
can differ from its `name`. The `type` key in the response corresponds to the `formatter.<key>.type` found in the compiler-explorer configuration properties
(see [Configuration.md](Configuration.md) for more details)

### `POST /api/format/<formatter>` - perform a formatter run

Formats a piece of code according to the given base style using the provided formatter. Be aware that this endpoint only
accepts JSON (e.g `content-type: application/json`).

Formatters available can be found with `GET /api/formats`

```JSON
{
    "source": "int main(     ) {}",
    "base": "Google",
    "useSpaces": false,
    "tabWidth": 4
}
```

The returned JSON body has the following object structure:

```JSON
{
    "answer": "int main() {}",
    "exit": 0
}
```

In cases of internal code formatter failure an additional field named `thrown` is also provided and set to true.

### `GET /api/asm/<instructionSet>/<opcode>` - get documentation for an opcode

Returns documentation for given `opcode` in an `instructionSet` (an attribute of a compiler).

```JSON
{
  "tooltip": "Load SIMD&FP Register (immediate offset). This instruction loads an element from memory, and writes the result as a scalar to the SIMD&FP register. The address that is used for the load is calculated from a base register value, a signed immediate offset, and an optional offset that is a multiple of the element size.",
  "html": "<p>Load SIMD&amp;FP Register (immediate offset). This instruction loads an element from memory, and writes the result as a scalar to the SIMD&amp;FP register. The address that is used for the load is calculated from a base register value, a signed immediate offset, and an optional offset that is a multiple of the element size.</p><p>Depending on the settings in the <xref linkend=\"AArch64.cpacr_el1\">CPACR_EL1</xref>, <xref linkend=\"AArch64.cptr_el2\">CPTR_EL2</xref>, and <xref linkend=\"AArch64.cptr_el3\">CPTR_EL3</xref> registers, and the current Security state and Exception level, an attempt to execute the instruction might be trapped.</p>",
  "url": "https://developer.arm.com/documentation/ddi0602/latest/Base-Instructions/"
}
```

In non-JSON version, this endpoint returns only the documentation in HTML format.

### `GET /api/version` - get compiler explorer version

Returns the Git release name of the Compiler Explorer instance.

### `GET /api/releaseBuild` - get release build number

Returns the release build number of the Compiler Explorer instance.

# Non-REST API's

### `POST /api/compiler/<compiler-id>/compile` - perform a compilation

This is same endpoint as for compilation using JSON.

A text compilation request has the source as the body of the post, and uses query parameters to pass the options and
filters. Filters are supplied as a comma-separated string. Use the query parameter `filters=XX` to set the filters
directly, else `addFilters=XX` to add a filter to defaults, or `removeFilters` to remove from defaults. Compiler
parameters should be passed as `options=-O2` and default to empty.

The text request is designed for simplicity for command-line clients like `curl`

```bash
$ curl 'https://godbolt.org/api/compiler/g63/compile?options=-Wall' --data-binary 'int foo() { return 1; }'
# Compilation provided by Compiler Explorer at godbolt.org
foo():
        push    rbp
        mov     rbp, rsp
        mov     eax, 1
        pop     rbp
        ret
```

If JSON is present in the request's `Accept` header, the compilation results are of the form:

(_Optional values are marked with a `**`_)

```javascript
{
  "code": 0 if successful, else compiler return code,
  "stdout": [
            {
              "text": Output,
              ** "tag": {
                          "line": Source line,
                          "text": Parsed error for that line
                 }
            },
            ...
  ],
  "stderr": (format is similar to that of stdout),
  "asm": [
         {
           "text": Assembly text,
           "source": {file: null for user input, else path, line: number} or null if none
         },
         ...
  ],
  "tools": [],
  "okToCache": true if output could be locally cached else false,
  ** "optOutput" : [{
                     "displayString" : String displayed in output,
                     "optType" : [ Missed | Passed | Analysis ] (Specifies the type of optimisation output),
                     "Pass" : Name of the optimisation pass,
                     "Name" : Name of the output (mostly represents the reason for the output),
                     "DebugLoc" : {
                        "File": Name of file,
                        "Line": Line number,
                        "Column": Column number in line
                     },
                     "Function": Name of function for which optimisation output is provided,
                     "Args": Array of objects representing the arguments that the optimiser used when trying to optimise
     }, ...]
}
```

### `POST /api/shortener` - saves given state _forever_ to a shortlink and returns the unique id for the link

Be sure that the Content-Type of your post is application/json. The body must be a JSON object; a JSON string at the top
level is not accepted.

The state you save is either of two objects:

- a [ClientState](../lib/clientstate.ts) (`{"sessions": [...]}`), which describes the editors, compilers, and executors
  without pinning a particular window arrangement, or
- a **GoldenLayout** (`{"content": [...]}`), which additionally captures a full custom panel layout.

Post that state object directly as the body. It is the exact object that gets stored and later delivered when the
shortlink is opened (via `/z/<id>`), and it is the same state object accepted by `/clientstate/<base64>` (there it is
base64-encoded in the URL rather than sent in a POST body).

You may optionally wrap the state object under a top-level `config` key (`{"config": <state>}`); only the value of
`config` is stored. This wrapper is what the site itself sends when you create a short link from the UI (its state is a
GoldenLayout captured from the current layout), and it is accepted for both forms. The value of `config` must be the
state object itself: a JSON-encoded string of it (`{"config": "{\"sessions\": ...}"}`) or an array is rejected with
status 400.

To save a client state _with a layout_, post a GoldenLayout. This one stacks an editor above its compiler in a single
column (the compiler's `source` refers to the editor's `id`):

```JSON
{
  "content": [
    {
      "type": "column",
      "content": [
        {
          "type": "component",
          "componentName": "codeEditor",
          "componentState": {"id": 1, "lang": "c++", "source": "int square(int n) { return n * n; }"}
        },
        {
          "type": "component",
          "componentName": "compiler",
          "componentState": {
            "id": 1,
            "source": 1,
            "lang": "c++",
            "compiler": "g82",
            "options": "-O2",
            "filters": {"intel": true, "demangle": true}
          }
        }
      ]
    }
  ]
}
```

**⚠️ Important: Shell Escaping**

When using curl with inline JSON, be careful of shell escaping issues. C++ code containing `<`, `>`, `&`, or other special characters can cause problems. **Recommended approach: save JSON to a file and use `--data-binary @filename`**.

An example of one the easiest forms of a clientstate:

```JSON
{
  "sessions": [
    {
      "id": 1,
      "language": "c++",
      "source": "int main() { return 42; }",
      "compilers": [
        {
          "id": "g82",
          "options": "-O3"
        }
      ],
      "executors": [
        {
          "arguments": "arg1",
          "compiler": {
              "id": "g92",
              "libs": [],
              "options": "-O3"
          },
          "stdin": ""
        }
      ]
    }
  ]
}
```

`compilers` and `executors` are optional; a session without either opens as just an editor.

A compiler that hands its output on to another language (cppfront's C++, say) can have `downstream` sessions. Each is
a session without a `source`: it opens as a read-only editor showing that compiler's output, and its own compilers and
executors compile that. They take their libraries and options from the state alone, so list any the output needs (the
upstream compiler's `handoffLibraries` and `handoffOptions` in `/api/compilers`). A downstream session with
`"upstreamOutput": "displayed"` shows the compiler's assembly as displayed instead, for analysis compilers such as
llvm-mca, and any compiler can have one. A downstream session's compilers can have downstream sessions of their own:

```JSON
{
  "sessions": [
    {
      "id": 1,
      "language": "cpp2_cppfront",
      "source": "main: () = std::cout << \"Hello\";",
      "compilers": [
        {
          "id": "cppfront_trunk",
          "downstream": [
            {
              "language": "c++",
              "compilers": [{"id": "g152", "options": "-std=c++20 -O2", "libs": [{"name": "cpp2util", "ver": "trunk"}]}]
            }
          ]
        }
      ]
    }
  ]
}
```

An executor with a `benchmark` object opens as a benchmark pane. The object holds the pane's display settings, all
optional: `chartMode` (`auto` or `bar`), `normalisation` (`absolute`, `baseline` or `noop`), `baseline` (a benchmark
name), `showNoop` and `timeMetric` (`cpu`, the default, or `real`). `{}` gives the defaults.

**Usage Examples:**

```bash
# Method 1: File-based (recommended for complex code)
curl -X POST -H "Content-Type: application/json" \
  --data-binary @payload.json \
  "https://godbolt.org/api/shortener"

# Method 2: Inline JSON (escape shell characters carefully)
curl -X POST -H "Content-Type: application/json" \
  -d '{"sessions":[{"id":1,"language":"c++","source":"int main() { return 42; }","compilers":[{"id":"g82","options":"-O3"}]}]}' \
  "https://godbolt.org/api/shortener"
```

**Common Issues:**
- If you get "Bad escaped character in JSON at position X" errors, it's often a shell escaping issue, not invalid JSON
- C++ template syntax (`<`, `>`) and operators (`&`, `|`) need careful escaping in shells
- Use the file-based approach to avoid these issues entirely

Returns:

```JSON
{
    "url": "https://godbolt.org/z/Km_340"
}
```

The storedId can be used in the api call `/api/shortlinkinfo/<id>` and to open in the website with a `/z/<id>`
shortlink.

### `GET /z/<id>` - Opens the website from a shortlink

This call opens the website in a state that was previously saved using the built-in shortener.

### `GET /z/<id>/code/<sourceid>` - Returns just the sourcecode from a shortlink

This call returns plain/text for the code that was previously saved using the built-in shortener.

If there were multiple editors during the saved session, you can retrieve them by setting `<sourceid>` to 1, 2, 3,
etcetera, otherwise `<sourceid>` can be set to 1.

### `GET /template/<id>` - Opens the website from a site template

This call opens the website in the state of the site template with the given `id` in
[`etc/config/site-templates.yaml`](../etc/config/site-templates.yaml), e.g. `/template/Google-Benchmark`. The link
always reflects the template's current state. An unknown id returns a 404.

### `GET /clientstate/<base64>` - Opens the website in a given state

This call is to open the website with a given state (without having to store the state first with /api/shortener). The
state is the same object described under `POST /api/shortener` above; here it is encoded with base64 and attached
directly onto the URL instead of being sent in a POST body. It is possible to compress the JSON string with the zlib
deflate method (compression used by gzip; available for many programming languages like
[javascript](https://nodejs.org/api/zlib.html)). It is automatically detected.

To avoid problems in reading base64 by the API, some characters must be kept in unicode. Therefore, before calling the
API, it is necessary to replace these characters with their respective unicodes. A suggestion is to use the Regex
expression `/[\u007F-\uFFFF]/g` that allows mapping these characters.

### `GET /noscript/clientstate/<base64>` - Opens the noscript version of the website in a given state

This is the noscript equivalent of `/clientstate/<base64>`, and accepts the same base64-encoded state in the same way.

Because the noscript version renders a simplified static page, a custom GoldenLayout panel arrangement is not preserved;
the layout is flattened to its editors, compilers, and executors.

# Implementations

Here are some examples of projects using the Compiler Explorer API:

- [Commandline CE by ethanhs](https://github.com/ethanhs/cce) (Rust)
- [VIM plugin by ldrumm](https://github.com/ldrumm/compiler-explorer.vim)
- [API in Delphi by partouf](https://github.com/partouf/compilerexplorer-api) (Delphi)
- [QTCreator Plugin by dobokirisame](https://github.com/dobokirisame/CompilerExplorer) (C++)
- [CLion plugin by ogrebenyuk](https://github.com/ogrebenyuk/compilerexplorer) (Java)
- [QCompilerExplorer - frontend in Qt](https://github.com/Waqar144/QCompilerExplorer) (C++)
- [Emacs client - compiler-explorer.el](https://github.com/mkcms/compiler-explorer.el)
- [compiler-explorer.nvim by krady21](https://github.com/krady21/compiler-explorer.nvim) (Lua)
- [ForCompile](https://github.com/gha3mi/forcompile) - A Fortran library to access the API by
  [gha3mi](https://github.com/gha3mi) (Fortran)
