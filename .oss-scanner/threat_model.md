# Threat model: Compiler Explorer

## What it does and where untrusted input enters

Compiler Explorer (godbolt.org) is a Node.js web service. Anonymous users send source code, compiler options,
library and tool selections, and optionally ask for the result to be executed. The server writes the source to a
per-request temporary directory, runs a compiler (and optionally tools, a linker and the resulting program), then
parses the output (assembly, diagnostics, opt remarks, ASTs, IR and so on) and returns it to the browser.

Untrusted input, all from anonymous users with no account:

- Everything in a compile, execute or format request to `/api/...` (see `lib/handlers/`), including the JSON and
  form bodies, compiler options and file names in multi-file (CMake and other build system) requests.
- The output of compilers, tools and user programs. Treat it as attacker-controlled: users can make a compiler
  print nearly anything, and the user's program can write any bytes, create symlinks and create files in its
  directory.
- Stored state: short links (`/z/...`), client state URLs (`/clientstate/...`) and Quick Bench links, which load a
  saved editor layout and source for whoever opens them.
- The MCP endpoint (`lib/mcp/`).

## How production contains it

On the live site, compilers, tools and user programs all run under nsjail, using the configs in `etc/nsjail/`
(`compilers-and-tools.cfg` for compilers and tools, `user-execution.cfg` for user programs). The server's own temp
root is mounted `nosymfollow`, so symlinks created by sandboxed processes are not followed when the server reads
their output. Local installs default to `sandboxType=none` and `executionType=none`: a local instance is assumed to
be used only by its owner, so running code unsandboxed there is by design.

Because compilers run inside the sandbox, a compiler option that reads or writes a file (for example `-include`,
`@file`, or a plugin) is not by itself a finding. It is a finding when it reaches something outside the sandbox.

## What matters most

- Escaping the sandbox or the server process's trust boundary: anything that lets a request read, write or run
  something outside its own temp directory with the server's privileges, including through the server's handling
  of compiler output, archives, symlinks, paths in multi-file requests, or arguments passed to tools it runs
  outside the sandbox (demanglers, objdump, formatters).
- Robustness failures caused by a request: crashes of the server process, hangs, promises that never settle,
  unbounded memory or CPU in the parsers (`lib/parsers/`, IR and AST handling), and leaked compile slots or
  temp directories. These have caused real outages, so rank them above contrived crafted-input scenarios.
- Cross-site scripting in the frontend (`static/`) from compiler output, tool output or a stored short link, since
  opening someone's link is a normal thing to do.
- Server-side request forgery from request fields that end up in an outbound URL.

## Out of scope or lower priority

- Operator-controlled configuration: `etc/config/*.properties`, the nsjail configs themselves, and anything
  only reachable by editing them. Hardening against crafted config is hygiene, not a vulnerability.
- Internal CE services the server talks to (the Conan library server, S3, SQS, the compilation router): treat
  their responses as trusted unless the issue chains from user input.
- Bugs in third-party compilers themselves (a compiler crash or miscompile).
- Resource use that is bounded by the existing timeouts and output limits.
- Anything requiring a malicious local operator.

## How to exercise it

- `npm run dev` starts a local instance on http://localhost:10240 with the system gcc and g++ and no sandbox.
  The API is documented in `docs/API.md`, e.g.
  `curl -s localhost:10240/api/compiler/gdefault/compile -H 'Content-Type: application/json' -d '{"source":"int f(int x){return x*x;}","options":{}}'`
  (`/api/compilers` lists the compiler ids). The server takes a few seconds to start.
- nsjail (Compiler Explorer's fork) and dumb-init are installed in `/usr/local/bin`, so the configs in `etc/nsjail/`
  can be tried directly. `docs/NsjailSandbox.md` describes the cgroup setup and the properties needed to make a
  local instance use them.
- Unit tests: `npm run test-min` (quick) or `npm test`; they live in `test/`.

## Severity

- Critical: code execution or file access outside the nsjail sandbox on a production-style configuration, or
  unauthenticated code execution as the server process that does not need a local, unsandboxed config.
- High: reading server-side files or secrets outside the request's temp directory; stored XSS through a short
  link; a single request that crashes or wedges the server process.
- Medium: reflected XSS; denial of service needing sustained traffic; SSRF limited to fixed hosts.
- Low: information leaks of non-sensitive data (paths, versions); issues only reachable with an unsandboxed local
  config.
