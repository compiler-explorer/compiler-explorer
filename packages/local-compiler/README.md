# `@compiler-explorer/local-compiler`

Minimal, zero-dependency bridge that exposes a local compiler build directory (e.g. a local LLVM/Clang build) over a loopback HTTP port so live Compiler Explorer (`https://godbolt.org`) can list it at the top of the compiler dropdown and compile against it via Chrome's Local Network Access (LNA) API (`targetAddressSpace: 'loopback'`).

## Quick start (Docker on macOS / Linux)

Point it at any Linux ELF compiler build directory (for example, a Linux LLVM build tree):

```sh
./packages/local-compiler/docker-run.sh \
  --dir /path/to/linux-llvm-build \
  --name "My LLVM Patch" \
  --port 10240
```

Or run `docker build` + `docker run` directly:

```sh
docker build -t ce-local-compiler packages/local-compiler

docker run --rm -p 127.0.0.1:10240:10240 \
  --cap-drop=ALL --security-opt=no-new-privileges \
  -v /path/to/linux-llvm-build:/compilers:ro \
  -e CE_COMPILER_NAME="My LLVM Patch" \
  -e CE_COMPILER_ARGS="--target=aarch64-linux-gnu" \
  ce-local-compiler
```

> **macOS Apple Silicon note (Mach-O vs Linux ELF):** A Linux Docker container cannot execute native macOS Mach-O binaries. If your LLVM build was compiled natively for macOS, run the exact same bridge directly with Node on the host (zero Docker overhead, identical HTTP/LNA protocol):
>
> ```sh
> node packages/local-compiler/bin/cli.mjs \
>   --dir /path/to/macos-llvm-build \
>   --name "My macOS LLVM" \
>   --port 10240
> ```

## Connect from live Compiler Explorer

1. Open **More → Local Compilers...**
2. Enter port `10240` (or `http://127.0.0.1:10240`), optional display-name override, and optional pairing token if you passed `--token` / `--generate-token`.
3. Click **Connect** and approve Chrome's loopback network access prompt.
4. Your local compiler(s) appear in a pinned **Local** group at the very top of the compiler dropdown.

## Overrides & multi-compiler config

- Single overrides: `--name`, `--id`, `--lang`, `--args`, `--exe`, `--demangler` (or `CE_COMPILER_*` env vars).
- Multiple compilers: pass `--config compilers.json` (or `CE_LOCAL_CONFIG`):

```json
{
  "serverName": "LLVM dev tree",
  "port": 10240,
  "compilers": [
    {"id": "my_clangxx", "name": "My Clang++ (patch)", "lang": "c++", "exe": "bin/clang++", "args": "-O2"},
    {"id": "my_llc", "name": "My llc (patch)", "lang": "llvm", "exe": "bin/llc"}
  ]
}
```

## Security model

- Binds to `127.0.0.1` on the host (never exposed to LAN).
- Never sends `Access-Control-Allow-Origin: *` — strictly allowlists `https://godbolt.org`, `https://compiler-explorer.com`, and loopback dev origins (overridable via `CE_ALLOWED_ORIGINS`).
- Sends `Access-Control-Allow-Private-Network: true` alongside LNA support.
- Optional per-session `X-CE-Local-Token` (`--generate-token` / `CE_LOCAL_TOKEN`) verified with `crypto.timingSafeEqual`.
- Execution is disabled (`supportsExecute: false`); only compilation (`-S`) is exposed.
