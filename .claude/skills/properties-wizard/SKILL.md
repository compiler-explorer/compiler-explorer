---
name: properties-wizard
description: Add compilers installed on this machine to a local Compiler Explorer with the CE properties wizard. Use when someone wants their own compiler (GCC, Clang, MSVC, Rust, ...) to show up in a local or self-hosted instance, or when changing the wizard itself. Not for adding compilers to godbolt.org.
---

# CE properties wizard

`etc/scripts/ce-properties-wizard/` detects a compiler from its path and adds it to `etc/config/<language>.local.properties`.
Its `README.md` has every option, MSVC setup and more examples. For compilers on godbolt.org, follow
`docs/AddingACompiler.md` instead.

On Windows, use `.\run.ps1` in place of `./run.sh`. From the wizard's directory:

1. See what it detects, without changing anything: `./run.sh /path/to/compiler --verify-only`
2. Add it: `./run.sh /path/to/compiler --yes`. Set `--id`, `--name`, `--group` or `--language` if the detected values are
   wrong. For MSVC, pass `--sdk-path` as well: with `--yes` it doesn't ask, and leaves the Windows SDK paths out.
3. To add everything on the PATH, preview with `./auto_discover_compilers.py --dry-run`, then run it with `--yes`.
4. Check the result with `npm run test:props` from the repository root, then restart the server and compile something with
   the new compiler.

The wizard backs up the file it changes, and only adds or updates entries.
