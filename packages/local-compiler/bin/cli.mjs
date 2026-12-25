#!/usr/bin/env node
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
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

import {loadConfig} from '../src/config.mjs';
import {createLocalCompilerServer} from '../src/server.mjs';

const USAGE = `Usage: ce-local-compiler [options]

Expose a local compiler build directory over loopback HTTP for Compiler Explorer.

Options:
  --dir <path>              Directory containing compiler binaries (or bin/) [env: CE_COMPILER_DIR]
  --exe <path>              Explicit path to a single compiler binary [env: CE_COMPILER_EXE]
  --name <label>            Override compiler display name in CE dropdown [env: CE_COMPILER_NAME]
  --id <id>                 Override compiler ID [env: CE_COMPILER_ID]
  --lang <lang>             Override language (c++, c, llvm) [env: CE_COMPILER_LANG]
  --isa <isa>               Override instruction set (aarch64, amd64, riscv64, ...) [env: CE_COMPILER_ISA]
  --args <flags>            Default extra compiler arguments [env: CE_COMPILER_ARGS]
  --config <file.json>      JSON config file defining one or more compilers [env: CE_LOCAL_CONFIG]
  --demangler <path>        Explicit path to llvm-cxxfilt / c++filt [env: CE_DEMANGLER_EXE]
  --port <port>             Port to listen on (default: 10240) [env: CE_LOCAL_PORT]
  --host <host>             Bind address (default: 127.0.0.1; 0.0.0.0 in Docker) [env: CE_LOCAL_HOST]
  --allowed-origins <csv>   Comma-separated allowed browser origins [env: CE_ALLOWED_ORIGINS]
  --token <secret>          Require X-CE-Local-Token header [env: CE_LOCAL_TOKEN]
  --generate-token          Generate a random per-session token [env: CE_LOCAL_GENERATE_TOKEN=1]
  --timeout-ms <ms>         Compilation timeout in ms (default: 15000) [env: CE_COMPILE_TIMEOUT_MS]
  --server-name <label>     Display name for this bridge instance [env: CE_LOCAL_SERVER_NAME]
  -h, --help                Show this help
`;

function main() {
    let config;
    try {
        config = loadConfig();
    } catch (err) {
        console.error(`Error: ${err.message}`);
        console.error('Run with --help for usage.');
        process.exit(1);
    }

    if (config.help) {
        process.stdout.write(USAGE);
        return;
    }

    const server = createLocalCompilerServer(config);
    server.listen(config.port, config.host, () => {
        const addr = server.address();
        const actualPort = typeof addr === 'object' && addr ? addr.port : config.port;
        console.log(`Compiler Explorer Local Bridge listening on http://127.0.0.1:${actualPort}`);
        console.log(`Allowed origins: ${config.allowedOrigins.join(', ')} (+ loopback dev origins)`);
        if (config.token) {
            console.log(`Pairing token (X-CE-Local-Token): ${config.token}`);
        }
        console.log('Exposed compilers:');
        for (const c of config.compilers) {
            console.log(`  - [${c.lang}] ${c.name} (id=${c.id}) -> ${c.exe}`);
        }
        console.log(`\nIn Compiler Explorer: More -> Local Compilers -> connect to http://127.0.0.1:${actualPort}`);
    });

    const shutdown = () => {
        server.close(() => process.exit(0));
    };
    process.on('SIGINT', shutdown);
    process.on('SIGTERM', shutdown);
}

main();
