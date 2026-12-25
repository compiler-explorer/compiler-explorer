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

import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';

import {afterEach, describe, expect, it} from 'vitest';

import {inferInstructionSet, loadConfig, splitArgs} from '../packages/local-compiler/src/config.mjs';
import {createLocalCompilerServer, isOriginAllowed} from '../packages/local-compiler/src/server.mjs';

function makeFakeCompilerDir(): string {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ce-local-bridge-test-'));
    const binDir = path.join(dir, 'bin');
    fs.mkdirSync(binDir, {recursive: true});
    const fakeClang = path.join(binDir, 'clang++');
    fs.writeFileSync(
        fakeClang,
        `#!/usr/bin/env sh
if [ "$1" = "--version" ]; then
    echo "clang version 23.0.0-local (test)"
    echo "Target: arm64-apple-darwin27.0.0"
    exit 0
fi
OUT=""
SRC=""
while [ $# -gt 0 ]; do
    case "$1" in
        -o) OUT="$2"; shift 2 ;;
        -*) shift 1 ;;
        *) SRC="$1"; shift 1 ;;
    esac
done
if grep -q "TRIGGER_ERR" "$SRC"; then
    echo "$SRC:2:5: error: use of undeclared identifier 'TRIGGER_ERR'" >&2
    exit 1
fi
cat <<'ASM' > "$OUT"
\t.file 1 "example.cpp"
_Z3fooi:
\t.loc 1 1 0
\tmov eax, edi
\tret
ASM
exit 0
`,
        {mode: 0o755},
    );
    return dir;
}

function requestHttp(
    port: number,
    method: string,
    urlPath: string,
    headers: Record<string, string> = {},
    body?: string,
): Promise<{status: number; headers: http.IncomingHttpHeaders; body: string}> {
    return new Promise((resolve, reject) => {
        const req = http.request({hostname: '127.0.0.1', port, method, path: urlPath, headers}, res => {
            const chunks: Buffer[] = [];
            res.on('data', c => chunks.push(c));
            res.on('end', () =>
                resolve({
                    status: res.statusCode ?? 0,
                    headers: res.headers,
                    body: Buffer.concat(chunks).toString('utf8'),
                }),
            );
        });
        req.on('error', reject);
        if (body) req.write(body);
        req.end();
    });
}

describe('local-compiler bridge package', () => {
    const tempDirs: string[] = [];
    const servers: http.Server[] = [];

    afterEach(async () => {
        while (servers.length > 0) {
            const srv = servers.pop()!;
            await new Promise<void>(resolve => srv.close(() => resolve()));
        }
        while (tempDirs.length > 0) {
            fs.rmSync(tempDirs.pop()!, {recursive: true, force: true});
        }
    });

    it('infers instructionSet and supportsIntel accurately from compiler Target line', () => {
        expect(inferInstructionSet('Homebrew clang version 23.1.4\nTarget: arm64-apple-darwin27.0.0', 'clang')).toBe(
            'aarch64',
        );
        expect(inferInstructionSet('clang version 20.0.0\nTarget: x86_64-unknown-linux-gnu', 'clang')).toBe('amd64');
        expect(inferInstructionSet('clang version 20.0.0\nTarget: riscv64-unknown-elf', 'clang')).toBe('riscv64');
        expect(inferInstructionSet('LLVM version 23.1.4\nDefault target: arm64-apple-darwin27.0.0', 'llc')).toBe(
            'llvm',
        );
    });

    it('splits quoted arguments safely without shell expansion', () => {
        expect(splitArgs('-O2 -DFOO="hello world" \'-mllvm -debug\'')).toEqual([
            '-O2',
            '-DFOO=hello world',
            '-mllvm -debug',
        ]);
    });

    it('discovers compilers from a mounted directory and applies name/id/args overrides', () => {
        const dir = makeFakeCompilerDir();
        tempDirs.push(dir);

        const cfg = loadConfig(
            ['--dir', dir, '--name', 'My LLVM Patch', '--id', 'my_llvm', '--args', '-O3', '--port', '0'],
            {},
        );
        expect(cfg.help).toBe(false);
        expect(cfg.compilers).toHaveLength(1);
        expect(cfg.compilers[0].id).toBe('my_llvm');
        expect(cfg.compilers[0].name).toBe('My LLVM Patch');
        expect(cfg.compilers[0].lang).toBe('c++');
        expect(cfg.compilers[0].defaultArgs).toEqual(['-O3']);
        expect(cfg.compilers[0].version).toContain('clang version 23.0.0-local');
    });

    it('enforces strict Origin allowlist and never sends Access-Control-Allow-Origin: *', () => {
        expect(isOriginAllowed('https://godbolt.org', ['https://godbolt.org'])).toBe(true);
        expect(isOriginAllowed('http://127.0.0.1:10240', ['https://godbolt.org'])).toBe(true);
        expect(isOriginAllowed('https://evil.example', ['https://godbolt.org'])).toBe(false);
    });

    it('serves LNA/PNA CORS headers, enforces token auth, and compiles source into CE result format', async () => {
        const dir = makeFakeCompilerDir();
        tempDirs.push(dir);

        const cfg = loadConfig(
            ['--dir', dir, '--name', 'Custom Clang', '--token', 'secret-token-123', '--port', '0'],
            {},
        );
        const server = createLocalCompilerServer(cfg);
        servers.push(server);
        await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()));
        const port = (server.address() as {port: number}).port;

        // Disallowed origin gets 403
        const blocked = await requestHttp(port, 'GET', '/api/local/info', {Origin: 'https://evil.example'});
        expect(blocked.status).toBe(403);
        expect(blocked.headers['access-control-allow-origin']).toBeUndefined();

        // Preflight from live godbolt.org gets exact origin + Allow-Private-Network
        const preflight = await requestHttp(port, 'OPTIONS', '/api/compilers/c++', {
            Origin: 'https://godbolt.org',
            'Access-Control-Request-Private-Network': 'true',
        });
        expect(preflight.status).toBe(204);
        expect(preflight.headers['access-control-allow-origin']).toBe('https://godbolt.org');
        expect(preflight.headers['access-control-allow-private-network']).toBe('true');

        // Missing token gets 401
        const unauth = await requestHttp(port, 'GET', '/api/compilers/c++', {Origin: 'https://godbolt.org'});
        expect(unauth.status).toBe(401);

        // Authorized compiler list returns custom name in __local__ group
        const listRes = await requestHttp(port, 'GET', '/api/compilers/c++', {
            Origin: 'https://godbolt.org',
            'X-CE-Local-Token': 'secret-token-123',
        });
        expect(listRes.status).toBe(200);
        const compilers = JSON.parse(listRes.body);
        expect(compilers).toHaveLength(1);
        expect(compilers[0].name).toBe('Custom Clang');
        expect(compilers[0].group).toBe('__local__');
        expect(compilers[0].instructionSet).toBe('aarch64');
        expect(compilers[0].supportsIntel).toBe(false);
        expect(compilers[0].supportsExecute).toBe(false);

        // Root status page works without token but hides compiler details when token-protected
        const rootUnauth = await requestHttp(port, 'GET', '/', {Accept: 'text/html'});
        expect(rootUnauth.status).toBe(200);
        expect(rootUnauth.body).toContain('Pairing token required');
        expect(rootUnauth.body).not.toContain('Custom Clang');

        const rootAuth = await requestHttp(port, 'GET', '/', {
            Accept: 'application/json',
            'X-CE-Local-Token': 'secret-token-123',
        });
        expect(rootAuth.status).toBe(200);
        expect(JSON.parse(rootAuth.body).compilers[0].instructionSet).toBe('aarch64');

        // Compile valid code -> asm + source line mapping
        const okCompile = await requestHttp(
            port,
            'POST',
            `/api/compiler/${compilers[0].id}/compile`,
            {
                Origin: 'https://godbolt.org',
                'Content-Type': 'application/json',
                'X-CE-Local-Token': 'secret-token-123',
            },
            JSON.stringify({source: 'int foo(int x) { return x; }\n', options: {filters: {demangle: false}}}),
        );
        expect(okCompile.status).toBe(200);
        const okJson = JSON.parse(okCompile.body);
        expect(okJson.code).toBe(0);
        expect(okJson.okToCache).toBe(false);
        expect(okJson.asm.some((l: {text: string}) => l.text.includes('mov eax, edi'))).toBe(true);
        expect(okJson.asm.find((l: {text: string}) => l.text.includes('mov eax, edi'))?.source).toEqual({
            file: null,
            line: 1,
        });

        // Compile error -> parsed stderr diagnostic tag with <source>
        const errCompile = await requestHttp(
            port,
            'POST',
            `/api/compiler/${compilers[0].id}/compile`,
            {
                Origin: 'https://godbolt.org',
                'Content-Type': 'application/json',
                'X-CE-Local-Token': 'secret-token-123',
            },
            JSON.stringify({source: 'int f() {\n    return TRIGGER_ERR;\n}\n'}),
        );
        expect(errCompile.status).toBe(200);
        const errJson = JSON.parse(errCompile.body);
        expect(errJson.code).toBe(1);
        expect(errJson.stderr[0].text).toContain('<source>:2:5:');
        expect(errJson.stderr[0].tag).toEqual({
            line: 2,
            column: 5,
            text: "use of undeclared identifier 'TRIGGER_ERR'",
            severity: 3,
        });
    });

    it('rejects path traversal in extra compilation files', async () => {
        const dir = makeFakeCompilerDir();
        tempDirs.push(dir);
        const cfg = loadConfig(['--dir', dir, '--port', '0'], {});
        const server = createLocalCompilerServer(cfg);
        servers.push(server);
        await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()));
        const port = (server.address() as {port: number}).port;

        const res = await requestHttp(
            port,
            'POST',
            `/api/compiler/${cfg.compilers[0].id}/compile`,
            {'Content-Type': 'application/json'},
            JSON.stringify({
                source: 'int main() { return 0; }',
                files: [{filename: '../escape.h', contents: 'bad'}],
            }),
        );
        expect(res.status).toBe(500);
        expect(res.body).toContain('Unsafe extra file path');
    });
});
