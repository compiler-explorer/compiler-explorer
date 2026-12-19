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

import {execFile} from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

import {splitArgs} from './config.mjs';

const MAX_OUTPUT_BYTES = 16 * 1024 * 1024;

const EXT_BY_LANG = {
    'c++': 'cpp',
    c: 'c',
    llvm: 'll',
};

const ANSI_STRIP_RE = /\x1B\[[\d;]*m/g;
const DIAG_LOC_RE = /^(?:<source>|[^:\s]+):(\d+)(?::(\d+))?:\s*(warning|error|fatal error|note)?:?\s*(.*)$/i;
const FILE_DIRECTIVE_RE = /^\s*\.file\s+(\d+)\s+"([^"]*)"(?:\s+"([^"]*)")?/;
const LOC_DIRECTIVE_RE = /^\s*\.loc\s+(\d+)\s+(\d+)(?:\s+(\d+))?/;
const LABEL_DEF_RE = /^([.\w$@]+):/;
const DIRECTIVE_RE = /^\s*\.[a-zA-Z_]/;

function execFileBounded(exe, args, options) {
    return new Promise(resolve => {
        const start = performance.now();
        let stdout = '';
        let stderr = '';
        let truncated = false;
        let timedOut = false;

        const child = execFile(exe, args, {
            cwd: options.cwd,
            env: options.env,
            maxBuffer: MAX_OUTPUT_BYTES,
            windowsHide: true,
        });

        const timer = setTimeout(() => {
            timedOut = true;
            child.kill('SIGTERM');
            setTimeout(() => child.kill('SIGKILL'), 1500).unref();
        }, options.timeoutMs);

        child.stdout?.on('data', chunk => {
            if (stdout.length + chunk.length > MAX_OUTPUT_BYTES) {
                truncated = true;
                return;
            }
            stdout += chunk;
        });
        child.stderr?.on('data', chunk => {
            if (stderr.length + chunk.length > MAX_OUTPUT_BYTES) {
                truncated = true;
                return;
            }
            stderr += chunk;
        });

        child.on('error', err => {
            clearTimeout(timer);
            resolve({
                code: -1,
                stdout,
                stderr: stderr || err.message,
                execTime: Math.round(performance.now() - start),
                timedOut,
                truncated,
            });
        });

        child.on('close', (code, signal) => {
            clearTimeout(timer);
            const suffix = timedOut
                ? `\nCompilation timed out after ${options.timeoutMs}ms`
                : truncated
                  ? '\n[Output truncated]'
                  : '';
            resolve({
                code: code ?? (signal ? 128 : -1),
                stdout,
                stderr: stderr + suffix,
                execTime: Math.round(performance.now() - start),
                timedOut,
                truncated,
            });
        });
    });
}

function toResultLines(text, inputFilename) {
    if (!text) return [];
    const lines = text.replace(/\r\n/g, '\n').split('\n');
    if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();
    return lines.map(raw => {
        const normalized = inputFilename ? raw.split(inputFilename).join('<source>') : raw;
        const plain = normalized.replace(ANSI_STRIP_RE, '');
        const match = plain.match(DIAG_LOC_RE);
        if (!match) {
            return {text: normalized};
        }
        const line = Number.parseInt(match[1], 10);
        const column = match[2] ? Number.parseInt(match[2], 10) : undefined;
        const sevWord = (match[3] || '').toLowerCase();
        const severity = sevWord.includes('error') ? 3 : sevWord === 'warning' ? 2 : 1;
        return {
            text: normalized,
            tag: {
                line,
                column,
                text: match[4] || plain,
                severity,
            },
        };
    });
}

async function maybeDemangle(asmText, demanglerExe, timeoutMs) {
    if (!demanglerExe || !asmText) return asmText;
    return new Promise(resolve => {
        const child = execFile(
            demanglerExe,
            [],
            {maxBuffer: MAX_OUTPUT_BYTES, timeout: Math.min(timeoutMs, 5000)},
            (err, stdout) => {
                if (err || !stdout) {
                    resolve(asmText);
                    return;
                }
                resolve(stdout);
            },
        );
        child.stdin?.end(asmText);
    });
}

function parseAssembly(rawAsm, filters, inputBasename) {
    if (!rawAsm) return [];
    const lines = rawAsm.replace(/\r\n/g, '\n').split('\n');
    if (lines.length > 0 && lines[lines.length - 1] === '') lines.pop();

    const filesById = new Map();
    let currentSource = null;
    const parsed = [];

    for (const line of lines) {
        const fileMatch = line.match(FILE_DIRECTIVE_RE);
        if (fileMatch) {
            const fileId = Number.parseInt(fileMatch[1], 10);
            const fileName = fileMatch[3] || fileMatch[2];
            filesById.set(fileId, fileName);
        }
        const locMatch = line.match(LOC_DIRECTIVE_RE);
        if (locMatch) {
            const fileId = Number.parseInt(locMatch[1], 10);
            const lineNum = Number.parseInt(locMatch[2], 10);
            const fileName = filesById.get(fileId) || '';
            const isMainFile =
                !fileName || fileName === inputBasename || fileName.endsWith(`/${inputBasename}`) || fileId === 1;
            currentSource = lineNum > 0 ? {file: isMainFile ? null : fileName, line: lineNum} : null;
        }

        const trimmed = line.trim();
        if (filters.directives && DIRECTIVE_RE.test(line)) {
            continue;
        }
        if (filters.commentOnly && (trimmed === '' || trimmed.startsWith('#') || trimmed.startsWith('//') || trimmed.startsWith(';'))) {
            continue;
        }
        if (LABEL_DEF_RE.test(line)) {
            parsed.push({text: line, source: null});
        } else {
            parsed.push({text: line, source: currentSource});
        }
    }

    if (!filters.labels) return parsed;

    // Drop unreferenced local labels (.L* / LBB*) when label filtering is enabled.
    const referenced = new Set();
    for (const item of parsed) {
        if (LABEL_DEF_RE.test(item.text)) continue;
        const matches = item.text.match(/(?:\.L|LBB)[A-Za-z0-9_$.]+/g);
        if (matches) {
            for (const m of matches) referenced.add(m);
        }
    }
    return parsed.filter(item => {
        const m = item.text.match(LABEL_DEF_RE);
        if (!m) return true;
        const label = m[1];
        if (label.startsWith('.L') || label.startsWith('LBB')) {
            return referenced.has(label);
        }
        return true;
    });
}

function validateRelativeFilename(filename) {
    if (typeof filename !== 'string' || filename.length === 0 || filename.includes('\0')) {
        throw new Error('Invalid extra file name');
    }
    const normalized = path.posix.normalize(filename.replace(/\\/g, '/'));
    if (path.posix.isAbsolute(normalized) || normalized === '..' || normalized.startsWith('../')) {
        throw new Error(`Unsafe extra file path: ${filename}`);
    }
    return normalized;
}

function buildCompileArgs(compiler, inputPath, outputPath, userArgs, filters) {
    const args = [...compiler.defaultArgs];
    if (compiler.kind === 'llc') {
        args.push(inputPath, '-o', outputPath);
        args.push(...userArgs);
        return args;
    }
    if (compiler.kind === 'opt') {
        args.push('-S', inputPath, '-o', outputPath);
        args.push(...userArgs);
        return args;
    }

    // Clang / GCC C & C++ drivers
    args.push('-g', '-S', '-o', outputPath);
    if (compiler.kind === 'clang') {
        args.push('-fcolor-diagnostics');
    } else if (compiler.kind === 'gcc') {
        args.push('-fdiagnostics-color=always');
    }

    const userSpecifiesTarget = userArgs.some(
        a => a === '-target' || a.startsWith('--target=') || a.startsWith('-march='),
    );
    const isX86Host = process.arch === 'x64';
    if (filters.intel && (isX86Host || userArgs.some(a => /x86_64|i[3-6]86|amd64/i.test(a)))) {
        if (!userSpecifiesTarget || userArgs.some(a => /x86_64|i[3-6]86|amd64/i.test(a))) {
            args.push('-masm=intel');
        }
    }

    args.push(...userArgs);
    args.push(inputPath);
    return args;
}

/**
 * Compile a CE compilation request using a local compiler entry.
 */
export async function runLocalCompile(compiler, request, timeoutMs) {
    const source = typeof request?.source === 'string' ? request.source : '';
    const userOptions = request?.options || {};
    const userArgs = splitArgs(userOptions.userArguments || '');
    const filters = {
        intel: Boolean(userOptions.filters?.intel),
        demangle: userOptions.filters?.demangle !== false,
        directives: userOptions.filters?.directives !== false,
        commentOnly: userOptions.filters?.commentOnly !== false,
        labels: userOptions.filters?.labels !== false,
    };

    const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'ce-local-'));
    try {
        const ext = EXT_BY_LANG[compiler.lang] || 'cpp';
        const inputBasename = `example.${ext}`;
        const inputPath = path.join(tempDir, inputBasename);
        const outputPath = path.join(tempDir, 'output.s');

        await fs.writeFile(inputPath, source, 'utf8');

        if (Array.isArray(request?.files)) {
            for (const f of request.files) {
                if (!f || typeof f.filename !== 'string' || typeof f.contents !== 'string') continue;
                const safeRel = validateRelativeFilename(f.filename);
                const fullPath = path.join(tempDir, safeRel);
                await fs.mkdir(path.dirname(fullPath), {recursive: true});
                await fs.writeFile(fullPath, f.contents, 'utf8');
            }
        }

        const args = buildCompileArgs(compiler, inputPath, outputPath, userArgs, filters);
        const execResult = await execFileBounded(compiler.exe, args, {
            cwd: tempDir,
            env: process.env,
            timeoutMs,
        });

        let rawAsm = '';
        if (execResult.code === 0) {
            try {
                rawAsm = await fs.readFile(outputPath, 'utf8');
            } catch {
                rawAsm = '';
            }
        }

        if (rawAsm && filters.demangle && compiler.demanglerExe && compiler.kind !== 'opt') {
            rawAsm = await maybeDemangle(rawAsm, compiler.demanglerExe, timeoutMs);
        }

        const asm =
            compiler.kind === 'opt'
                ? rawAsm
                      .replace(/\r\n/g, '\n')
                      .split('\n')
                      .map(text => ({text, source: null}))
                : parseAssembly(rawAsm, filters, inputBasename);

        return {
            code: execResult.code,
            okToCache: false,
            timedOut: execResult.timedOut,
            inputFilename: inputPath,
            stdout: toResultLines(execResult.stdout, inputPath),
            stderr: toResultLines(execResult.stderr, inputPath),
            asm,
            execTime: execResult.execTime,
        };
    } finally {
        await fs.rm(tempDir, {recursive: true, force: true});
    }
}
