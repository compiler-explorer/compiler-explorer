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

import {execFileSync} from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

export const DEFAULT_PORT = 10240;
export const DEFAULT_HOST = '127.0.0.1';
export const DEFAULT_TIMEOUT_MS = 15_000;
export const DEFAULT_ALLOWED_ORIGINS = [
    'https://godbolt.org',
    'https://compiler-explorer.com',
    'https://www.godbolt.org',
    'https://www.compiler-explorer.com',
];

const KNOWN_CANDIDATES = [
    {bin: 'clang++', id: 'local_clangxx', defaultName: 'Local clang++', lang: 'c++', kind: 'clang'},
    {bin: 'clang', id: 'local_clang', defaultName: 'Local clang', lang: 'c', kind: 'clang'},
    {bin: 'g++', id: 'local_gxx', defaultName: 'Local g++', lang: 'c++', kind: 'gcc'},
    {bin: 'gcc', id: 'local_gcc', defaultName: 'Local gcc', lang: 'c', kind: 'gcc'},
    {bin: 'llc', id: 'local_llc', defaultName: 'Local llc', lang: 'llvm', kind: 'llc'},
    {bin: 'opt', id: 'local_opt', defaultName: 'Local opt', lang: 'llvm', kind: 'opt'},
];

const DEMANGLER_CANDIDATES = ['llvm-cxxfilt', 'c++filt'];

/**
 * Split a shell-like argument string into argv tokens without invoking a shell.
 */
export function splitArgs(raw) {
    if (!raw || typeof raw !== 'string') return [];
    const args = [];
    let current = '';
    let quote = null;
    let escaped = false;
    for (let i = 0; i < raw.length; i++) {
        const ch = raw[i];
        if (escaped) {
            current += ch;
            escaped = false;
            continue;
        }
        if (ch === '\\' && quote !== "'") {
            escaped = true;
            continue;
        }
        if (quote) {
            if (ch === quote) {
                quote = null;
            } else {
                current += ch;
            }
            continue;
        }
        if (ch === '"' || ch === "'") {
            quote = ch;
            continue;
        }
        if (/\s/.test(ch)) {
            if (current.length > 0) {
                args.push(current);
                current = '';
            }
            continue;
        }
        current += ch;
    }
    if (escaped) current += '\\';
    if (current.length > 0) args.push(current);
    return args;
}

function isExecutableFile(filePath) {
    try {
        const st = fs.statSync(filePath);
        if (!st.isFile()) return false;
        fs.accessSync(filePath, fs.constants.X_OK);
        return true;
    } catch {
        return false;
    }
}

function inferKindFromExe(exePath, lang) {
    const base = path.basename(exePath).toLowerCase();
    if (base.includes('clang')) return 'clang';
    if (base.includes('llc')) return 'llc';
    if (base.includes('opt')) return 'opt';
    if (base.includes('g++') || base.includes('gcc')) return 'gcc';
    return lang === 'llvm' ? 'llc' : 'clang';
}

function inferLangFromExe(exePath) {
    const base = path.basename(exePath).toLowerCase();
    if (base.includes('++') || base.includes('cxx')) return 'c++';
    if (base === 'llc' || base === 'opt' || base.startsWith('llc-') || base.startsWith('opt-')) return 'llvm';
    if (base.includes('clang') || base.includes('gcc')) return 'c';
    return 'c++';
}

function sanitizeCompilerId(raw) {
    return (
        String(raw)
            .toLowerCase()
            .replace(/[^a-z0-9._-]+/g, '_')
            .replace(/^_+|_+$/g, '') || 'local_compiler'
    );
}

function probeVersion(exePath) {
    try {
        const out = execFileSync(exePath, ['--version'], {
            encoding: 'utf8',
            timeout: 3000,
            maxBuffer: 64 * 1024,
            stdio: ['ignore', 'pipe', 'pipe'],
        });
        const firstLine = out
            .split(/\r?\n/)
            .map(l => l.trim())
            .find(Boolean);
        return {
            version: firstLine || path.basename(exePath),
            fullVersion: out.trim() || path.basename(exePath),
        };
    } catch {
        return {
            version: path.basename(exePath),
            fullVersion: path.basename(exePath),
        };
    }
}

function findDemangler(dir, explicitDemangler) {
    if (explicitDemangler && isExecutableFile(explicitDemangler)) {
        return explicitDemangler;
    }
    const searchDirs = [];
    if (dir) {
        searchDirs.push(path.join(dir, 'bin'), dir);
    }
    for (const d of searchDirs) {
        for (const name of DEMANGLER_CANDIDATES) {
            const candidate = path.join(d, name);
            if (isExecutableFile(candidate)) return candidate;
        }
    }
    const pathDirs = (process.env.PATH || '').split(path.delimiter).filter(Boolean);
    for (const d of pathDirs) {
        for (const name of DEMANGLER_CANDIDATES) {
            const candidate = path.join(d, name);
            if (isExecutableFile(candidate)) return candidate;
        }
    }
    return null;
}

function parseTargetArch(fullVersion) {
    if (!fullVersion) return null;
    const match = fullVersion.match(/^\s*(?:Default\s+)?Target:\s*([^\s]+)/im);
    return match ? match[1].toLowerCase() : null;
}

export function inferInstructionSet(fullVersion, kind) {
    if (kind === 'llc' || kind === 'opt') return 'llvm';
    const target = parseTargetArch(fullVersion);
    const arch = target ? target.split('-')[0] : process.arch;
    if (arch === 'arm64' || arch.startsWith('aarch64') || arch.startsWith('arm64')) return 'aarch64';
    if (arch === 'x64' || arch === 'x86_64' || arch === 'amd64') return 'amd64';
    if (arch === 'ia32' || arch === 'x86' || /^i[3-6]86$/.test(arch)) return 'x86';
    if (arch.startsWith('riscv64')) return 'riscv64';
    if (arch.startsWith('riscv32')) return 'riscv32';
    if (arch.startsWith('arm') || arch.startsWith('thumb')) return 'arm32';
    if (arch.startsWith('wasm')) return 'wasm32';
    if (arch.startsWith('ppc64') || arch.startsWith('powerpc64')) return 'ppc64';
    if (arch.startsWith('mips')) return 'mips';
    if (arch.startsWith('s390x')) return 's390x';
    return 'amd64';
}

function buildCompilerEntry(spec, orderIndex, demanglerExe) {
    const exe = path.resolve(spec.exe);
    if (!isExecutableFile(exe)) {
        throw new Error(`Compiler executable not found or not executable: ${exe}`);
    }
    const lang = spec.lang || inferLangFromExe(exe);
    const kind = spec.kind || inferKindFromExe(exe, lang);
    const {version, fullVersion} = probeVersion(exe);
    const instructionSet = spec.instructionSet || inferInstructionSet(fullVersion, kind);
    const baseName = path.basename(exe);
    const id = sanitizeCompilerId(spec.id || `local_${baseName}`);
    const name = spec.name || `Local ${baseName}`;
    const defaultArgs = Array.isArray(spec.args) ? spec.args : splitArgs(spec.args || '');

    return {
        id,
        name,
        lang,
        kind,
        exe,
        version,
        fullVersion,
        instructionSet,
        baseName,
        defaultArgs,
        demanglerExe: spec.demanglerExe ?? demanglerExe,
        order: orderIndex,
    };
}

/**
 * Convert an internal local compiler entry to a CE-compatible CompilerInfo object.
 */
export function toCompilerInfo(entry) {
    const instructionSet = entry.instructionSet || inferInstructionSet(entry.fullVersion, entry.kind);
    const supportsIntel = instructionSet === 'amd64' || instructionSet === 'x86';
    return {
        id: entry.id,
        name: entry.name,
        version: entry.version,
        fullVersion: entry.fullVersion,
        baseName: entry.baseName,
        alias: [],
        lang: entry.lang,
        group: '__local__',
        groupName: 'Local',
        options: entry.defaultArgs.join(' '),
        tools: [],
        libsArr: [],
        hidden: false,
        instructionSet,
        unwiseOptions: [],
        compilerCategories: ['local'],
        semver: 'local',
        isNightly: false,
        disabledFilters: ['binary', 'binaryObject', 'execute'],
        $order: entry.order,
        supportsExecute: false,
        supportsAsmDocs: true,
        supportsIntel,
        supportsBinary: false,
        supportsBinaryObject: false,
        supportsOptOutput: false,
        supportsStackUsageOutput: false,
        supportsPpView: false,
        supportsGccDump: false,
        supportsIrView: false,
        supportsAstView: false,
        supportsCfg: false,
        supportsDemangle: Boolean(entry.demanglerExe),
        supportsVerboseDemangling: false,
        supportsFiltersInBinary: false,
        supportsDarkBackgroundColours: false,
        supportsLibraryCodeFilter: false,
    };
}

function discoverInDirectory(dir, overrides, demanglerExe) {
    const resolvedDir = path.resolve(dir);
    if (!fs.existsSync(resolvedDir)) {
        throw new Error(`Compiler directory does not exist: ${resolvedDir}`);
    }
    const searchDirs = [path.join(resolvedDir, 'bin'), resolvedDir];
    const discovered = [];
    const seenExe = new Set();

    for (const candidate of KNOWN_CANDIDATES) {
        for (const searchDir of searchDirs) {
            const exePath = path.join(searchDir, candidate.bin);
            if (!isExecutableFile(exePath)) continue;
            const real = fs.realpathSync(exePath);
            if (seenExe.has(real) && candidate.bin !== 'clang' && candidate.bin !== 'clang++') continue;
            seenExe.add(real);
            const isPrimary = discovered.length === 0;
            const name =
                overrides.name && isPrimary
                    ? overrides.name
                    : overrides.name
                      ? `${overrides.name} (${candidate.bin})`
                      : candidate.defaultName;
            const id =
                overrides.id && isPrimary
                    ? overrides.id
                    : overrides.id
                      ? `${overrides.id}_${candidate.bin}`
                      : candidate.id;
            discovered.push(
                buildCompilerEntry(
                    {
                        exe: exePath,
                        id,
                        name,
                        lang: overrides.lang && isPrimary ? overrides.lang : candidate.lang,
                        kind: candidate.kind,
                        instructionSet: overrides.instructionSet && isPrimary ? overrides.instructionSet : undefined,
                        args: overrides.args,
                    },
                    discovered.length,
                    demanglerExe,
                ),
            );
            break;
        }
    }

    if (discovered.length === 0) {
        throw new Error(
            `No supported compilers (clang++, clang, g++, gcc, llc, opt) found in ${resolvedDir} or ${path.join(resolvedDir, 'bin')}. Pass --exe <path> or CE_COMPILER_EXE to specify a binary directly.`,
        );
    }
    return discovered;
}

/**
 * Parse CLI arguments and environment variables into a validated server configuration.
 */
export function loadConfig(argv = process.argv.slice(2), env = process.env) {
    const cli = {};
    for (let i = 0; i < argv.length; i++) {
        const arg = argv[i];
        const next = () => {
            if (i + 1 >= argv.length) throw new Error(`Missing value for ${arg}`);
            return argv[++i];
        };
        switch (arg) {
            case '--dir':
                cli.dir = next();
                break;
            case '--exe':
                cli.exe = next();
                break;
            case '--name':
                cli.name = next();
                break;
            case '--id':
                cli.id = next();
                break;
            case '--lang':
                cli.lang = next();
                break;
            case '--isa':
                cli.instructionSet = next();
                break;
            case '--args':
                cli.args = next();
                break;
            case '--config':
                cli.configPath = next();
                break;
            case '--demangler':
                cli.demangler = next();
                break;
            case '--port':
                cli.port = Number.parseInt(next(), 10);
                break;
            case '--host':
                cli.host = next();
                break;
            case '--allowed-origins':
                cli.allowedOrigins = next();
                break;
            case '--token':
                cli.token = next();
                break;
            case '--generate-token':
                cli.generateToken = true;
                break;
            case '--timeout-ms':
                cli.timeoutMs = Number.parseInt(next(), 10);
                break;
            case '--server-name':
                cli.serverName = next();
                break;
            case '--help':
            case '-h':
                cli.help = true;
                break;
            default:
                throw new Error(`Unknown option: ${arg}`);
        }
    }

    if (cli.help) {
        return {help: true};
    }

    const configPath = cli.configPath || env.CE_LOCAL_CONFIG;
    let fileConfig = {};
    if (configPath) {
        const raw = fs.readFileSync(path.resolve(configPath), 'utf8');
        fileConfig = JSON.parse(raw);
    }

    const port = cli.port ?? (env.CE_LOCAL_PORT ? Number.parseInt(env.CE_LOCAL_PORT, 10) : fileConfig.port ?? DEFAULT_PORT);
    if (!Number.isInteger(port) || port < 0 || port > 65535) {
        throw new Error(`Invalid port: ${port}`);
    }

    const host = cli.host || env.CE_LOCAL_HOST || fileConfig.host || DEFAULT_HOST;
    const timeoutMs =
        cli.timeoutMs ??
        (env.CE_COMPILE_TIMEOUT_MS
            ? Number.parseInt(env.CE_COMPILE_TIMEOUT_MS, 10)
            : fileConfig.timeoutMs ?? DEFAULT_TIMEOUT_MS);

    const rawOrigins = cli.allowedOrigins || env.CE_ALLOWED_ORIGINS;
    const allowedOrigins = rawOrigins
        ? rawOrigins
              .split(',')
              .map(s => s.trim())
              .filter(Boolean)
        : Array.isArray(fileConfig.allowedOrigins)
          ? fileConfig.allowedOrigins
          : DEFAULT_ALLOWED_ORIGINS;

    let token = cli.token ?? env.CE_LOCAL_TOKEN ?? fileConfig.token ?? null;
    if (cli.generateToken || env.CE_LOCAL_GENERATE_TOKEN === '1') {
        token = crypto.randomBytes(24).toString('hex');
    }

    const dir = cli.dir || env.CE_COMPILER_DIR || fileConfig.dir;
    const exe = cli.exe || env.CE_COMPILER_EXE || fileConfig.exe;
    const overrides = {
        name: cli.name || env.CE_COMPILER_NAME || fileConfig.name,
        id: cli.id || env.CE_COMPILER_ID || fileConfig.id,
        lang: cli.lang || env.CE_COMPILER_LANG || fileConfig.lang,
        instructionSet: cli.instructionSet || env.CE_COMPILER_ISA || fileConfig.instructionSet,
        args: cli.args ?? env.CE_COMPILER_ARGS ?? fileConfig.args ?? '',
    };
    const demanglerExe = findDemangler(dir, cli.demangler || env.CE_DEMANGLER_EXE || fileConfig.demangler);

    let compilers;
    if (Array.isArray(fileConfig.compilers) && fileConfig.compilers.length > 0) {
        compilers = fileConfig.compilers.map((spec, idx) =>
            buildCompilerEntry(
                {
                    ...spec,
                    exe: path.isAbsolute(spec.exe) || !dir ? spec.exe : path.join(dir, spec.exe),
                },
                idx,
                demanglerExe,
            ),
        );
    } else if (exe) {
        const resolvedExe = path.isAbsolute(exe) || !dir ? exe : path.join(dir, exe);
        compilers = [
            buildCompilerEntry(
                {
                    exe: resolvedExe,
                    id: overrides.id,
                    name: overrides.name,
                    lang: overrides.lang,
                    instructionSet: overrides.instructionSet,
                    args: overrides.args,
                },
                0,
                demanglerExe,
            ),
        ];
    } else if (dir) {
        compilers = discoverInDirectory(dir, overrides, demanglerExe);
    } else {
        throw new Error('Specify --dir <path>, --exe <path>, or --config <file> (or CE_COMPILER_DIR / CE_COMPILER_EXE).');
    }

    const serverName = cli.serverName || env.CE_LOCAL_SERVER_NAME || fileConfig.serverName || 'Local Compiler Bridge';

    return {
        help: false,
        serverName,
        host,
        port,
        timeoutMs,
        allowedOrigins,
        token,
        compilers,
    };
}
