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

import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import zlib from 'node:zlib';

import tar from 'tar-stream';
import {afterAll, afterEach, beforeAll, describe, expect, it, vi} from 'vitest';

import {BuildEnvSetupError} from '../lib/buildenvsetup/base.js';
import {BuildEnvSetupCeConanDirect} from '../lib/buildenvsetup/ceconan.js';
import {BuildEnvSetupCeConanCircleDirect} from '../lib/buildenvsetup/ceconan-circle.js';
import {BuildEnvSetupCeConanFortranDirect} from '../lib/buildenvsetup/ceconan-fortran.js';
import * as temp from '../lib/temp.js';
import type {LibraryBuildType} from '../types/libraries/libraries.interfaces.js';
import {makeCompilationEnvironment, makeFakeCompilerInfo} from './utils.js';

const languages = {
    'c++': {id: 'c++'},
} as const;

// Hand-built tar entry: tar-stream's packer won't produce malformed archives (e.g. a
// directory entry claiming a non-zero size), which we need to test robustness against.
function rawTarEntry(name: string, typeflag: string, size: number, content: Buffer): Buffer {
    const header = Buffer.alloc(512);
    header.write(name, 0);
    header.write('0000777\0', 100);
    header.write('0000000\0', 108);
    header.write('0000000\0', 116);
    header.write(`${size.toString(8).padStart(11, '0')}\0`, 124);
    header.write('00000000000\0', 136);
    header.fill(' ', 148, 156);
    header.write(typeflag, 156);
    header.write('ustar\0', 257);
    header.write('00', 263);
    let checksum = 0;
    for (const byte of header) checksum += byte;
    header.write(`${checksum.toString(8).padStart(6, '0')}\0 `, 148);
    const body = Buffer.alloc(Math.ceil(size / 512) * 512);
    content.copy(body);
    return Buffer.concat([header, body]);
}

async function makeTarGz(files: Record<string, string>): Promise<Buffer> {
    const pack = tar.pack();
    for (const [name, content] of Object.entries(files)) {
        pack.entry({name}, content);
    }
    pack.finalize();
    const chunks: Buffer[] = [];
    for await (const chunk of pack) {
        chunks.push(chunk as Buffer);
    }
    return zlib.gzipSync(Buffer.concat(chunks));
}

describe('BuildEnvSetupCeConanDirect.downloadAndExtractPackage', () => {
    let server: http.Server;
    let baseUrl: string;
    let setup: BuildEnvSetupCeConanDirect;
    let packageTarGz: Buffer;
    let zipSlipTarGz: Buffer;
    let sizedDirTarGz: Buffer;
    let manyFilesTarGz: Buffer;
    let manyDirsTarGz: Buffer;
    let samePathTwiceTarGz: Buffer;
    const fileContents = crypto.randomBytes(64 * 1024).toString('hex');
    const manyFiles: Record<string, string> = {};
    for (let i = 0; i < 40; i++) manyFiles[`include/file${i}.h`] = `// file ${i}\n`;
    const manyDirs: Record<string, string> = {};
    for (let i = 0; i < 6; i++) manyDirs[`dir${i}/file.h`] = `// file ${i}\n`;

    afterEach(() => {
        vi.restoreAllMocks();
    });

    beforeAll(async () => {
        manyFilesTarGz = await makeTarGz(manyFiles);
        manyDirsTarGz = await makeTarGz(manyDirs);
        packageTarGz = await makeTarGz({
            'include/somelib.h': fileContents,
            'empty.txt': '',
        });
        zipSlipTarGz = await makeTarGz({
            'good.txt': 'good',
            // A directory merely *named* with leading dots is legitimate, not a traversal.
            '..odd/inside.txt': 'inside',
            // Escapes the download path entirely.
            '../../escape.txt': 'escaped',
            // Stays within the download path but escapes this library's own subdirectory.
            '../sibling.txt': 'sneaky',
        });
        samePathTwiceTarGz = zlib.gzipSync(
            Buffer.concat([
                rawTarEntry('include/same.h', '0', 22, Buffer.from('// the earlier, longer')),
                rawTarEntry('include/./same.h', '0', 9, Buffer.from('// latest')),
                Buffer.alloc(1024),
            ]),
        );
        sizedDirTarGz = zlib.gzipSync(
            Buffer.concat([
                rawTarEntry('ok.txt', '0', 2, Buffer.from('ok')),
                rawTarEntry('evildir/', '5', 10, Buffer.from('whoops....')),
                Buffer.alloc(1024),
            ]),
        );

        server = http.createServer((req, res) => {
            if (req.url === '/package.tgz') {
                res.writeHead(200, {'Content-Type': 'application/octet-stream'});
                res.end(packageTarGz);
            } else if (req.url === '/zipslip.tgz') {
                res.writeHead(200, {'Content-Type': 'application/octet-stream'});
                res.end(zipSlipTarGz);
            } else if (req.url === '/sizeddir.tgz') {
                res.writeHead(200, {'Content-Type': 'application/octet-stream'});
                res.end(sizedDirTarGz);
            } else if (req.url === '/manyfiles.tgz') {
                res.writeHead(200, {'Content-Type': 'application/octet-stream'});
                res.end(manyFilesTarGz);
            } else if (req.url === '/manydirs.tgz') {
                res.writeHead(200, {'Content-Type': 'application/octet-stream'});
                res.end(manyDirsTarGz);
            } else if (req.url === '/samepathtwice.tgz') {
                res.writeHead(200, {'Content-Type': 'application/octet-stream'});
                res.end(samePathTwiceTarGz);
            } else if (req.url === '/chunked.tgz') {
                // No Content-Length, so only the streaming byte count can enforce the cap.
                res.writeHead(200, {'Content-Type': 'application/octet-stream'});
                res.write(packageTarGz.subarray(0, 1024));
                res.end(packageTarGz.subarray(1024));
            } else if (req.url === '/trickle.tgz') {
                // Arrives steadily but slowly: the whole transfer outlasts the timeout, no gap does.
                res.writeHead(200, {'Content-Type': 'application/octet-stream'});
                const chunkSize = Math.ceil(packageTarGz.length / 8);
                let offset = 0;
                const sendNext = () => {
                    res.write(packageTarGz.subarray(offset, offset + chunkSize));
                    offset += chunkSize;
                    if (offset >= packageTarGz.length) res.end();
                    else setTimeout(sendNext, 200);
                };
                sendNext();
            } else if (req.url === '/stalled.tgz') {
                // Sends part of the body and then nothing more, without closing the connection.
                res.writeHead(200, {'Content-Type': 'application/octet-stream'});
                res.write(packageTarGz.subarray(0, 1024));
            } else if (req.url === '/severed.tgz') {
                // Send a valid gzip prefix then cut the connection mid-stream, as seen when a
                // download is interrupted: the client must reject, not hang forever.
                res.writeHead(200, {'Content-Type': 'application/octet-stream'});
                res.write(packageTarGz.subarray(0, Math.floor(packageTarGz.length / 2)));
                setTimeout(() => res.destroy(), 50);
            } else {
                res.writeHead(404);
                res.end();
            }
        });
        await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
        const address = server.address();
        if (address === null || typeof address !== 'object') throw new Error('no server address');
        baseUrl = `http://127.0.0.1:${address.port}`;

        const ce = makeCompilationEnvironment({languages});
        const compilerInfo = makeFakeCompilerInfo({
            lang: 'c++',
            exe: '/dev/null',
            options: '',
            buildenvsetup: {
                id: 'ceconan',
                props: (name: string, def?: any) => def,
            },
        });
        setup = new BuildEnvSetupCeConanDirect(compilerInfo, ce);
    });

    afterAll(async () => {
        server.closeAllConnections();
        await new Promise<void>(resolve => {
            server.close(() => resolve());
        });
    });

    it('downloads and extracts a package', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        const info = await setup.downloadAndExtractPackage('somelib', '1.0', downloadPath, `${baseUrl}/package.tgz`);
        expect(info.packageUrl).toEqual(`${baseUrl}/package.tgz`);
        const extracted = await fs.promises.readFile(path.join(downloadPath, 'somelib', 'include/somelib.h'), 'utf8');
        expect(extracted).toEqual(fileContents);
        const empty = await fs.promises.readFile(path.join(downloadPath, 'somelib', 'empty.txt'), 'utf8');
        expect(empty).toEqual('');
    });

    it('skips entries that try to escape the library extraction root', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        await setup.downloadAndExtractPackage('somelib', '1.0', downloadPath, `${baseUrl}/zipslip.tgz`);
        await expect(fs.promises.readFile(path.join(downloadPath, 'somelib', 'good.txt'), 'utf8')).resolves.toEqual(
            'good',
        );
        await expect(
            fs.promises.readFile(path.join(downloadPath, 'somelib', '..odd', 'inside.txt'), 'utf8'),
        ).resolves.toEqual('inside');
        await expect(fs.promises.access(path.resolve(downloadPath, '..', 'escape.txt'))).rejects.toThrow();
        await expect(fs.promises.access(path.join(downloadPath, 'sibling.txt'))).rejects.toThrow();
    });

    it('rejects when the server returns an error status', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        await expect(
            setup.downloadAndExtractPackage('somelib', '1.0', downloadPath, `${baseUrl}/missing.tgz`),
        ).rejects.toThrow('Unable to request library from conan: 404');
    });

    it('does not hang on a directory entry claiming a non-zero size', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        // Whether such a malformed archive extracts or rejects is tar-stream's business; ours is
        // that the promise settles rather than wedging a compilation queue slot forever.
        await setup
            .downloadAndExtractPackage('somelib', '1.0', downloadPath, `${baseUrl}/sizeddir.tgz`)
            .catch(() => {});
        // The good entry preceding the malformed one proves the archive was actually processed.
        await expect(fs.promises.readFile(path.join(downloadPath, 'somelib', 'ok.txt'), 'utf8')).resolves.toEqual('ok');
        await expect(fs.promises.access(path.join(downloadPath, 'somelib', 'evildir'))).rejects.toThrow();
    }, 10_000);

    it('rejects a package whose extracted size exceeds the cap', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        (setup as any).maxExtractedBytes = 1024;
        try {
            await expect(
                setup.downloadAndExtractPackage('somelib', '1.0', downloadPath, `${baseUrl}/package.tgz`),
            ).rejects.toThrow(/exceeds 1024 bytes/);
        } finally {
            (setup as any).maxExtractedBytes = 2 * 1024 * 1024 * 1024;
        }
    });

    it('rejects a non-http(s) package URL', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        await expect(
            setup.downloadAndExtractPackage('somelib', '1.0', downloadPath, 'file:///etc/passwd'),
        ).rejects.toThrow(/Unexpected protocol 'file:'/);
    });

    it('rejects when the download is severed mid-stream', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        await expect(
            setup.downloadAndExtractPackage('somelib', '1.0', downloadPath, `${baseUrl}/severed.tgz`),
        ).rejects.toThrow();
    }, 10_000);

    it('rejects a package bigger than the download cap', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        (setup as any).maxDownloadBytes = 1024;
        try {
            await expect(
                setup.downloadAndExtractPackage('somelib', '1.0', downloadPath, `${baseUrl}/package.tgz`),
            ).rejects.toThrow(/exceed 1024 bytes downloaded/);
            await expect(
                setup.downloadAndExtractPackage('somelib', '1.0', downloadPath, `${baseUrl}/chunked.tgz`),
            ).rejects.toThrow(/exceed 1024 bytes downloaded/);
        } finally {
            (setup as any).maxDownloadBytes = 1024 * 1024 * 1024;
        }
    });

    it('applies the download cap across all packages of one compilation', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        (setup as any).maxDownloadBytes = Math.floor(packageTarGz.length * 1.5);
        try {
            const budget = {downloadedBytes: 0};
            await setup.downloadAndExtractPackage('lib1', '1.0', downloadPath, `${baseUrl}/chunked.tgz`, budget);
            expect(budget.downloadedBytes).toEqual(packageTarGz.length);
            await expect(
                setup.downloadAndExtractPackage('lib2', '1.0', downloadPath, `${baseUrl}/chunked.tgz`, budget),
            ).rejects.toThrow(/bytes downloaded/);
            // A fresh compilation starts with a fresh budget.
            await setup.downloadAndExtractPackage('lib3', '1.0', downloadPath, `${baseUrl}/package.tgz`);
        } finally {
            (setup as any).maxDownloadBytes = 1024 * 1024 * 1024;
        }
    });

    it('lets a download that keeps arriving outlast the timeout', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        const {fetchTimeoutMs} = setup as any;
        (setup as any).fetchTimeoutMs = 1000;
        try {
            await setup.downloadAndExtractPackage('somelib', '1.0', downloadPath, `${baseUrl}/trickle.tgz`);
            const extracted = await fs.promises.readFile(
                path.join(downloadPath, 'somelib', 'include/somelib.h'),
                'utf8',
            );
            expect(extracted).toEqual(fileContents);
        } finally {
            Object.assign(setup, {fetchTimeoutMs});
        }
    }, 10_000);

    it('gives up on a download that keeps arriving but takes too long overall', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        const {fetchTimeoutMs, downloadTimeoutMs} = setup as any;
        (setup as any).fetchTimeoutMs = 1000;
        (setup as any).downloadTimeoutMs = 500;
        try {
            const error = await setup
                .downloadAndExtractPackage('somelib', '1.0', downloadPath, `${baseUrl}/trickle.tgz`)
                .then(
                    () => undefined,
                    (e: any) => e,
                );
            expect(error?.name).toEqual('TimeoutError');
            expect(String(error?.message)).not.toMatch(/no progress/);
        } finally {
            Object.assign(setup, {fetchTimeoutMs, downloadTimeoutMs});
        }
    }, 10_000);

    it('stops a download part way through when the compilation is aborted', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        const abort = new AbortController();
        const context = {downloadedBytes: 0, signal: abort.signal};
        // stalled.tgz never finishes and the default no-progress timeout outlasts the test's, so only the abort can
        // end this.
        const download = setup.downloadAndExtractPackage(
            'somelib',
            '1.0',
            downloadPath,
            `${baseUrl}/stalled.tgz`,
            context,
        );
        await vi.waitFor(() => expect(context.downloadedBytes).toBeGreaterThan(0));
        // As download() does it: no reason given.
        abort.abort();
        await expect(download).rejects.toMatchObject({name: 'AbortError'});
    }, 10_000);

    it('writes several files at once, up to maxConcurrentWrites', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        const limit: number = (setup as any).maxConcurrentWrites;
        const writeFile = fs.promises.writeFile;
        let writing = 0;
        let mostWriting = 0;
        let openGate = () => {};
        const gate = new Promise<void>(resolve => {
            openGate = resolve;
        });
        vi.spyOn(fs.promises, 'writeFile').mockImplementation(async (...args: Parameters<typeof writeFile>) => {
            mostWriting = Math.max(mostWriting, ++writing);
            // Hold every write until as many as allowed have started; one at a time, they never would.
            if (writing === limit) openGate();
            await gate;
            await writeFile(...args);
            writing--;
        });
        await setup.downloadAndExtractPackage('manylib', '1.0', downloadPath, `${baseUrl}/manyfiles.tgz`);
        expect(mostWriting).toEqual(limit);
        for (const [name, content] of Object.entries(manyFiles)) {
            await expect(fs.promises.readFile(path.join(downloadPath, 'manylib', name), 'utf8')).resolves.toEqual(
                content,
            );
        }
    }, 10_000);

    it('fails when a file cannot be written, even after the whole archive has been read', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        const writeFile = fs.promises.writeFile;
        vi.spyOn(fs.promises, 'writeFile').mockImplementation(async (...args: Parameters<typeof writeFile>) => {
            if (String(args[0]).endsWith('file39.h')) {
                await new Promise(resolve => setTimeout(resolve, 100));
                throw new Error('disk full');
            }
            await writeFile(...args);
        });
        await expect(
            setup.downloadAndExtractPackage('manylib', '1.0', downloadPath, `${baseUrl}/manyfiles.tgz`),
        ).rejects.toThrow('disk full');
    }, 10_000);

    it('keeps the last copy of a file the archive holds twice', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        const writeFile = fs.promises.writeFile;
        let first = true;
        vi.spyOn(fs.promises, 'writeFile').mockImplementation(async (...args: Parameters<typeof writeFile>) => {
            if (first) {
                first = false;
                await new Promise(resolve => setTimeout(resolve, 100));
            }
            await writeFile(...args);
        });
        await setup.downloadAndExtractPackage('twicelib', '1.0', downloadPath, `${baseUrl}/samepathtwice.tgz`);
        await expect(
            fs.promises.readFile(path.join(downloadPath, 'twicelib', 'include', 'same.h'), 'utf8'),
        ).resolves.toEqual('// latest');
    }, 10_000);

    it('does not mistake slow extraction for a stalled download', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        const {fetchTimeoutMs} = setup as any;
        (setup as any).fetchTimeoutMs = 200;
        const mkdir = fs.promises.mkdir;
        // The whole package arrives at once, then each of its directories takes 100 ms to make. That time passes
        // on a fake clock, so a slow runner's own delays can't add to it and only the extraction counts.
        vi.useFakeTimers({toFake: ['setTimeout', 'clearTimeout']});
        vi.spyOn(fs.promises, 'mkdir').mockImplementation(async (...args: Parameters<typeof mkdir>) => {
            vi.advanceTimersByTime(100);
            return mkdir(...args);
        });
        try {
            await setup.downloadAndExtractPackage('dirslib', '1.0', downloadPath, `${baseUrl}/manydirs.tgz`);
            for (const [name, content] of Object.entries(manyDirs)) {
                await expect(fs.promises.readFile(path.join(downloadPath, 'dirslib', name), 'utf8')).resolves.toEqual(
                    content,
                );
            }
        } finally {
            vi.useRealTimers();
            Object.assign(setup, {fetchTimeoutMs});
        }
    }, 10_000);

    it('gives up on a download that stalls', async () => {
        const downloadPath = await temp.mkdir('ce-conan-test');
        const {fetchTimeoutMs} = setup as any;
        (setup as any).fetchTimeoutMs = 200;
        try {
            await expect(
                setup.downloadAndExtractPackage('somelib', '1.0', downloadPath, `${baseUrl}/stalled.tgz`),
            ).rejects.toThrow(/no progress for 200 ms/);
        } finally {
            Object.assign(setup, {fetchTimeoutMs});
        }
    }, 10_000);
});

function makeLibraryDetails(count: number): Record<string, any> {
    const details: Record<string, any> = {};
    for (let i = 0; i < count; i++) {
        details[`lib${i}`] = {
            version: '1.0',
            packagedheaders: true,
            libpath: [],
            staticliblink: [],
            liblink: [],
        };
    }
    return details;
}

describe('BuildEnvSetupCeConanDirect library limits', () => {
    const fakeKey = {libraries: [], options: []} as any;

    function makeSetup(props: Record<string, any>) {
        const ce = makeCompilationEnvironment({languages});
        const compilerInfo = makeFakeCompilerInfo({
            lang: 'c++',
            exe: '/dev/null',
            options: '',
            buildenvsetup: {
                id: 'ceconan',
                props: (name: string, def?: any) => (name in props ? props[name] : def),
            },
        });
        return new BuildEnvSetupCeConanDirect(compilerInfo, ce);
    }

    afterEach(() => {
        vi.restoreAllMocks();
    });

    it('reads limits from properties', () => {
        const setup = makeSetup({
            fetchTimeoutMs: 1234,
            downloadTimeoutMs: 4321,
            maxLibraries: 3,
            maxDownloadBytes: 5678,
            maxExtractedBytes: 91,
        });
        expect((setup as any).downloadTimeoutMs).toEqual(4321);
        expect((setup as any).fetchTimeoutMs).toEqual(1234);
        expect((setup as any).maxExtractedBytes).toEqual(91);
        expect((setup as any).maxLibraries).toEqual(3);
        expect((setup as any).maxDownloadBytes).toEqual(5678);
    });

    it('rejects more libraries than the cap without contacting the server', async () => {
        const fetchSpy = vi.spyOn(globalThis, 'fetch');
        const setup = makeSetup({host: 'http://conan.invalid', maxLibraries: 2});
        await expect(setup.download(fakeKey, '/nonexistent', makeLibraryDetails(3))).rejects.toThrow(
            /Too many libraries selected \(3\); at most 2/,
        );
        expect(fetchSpy).not.toHaveBeenCalled();
    });

    it('allows libraries up to the cap', async () => {
        const fetchSpy = vi
            .spyOn(globalThis, 'fetch')
            .mockImplementation(async () => new Response('{}', {status: 200}) as Response);
        const setup = makeSetup({host: 'http://conan.invalid', maxLibraries: 2});
        // No builds match the empty search results, so nothing is downloaded.
        await expect(setup.download(fakeKey, '/nonexistent', makeLibraryDetails(2))).resolves.toEqual({
            downloads: [],
            unavailableLibraries: [
                {id: 'lib0', version: '1.0'},
                {id: 'lib1', version: '1.0'},
            ],
        });
        expect(fetchSpy).toHaveBeenCalledTimes(2);
    });

    it('passes a timeout signal to every conan request', async () => {
        const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(
            (_url, init) =>
                new Promise((_resolve, reject) => {
                    init?.signal?.addEventListener('abort', () => reject(init.signal?.reason));
                }),
        );
        const setup = makeSetup({host: 'http://conan.invalid', fetchTimeoutMs: 50});
        await expect(setup.getAllPossibleBuilds('somelib', '1.0')).rejects.toThrow(/timeout/i);
        await expect(setup.getPackageUrl('somelib', '1.0', 'abc')).rejects.toThrow(/timeout/i);
        expect(fetchSpy).toHaveBeenCalledTimes(2);
    });

    describe('download orchestration', () => {
        const sleep = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));

        function stubLookups(setup: BuildEnvSetupCeConanDirect, searchDelays: Record<string, number>) {
            vi.spyOn(setup, 'getAllPossibleBuilds').mockImplementation(async (libid: string) => {
                await sleep(searchDelays[libid] ?? 0);
                return {[`hash-${libid}`]: {}};
            });
            vi.spyOn(setup, 'findBuildHash').mockImplementation(async (_key, builds: any) => ({
                hash: Object.keys(builds)[0],
                buildType: 'Debug',
            }));
            vi.spyOn(setup, 'getPackageUrl').mockImplementation(async (libid: string) => `http://pkg/${libid}`);
        }

        it('fails the compilation when a library search fails for a reason other than not found', async () => {
            const setup = makeSetup({host: 'http://conan.invalid'});
            vi.spyOn(setup, 'getAllPossibleBuilds').mockRejectedValue(new Error('conan unreachable'));
            await expect(setup.download(fakeKey, '/nonexistent', makeLibraryDetails(1))).rejects.toThrow(
                'conan unreachable',
            );
        });

        it('fails the compilation when a library search returns a server error', async () => {
            vi.spyOn(globalThis, 'fetch').mockImplementation(
                async () => new Response('<html>Bad Gateway</html>', {status: 502}) as Response,
            );
            const setup = makeSetup({host: 'http://conan.invalid'});
            await expect(setup.download(fakeKey, '/nonexistent', makeLibraryDetails(1))).rejects.toThrow(/status 502/);
        });

        it('fails at once when a later library search fails while an earlier one is slow', async () => {
            const setup = makeSetup({host: 'http://conan.invalid'});
            vi.spyOn(setup, 'getAllPossibleBuilds').mockImplementation((libid: string, _v, signal) => {
                if (libid === 'lib1') return Promise.reject(new Error('conan unreachable'));
                // Settles on its own after a while, so a missing early abort shows up as the wrong error, not a hang.
                return new Promise((resolve, reject) => {
                    signal?.addEventListener('abort', () => reject(new Error('aborted')));
                    setTimeout(() => resolve({}), 1000);
                });
            });
            const start = Date.now();
            await expect(setup.download(fakeKey, '/nonexistent', makeLibraryDetails(2))).rejects.toThrow(
                'conan unreachable',
            );
            expect(Date.now() - start).toBeLessThan(500);
        });

        it('reports any failure from setup as a library setup error', async () => {
            const setup = makeSetup({host: 'http://conan.invalid', maxLibraries: 1});
            const error = await setup.setup(fakeKey, '/nonexistent', makeLibraryDetails(2), true).catch(e => e);
            expect(error).toBeInstanceOf(BuildEnvSetupError);
            expect(error.message).toMatch(/^Library setup failed: Too many libraries selected/);
        });

        it('skips and reports a library conan does not have', async () => {
            const setup = makeSetup({host: 'http://conan.invalid'});
            vi.spyOn(setup, 'getAllPossibleBuilds').mockRejectedValue('Not found (http://conan.invalid/x)');
            await expect(setup.download(fakeKey, '/nonexistent', makeLibraryDetails(1))).resolves.toEqual({
                downloads: [],
                unavailableLibraries: [{id: 'lib0', version: '1.0'}],
            });
        });

        it('reports only the libraries with no build matching the compiler', async () => {
            const setup = makeSetup({host: 'http://conan.invalid'});
            stubLookups(setup, {});
            vi.spyOn(setup, 'findBuildHash').mockImplementation(async (_key, builds: any) =>
                'hash-lib0' in builds ? {hash: 'hash-lib0', buildType: 'Debug'} : undefined,
            );
            const download = {step: 'Download lib0', packageUrl: 'http://pkg/lib0', time: 1, libId: 'lib0'};
            vi.spyOn(setup, 'downloadAndExtractPackage').mockResolvedValue(download);
            await expect(setup.download(fakeKey, '/nonexistent', makeLibraryDetails(2))).resolves.toEqual({
                downloads: [download],
                unavailableLibraries: [{id: 'lib1', version: '1.0'}],
            });
        });

        it('reports nothing unavailable when it was not asked to download', async () => {
            const setup = makeSetup({host: 'http://conan.invalid', onlyonstaticliblink: true});
            const search = vi.spyOn(setup, 'getAllPossibleBuilds');
            await expect(setup.setup(fakeKey, '/nonexistent', makeLibraryDetails(1), false)).resolves.toEqual({
                downloads: [],
                unavailableLibraries: [],
            });
            expect(search).not.toHaveBeenCalled();
        });

        it('handles a failed download while later libraries are still being looked up', async () => {
            const setup = makeSetup({host: 'http://conan.invalid'});
            stubLookups(setup, {lib0: 0, lib1: 100});
            const extract = vi.spyOn(setup, 'downloadAndExtractPackage').mockImplementation(async () => {
                await sleep(10);
                throw new Error('package too big');
            });
            // Without a handler attached as the download starts, this rejection would go unhandled while
            // lib1's search is awaited, and vitest would fail the run.
            await expect(setup.download(fakeKey, '/nonexistent', makeLibraryDetails(2))).rejects.toThrow(
                'package too big',
            );
            // lib1's search was aborted with the rest, so its download never started.
            expect(extract).toHaveBeenCalledTimes(1);
        });

        it('fails even when a download rejects without a reason', async () => {
            const setup = makeSetup({host: 'http://conan.invalid'});
            stubLookups(setup, {});
            vi.spyOn(setup, 'downloadAndExtractPackage').mockImplementation(() => Promise.reject(undefined));
            await expect(setup.download(fakeKey, '/nonexistent', makeLibraryDetails(2))).rejects.toBeUndefined();
        });

        it('aborts and waits for sibling downloads when one fails', async () => {
            const setup = makeSetup({host: 'http://conan.invalid'});
            stubLookups(setup, {});
            let siblingSettled = false;
            vi.spyOn(setup, 'downloadAndExtractPackage').mockImplementation(async (libId, _v, _d, _u, context) => {
                if (libId === 'lib0') {
                    await sleep(10);
                    throw new Error('package too big');
                }
                await new Promise<void>(resolve => context?.signal?.addEventListener('abort', () => resolve()));
                await sleep(50);
                siblingSettled = true;
                throw new Error('aborted');
            });
            await expect(setup.download(fakeKey, '/nonexistent', makeLibraryDetails(2))).rejects.toThrow(
                'package too big',
            );
            expect(siblingSettled).toBe(true);
        });
    });
});

describe('BuildEnvSetupCeConanDirect.findBuildHash', () => {
    const ce = makeCompilationEnvironment({languages});
    const compilerInfo = makeFakeCompilerInfo({
        id: 'g132',
        lang: 'c++',
        exe: '/dev/null',
        options: '',
        buildenvsetup: {
            id: 'ceconan',
            props: (name: string, def?: any) => def,
        },
    });
    const setup = new BuildEnvSetupCeConanDirect(compilerInfo, ce);
    const key = {options: [] as string[]} as any;

    async function settingsFor(buildType: LibraryBuildType) {
        return {settings: await setup.getConanBuildProperties(key, buildType)};
    }

    it('uses the Debug package by default even when a Release one exists', async () => {
        const possibleBuilds = {debughash: await settingsFor('Debug'), releasehash: await settingsFor('Release')};
        expect(await setup.findBuildHash(key, possibleBuilds, 'Debug')).toEqual({
            hash: 'debughash',
            buildType: 'Debug',
        });
    });

    it('uses the Release package when the request asks for it', async () => {
        const possibleBuilds = {debughash: await settingsFor('Debug'), releasehash: await settingsFor('Release')};
        expect(await setup.findBuildHash(key, possibleBuilds, 'Release')).toEqual({
            hash: 'releasehash',
            buildType: 'Release',
        });
    });

    it('does not fall back to Debug when Release is asked for but not built', async () => {
        const possibleBuilds = {debughash: await settingsFor('Debug')};
        expect(await setup.findBuildHash(key, possibleBuilds, 'Release')).toBeUndefined();
    });

    it('reports the library as unavailable when Release is requested and only Debug is built', async () => {
        vi.spyOn(setup, 'getAllPossibleBuilds').mockResolvedValue({debughash: await settingsFor('Debug')} as any);
        const details = {lib: {version: '1.0', packagedheaders: true, buildType: 'Release'}} as any;
        await expect(setup.download(key, '/nonexistent', details)).resolves.toEqual({
            downloads: [],
            unavailableLibraries: [{id: 'lib', version: '1.0'}],
        });
    });

    it('does not use the Release package when Debug is requested', async () => {
        vi.spyOn(setup, 'getAllPossibleBuilds').mockResolvedValue({releasehash: await settingsFor('Release')} as any);
        const details = {lib: {version: '1.0', packagedheaders: true}} as any;
        await expect(setup.download(key, '/nonexistent', details)).resolves.toEqual({
            downloads: [],
            unavailableLibraries: [{id: 'lib', version: '1.0'}],
        });
    });

    it('returns undefined when nothing matches', async () => {
        const other = await settingsFor('Debug');
        const possibleBuilds = {otherhash: {settings: {...other.settings, 'compiler.version': 'clang1600'}}};
        expect(await setup.findBuildHash(key, possibleBuilds, 'Debug')).toBeUndefined();
    });
});

describe('Conan subclasses honour the requested build type', () => {
    const ce = makeCompilationEnvironment({languages});
    const key = {options: [] as string[]} as any;

    it('circle', async () => {
        const linked: Record<string, string> = {linkedCompilerId: 'g132', linkedCompilerType: 'gcc'};
        const compilerInfo = makeFakeCompilerInfo({
            lang: 'c++',
            exe: '/dev/null',
            options: '',
            buildenvsetup: {id: 'ceconan-circle', props: (name: string, def?: any) => linked[name] ?? def},
        });
        const setup = new BuildEnvSetupCeConanCircleDirect(compilerInfo, ce);
        const props = await setup.getConanBuildProperties(key, 'Release');
        expect(props.build_type).toEqual('Release');
        expect(props['compiler.version']).toEqual('g132');
    });

    it('fortran', async () => {
        const compilerInfo = makeFakeCompilerInfo({
            lang: 'c++',
            exe: '/dev/null',
            options: '',
            buildenvsetup: {id: 'ceconan-fortran', props: (name: string, def?: any) => def},
        });
        const setup = new BuildEnvSetupCeConanFortranDirect(compilerInfo, ce);
        expect((await setup.getConanBuildProperties(key, 'Release')).build_type).toEqual('Release');
    });
});

describe('Arch detection for clang compilers', () => {
    const ce = makeCompilationEnvironment({languages});
    const key = {options: [] as string[]} as any;
    const llcVersion =
        '  Registered Targets:\n    x86    - 32-bit X86: Pentium-Pro and above\n    x86-64 - 64-bit X86: EM64T and AMD64\n';
    const platform = Object.getOwnPropertyDescriptor(process, 'platform');
    let bindir: string;

    afterEach(async () => {
        if (platform) Object.defineProperty(process, 'platform', platform);
        await fs.promises.rm(bindir, {recursive: true, force: true});
    });

    it.each([
        {os: 'win32', compilerType: 'win32-mingw-clang', clang: 'clang++.exe', llc: 'llc.exe'},
        {os: 'linux', compilerType: 'clang', clang: 'clang++', llc: 'llc'},
    ] as const)(
        'asks conan for x86_64 when $llc is next to a $compilerType compiler',
        async ({os, compilerType, clang, llc}) => {
            Object.defineProperty(process, 'platform', {value: os});
            bindir = await temp.mkdir('ce-llc-test');
            await fs.promises.writeFile(path.join(bindir, llc), '');
            const compilerInfo = makeFakeCompilerInfo({
                lang: 'c++',
                compilerType,
                exe: path.join(bindir, clang),
                options: '',
                buildenvsetup: {id: 'ceconan', props: (name: string, def?: any) => def},
            });
            const setup = new BuildEnvSetupCeConanDirect(compilerInfo, ce);
            const exec = vi.fn().mockResolvedValue({code: 0, stdout: llcVersion, stderr: ''});

            await setup.initialise(exec);

            expect(exec).toHaveBeenCalledWith(path.join(bindir, llc), ['--version']);
            expect((await setup.getConanBuildProperties(key, 'Debug')).arch).toEqual('x86_64');
        },
    );
});

describe('Option spellings used to pick the prebuilt library variant', () => {
    const setup = new BuildEnvSetupCeConanDirect(
        makeFakeCompilerInfo({
            lang: 'c++',
            compilerType: 'clang',
            exe: '/opt/clang/bin/clang++',
            options: '',
            buildenvsetup: {id: 'ceconan', props: (name: string, def?: any) => def},
        }),
        makeCompilationEnvironment({languages}),
    );

    it('takes the last stdlib and target, in their separate spellings too', () => {
        const key = {
            options: ['-stdlib=libstdc++', '--stdlib', 'libc++', '--target=aarch64', '-target', 'i686-linux-gnu'],
        } as any;
        expect(setup.getLibcxx(key)).toEqual('libc++');
        expect(setup.getTarget(key)).toEqual('i686-linux-gnu');
    });
});

describe('Arch detection and conan lookup for nvcpp compilers', () => {
    const ce = makeCompilationEnvironment({languages});
    const key = {options: [] as string[]} as any;

    it('normalises nvcpp to gcc for arch detection and conan build properties', async () => {
        const compilerInfo = makeFakeCompilerInfo({
            id: 'nvcxx_x86_cxx26_9',
            lang: 'c++',
            compilerType: 'nvcpp',
            exe: '/opt/compiler-explorer/hpc_sdk/Linux_x86_64/26.9/compilers/bin/nvc++',
            options: '',
            group: 'nvcxx_x86_cxx',
            buildenvsetup: {id: 'ceconan', props: (name: string, def?: any) => def},
        });
        const setup = new BuildEnvSetupCeConanDirect(compilerInfo, ce);
        const exec = vi.fn().mockResolvedValue({code: 0, stdout: '  x86_64\n', stderr: ''});

        await setup.initialise(exec);

        expect(exec).toHaveBeenCalledWith(compilerInfo.exe, ['--target-help']);
        const props = await setup.getConanBuildProperties(key, 'Debug');
        expect(props.compiler).toEqual('gcc');
        expect(props['compiler.version']).toEqual('nvcxx_x86_cxx26_9');
        expect(props.arch).toEqual('x86_64');
    });
});
