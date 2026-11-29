// Copyright (c) 2023, Compiler Explorer Authors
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

import * as oldfs from 'node:fs';
import {createWriteStream, constants as fsConstants, WriteStream} from 'node:fs';
import * as fs from 'node:fs/promises';
import * as net from 'node:net';
import path from 'node:path';
import {pipeline, Transform, TransformCallback} from 'node:stream';

import {ExecutionOptions} from '../../types/compilation/compilation.interfaces.js';
import {
    RuntimeToolOptions,
    TypicalExecutionFunc,
    UnprocessedExecResult,
} from '../../types/execution/execution.interfaces.js';
import {CompilationEnvironment} from '../compilation-env.js';
import {executeDirect} from '../exec.js';
import {logger} from '../logger.js';
import {PropertyGetter} from '../properties.interfaces.js';
import {exemptFromSweep} from '../request-dir-sweep.js';
import * as utils from '../utils.js';
import {BaseRuntimeTool} from './base-runtime-tool.js';

const O_NONBLOCK = fsConstants.O_NONBLOCK;

// Synchronous so that the open can't wait in the thread pool's queue; O_NONBLOCK keeps it from blocking the event loop.
function openChecked(filePath: string, flags: number, kind: 'isFile' | 'isFIFO'): number {
    const fd = oldfs.openSync(filePath, flags, 0o666);
    if (!oldfs.fstatSync(fd)[kind]()) {
        oldfs.closeSync(fd);
        throw new Error(`${filePath} is not what heaptrack expects`);
    }
    return fd;
}

// At roughly 36 bytes per allocation event this is about 7M allocations.
const DEFAULT_MAX_RAW_OUTPUT = 256 * 1024 * 1024;

function formatBytes(bytes: number) {
    const mib = bytes / (1024 * 1024);
    return Number.isInteger(mib) ? `${mib} MiB` : `${bytes} bytes`;
}

export class ByteLimitExceededError extends Error {
    constructor(public readonly limit: number) {
        super(`Output exceeded the limit of ${limit} bytes`);
        this.name = 'ByteLimitExceededError';
    }
}

// Passes data through until more than `limit` bytes have been seen, then fails the stream (and so any pipeline it
// is part of). Nothing from the chunk that crosses the limit is passed on.
export class ByteLimitTransform extends Transform {
    private seen = 0;

    constructor(private readonly limit: number) {
        super();
    }

    get bytesSeen() {
        return this.seen;
    }

    override _transform(chunk: Buffer, _encoding: BufferEncoding, callback: TransformCallback) {
        this.seen += chunk.length;
        if (this.seen > this.limit) {
            callback(new ByteLimitExceededError(this.limit));
        } else {
            callback(null, chunk);
        }
    }
}

export class HeaptrackWrapper extends BaseRuntimeTool {
    private rawOutput: string;
    private pipe: string;
    private interpretedPath: string;
    private heaptrackPath: string;
    private mkfifoPath: string;
    private preload: string;
    private interpreter: string;
    private printer: string;
    private maxRawOutput: number;

    public static FlamegraphFilename = 'heaptrack.flamegraph.txt';

    constructor(
        dirPath: string,
        sandboxFunc: TypicalExecutionFunc,
        execFunc: TypicalExecutionFunc,
        options: RuntimeToolOptions,
        ceProps: PropertyGetter,
        sandboxType: string,
    ) {
        super(dirPath, sandboxFunc, execFunc, options, sandboxType);

        this.mkfifoPath = ceProps('mkfifo', '/usr/bin/mkfifo');

        this.pipe = path.join(this.dirPath, 'heaptrack_fifo');
        this.rawOutput = path.join(this.dirPath, 'heaptrack_raw.txt');
        this.interpretedPath = path.join(this.dirPath, 'heaptrack_interpreted.txt');

        this.heaptrackPath = ceProps('heaptrackPath', '');

        this.preload = path.join(this.heaptrackPath, 'lib/libheaptrack_preload.so');
        this.interpreter = path.join(this.heaptrackPath, 'libexec/heaptrack_interpret');
        this.printer = path.join(this.heaptrackPath, 'bin/heaptrack_print');
        this.maxRawOutput = ceProps('heaptrackMaxRawOutput', DEFAULT_MAX_RAW_OUTPUT);
    }

    public static isSupported(compiler: CompilationEnvironment) {
        return process.platform !== 'win32' && compiler.ceProps('heaptrackPath', '') !== '';
    }

    private async mkfifo(path: string, rights: number) {
        const result = await executeDirect(this.mkfifoPath, ['-m', rights.toString(8), path], {});
        if (result.code !== 0) throw new Error(`mkfifo ${path} failed: ${result.stderr.trim()}`);
    }

    // Returns the read end of a FIFO this call made. Whatever an earlier run left at the path is replaced first, and the
    // open is checked to be a FIFO, so a regular file there can't be mistaken for one and leak its descriptor.
    private async openPipe(): Promise<number> {
        await fs.rm(this.pipe, {recursive: true, force: true});
        await this.mkfifo(this.pipe, 0o666);
        return openChecked(this.pipe, O_NONBLOCK | fsConstants.O_RDWR | fsConstants.O_NOFOLLOW, 'isFIFO');
    }

    // Opened now, before the run starts, rather than lazily by a WriteStream: a lazy open sits in the thread pool's
    // queue, and a FIFO the program makes at this path meanwhile would block it for good. O_EXCL after the unlink means
    // the descriptor is a regular file this call made.
    private async openRawOutput(): Promise<number> {
        await fs.rm(this.rawOutput, {recursive: true, force: true});
        const flags =
            fsConstants.O_WRONLY | fsConstants.O_CREAT | fsConstants.O_EXCL | fsConstants.O_NOFOLLOW | O_NONBLOCK;
        return openChecked(this.rawOutput, flags, 'isFile');
    }

    private addToEnv(execOptions: ExecutionOptions) {
        if (!execOptions.env) execOptions.env = {};

        if (execOptions.env.LD_PRELOAD) {
            execOptions.env.LD_PRELOAD = this.preload + ':' + execOptions.env.LD_PRELOAD;
        } else {
            execOptions.env.LD_PRELOAD = this.preload;
        }

        if (this.sandboxType === 'nsjail') {
            execOptions.env.DUMP_HEAPTRACK_OUTPUT = '/app/heaptrack_fifo';
        } else {
            execOptions.env.DUMP_HEAPTRACK_OUTPUT = this.pipe;
        }
    }

    private async interpret(execOptions: ExecutionOptions): Promise<UnprocessedExecResult> {
        return this.execFunc(this.interpreter, [this.rawOutput], execOptions);
    }

    private async finishPipesAndStreams(
        fd: number,
        file: WriteStream,
        socket: net.Socket,
        pipelineDone: Promise<void>,
    ): Promise<void> {
        // If the pipeline was torn down (e.g. the byte limit was hit) the end() callbacks of the destroyed streams
        // never fire, so don't wait on them past the pipeline finishing.
        socket.push(null);
        await Promise.race([new Promise(resolve => socket.end(() => resolve(true))), pipelineDone]);

        await Promise.race([new Promise(resolve => file.end(() => resolve(true))), pipelineDone]);

        if (!file.destroyed) file.write(Buffer.from([0]));

        // Don't manually close fd - the socket owns it and closes it during cleanup
        if (socket.resetAndDestroy) socket.resetAndDestroy();
        socket.unref();

        await Promise.race([
            new Promise(resolve => {
                file.close(err => {
                    if (err) logger.error('Error while closing heaptrack log: ', err);
                    resolve(true);
                });
            }),
            pipelineDone,
        ]);
    }

    // Returns false if the interpreted output was unusable, in which case `result` explains why.
    private async interpretAndSave(execOptions: ExecutionOptions, result: UnprocessedExecResult): Promise<boolean> {
        const raw = await utils.readOutputFile(this.rawOutput, 'utf8');
        if (raw === undefined) {
            result.stderr += '\nThe heaptrack trace was replaced during the run; no heaptrack results are available.\n';
            return false;
        }
        execOptions.input = raw;

        const interpretResults = await this.interpret(execOptions);

        if (this.getOptionValue('summary') === 'stderr') {
            result.stderr += interpretResults.stderr;
        }

        if (interpretResults.truncated) {
            result.stderr += HeaptrackWrapper.noResultsMessage(
                `Interpreted heaptrack trace exceeded ${formatBytes(this.maxRawOutput)}`,
            );
            return false;
        }

        await fs.writeFile(this.interpretedPath, interpretResults.stdout);
        return true;
    }

    private static noResultsMessage(reason: string) {
        return `\n${reason}; no heaptrack results are available. Try reducing the number of allocations.\n`;
    }

    private async saveFlamegraph(execOptions: ExecutionOptions, result: UnprocessedExecResult) {
        const args = [this.interpretedPath];

        if (this.getOptionValue('graph') === 'yes') {
            const flamesFilepath = path.join(this.dirPath, HeaptrackWrapper.FlamegraphFilename);
            args.push('-F', flamesFilepath);
        }

        const printResults = await this.execFunc(this.printer, args, execOptions);
        if (printResults.stderr) result.stderr += printResults.stderr;

        if (this.getOptionValue('details') === 'stderr') {
            result.stderr += printResults.stdout;
        }
    }

    public async exec(filepath: string, args: string[], execOptions: ExecutionOptions): Promise<UnprocessedExecResult> {
        const runOptions = JSON.parse(JSON.stringify(execOptions));
        const interpretOptions = JSON.parse(JSON.stringify(execOptions));
        // heaptrack_interpret output is typically a quarter of the raw trace's size.
        interpretOptions.maxOutput = this.maxRawOutput;
        this.addToEnv(runOptions);

        // The pipe is in the directory the run is jailed in, so it has to be kept from the sweep that follows the run.
        const releasePipe = exemptFromSweep(this.pipe);
        try {
            return await this.recordAndReport(filepath, args, execOptions, runOptions, interpretOptions);
        } finally {
            releasePipe();
        }
    }

    private async recordAndReport(
        filepath: string,
        args: string[],
        execOptions: ExecutionOptions,
        runOptions: ExecutionOptions,
        interpretOptions: ExecutionOptions,
    ): Promise<UnprocessedExecResult> {
        const fd = await this.openPipe();
        let rawFd: number;
        try {
            rawFd = await this.openRawOutput();
        } catch (e) {
            oldfs.closeSync(fd);
            throw e;
        }
        const socket = new net.Socket({fd: fd, readable: true, writable: true});

        const file = createWriteStream('', {fd: rawFd});
        const recording: {error: Error | null} = {error: null};
        const pipelineDone = new Promise<void>(resolve => {
            pipeline(socket, new ByteLimitTransform(this.maxRawOutput), file, err => {
                if (err && !(err instanceof ByteLimitExceededError)) {
                    logger.error('Error during heaptrack pipeline: ', err);
                }
                recording.error = err ?? null;
                resolve();
            });
        });

        let result: UnprocessedExecResult;
        try {
            result = await this.sandboxFunc(filepath, args, runOptions);
        } catch (e) {
            // Nothing will write to the pipe again, but its read end stays open until we close it.
            await this.finishPipesAndStreams(fd, file, socket, pipelineDone);
            await fs.unlink(this.pipe).catch(() => {});
            throw e;
        }

        await this.finishPipesAndStreams(fd, file, socket, pipelineDone);

        // A directory the run left unsweepable has been moved away, trace and all; the run's result already says so.
        if (!(await utils.dirExists(this.dirPath))) return result;

        await fs.unlink(this.pipe);

        const recordError = recording.error;
        if (recordError) {
            result.stderr += HeaptrackWrapper.noResultsMessage(
                recordError instanceof ByteLimitExceededError
                    ? `Heaptrack trace exceeded ${formatBytes(this.maxRawOutput)} and was discarded`
                    : 'Heaptrack trace could not be recorded',
            );
            await fs.unlink(this.rawOutput).catch(() => {});
            return result;
        }

        if (!(await this.interpretAndSave(interpretOptions, result))) return result;

        await this.saveFlamegraph(execOptions, result);

        return result;
    }
}
