// Copyright (c) 2024, Compiler Explorer Authors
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

import fs from 'node:fs/promises';
import path from 'node:path';

import {splitArguments} from '../../shared/common-utils.js';
import {
    BuildResult,
    ExecutionOptions,
    ExecutionOptionsWithEnv,
    ExecutionParams,
} from '../../types/compilation/compilation.interfaces.js';
import {
    BasicExecutionResult,
    ConfiguredRuntimeTool,
    ConfiguredRuntimeTools,
    ExecutableExecutionOptions,
    RuntimeToolType,
    UnprocessedExecResult,
} from '../../types/execution/execution.interfaces.js';
import {addHeaptrackResults} from '../artifact-utils.js';
import {assert, unwrap} from '../assert.js';
import {CompilationEnvironment} from '../compilation-env.js';
import * as exec from '../exec.js';
import {logger} from '../logger.js';
import {Packager} from '../packager.js';
import {propsFor} from '../properties.js';
import {addGoogleBenchmarkResults, googleBenchmarkArgs} from '../runtime-tools/google-benchmark.js';
import {HeaptrackWrapper} from '../runtime-tools/heaptrack-wrapper.js';
import {addPerfAnnotation, getPerfSettings, perfSettingsForRun, recordWithPerf} from '../runtime-tools/perf.js';
import {addPerfCounters} from '../runtime-tools/perf-counters.js';
import * as temp from '../temp.js';
import * as utils from '../utils.js';
import {ExecutablePackageCacheMiss, IExecutionEnvironment} from './execution-env.interfaces.js';

export class LocalExecutionEnvironment implements IExecutionEnvironment {
    protected packager: Packager;
    protected dirPath: string | undefined;
    protected buildResult: BuildResult | undefined;
    protected environment: CompilationEnvironment;
    protected timeoutMs: number;
    protected sandboxType: string;
    protected useSanitizerEnvHints: boolean;
    protected maxExecOutputSize: number;

    static get key() {
        return 'local';
    }

    constructor(environment: CompilationEnvironment) {
        this.environment = environment;
        this.timeoutMs = this.environment.ceProps('binaryExecTimeoutMs', 2000);
        this.maxExecOutputSize = this.environment.ceProps('max-executable-output-size', 32 * 1024);

        this.useSanitizerEnvHints = true;

        const execProps = propsFor('execution');
        this.sandboxType = execProps('sandboxType', 'none');

        this.packager = new Packager();
    }

    protected async executableGet(hash: string, destinationFolder: string) {
        // The hash becomes a file name below, and on /localexecution it comes straight from the URL.
        if (!/^[\da-f]{64}_exec$/.test(hash)) throw new Error('Invalid package hash');
        const result = await this.environment.executableCache.get(hash);
        if (!result.hit) return null;
        const filepath = destinationFolder + '/' + hash;
        await fs.writeFile(filepath, unwrap(result.data));
        return filepath;
    }

    protected async loadPackageWithExecutable(hash: string, dirPath: string): Promise<BuildResult> {
        const compilationResultFilename = 'compilation-result.json';
        const startTime = process.hrtime.bigint();
        const outputFilename = await this.executableGet(hash, dirPath);
        if (outputFilename) {
            logger.debug(`Using cached package ${outputFilename}`);
            await this.packager.unpack(outputFilename, dirPath);
            const buildResultsBuf = await fs.readFile(path.join(dirPath, compilationResultFilename));
            const buildResults = JSON.parse(buildResultsBuf.toString('utf8'));
            logger.debug(hash + ' => ' + JSON.stringify(buildResults));
            const endTime = process.hrtime.bigint();

            let inputFilename = '';
            if (buildResults.inputFilename) {
                inputFilename = path.join(dirPath, path.basename(buildResults.inputFilename));
            }

            let executableFilename = '';
            if (buildResults.executableFilename) {
                const execPath = utils.maskRootdir(buildResults.executableFilename);
                executableFilename = path.join(dirPath, execPath);
                logger.debug('executableFilename => ' + executableFilename);
            } else {
                logger.error(`No executableFilename provided for package ${hash}`);
            }

            return Object.assign({}, buildResults, {
                code: 0,
                inputFilename: inputFilename,
                dirPath: dirPath,
                executableFilename: executableFilename,
                packageDownloadAndUnzipTime: utils.deltaTimeNanoToMili(startTime, endTime),
            });
        }
        throw new ExecutablePackageCacheMiss('Tried to get executable from cache, but got a cache miss');
    }

    async downloadExecutablePackage(hash: string): Promise<void> {
        // Held until cleanup(): executions run outside the compilation queue, so the temp sweep, which runs whenever
        // that queue is idle, would otherwise take the directory from under a running one.
        this.dirPath = await temp.mkdir(utils.ce_temp_prefix, {hold: true});

        this.buildResult = await this.loadPackageWithExecutable(hash, this.dirPath);
    }

    async cleanup(): Promise<void> {
        if (!this.dirPath) return;
        temp.release(this.dirPath);
        if (this.environment.ceProps('delayCleanupTemp', false)) return;
        await fs.rm(this.dirPath, {recursive: true, force: true}).catch(() => {});
    }

    protected getDefaultExecOptions(params: ExecutionParams): ExecutionOptionsWithEnv {
        const env: Record<string, string> = {};
        env.PATH = '';

        if (params.runtimeTools) {
            const runtimeEnv = params.runtimeTools.find(tool => tool.name === RuntimeToolType.env);
            if (runtimeEnv) {
                for (const opt of runtimeEnv.options) {
                    env[opt.name] = opt.value;
                }
            }
        }

        if (this.buildResult?.defaultExecOptions?.env?.PATH) {
            if (env.PATH.length > 0)
                env.PATH = env.PATH + path.delimiter + this.buildResult.defaultExecOptions.env.PATH;
            else env.PATH = this.buildResult.defaultExecOptions.env.PATH;
        }

        let extraLdPaths: string[] = [];
        if (env.LD_LIBRARY_PATH) {
            extraLdPaths = env.LD_LIBRARY_PATH.split(path.delimiter);
            delete env.LD_LIBRARY_PATH;
        }

        const execOptions: ExecutionOptionsWithEnv = {
            env,
        };

        if (this.buildResult?.preparedLdPaths) {
            execOptions.ldPath = this.buildResult.preparedLdPaths.concat(extraLdPaths);
        } else {
            execOptions.ldPath = extraLdPaths;
        }

        return execOptions;
    }

    setTimeoutMs(timeoutMs: number) {
        this.timeoutMs = timeoutMs;
    }

    async execute(params: ExecutionParams): Promise<BasicExecutionResult> {
        assert(this.buildResult);
        assert(this.dirPath);

        const execExecutableOptions: ExecutableExecutionOptions = {
            args: typeof params.args === 'string' ? splitArguments(params.args) : params.args || [],
            stdin: params.stdin || '',
            ldPath: this.buildResult.preparedLdPaths || [],
            env: {},
            runtimeTools: params.runtimeTools,
            ...(this.buildResult.runner && {runner: this.buildResult.runner}),
        };

        const file = this.buildResult.executableFilename;
        assert(file !== '', 'Internal error, no executableFilename available');

        return await this.execBinary(file, execExecutableOptions, this.dirPath);
    }

    static setEnvironmentVariablesFromRuntime(configuredTools: ConfiguredRuntimeTools, execOptions: ExecutionOptions) {
        for (const runtime of configuredTools) {
            if (runtime.name === RuntimeToolType.env) {
                for (const env of runtime.options) {
                    if (!execOptions.env) execOptions.env = {};

                    execOptions.env[env.name] = env.value;
                }
            }
        }
    }

    async execBinary(
        executable: string,
        executeParameters: ExecutableExecutionOptions,
        homeDir: string,
        extraConfiguration?: any,
    ): Promise<BasicExecutionResult> {
        // Windows has no execute bit to check, and a bare program name is found through PATH.
        const isExecutable =
            process.platform === 'win32' ||
            !path.isAbsolute(executable) ||
            executeParameters.runner !== undefined ||
            (await fs.access(executable, fs.constants.X_OK).then(
                () => true,
                () => false,
            ));
        if (!isExecutable) {
            return {
                ...utils.getEmptyExecutionResult(),
                stderr: [
                    {
                        text: 'The compiler output is not an executable file. Options such as -c or -S stop the compiler before it links.',
                    },
                ],
            };
        }

        try {
            const execOptions: ExecutionOptions = {
                maxOutput: this.maxExecOutputSize,
                timeoutMs: this.timeoutMs,
                ldPath: [...executeParameters.ldPath],
                input: executeParameters.stdin,
                customCwd: homeDir,
                appHome: homeDir,
            };

            if (this.useSanitizerEnvHints) {
                execOptions.env = {
                    ASAN_OPTIONS: 'color=always',
                    UBSAN_OPTIONS: 'color=always',
                    MSAN_OPTIONS: 'color=always',
                    LSAN_OPTIONS: 'color=always',
                    ...executeParameters.env,
                };
            } else {
                execOptions.env = {
                    ...executeParameters.env,
                };
            }

            return await this.execBinaryMaybeWrapped(
                executable,
                executeParameters.args as string[],
                execOptions,
                executeParameters,
                homeDir,
            );
        } catch (err: any) {
            if (err.code && err.stderr) {
                return utils.processExecutionResult(err);
            }
            return {
                ...utils.getEmptyExecutionResult(),
                stdout: err.stdout ? utils.parseOutput(err.stdout) : [],
                stderr: err.stderr ? utils.parseOutput(err.stderr) : [],
                code: err.code === undefined ? -1 : err.code,
            };
        }
    }

    protected async execBinaryMaybeWrapped(
        executable: string,
        args: string[],
        execOptions: ExecutionOptions,
        executeParameters: ExecutableExecutionOptions,
        homeDir: string,
    ): Promise<BasicExecutionResult> {
        let runWithHeaptrack: ConfiguredRuntimeTool | undefined;
        let runWithLibSegFault: ConfiguredRuntimeTool | undefined;
        let runWithGoogleBenchmark: ConfiguredRuntimeTool | undefined;
        const lineParseOptions: Set<utils.LineParseOption> = new Set<utils.LineParseOption>();

        const runner = executeParameters.runner;
        // The variables that the user sets are the program's, not the runner's.
        const programOptions: ExecutionOptions & {env: Record<string, string>} = {env: {}};

        if (!execOptions.env) execOptions.env = {};
        execOptions.timeoutSubject = 'execution';

        if (executeParameters.runtimeTools) {
            LocalExecutionEnvironment.setEnvironmentVariablesFromRuntime(
                executeParameters.runtimeTools,
                runner ? programOptions : execOptions,
            );

            for (const runtime of executeParameters.runtimeTools) {
                if (runtime.name === RuntimeToolType.heaptrack) {
                    runWithHeaptrack = runtime;
                } else if (runtime.name === RuntimeToolType.libsegfault) {
                    runWithLibSegFault = runtime;
                } else if (runtime.name === RuntimeToolType.googlebenchmark) {
                    runWithGoogleBenchmark = runtime;
                }
            }
        }

        // Last, so that they win over anything the user passed.
        const runArgs = runWithGoogleBenchmark ? [...args, ...googleBenchmarkArgs] : args;

        if (runWithLibSegFault && !runner) {
            lineParseOptions.add(utils.LineParseOption.AtFileLine);

            const libSegFaultPath = this.environment.ceProps('libSegFaultPath', '/usr/lib');
            const preloadSo = path.join(libSegFaultPath, 'libSegFault.so');
            const tracer = path.join(libSegFaultPath, 'tracer');

            if (execOptions.env.LD_PRELOAD) {
                execOptions.env.LD_PRELOAD = preloadSo + ':' + execOptions.env.LD_PRELOAD;
            } else {
                execOptions.env.LD_PRELOAD = preloadSo;
            }

            execOptions.env.LIBSEGFAULT_TRACER = tracer;

            for (const opt of runWithLibSegFault.options) {
                if (opt.name === 'registers' && opt.value === 'yes') {
                    execOptions.env.LIBSEGFAULT_REGISTERS = '1';
                } else if (opt.name === 'memory' && opt.value === 'yes') {
                    execOptions.env.LIBSEGFAULT_MEMORY = '1';
                }
            }
        }

        // It would follow the runner's memory, not the program's.
        if (runWithHeaptrack && !runner && HeaptrackWrapper.isSupported(this.environment)) {
            lineParseOptions.add(utils.LineParseOption.AtFileLine);

            const wrapper = new HeaptrackWrapper(
                homeDir,
                exec.sandbox,
                exec.execute,
                runWithHeaptrack.options,
                this.environment.ceProps,
                this.sandboxType,
            );
            const execResult: UnprocessedExecResult = await wrapper.exec(executable, runArgs, execOptions);
            const processed = this.processUserExecutableExecutionResult(
                execResult,
                Array.from(lineParseOptions.values()),
            );

            if (executeParameters.runtimeTools) {
                for (const runtime of executeParameters.runtimeTools) {
                    if (runtime.name === RuntimeToolType.heaptrack) {
                        await addHeaptrackResults(processed, homeDir);
                    }
                }
            }
            if (runWithGoogleBenchmark) await addGoogleBenchmarkResults(processed, homeDir);

            return processed;
        }
        // Benchmarks are profiled wherever perf is set up, which is only on the hosts that run them for the site.
        const hostPerf = runWithGoogleBenchmark ? getPerfSettings(this.environment.ceProps) : undefined;
        const perf = hostPerf && perfSettingsForRun(hostPerf, runWithGoogleBenchmark?.options);
        if (hostPerf && !perf) {
            // Sampling another event instead would be cached as the answer to a request for this one.
            return {
                ...utils.getEmptyExecutionResult(),
                stderr: [
                    {
                        text: `This benchmark host doesn't support the requested perf event. Available events: ${hostPerf.sampledEvents.join(', ')}.`,
                    },
                ],
            };
        }
        const annotateTimeoutMs = perf ? recordWithPerf(execOptions, perf, homeDir) : 0;
        let resultsDir = homeDir;
        if (runner) {
            execOptions.env = {...execOptions.env, ...runner.env};
            // The program gets a new directory as its own, as it could write over itself in this one.
            resultsDir = await fs.mkdtemp(path.join(homeDir, 'wasi-'));
        }
        const execResult = await (runner
            ? exec.sandbox(
                  runner.exe,
                  [
                      ...runner.args,
                      ...['--dir', `${path.basename(resultsDir)}::.`],
                      ...Object.entries(programOptions.env).flatMap(([name, value]) => ['--env', `${name}=${value}`]),
                      executable,
                      ...runArgs,
                  ],
                  execOptions,
              )
            : exec.sandbox(executable, runArgs, execOptions));
        const processed = this.processUserExecutableExecutionResult(execResult, Array.from(lineParseOptions.values()));
        if (runWithGoogleBenchmark) await addGoogleBenchmarkResults(processed, resultsDir);
        if (perf) {
            // perf stops a run whose recording gets too big, and when that happens depends on how fast this host is.
            if (execResult.code !== 0) processed.okToCache = false;
            await Promise.all([
                addPerfAnnotation(processed, executable, homeDir, perf, annotateTimeoutMs),
                addPerfCounters(processed, homeDir, perf, annotateTimeoutMs),
            ]);
        }
        return processed;
    }

    processUserExecutableExecutionResult(
        input: UnprocessedExecResult,
        stdErrlineParseOptions: utils.LineParseOptions,
    ): BasicExecutionResult {
        const start = performance.now();
        const stdout = utils.parseOutput(input.stdout, undefined, undefined, []);
        const stderr = utils.parseOutput(input.stderr, undefined, undefined, stdErrlineParseOptions);
        const end = performance.now();
        return {
            ...input,
            stdout,
            stderr,
            processExecutionResultTime: end - start,
        };
    }
}
