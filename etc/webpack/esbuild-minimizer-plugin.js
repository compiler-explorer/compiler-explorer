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

import {transform} from 'esbuild';

const JS_ASSET_RE = /\.[cm]?js(\?.*)?$/i;
const CSS_ASSET_RE = /\.css(\?.*)?$/i;

export class EsbuildMinimizerPlugin {
    constructor(options = {}) {
        this.target = options.target ?? 'es2022';
        this.cssTarget = options.cssTarget ?? ['chrome120', 'edge120', 'firefox117', 'safari17.2'];
        this.css = options.css ?? true;
        this.concurrency = options.concurrency ?? 8;
    }

    apply(compiler) {
        const pluginName = 'EsbuildMinimizerPlugin';
        const {Compilation, sources} = compiler.webpack;
        const {RawSource, SourceMapSource} = sources;

        compiler.hooks.compilation.tap(pluginName, compilation => {
            compilation.hooks.processAssets.tapPromise(
                {
                    name: pluginName,
                    stage: Compilation.PROCESS_ASSETS_STAGE_OPTIMIZE_SIZE,
                    additionalAssets: true,
                },
                async assets => {
                    const useSourceMap = Boolean(compiler.options.devtool);
                    const queue = [];

                    for (const name of Object.keys(assets)) {
                        const asset = compilation.getAsset(name);
                        if (!asset || asset.info?.minimized) continue;

                        if (JS_ASSET_RE.test(name)) {
                            queue.push({name, asset, loader: 'js'});
                        } else if (this.css && CSS_ASSET_RE.test(name)) {
                            queue.push({name, asset, loader: 'css'});
                        }
                    }

                    if (queue.length === 0) return;

                    let cursor = 0;
                    const worker = async () => {
                        while (cursor < queue.length) {
                            const item = queue[cursor++];
                            const {name, asset, loader} = item;
                            const {source, map} = asset.source.sourceAndMap();
                            const inputCode = typeof source === 'string' ? source : source.toString('utf8');

                            const result = await transform(inputCode, {
                                loader,
                                minify: true,
                                target: loader === 'css' ? this.cssTarget : this.target,
                                sourcemap: useSourceMap ? 'external' : false,
                                sourcefile: name,
                                legalComments: 'none',
                                logOverride: {'suspicious-boolean-not': 'silent'},
                            });

                            for (const warning of result.warnings) {
                                compilation.warnings.push(
                                    new compiler.webpack.WebpackError(`${name}: ${warning.text}`),
                                );
                            }

                            const nextSource =
                                useSourceMap && result.map
                                    ? new SourceMapSource(
                                          result.code,
                                          name,
                                          JSON.parse(result.map),
                                          inputCode,
                                          map ?? undefined,
                                          true,
                                      )
                                    : new RawSource(result.code);

                            compilation.updateAsset(name, nextSource, {
                                ...asset.info,
                                minimized: true,
                            });
                        }
                    };

                    const workers = Array.from({length: Math.min(this.concurrency, queue.length)}, () => worker());
                    await Promise.all(workers);
                },
            );
        });
    }
}
