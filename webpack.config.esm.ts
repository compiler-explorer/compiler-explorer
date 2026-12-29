// Copyright (c) 2020, Compiler Explorer Authors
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
import os from 'node:os';
import path from 'node:path';

import CopyWebpackPlugin from 'copy-webpack-plugin';
import MiniCssExtractPlugin from 'mini-css-extract-plugin';
import Webpack from 'webpack';
import {WebpackManifestPlugin} from 'webpack-manifest-plugin';

import {EsbuildMinimizerPlugin} from './etc/webpack/esbuild-minimizer-plugin.js';

const __dirname = import.meta.dirname;
const isDev = process.env.NODE_ENV !== 'production';
const isCI = Boolean(process.env.CI);

function log(message: string) {
    console.log('webpack: ', message);
}

log(`compiling for ${isDev ? 'development' : 'production'}.`);
// Memory limits us in most cases, so restrict parallelism to keep us in a sane amount of RAM
const parallelism = Math.floor(os.totalmem() / (4 * 1024 * 1024 * 1024)) + 1;
log(`Limiting parallelism to ${parallelism}`);

const manifestPath = path.resolve(__dirname, 'out', 'dist');
const staticPath = path.resolve(__dirname, 'out', 'webpack', 'static');
const hasGit = fs.existsSync(path.resolve(__dirname, '.git'));

const plugins: Webpack.WebpackPluginInstance[] = [
    new MiniCssExtractPlugin({
        filename: isDev ? '[name].css' : '[name].[contenthash].css',
        chunkFilename: isDev ? '[name].css' : '[name].[contenthash].css',
    }),
    new WebpackManifestPlugin({
        fileName: path.resolve(manifestPath, 'manifest.json'),
        publicPath: '',
    }),
    new Webpack.DefinePlugin({
        'window.PRODUCTION': JSON.stringify(!isDev),
        __SENTRY_DEBUG__: JSON.stringify(false),
        __SENTRY_TRACING__: JSON.stringify(false),
        __RRWEB_EXCLUDE_IFRAME__: JSON.stringify(true),
        __RRWEB_EXCLUDE_SHADOW_DOM__: JSON.stringify(true),
        __SENTRY_EXCLUDE_REPLAY_WORKER__: JSON.stringify(true),
    }),
    new CopyWebpackPlugin({
        patterns: [{from: './public', to: staticPath}],
    }),
];

if (isDev) {
    plugins.push(new Webpack.HotModuleReplacementPlugin());
}

export default {
    mode: isDev ? 'development' : 'production',
    entry: {
        main: './static/main.ts',
        noscript: './static/noscript.ts',
        'editor.worker': {
            import: 'monaco-editor/editor/editor.worker',
            runtime: false,
            chunkLoading: false,
        },
        'ts.worker': {
            import: 'monaco-editor/languages/features/typescript/ts.worker',
            runtime: false,
            chunkLoading: false,
        },
    },
    output: {
        filename: isDev ? '[name].js' : '[name].[contenthash].js',
        chunkFilename: isDev ? '[name].chunk.js' : '[name].[contenthash].js',
        path: staticPath,
        allowOutside: [manifestPath],
    },
    cache: isCI
        ? false
        : {
              type: 'filesystem',
              buildDependencies: {
                  config: [
                      import.meta.filename,
                      // Depend on the package.json to force a recache if something changes:
                      // this is only because something in Monaco upsets the cache if its version changes
                      path.resolve(__dirname, 'package.json'),
                  ],
              },
          },
    resolve: {
        tsconfig: path.resolve(__dirname, 'tsconfig.frontend.json'),
        alias: {
            'monaco-editor$': 'monaco-editor/editor/editor.api',
            // monaco-vim still imports Monaco through pre-0.56 deep paths, which the package's "exports" map no longer
            // allows. Map exactly those requests onto the supported subpaths, and remove these two aliases (and their
            // copies in vitest.config.ts) once monaco-vim ships https://github.com/brijeshb42/monaco-vim/pull/172.
            'monaco-editor/esm/vs/editor/editor.api$': 'monaco-editor/editor/editor.api',
            'monaco-editor/esm/vs/editor/common/commands/shiftCommand$':
                'monaco-editor/editor/common/commands/shiftCommand',
            // The package's "browser" export is a UMD bundle with its own copy of monaco-editor inlined, which
            // is out of step with ours. The exports map blocks deep imports, hence the absolute path.
            'monaco-vim$': path.resolve(__dirname, 'node_modules/monaco-vim/dist/index.mjs'),
            // Monaco's internal workers.js side-effect-imports all 64 editor features; keep only createWebWorker.
            'monaco-editor/esm/vs/internal/common/workers.js$': path.resolve(
                __dirname,
                'etc/webpack/monaco-workers-shim.js',
            ),
            'monaco-editor/internal/common/workers.js$': path.resolve(
                __dirname,
                'etc/webpack/monaco-workers-shim.js',
            ),
        },
        fallback: {
            path: 'path-browserify',
        },
        modules: ['./static', './node_modules'],
        extensions: ['.ts', '.js'],
        extensionAlias: {
            '.js': ['.ts', '.js'],
            '.mjs': ['.mts', '.mjs'],
        },
    },
    stats: 'normal',
    devtool: 'source-map',
    optimization: {
        runtimeChunk: 'single',
        splitChunks: {
            cacheGroups: {
                monaco: {
                    test: /[/\\]node_modules[/\\]monaco-editor[/\\]/,
                    name: 'monaco',
                    chunks: chunk => chunk.name === 'main',
                    priority: 0,
                    enforce: true,
                },
                vendors: {
                    test: /[/\\]node_modules[/\\]|fontawesome-subset\.css$/,
                    name: 'vendor',
                    chunks: chunk => chunk.name === 'main' || chunk.name === 'noscript',
                    priority: -10,
                },
                default: {
                    minChunks: 2,
                    priority: -20,
                    reuseExistingChunk: true,
                    // Keep standalone per-theme CSS chunks and the batched themes-all chunk self-contained.
                    test: module => module.type !== 'css/mini-extract',
                },
            },
        },
        moduleIds: 'deterministic',
        minimizer: [
            new EsbuildMinimizerPlugin({
                target: 'es2022',
                cssTarget: ['chrome120', 'edge120', 'firefox117', 'safari17.2'],
                css: true,
                concurrency: Math.min(parallelism, 8),
            }),
        ],
    },
    parallelism: parallelism,
    module: {
        rules: [
            {
                test: /\.css$/,
                exclude: /fontawesome-subset\.css$/,
                use: [
                    {
                        loader: MiniCssExtractPlugin.loader,
                        options: {
                            publicPath: './',
                        },
                    },
                    'css-loader',
                ],
            },
            {
                test: /fontawesome-subset\.css$/,
                use: [
                    {
                        loader: MiniCssExtractPlugin.loader,
                        options: {
                            publicPath: './',
                        },
                    },
                    'css-loader',
                    path.resolve(__dirname, 'etc/webpack/fontawesome-subset-loader.js'),
                ],
            },
            {
                test: /\.(png|woff|woff2|eot|ttf|svg)$/,
                type: 'asset',
                parser: {dataUrlCondition: {maxSize: 8192}},
            },
            {
                test: /\.pug$/,
                loader: path.resolve(__dirname, 'etc/webpack/parsed-pug-loader.js'),
                options: {
                    useGit: hasGit,
                },
            },
            {
                test: /\.ts$/,
                loader: path.resolve(__dirname, 'etc/webpack/esbuild-ts-loader.js'),
                // Stopgap until ts-loader supports TypeScript 7: see #9737.
                // Keep in step with "target" in tsconfig.frontend.json.
                options: {target: 'es2022'},
            },
            {
                test: /\.js$/,
                loader: 'source-map-loader',
            },
            {
                // monaco-vim's ESM build imports monaco-editor internals without file extensions, which strict .mjs
                // resolution rejects.
                test: /monaco-vim[/\\]dist[/\\]index\.mjs$/,
                resolve: {fullySpecified: false},
            },
            {
                // Each Monaco language feature with a worker has a fallback, `new Worker(new URL(...))`, for when
                // MonacoEnvironment can't create one. Ours always can, through the MonacoEditorWebpackPlugin's
                // getWorkerUrl, but webpack would still build the fallback as a worker entry of its own, and the
                // 'vendor' cacheGroup would then put that worker's dependencies (for TypeScript, the whole compiler)
                // into the bundle every page loads.
                test: /monaco-editor[/\\]esm[/\\]vs[/\\]languages[/\\]features[/\\][^/\\]+[/\\]workerManager\.js$/,
                parser: {worker: false, url: false},
            },
        ],
    },
    plugins: plugins,
} satisfies Webpack.Configuration;
