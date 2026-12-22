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

import {createHash} from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

import CopyWebpackPlugin from 'copy-webpack-plugin';
import CssMinimizerPlugin from 'css-minimizer-webpack-plugin';
import MiniCssExtractPlugin from 'mini-css-extract-plugin';
import MonacoEditorWebpackPlugin from 'monaco-editor-webpack-plugin';
import TerserPlugin from 'terser-webpack-plugin';
import Webpack from 'webpack';
import {WebpackManifestPlugin} from 'webpack-manifest-plugin';

const __dirname = path.resolve(path.dirname(fileURLToPath(import.meta.url)));
const isDev = process.env.NODE_ENV !== 'production';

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

// monaco-editor-webpack-plugin computes a worker's [contenthash] from its tiny entry stub, not from the bundle webpack
// builds from it, so toolchain changes alter the worker's bytes without altering its name. The CDN requires a name to
// always map to the same bytes, so fold the versions of everything that shapes the bundle into the name.
const workerBuildPackages = [
    'monaco-editor',
    'monaco-editor-webpack-plugin',
    'terser',
    'terser-webpack-plugin',
    'webpack',
];
function installedVersion(pkg: string): string {
    return JSON.parse(fs.readFileSync(path.resolve(__dirname, 'node_modules', pkg, 'package.json'), 'utf8')).version;
}
const workerBuildSalt = createHash('sha256')
    .update(
        workerBuildPackages.map(pkg => `${pkg}@${installedVersion(pkg)}`).join('\n'),
    )
    .digest('hex')
    .slice(0, 8);

const plugins: Webpack.WebpackPluginInstance[] = [
    new MonacoEditorWebpackPlugin({
        languages: [
            'cpp',
            'go',
            'pascal',
            'perl',
            'python',
            'rust',
            'swift',
            'java',
            'julia',
            'kotlin',
            'scala',
            'ruby',
            'csharp',
            'fsharp',
            'vb',
            'dart',
            'typescript',
            'solidity',
            'scheme',
            'objective-c',
            'elixir',
            'clojure',
            'coffee',
            'lua',
            'xml',
        ],
        filename: isDev ? '[name].worker.js' : `[name].worker.${workerBuildSalt}.[contenthash].js`,
    }),
    new MiniCssExtractPlugin({
        filename: isDev ? '[name].css' : '[name].[contenthash].css',
    }),
    new WebpackManifestPlugin({
        fileName: path.resolve(manifestPath, 'manifest.json'),
        publicPath: '',
    }),
    new Webpack.DefinePlugin({
        'window.PRODUCTION': JSON.stringify(!isDev),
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
    },
    output: {
        filename: isDev ? '[name].js' : '[name].[contenthash].js',
        path: staticPath,
    },
    cache: {
        type: 'filesystem',
        buildDependencies: {
            config: [
                fileURLToPath(import.meta.url),
                // Depend on the package.json to force a recache if something changes:
                // this is only because something in Monaco upsets the cache if its version changes
                path.resolve(__dirname, 'package.json'),
            ],
        },
    },
    resolve: {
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
                vendors: {
                    test: /[/\\]node_modules[/\\]/,
                    name: 'vendor',
                    chunks: 'all',
                    priority: -10,
                },
            },
        },
        moduleIds: 'deterministic',
        minimizer: [
            new CssMinimizerPlugin(),
            new TerserPlugin({
                parallel: true,
                terserOptions: {
                    ecma: 5,
                    sourceMap: true,
                },
            }),
        ],
    },
    parallelism: parallelism,
    module: {
        rules: [
            {
                test: /\.s?css$/,
                use: [
                    {
                        loader: MiniCssExtractPlugin.loader,
                        options: {
                            publicPath: './',
                        },
                    },
                    'css-loader',
                    {
                        loader: 'sass-loader',
                        options: {
                            sassOptions: {
                                fatalDeprecations: ['import'],
                            },
                        },
                    },
                    {
                        loader: path.resolve(__dirname, 'etc/webpack/replace-golden-layout-imports.js'),
                    },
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
