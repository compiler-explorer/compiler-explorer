// TypeScript 7 has no JavaScript compiler API, so ts-loader cannot drive it. Type checking is `npm run ts-check`'s job;
// all webpack needs is the types stripped, which esbuild does a file at a time. tsconfig.frontend.json sets
// isolatedModules so that tsc rejects anything a per-file transform would get wrong.
//
// TODO(#9737): this is a stopgap. Go back to ts-loader (v10, built on TypeScript 7.1's native API) once it and
// TypeScript 7.1 are stable, and delete this file.

import {transform} from 'esbuild';

export default function (source) {
    const callback = this.async();
    const {target} = this.getOptions();
    transform(source, {
        loader: 'ts',
        format: 'esm',
        target,
        // Must match useDefineForClassFields in tsconfig.frontend.json; esbuild would otherwise infer it from `target`.
        tsconfigRaw: {compilerOptions: {target, useDefineForClassFields: false}},
        sourcemap: 'external',
        sourcefile: this.resourcePath,
        sourcesContent: true,
    }).then(
        result => {
            for (const warning of result.warnings) {
                const line = warning.location ? `:${warning.location.line}` : '';
                this.emitWarning(new Error(`${this.resourcePath}${line}: ${warning.text}`));
            }
            callback(null, result.code, result.map);
        },
        err => callback(err),
    );
}
