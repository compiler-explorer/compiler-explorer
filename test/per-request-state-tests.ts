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
import fsp from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';

import {afterEach, beforeAll, describe, expect, it, vi} from 'vitest';

import {CompilationEnvironment} from '../lib/compilation-env.js';
import {ClojureCompiler} from '../lib/compilers/clojure.js';
import {D8Compiler} from '../lib/compilers/d8.js';
import {Dex2OatCompiler} from '../lib/compilers/dex2oat.js';
import {JavaCompiler} from '../lib/compilers/java.js';
import {PascalWinCompiler} from '../lib/compilers/pascal-win.js';
import {R8Compiler} from '../lib/compilers/r8.js';
import {ScalaCompiler} from '../lib/compilers/scala.js';
import {SpiceCompiler} from '../lib/compilers/spice.js';
import {CompilerInfo} from '../types/compiler.interfaces.js';
import {ParseFiltersAndOutputOptions} from '../types/features/filters.interfaces.js';
import {makeCompilationEnvironment} from './utils.js';

// A compiler object serves every request for its compiler id, and requests interleave across awaits: so anything
// worked out for one request has to stay with that request. Each test sets up two requests on one object, the second
// before the first is finished, and checks the first still gets its own.

const mapFilesRead = vi.hoisted(() => [] as string[]);
vi.mock('../lib/mapfiles/map-file-delphi.js', () => ({
    MapFileReaderDelphi: class {
        constructor(filename: string) {
            mapFilesRead.push(filename);
        }
        run() {}
    },
}));
vi.mock('../lib/pe32-support.js', () => ({
    PELabelReconstructor: class {
        constructor(
            public asmLines: string[],
            _dontLabel: boolean,
            _reader: unknown,
        ) {}
        run() {}
    },
}));

const languages = {
    spice: {id: 'spice'},
    pascal: {id: 'pascal'},
    java: {id: 'java'},
    scala: {id: 'scala'},
    clojure: {id: 'clojure'},
    androidJava: {id: 'android-java'},
};

function compilerInfo(lang: string, exe = 'compiler') {
    return {exe, remote: true, lang, libPath: [], envVars: []} as unknown as CompilerInfo;
}

function isolate(dir: string, name: string) {
    return path.join(path.sep, 'tmp', dir, name);
}

describe('Per-request state on shared compiler objects', () => {
    let env: CompilationEnvironment;

    beforeAll(() => {
        env = makeCompilationEnvironment({languages});
    });

    afterEach(() => {
        vi.restoreAllMocks();
        mapFilesRead.length = 0;
    });

    it('Spice names the IR file after the optimisation level of its own request', () => {
        const compiler = new SpiceCompiler(compilerInfo('spice'), env);
        const filters = {} as ParseFiltersAndOutputOptions;
        const first = isolate('first', 'example.spice');

        compiler.optionsForFilter(filters, isolate('first', 'out.s'), ['-O2']);
        compiler.optionsForFilter(filters, isolate('second', 'out.s'), ['-Os']);

        expect(compiler.getIrOutputFilename(first, filters, undefined, ['build', '-O2'])).toEqual(
            isolate('first', 'example-ir-code-O2.ll'),
        );
        expect(compiler.getIrOutputFilename(first, filters, undefined, ['-Os'])).toEqual(
            isolate('first', 'example-ir-code-O4.ll'),
        );
        expect(compiler.getIrOutputFilename(first, filters, undefined, ['-O3', '-O0'])).toEqual(
            isolate('first', 'example-ir-code.ll'),
        );
    });

    it('Pascal (Windows) reads the map file beside its own output', () => {
        const compiler = new PascalWinCompiler(compilerInfo('pascal', 'pascal.exe') as any, env);
        const firstFilters = {} as ParseFiltersAndOutputOptions;
        const secondFilters = {} as ParseFiltersAndOutputOptions;

        compiler.optionsForFilter(firstFilters, isolate('first', 'prog.exe'));
        compiler.optionsForFilter(secondFilters, isolate('second', 'prog.exe'));
        firstFilters.preProcessBinaryAsmLines!([]);
        secondFilters.preProcessBinaryAsmLines!([]);

        expect(mapFilesRead).toEqual([isolate('first', 'prog.map'), isolate('second', 'prog.map')]);
    });

    it('Java puts its own libraries on the classpath', async () => {
        const compiler = new JavaCompiler(compilerInfo('java'), env);
        vi.spyOn(compiler, 'findLibVersion').mockImplementation(
            lib =>
                ({path: [`/opt/libs/${lib.id}.jar`], liblink: [], staticliblink: [], libpath: [], options: []}) as any,
        );
        const exec = vi.spyOn(compiler, 'exec').mockResolvedValue({
            code: 0,
            stdout: '',
            stderr: '',
            filenameTransform: (f: string) => f,
        } as any);
        const firstInput = isolate('first', 'example.java');
        const firstOptions = compiler.prepareArguments(
            [],
            {},
            {},
            firstInput,
            isolate('first', 'example.class'),
            [{id: 'guava', version: '1'}],
            [],
        );
        compiler.prepareArguments([], {}, {}, isolate('second', 'example.java'), '', [], []);

        await compiler.runCompiler('javac', firstOptions, firstInput, {} as any);

        const args = exec.mock.calls[0][1];
        expect(args.slice(0, 2)).toEqual(['-cp', '/opt/libs/guava.jar']);
        expect(args.at(-1)).toEqual(firstInput);
    });

    it('Java finds the source file itself, not a classpath entry ending in .java', async () => {
        const compiler = new JavaCompiler(compilerInfo('java'), env);
        vi.spyOn(compiler, 'findLibVersion').mockImplementation(
            () => ({path: ['/opt/classes.java'], liblink: [], staticliblink: [], libpath: [], options: []}) as any,
        );
        const exec = vi.spyOn(compiler, 'exec').mockResolvedValue({
            code: 0,
            stdout: '',
            stderr: '',
            filenameTransform: (f: string) => f,
        } as any);
        const input = isolate('first', 'example.java');
        const options = compiler.prepareArguments([], {}, {}, input, '', [{id: 'odd', version: '1'}], []);

        await compiler.runCompiler('javac', options, input, {} as any);

        const args = exec.mock.calls[0][1];
        expect(args.slice(0, 2)).toEqual(['-cp', '/opt/classes.java']);
        expect(args.at(-1)).toEqual(input);
    });

    it('Scala passes its source once and keeps a user option ending in .java', async () => {
        const compiler = new ScalaCompiler(compilerInfo('scala'), env);
        vi.spyOn(compiler, 'findLibVersion').mockImplementation(
            () => ({path: ['/opt/libs/cats.jar'], liblink: [], staticliblink: [], libpath: [], options: []}) as any,
        );
        const exec = vi.spyOn(compiler, 'exec').mockResolvedValue({
            code: 0,
            stdout: '',
            stderr: '',
            filenameTransform: (f: string) => f,
        } as any);
        const input = isolate('first', 'example.scala');
        const options = compiler.prepareArguments(['Helper.java'], {}, {}, input, '', [{id: 'cats', version: '1'}], []);

        await compiler.runCompiler('scalac', options, input, {} as any);

        const args = exec.mock.calls[0][1];
        expect(args).toContain('Helper.java');
        expect(args.filter(arg => arg === input)).toHaveLength(1);
        expect(args.at(-1)).toEqual(input);
    });

    it('Spice reads the IR file each request produced, through generateIR', async () => {
        const compiler = new SpiceCompiler(compilerInfo('spice'), env);
        const root = await fsp.mkdtemp(path.join(os.tmpdir(), 'ce-spice-overlap-'));
        try {
            const requests = [
                {opt: '-O2', file: 'example-ir-code-O2.ll'},
                {opt: '-Os', file: 'example-ir-code-O4.ll'},
            ].map(({opt, file}) => ({opt, input: path.join(root, opt, 'example.spice'), file}));
            for (const {input, file, opt} of requests) {
                await fsp.mkdir(path.dirname(input), {recursive: true});
                await fsp.writeFile(path.join(path.dirname(input), file), `ir for ${opt}`);
            }
            vi.spyOn((compiler as any).llvmIr, 'process').mockImplementation(async (text: any) => ({
                asm: [{text}],
                languageId: 'llvm-ir',
            }));
            const gate = held();
            let started = 0;
            vi.spyOn(compiler, 'runCompiler').mockImplementation(async (_exe, _options, inputFilename) => {
                started++;
                await gate.wait();
                return {code: 0, inputFilename} as any;
            });

            const runs = requests.map(({opt, input}) =>
                compiler.generateIR(input, ['build', opt, input], {} as any, false, {} as ParseFiltersAndOutputOptions),
            );
            await vi.waitFor(() => expect(started).toEqual(2));
            gate.releaseAll();
            const results = await Promise.all(runs);

            expect(results.map(r => r.asm[0].text)).toEqual(['ir for -O2', 'ir for -Os']);
        } finally {
            await fsp.rm(root, {recursive: true, force: true});
        }
    });

    it('Scala, which uses the Java runCompiler, puts libraries on the classpath', () => {
        const compiler = new ScalaCompiler(compilerInfo('scala'), env);
        vi.spyOn(compiler, 'findLibVersion').mockImplementation(
            lib =>
                ({path: [`/opt/libs/${lib.id}.jar`], liblink: [], staticliblink: [], libpath: [], options: []}) as any,
        );

        const options = compiler.prepareArguments(
            [],
            {},
            {},
            isolate('a', 'example.scala'),
            '',
            [{id: 'x', version: '1'}],
            [],
        );

        expect(options.slice(0, 2)).toEqual(['-cp', '/opt/libs/x.jar']);
    });

    it('Clojure, which builds its own command line, keeps the base argument order', () => {
        const compiler = new ClojureCompiler(compilerInfo('clojure'), env);
        vi.spyOn(compiler, 'findLibVersion').mockImplementation(
            lib =>
                ({path: [`/opt/libs/${lib.id}.jar`], liblink: [], staticliblink: [], libpath: [], options: []}) as any,
        );

        const options = compiler.prepareArguments(
            [],
            {},
            {},
            isolate('a', 'example.clj'),
            '',
            [{id: 'x', version: '1'}],
            [],
        );

        expect(options).not.toContain('-cp');
    });

    it('D8 reads its own library paths back from its arguments', () => {
        const compiler = new D8Compiler(compilerInfo('android-java'), env);
        vi.spyOn(compiler, 'findLibVersion').mockImplementation(
            lib =>
                ({path: [`/opt/libs/${lib.id}.jar`], liblink: [], staticliblink: [], libpath: [], options: []}) as any,
        );
        const firstInput = isolate('first', 'example.java');
        const secondInput = isolate('second', 'example.java');
        const firstOptions = compiler.prepareArguments(
            ['--main-dex-rules', 'Keep.java'],
            {},
            {},
            firstInput,
            '',
            [{id: 'guava', version: '1'}],
            [],
        );
        const secondOptions = compiler.prepareArguments(
            ['--main-dex-rules', 'Keep.java'],
            {},
            {},
            secondInput,
            '',
            [],
            [],
        );

        expect(D8Compiler.getLibPathsFromOptions(firstOptions, firstInput)).toEqual(['/opt/libs/guava.jar']);
        expect(D8Compiler.getLibPathsFromOptions(secondOptions, secondInput)).toEqual([]);
        expect(D8Compiler.getClasspathArgument(['/a.jar', '/b.jar'])).toEqual(['-cp', '/a.jar:/b.jar']);
    });

    it('dex2oat decides full output from the options of each request', async () => {
        const compiler = new Dex2OatCompiler(compilerInfo('android-java', 'dex2oat'), env);
        const oatdump = fs.readFileSync('test/android/java/oatdump.asm', 'utf-8');
        const filters = compiler.getDefaultFilters();

        const [full, parsed] = await Promise.all([
            compiler.processAsm({asm: [{text: oatdump}]}, filters, [compiler.fullOutputFlag]),
            compiler.processAsm({asm: [{text: oatdump}]}, filters, []),
        ]);

        expect(full.asm).toEqual([{text: oatdump, source: null}]);
        expect(parsed.asm.length).toBeGreaterThan(1);
    });

    it('dex2oat honours full output chosen as an override', async () => {
        const compiler = new Dex2OatCompiler(compilerInfo('android-java', 'dex2oat'), env);
        const oatdump = fs.readFileSync('test/android/java/oatdump.asm', 'utf-8');

        // Overrides reach the compiler's own options, not the user's.
        const result = {asm: [{text: oatdump}], compilationOptions: [compiler.fullOutputFlag, 'Example.java']};
        const processed = await compiler.processAsm(result, compiler.getDefaultFilters(), []);

        expect(processed.asm).toEqual([{text: oatdump, source: null}]);
    });

    it('dex2oat leaves --full-output given to D8 alone', () => {
        const compiler = new Dex2OatCompiler(compilerInfo('android-java', 'dex2oat'), env);

        expect(compiler.wantsFullOutput(['--d8-flags', compiler.fullOutputFlag, 'Example.java'])).toBe(false);
        expect(compiler.wantsFullOutput(['--d8-flags', '-g', compiler.fullOutputFlag])).toBe(true);
    });

    function libVersions(compiler: {findLibVersion: unknown}) {
        vi.spyOn(compiler as any, 'findLibVersion').mockImplementation(
            (lib: any) =>
                ({path: [`/opt/libs/${lib.id}.jar`], liblink: [], staticliblink: [], libpath: [], options: []}) as any,
        );
    }

    // Holds each call until released, so two requests can be in flight on one compiler at once.
    function held() {
        const releases: (() => void)[] = [];
        const wait = () =>
            new Promise<void>(resolve => {
                releases.push(resolve);
            });
        const releaseAll = () => {
            for (const release of releases.splice(0)) release();
        };
        return {wait, releaseAll};
    }

    it('D8 hands each request its own libraries as the javac classpath', async () => {
        const d8 = new D8Compiler(compilerInfo('android-java'), env);
        const java = new JavaCompiler(compilerInfo('java'), env);
        libVersions(d8);
        vi.spyOn(env, 'findCompiler').mockReturnValue(java);
        const gate = held();
        const javacOptions: string[][] = [];
        vi.spyOn(java, 'runCompiler').mockImplementation(async (_exe, options) => {
            javacOptions.push(options);
            await gate.wait();
            return {code: 1} as any;
        });

        // As in doCompilation, both requests' arguments are prepared before either compiler runs.
        const prepared = ['guava', 'okio'].map(lib => {
            const input = isolate(lib, 'example.java');
            return {input, options: d8.prepareArguments([], {}, {}, input, '', [{id: lib, version: '1'}], [])};
        });
        const runs = prepared.map(({input, options}) => d8.runCompiler('d8', options, input, {} as any));
        await vi.waitFor(() => expect(javacOptions).toHaveLength(2));
        gate.releaseAll();
        await Promise.all(runs);

        const classpathOf = (options: string[]) => options[options.indexOf('-cp') + 1];
        expect(javacOptions.map(classpathOf)).toEqual(['/opt/libs/guava.jar', '/opt/libs/okio.jar']);
    });

    it('R8 hands each request its own libraries as --lib', async () => {
        const r8 = new R8Compiler(compilerInfo('android-java'), env);
        const java = new JavaCompiler(compilerInfo('java'), env);
        libVersions(r8);
        vi.spyOn(env, 'findCompiler').mockReturnValue(java);
        vi.spyOn(java, 'runCompiler').mockResolvedValue({code: 0} as any);
        const gate = held();
        const r8Args: string[][] = [];
        const r8Dirs: string[] = [];
        vi.spyOn(r8, 'exec').mockImplementation(async (_exe, args, execOptions) => {
            r8Args.push(args);
            r8Dirs.push(path.basename(execOptions.customCwd!));
            await gate.wait();
            return {code: 0, stdout: '', stderr: '', filenameTransform: (f: string) => f} as any;
        });
        const root = await fsp.mkdtemp(path.join(os.tmpdir(), 'ce-r8-overlap-'));
        try {
            const inputs = ['guava', 'okio'].map(lib => path.join(root, lib, 'example.java'));
            for (const input of inputs) await fsp.mkdir(path.dirname(input), {recursive: true});
            const prepared = inputs.map((input, i) => ({
                input,
                options: r8.prepareArguments([], {}, {}, input, '', [{id: ['guava', 'okio'][i], version: '1'}], []),
            }));
            const runs = prepared.map(({input, options}) => r8.runCompiler('r8', options, input, {} as any));
            await vi.waitFor(() => expect(r8Args).toHaveLength(2));
            gate.releaseAll();
            await Promise.all(runs);
        } finally {
            await fsp.rm(root, {recursive: true, force: true});
        }

        const libsOf = (args: string[]) => args.flatMap((a, i) => (a === '--lib' ? [args[i + 1]] : []));
        // The two runs reach R8 in either order; each must carry the library of its own directory.
        expect(r8Args.map(libsOf)).toEqual(r8Dirs.map(dir => [`/opt/libs/${dir}.jar`]));
    });

    it('dex2oat passes each request its own libraries on to D8', async () => {
        const dex2oat = new Dex2OatCompiler(compilerInfo('android-java', 'dex2oat'), env);
        const d8 = new D8Compiler(compilerInfo('android-java'), env);
        libVersions(dex2oat);
        libVersions(d8);
        vi.spyOn(env, 'findCompiler').mockReturnValue(d8);
        const gate = held();
        const d8Options: string[][] = [];
        vi.spyOn(d8, 'runCompiler').mockImplementation(async (_exe, options) => {
            d8Options.push(options);
            await gate.wait();
            return {code: 1} as any;
        });

        const prepared = ['guava', 'okio'].map(lib => {
            const input = isolate(lib, 'example.java');
            return {input, options: dex2oat.prepareArguments([], {}, {}, input, '', [{id: lib, version: '1'}], [])};
        });
        const runs = prepared.map(({input, options}) => dex2oat.runCompiler('dex2oat', options, input, {} as any));
        await vi.waitFor(() => expect(d8Options).toHaveLength(2));
        gate.releaseAll();
        await Promise.all(runs);

        expect(d8Options[0].at(-1)).toEqual('/opt/libs/guava.jar');
        expect(d8Options[1].at(-1)).toEqual('/opt/libs/okio.jar');
    });
});
