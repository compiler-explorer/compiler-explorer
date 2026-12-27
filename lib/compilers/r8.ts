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

import type {PreliminaryCompilerInfo} from '../../types/compiler.interfaces.js';
import {SimpleOutputFilenameCompiler} from '../base-compiler.js';
import {CompilationEnvironment} from '../compilation-env.js';
import * as utils from '../utils.js';
import {D8Compiler} from './d8.js';

export class R8Compiler extends D8Compiler implements SimpleOutputFilenameCompiler {
    static override get key() {
        return 'android-r8';
    }

    kotlinLibPath: string;

    constructor(compilerInfo: PreliminaryCompilerInfo, env: CompilationEnvironment) {
        super({...compilerInfo}, env);
        this.kotlinLibPath = this.compilerProps<string>(`group.${this.compiler.group}.kotlinLibPath`);
    }

    protected override async getMainClassArguments(libPaths: string[], dirPath: string): Promise<string[]> {
        return [
            'com.android.tools.r8.R8',
            ...(await this.getProguardConfigArguments(dirPath)),
            ...this.getR8LibArguments(libPaths),
        ];
    }

    protected override getJvmArguments(): string[] {
        return ['-Dcom.android.tools.r8.enableKeepAnnotations=1'];
    }

    getR8LibArguments(libPaths: string[]): string[] {
        const libArgs: string[] = [];
        for (const libPath of libPaths) {
            libArgs.push('--lib', libPath);
        }
        if (this.lang.id === 'android-kotlin') {
            libArgs.push(
                '--lib',
                this.kotlinLibPath + '/kotlin-stdlib.jar',
                '--lib',
                this.kotlinLibPath + '/annotations-13.0.jar',
            );
        }
        return libArgs;
    }

    async getProguardConfigArguments(dir: string): Promise<string[]> {
        const proguardCfgArgs: string[] = [];
        const proguardCfgPath = `${dir}/proguard.cfg`;
        if (await utils.fileExists(proguardCfgPath)) {
            proguardCfgArgs.push('--pg-conf', proguardCfgPath);
        }
        return proguardCfgArgs;
    }
}
