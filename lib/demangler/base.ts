// Copyright (c) 2018, Compiler Explorer Authors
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

import type {ParsedAsmResult} from '../../types/asmresult/asmresult.interfaces.js';
import type {DemanglerExecutionOptions, ExecutionOptions} from '../../types/compilation/compilation.interfaces.js';
import type {UnprocessedExecResult} from '../../types/execution/execution.interfaces.js';
import {unwrap} from '../assert.js';
import {BaseCompiler} from '../base-compiler.js';
import {logger} from '../logger.js';
import {AsmRegex} from '../parsers/asmregex.js';
import {SymbolStore} from '../symbol-store.js';
import * as utils from '../utils.js';
import {PrefixTree} from './prefix-tree.js';

export class BaseDemangler extends AsmRegex {
    readonly demanglerExe: string;
    readonly demanglerArguments: string[];
    symbolstore: SymbolStore | null;
    othersymbols: SymbolStore;
    result: ParsedAsmResult;
    input: string[];
    readonly includeMetadata: boolean;
    readonly compiler: BaseCompiler;

    readonly jumpDef = /(j\w+|b|bl|blx)\s+([$_a-z][\w$.@]*|"[$_a-z][\w$.@]*")/i;
    readonly callDef = /callq?\s+([$._a-z][\w$.@]*|"[$._a-z][\w$.@]*")/i;
    readonly callPtrDef1 = /callq?.*ptr\s\[[a-z]*\s\+\s([$._a-z][\w$.@]*|"[$._a-z][\w$.@]*")]/i;
    readonly callPtrDef2 = /callq?\s+([$*._a-z][\w$.@]*|"[$*._a-z][\w$.@]*")/i;
    readonly callPtrDef3 = /callq?.*\[qword ptr\s([$._a-z][\w$.@]*|"[$._a-z][\w$.@]*").*]/i;
    readonly callPtrDef4 = /callq?.*qword\sptr\s\[[a-z]*\s\+\s([$._a-z][\w$.@]*|"[$._a-z][\w$.@]*")\+?\d?]/i;

    // symbols in a mov or lea command starting with an underscore
    readonly movUnderscoreDef = /mov.*[\s:](_[\w$.@]*|"[\w$.@]*")/i;
    readonly leaUnderscoreDef = /lea.*[\s:](_[\w$.@]*)/i;
    readonly quadUnderscoreDef = /\.quad\s*(_[\w$.@]*|"[\w$.@]*")/i;
    readonly ptrOffset = /\bptr\s*\[.+\b(_[\w$.@]*|"[\w$.@]*")\s*]/i;

    // Itanium (`_Z...`) and Rust v0 (`_R...`) symbols used as operands of any instruction, e.g. the relocation operators
    // of AArch64 (`:got:_ZN2ns3fooE`), RISC-V (`%got_pcrel_hi(_ZN2ns3fooE)`), PowerPC (`_ZN2ns3fooE@toc@ha`) or MIPS
    readonly instructionLine = /^\s*[a-z]/i;
    readonly mangledOperandDef = /(?<![\w$.@])(_Z[\w$.@]*|_R[A-Z][\w$.@]*)/g;

    // E.g., ".entry _Z6squarePii("
    // E.g., ".func  (.param .b32 func_retval0) bar("
    readonly ptxFuncDef = /\.(entry|func)\s+(?:\([^)]*\)\s*)?([$.A-Z_a-z][\w$.]*)\(/;
    // E.g., ".const .attribute(.managed) .align 4 .v4 .u32 myvar"
    // E.g., ".global .texref mytex"
    readonly ptxVarDef =
        /^\.(global|const)\s+(?:\.(tex|sampler|surf)ref\s+)?(?:\.attribute\([^)]*\)\s+)?(?:\.align\s+\d+\s+)?(?:\.v\d+\s+)?(?:\.[a-z]\d+\s+)?([$.A-Z_a-z][\w$.]*)/;

    // E.g., the "@PLT" of "_Z3fooi@PLT". It isn't part of the name, and llvm-cxxfilt before LLVM 9 rejects names with one.
    readonly relocationSuffix = /(?<=^_+Z[^@]*)@.*/;

    constructor(demanglerExe: string, compiler: BaseCompiler, demanglerArguments: string[] = []) {
        super();

        this.demanglerExe = demanglerExe;
        this.demanglerArguments = demanglerArguments;
        this.symbolstore = null;
        this.othersymbols = new SymbolStore();
        this.result = {
            asm: [],
        };
        this.input = [];
        this.includeMetadata = true;
        this.compiler = compiler;
    }

    public canDemangle() {
        return !!this.demanglerExe;
    }

    protected demangleLabelDefinitions(
        labelDefinitions: Record<string, number> | undefined,
        translations: [string, string][],
    ) {
        if (!labelDefinitions) return;

        for (const [oldValue, newValue] of translations) {
            const value = labelDefinitions[oldValue];
            if (value && oldValue !== newValue) {
                labelDefinitions[newValue] = value;
                delete labelDefinitions[oldValue];
            }
        }
    }

    protected collectLabels() {
        const symbolMatchers = [
            // this.ptrOffset needs to be checked before the jmp test since the jumpDef regex doesn't match the mangled
            // symbol in `qword ptr [rip + _Z...]` and instead matches the `qword`
            this.ptrOffset,
            this.jumpDef,
            this.callPtrDef4,
            this.callPtrDef3,
            this.callPtrDef2,
            this.callPtrDef1,
            this.callDef,
            this.movUnderscoreDef,
            this.leaUnderscoreDef,
            this.quadUnderscoreDef,
            this.ptxFuncDef,
            this.ptxVarDef,
        ];
        for (const {text: line, labels} of this.result.asm) {
            if (!line) continue;

            if (labels) {
                for (const label of labels) {
                    if (label.target !== undefined) {
                        unwrap(this.symbolstore).add(label.target);
                        this.othersymbols.add(label.name);
                    } else {
                        unwrap(this.symbolstore).add(label.name);
                    }
                }
            }

            const labelMatch = line.match(this.labelDef);
            if (labelMatch) unwrap(this.symbolstore).add(labelMatch[labelMatch.length - 1]);

            for (const reToMatch of symbolMatchers) {
                const matches = line.match(reToMatch);
                if (matches) {
                    this.othersymbols.add(matches[matches.length - 1]);
                    break;
                }
            }

            // Most lines have no mangled name, and a plain search is much cheaper than the regexes.
            const mayHaveMangledName = line.includes('_Z') || line.includes('_R');
            if (!labelMatch && mayHaveMangledName && this.instructionLine.test(line)) {
                for (const [, symbol] of line.matchAll(this.mangledOperandDef)) this.othersymbols.add(symbol);
            }
        }

        this.othersymbols.exclude(unwrap(this.symbolstore));
    }

    protected getInput() {
        this.input = [];
        this.input = this.input.concat(unwrap(this.symbolstore).listSymbols());
        this.input = this.input.concat(this.othersymbols.listSymbols());

        return this.input.map(symbol => symbol.replace(this.relocationSuffix, '')).join('\n');
    }

    protected getMetadata(symbol: string): {ident: RegExp; description: string}[] {
        return [];
    }

    protected addTranslation(symbol: string, translation: string) {
        if (this.includeMetadata) {
            translation += this.getMetadata(symbol)
                .map(meta => ` [${meta.description}]`)
                .join(',');
        }

        if (unwrap(this.symbolstore).contains(symbol)) {
            unwrap(this.symbolstore).add(symbol, translation);
        } else {
            this.othersymbols.add(symbol, translation);
        }
    }

    protected processOutput(output: UnprocessedExecResult) {
        if (output.stdout.length === 0 && output.stderr.length > 0) {
            logger.error(`Error executing demangler ${this.demanglerExe}`, output);
            return;
        }

        const lines = utils.splitLines(output.stdout);
        if (lines.length > this.input.length) {
            logger.error(`Demangler output issue ${lines.length} > ${this.input.length}`, this.input, output);
            throw new Error('Internal issue in demangler');
        }
        for (let i = 0; i < lines.length; ++i) {
            const suffix = this.input[i].match(this.relocationSuffix)?.[0] ?? '';
            this.addTranslation(this.input[i], lines[i] + suffix);
        }
    }

    protected applyTranslations(identifierChar?: RegExp) {
        const translations = this.getTranslations();
        if (translations.length > 0) {
            const tree = new PrefixTree(translations, identifierChar);
            const translationsDict = Object.fromEntries(translations);
            for (const asm of this.result.asm) {
                const {newText, mapRanges, mapNames} = tree.replaceAll(asm.text);
                asm.text = newText;
                // We try to represent in labels.ranges the exact modifications done by replaceAll,
                // but replaceAll sometimes modifies substrings not recognized as labels :(
                if (asm.labels) {
                    for (const label of asm.labels) {
                        if (mapRanges[label.range.startCol])
                            label.range = mapRanges[label.range.startCol][label.range.endCol] || label.range;
                        label.name = mapNames[label.name] || label.name;
                        if (label.target !== undefined) {
                            label.target = translationsDict[label.target] || label.target;
                        }
                    }
                }
            }

            this.demangleLabelDefinitions(this.result.labelDefinitions, translations);
        }
        return this.result;
    }

    protected execDemangler(options: ExecutionOptions) {
        options.maxOutput = -1;

        return this.compiler.exec(this.demanglerExe, this.demanglerArguments, options);
    }

    public async process(result: ParsedAsmResult, execOptions?: DemanglerExecutionOptions): Promise<ParsedAsmResult> {
        const options = execOptions || {};
        this.result = result;

        if (!this.symbolstore) {
            this.symbolstore = new SymbolStore();
        }

        if (options.overrideSymbols) {
            for (const symbol of options.overrideSymbols) {
                this.symbolstore.add(symbol);
            }
        } else {
            this.collectLabels();
        }

        options.input = this.getInput();

        if (options.input === '') {
            return this.result;
        }

        this.processOutput(await this.execDemangler(options));
        if (options.skipTranslation) {
            return this.result;
        }
        return this.applyTranslations(options.identifierChar);
    }

    public getTranslations() {
        return [...unwrap(this.symbolstore).listTranslations(), ...this.othersymbols.listTranslations()].filter(
            elem => elem[0] !== elem[1],
        );
    }
}
