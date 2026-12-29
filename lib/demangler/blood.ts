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

import _ from 'underscore';

import type {ParsedAsmResult} from '../../types/asmresult/asmresult.interfaces.js';
import type {DemanglerExecutionOptions} from '../../types/compilation/compilation.interfaces.js';
import {SymbolStore} from '../symbol-store.js';
import {BaseDemangler} from './base.js';

/** The package name given to programs that don't bring their own manifest. */
export const bloodPackageName = 'example';

const symbolsInTextRe = /blood\$[\w.$]+?\$[\da-f]{32}\b/g;
const symbolRe = /^blood\$(?<name>.+)\$(?<hash>[\da-f]{32})$/;
const instanceRe = /_(?<short>[\da-f]{8})[\da-f]{32,}$/;

/**
 * `blood$<package>_<path>$<hash>`, or `blood$std.<path>$<hash>` for the standard library. Closures and instances of a
 * generic function add a hash of their own to the path. The start of that one is kept, as it's all that tells two
 * instances of the same function apart.
 */
export function demangleBloodSymbol(symbol: string): string {
    const name = symbol.match(symbolRe)?.groups?.name;
    if (!name) return symbol;
    const packagePrefix = `${bloodPackageName}_`;
    const path = name.startsWith(packagePrefix) ? name.slice(packagePrefix.length) : name;
    return path.replace(instanceRe, '_$<short>');
}

/** Blood has no demangler program, so this one needs no executable. */
export class BloodDemangler extends BaseDemangler {
    static get key() {
        return 'blood';
    }

    public override canDemangle() {
        return true;
    }

    public override async process(
        result: ParsedAsmResult,
        execOptions?: DemanglerExecutionOptions,
    ): Promise<ParsedAsmResult> {
        this.result = result;
        this.symbolstore ??= new SymbolStore();
        this.collectLabels();
        // A call to a function that was filtered out, as the library's are, has no label.
        for (const {text} of result.asm) {
            for (const [symbol] of text.matchAll(symbolsInTextRe)) {
                if (!this.symbolstore.contains(symbol)) this.othersymbols.add(symbol);
            }
        }
        const symbols = [...this.symbolstore.listSymbols(), ...this.othersymbols.listSymbols()];
        const uses = _.countBy(symbols, demangleBloodSymbol);
        for (const symbol of symbols) {
            const name = demangleBloodSymbol(symbol);
            const hash = symbol.match(symbolRe)?.groups?.hash;
            // The program's main has the same name as the C one that starts it.
            this.addTranslation(symbol, hash && uses[name] > 1 ? `${name}_${hash.slice(0, 8)}` : name);
        }
        return this.applyTranslations(execOptions?.identifierChar);
    }
}
