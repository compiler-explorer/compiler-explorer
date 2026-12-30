// Copyright (c) 2025, Compiler Explorer Authors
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

import path from 'node:path';

import {AsmResultSource} from '../../types/asmresult/asmresult.interfaces.js';
import * as utils from '../utils.js';

export type SourceHandlerContext = {
    files: Record<number, string>;
    dontMaskFilenames: boolean;
};

export type SourceLinePatterns = {
    source6502Dbg: RegExp;
    source6502DbgEnd: RegExp;
    stdInLooking: RegExp;
};

// STAB debugging format constants
// See: http://www.math.utah.edu/docs/info/stabs_11.html#SEC48
const STAB_N_SLINE = 68; // Source line: maps line numbers to addresses
const STAB_N_SO = 100; // Source file: marks beginning of source file debugging info
const STAB_N_SOL = 132; // Included file: tracks #included files

export class SourceLineHandler {
    private readonly sourceTag: RegExp;
    private readonly sourceD2Tag: RegExp;
    private readonly sourceCVTag: RegExp;
    private readonly source6502Dbg: RegExp;
    private readonly source6502DbgEnd: RegExp;
    private readonly sourceStab: RegExp;
    private readonly stdInLooking: RegExp;
    // `file:line[:column]`; lazy, so a colon in the path (C:\...) stays in the file
    private readonly inlinedAtFrame = /^(.*?):(\d+)(?::(\d+))?$/;

    constructor(patterns: Partial<SourceLinePatterns> = {}) {
        this.sourceTag = /^\s*\.loc\s+(\d+)\s+(\d+)\s+(.*)/;
        this.sourceD2Tag = /^\s*\.d2line\s+(\d+),?\s*(\d*).*/;
        this.sourceCVTag = /^\s*\.cv_loc\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+).*/;
        this.source6502Dbg = patterns.source6502Dbg ?? /^\s*\.dbg\s+line,\s*"([^"]+)",\s*(\d+)/;
        this.source6502DbgEnd = patterns.source6502DbgEnd ?? /^\s*\.dbg\s+line[^,]/;
        this.sourceStab = /^\s*\.stabn\s+(\d+),0,(\d+),.*/;
        this.stdInLooking = patterns.stdInLooking ?? /<stdin>|^-$|example\.[^/]+$|<source>/;
    }

    protected createSource(
        file: string,
        line: number,
        context: SourceHandlerContext,
        column?: number,
    ): AsmResultSource {
        const isMainSource = this.stdInLooking.test(file);
        const source: AsmResultSource = context.dontMaskFilenames
            ? {
                  file,
                  line,
                  mainsource: isMainSource,
              }
            : {
                  file: isMainSource ? null : file,
                  line,
              };

        if (column !== undefined && !Number.isNaN(column) && column !== 0) {
            source.column = column;
        }

        return source;
    }

    // A path from the .file table. Clang names the headers of a multi-file program relative to the directory it ran
    // in (`.file 6 "helper.h"`), while libraries, the compiler's own headers and Julia's Base have absolute paths.
    private isUserFile(file: string): boolean {
        return this.stdInLooking.test(file) || utils.isProgramFile(file) || !path.win32.isAbsolute(file);
    }

    // A call site names its file without the directory the .file table joins to it: `promotion.jl` is
    // `.file 3 "/cefs/.../share/julia/base" "promotion.jl"`, so it can't be judged by its name alone.
    private resolveCallSiteFile(name: string, files: Record<number, string>): string | undefined {
        const paths = Object.values(files);
        if (paths.includes(name)) return name;
        const matches = new Set(paths.filter(file => file.endsWith(`/${name}`)));
        if (matches.size === 1) return matches.values().next().value;
        return this.stdInLooking.test(name) ? name : undefined;
    }

    // LLVM's verbose asm follows the `.loc` of inlined code with the call sites it was inlined at, innermost first:
    //   .loc 2 89 1 prologue_end # int.jl:89:1 @[ /app/example.jl:2 ]
    // The comment character varies by target (`#`, `//`, `@`), so this keys on the ` @[ ` separators only.
    private findUserCallSite(
        locOperands: string,
        files: Record<number, string>,
    ): {file: string; line: number; column?: number} | undefined {
        for (const frame of locOperands.split(' @[ ').slice(1)) {
            const match = frame.replace(/[\s\]]+$/, '').match(this.inlinedAtFrame);
            if (!match) continue;
            const file = this.resolveCallSiteFile(match[1], files);
            if (file !== undefined && this.isUserFile(file)) {
                return {
                    file,
                    line: Number.parseInt(match[2], 10),
                    column: match[3] ? Number.parseInt(match[3], 10) : undefined,
                };
            }
        }
        return undefined;
    }

    handleSourceTag(line: string, context: SourceHandlerContext): AsmResultSource | null {
        const match = line.match(this.sourceTag);
        if (!match) return null;

        const file = context.files[Number.parseInt(match[1], 10)];
        if (!file) return null;

        // Code inlined from outside the user's program is shown at the call site it was inlined at, as the IR view
        // does, which is the line the user wrote.
        if (!this.isUserFile(file)) {
            const callSite = this.findUserCallSite(match[3], context.files);
            if (callSite) {
                return this.createSource(utils.maskRootdir(callSite.file), callSite.line, context, callSite.column);
            }
        }

        return this.createSource(
            utils.maskRootdir(file),
            Number.parseInt(match[2], 10),
            context,
            Number.parseInt(match[3], 10),
        );
    }

    handleD2Tag(line: string): AsmResultSource | null {
        const match = line.match(this.sourceD2Tag);
        if (!match) return null;

        return {
            file: null,
            line: Number.parseInt(match[1], 10),
        };
    }

    handleCVTag(line: string, context: SourceHandlerContext): AsmResultSource | null {
        const match = line.match(this.sourceCVTag);
        if (!match) return null;

        const sourceLine = Number.parseInt(match[3], 10);
        const file = utils.maskRootdir(context.files[Number.parseInt(match[2], 10)]);

        return this.createSource(file, sourceLine, context, Number.parseInt(match[4], 10));
    }

    handle6502Debug(line: string, context: SourceHandlerContext): AsmResultSource | null {
        if (this.source6502DbgEnd.test(line)) {
            return null;
        }

        const match = line.match(this.source6502Dbg);
        if (!match) return null;

        const file = utils.maskRootdir(match[1]);
        const sourceLine = Number.parseInt(match[2], 10);

        return this.createSource(file, sourceLine, context);
    }

    handleStabs(line: string): AsmResultSource | null | undefined {
        const match = line.match(this.sourceStab);
        if (!match) return undefined;

        // cf http://www.math.utah.edu/docs/info/stabs_11.html#SEC48
        switch (Number.parseInt(match[1], 10)) {
            case STAB_N_SLINE:
                return {file: null, line: Number.parseInt(match[2], 10)};
            case STAB_N_SO:
            case STAB_N_SOL:
                return null;
            default:
                return undefined;
        }
    }

    /**
     * Whether the line is one of the source-location directives this handler consumes,
     * rather than something the compiler was asked to assemble.
     */
    isSourceLocationDirective(line: string): boolean {
        return (
            this.sourceTag.test(line) ||
            this.sourceD2Tag.test(line) ||
            this.sourceCVTag.test(line) ||
            this.source6502Dbg.test(line) ||
            this.source6502DbgEnd.test(line) ||
            this.sourceStab.test(line)
        );
    }

    processSourceLine(
        line: string,
        context: SourceHandlerContext,
    ): {
        source: AsmResultSource | null | undefined;
        resetPrevLabel: boolean;
    } {
        // Try each source handler in order
        const handlers: Array<() => AsmResultSource | null> = [
            () => this.handleSourceTag(line, context),
            () => this.handleD2Tag(line),
            () => this.handleCVTag(line, context),
            () => this.handle6502Debug(line, context),
        ];

        for (const handler of handlers) {
            const source = handler();
            if (source) {
                return {source, resetPrevLabel: false};
            }
        }

        if (this.source6502DbgEnd.test(line)) {
            return {source: null, resetPrevLabel: false};
        }

        // Special handling for stabs
        const stabResult = this.handleStabs(line);
        if (stabResult !== undefined) {
            const stabMatch = line.match(this.sourceStab);
            const resetPrevLabel =
                stabResult === null && (stabMatch?.[1] === String(STAB_N_SOL) || stabMatch?.[1] === String(STAB_N_SO));
            return {source: stabResult, resetPrevLabel};
        }

        return {source: undefined, resetPrevLabel: false};
    }
}
