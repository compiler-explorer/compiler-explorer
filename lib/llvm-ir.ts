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

import {isString} from '../shared/common-utils.js';
import type {IRResultLine, ParsedAsmResult} from '../types/asmresult/asmresult.interfaces.js';
import {LLVMIrBackendOptions} from '../types/compilation/ir.interfaces.js';
import {ParseFiltersAndOutputOptions} from '../types/features/filters.interfaces.js';
import {LLVMIRDemangler} from './demangler/llvm.js';
import {PropertyGetter} from './properties.interfaces.js';
import * as utils from './utils.js';

type MetaNode = {
    [key: string]: string | number | undefined;
    metaId: string;
    metaType?: string;
    file?: string;
    filename?: string;
    line?: number;
    column?: number;
    scope?: string;
    inlinedAt?: string;
};

export class LlvmIrParser {
    private readonly maxIrLines: number;
    private readonly debugReference: RegExp;
    private readonly moduleStart: RegExp;
    private readonly metaNodeRe: RegExp;
    private readonly debugMetaNodeLine: RegExp;
    private readonly otherMetaDirective: RegExp;
    private readonly namedMetaDirective: RegExp;
    private readonly metaNodeOptionsRe: RegExp;
    private readonly llvmDebugIntrinsicLine: RegExp;
    private readonly llvmDebugRecordLine: RegExp;
    private readonly llvmDebugAnnotation: RegExp;
    private readonly otherMetadataAnnotation: RegExp;
    private readonly attributeAnnotation: RegExp;
    private readonly attributeDirective: RegExp;
    private readonly moduleMetadata: RegExp;
    private readonly functionAttrs: RegExp;
    private readonly commentOnly: RegExp;
    private readonly commentAtEOL: RegExp;
    private readonly declareLine: RegExp;
    private readonly libraryFunctionDefine: RegExp;

    constructor(
        compilerProps: PropertyGetter,
        private readonly createIrDemangler: () => LLVMIRDemangler,
    ) {
        this.maxIrLines = 5000;
        if (compilerProps) {
            this.maxIrLines = compilerProps('maxLinesOfAsm', this.maxIrLines);
        }

        this.debugReference = /!dbg (!\d+)/;
        this.moduleStart = /^; ModuleID = /;
        this.metaNodeRe = /^(!\d+) = (?:distinct )?!DI([A-Za-z]+)\((.*)\)/;
        // Anchored to a line start so IR embedded as a string in assembly (e.g. clang's
        // -fsycl/-foffload `.llvm.offloading` section) isn't mistaken for IR output.
        this.debugMetaNodeLine = /^!\d+ = (?:distinct )?!DI/m;
        this.otherMetaDirective = /^(!\d+) = (?:distinct )?!{.*}/;
        this.namedMetaDirective = /^(![.A-Z_a-z-]+) = (?:distinct )?!{.*}/;
        this.metaNodeOptionsRe = /(\w+): (!?\d+|\w+|""|"(?:[^"]|\\")*[^\\]")/gi;

        this.llvmDebugIntrinsicLine = /^\s*(tail\s)?call void @llvm\.dbg\..*$/;
        this.llvmDebugRecordLine = /^\s*#dbg_.*$/;
        this.llvmDebugAnnotation = /,? !dbg !\d+/;
        this.otherMetadataAnnotation = /,? !(?!dbg)[\w.]+ (!\d+)/;
        this.attributeAnnotation = /,? #\d+(?= )/;
        this.attributeDirective = /^attributes #\d+ = { .+ }$/;
        this.functionAttrs = /^; Function Attrs: .+$/;
        this.moduleMetadata = /^((source_filename|target datalayout|target triple) = ".+"|; ModuleID = '.+')$/;
        this.commentOnly = /^\s*;.*$/;

        // Issue #5923: make sure the comment mark `;` is outside quotes
        this.commentAtEOL = /\s*;(?=(?:[^"]|"[^"]*")*$).*$/;

        // External function declarations (issue #6319)
        this.declareLine = /^declare\s+/;

        // Julia foreign-pointer thunks: auto-generated dispatch wrappers of the form @jfptr_<name>_<id>.
        // These are not user code and clutter the IR view. See: #6320
        // TODO: consider making this list configurable per compiler/language to support
        // other runtimes that generate similar boilerplate (e.g. C++ vtable thunks, Rust shims).
        this.libraryFunctionDefine = /^define\s+.*@jfptr_/;
    }

    // Returns undefined when the scope chain has no file information.
    private findFilename(debugInfo: Record<string, MetaNode>, scope: string): string | undefined {
        const node = debugInfo[scope];
        if (!node) return undefined;
        if (node.filename) return node.filename;
        if (node.file) return this.findFilename(debugInfo, node.file);
        if (node.scope) return this.findFilename(debugInfo, node.scope);
        return undefined;
    }

    private isUserSourceFile(filename: string): boolean {
        return /.*<stdin>|^-$|example\.[^/]+$|<source>/.test(filename);
    }

    // Null for the user's source, and also when the scope has no file information.
    getFileName(debugInfo: Record<string, MetaNode>, scope: string): string | null {
        const filename = this.findFilename(debugInfo, scope);
        return filename === undefined || this.isUserSourceFile(filename) ? null : filename;
    }

    getSourceLineNumber(debugInfo: Record<string, MetaNode>, scope: string): number | null {
        if (!debugInfo[scope]) {
            return null;
        }
        if (debugInfo[scope].line) {
            return Number(debugInfo[scope].line);
        }
        if (debugInfo[scope].scope) {
            return this.getSourceLineNumber(debugInfo, debugInfo[scope].scope!);
        }
        return null;
    }

    // An inlined instruction's location is in the callee. When the callee is outside the user's
    // source (a library header, or Julia's `*` from int.jl), the call site it was inlined at is
    // the user-visible line, so follow `inlinedAt` until a location in the user's source.
    findUserSourceLocation(debugInfo: Record<string, MetaNode>, scope: string): string {
        const visited = new Set<string>();
        let location: string | undefined = scope;
        while (location && !visited.has(location)) {
            const filename = this.findFilename(debugInfo, location);
            if (filename !== undefined && this.isUserSourceFile(filename)) return location;
            visited.add(location);
            location = debugInfo[location]?.inlinedAt;
        }
        return scope;
    }

    getSourceColumn(debugInfo: Record<string, MetaNode>, scope: string): number | undefined {
        if (!debugInfo[scope]) {
            return;
        }
        if (debugInfo[scope].column) {
            return Number(debugInfo[scope].column);
        }
        if (debugInfo[scope].scope) {
            return this.getSourceColumn(debugInfo, debugInfo[scope].scope!);
        }
    }

    parseMetaNode(line: string): MetaNode | null {
        // Metadata Nodes
        // See: https://llvm.org/docs/LangRef.html#metadata
        const match = line.match(this.metaNodeRe);
        if (!match) {
            return null;
        }
        const metaNode: MetaNode = {
            metaId: match[1],
            metaType: match[2],
        };

        let keyValuePair;
        while ((keyValuePair = this.metaNodeOptionsRe.exec(match[3]))) {
            const key = keyValuePair[1];
            let val = keyValuePair[2];
            // Remove "" from string
            if (isString(val) && val[0] === '"') {
                val = val.substring(1, val.length - 1);
            }
            metaNode[key] = val;
        }

        return metaNode;
    }

    async processIr(ir: string, options: LLVMIrBackendOptions) {
        const result: IRResultLine[] = [];
        const irLines = utils.splitLines(ir);
        // Each module numbers its metadata from !0, and some compilers print several modules one
        // after another (Julia prints one per method), so a !dbg reference resolves in its own module.
        let debugInfo: Record<string, MetaNode> = {};
        const lineDebugInfo = new Map<IRResultLine, Record<string, MetaNode>>();
        // Set to true initially to prevent any leading newlines as a result of filtering
        let prevLineEmpty = true;

        const filters: RegExp[] = [];
        const lineFilters: RegExp[] = [];

        if (options.filterDebugInfo) {
            filters.push(this.llvmDebugIntrinsicLine, this.llvmDebugRecordLine);
            lineFilters.push(this.llvmDebugAnnotation);
        }
        if (options.filterIRMetadata) {
            filters.push(this.moduleMetadata, this.metaNodeRe, this.otherMetaDirective, this.namedMetaDirective);
            lineFilters.push(this.otherMetadataAnnotation);
        }
        if (options.filterAttributes) {
            filters.push(this.attributeDirective, this.functionAttrs);
            lineFilters.push(this.attributeAnnotation);
        }
        if (options.filterComments) {
            filters.push(this.commentOnly);
            lineFilters.push(this.commentAtEOL);
        }
        if (options.filterDeclarations) {
            filters.push(this.declareLine);
        }

        let inFilteredFunctionBody = false;
        for (const line of irLines) {
            // Block-level filtering for library function thunks (e.g. @jfptr_* in Julia)
            if (options.filterLibraryFunctions) {
                if (!inFilteredFunctionBody && this.libraryFunctionDefine.test(line)) {
                    inFilteredFunctionBody = true;
                }
                if (inFilteredFunctionBody) {
                    if (line.trim() === '}') {
                        inFilteredFunctionBody = false;
                    }
                    continue;
                }
            }
            if (line.trim().length === 0) {
                // Avoid multiple successive empty lines.
                if (!prevLineEmpty) {
                    result.push({text: ''});
                }
                prevLineEmpty = true;
            } else {
                let newLine = line;

                while (true) {
                    const temp = newLine;
                    for (const re of lineFilters) {
                        newLine = newLine.replace(re, '');
                    }
                    if (newLine === temp) {
                        break;
                    }
                }

                const resultLine: IRResultLine = {
                    text: newLine,
                };

                if (this.moduleStart.test(line)) {
                    debugInfo = {};
                }

                // Non-Meta IR line. Metadata is attached to it using "!dbg !123"
                const debugReferenceMatch = line.match(this.debugReference);
                if (debugReferenceMatch) {
                    resultLine.scope = debugReferenceMatch[1];
                    lineDebugInfo.set(resultLine, debugInfo);
                }

                const metaNode = this.parseMetaNode(line);
                if (metaNode) {
                    debugInfo[metaNode.metaId] = metaNode;
                }

                // Filtering a full line
                if (filters.some(re => line.match(re))) {
                    continue;
                }

                result.push(resultLine);
                prevLineEmpty = false;
            }
        }

        if (result.length >= this.maxIrLines) {
            result.length = this.maxIrLines + 1;
            result[this.maxIrLines] = {text: '[truncated; too many lines]'};
        }

        for (const line of result) {
            const moduleDebugInfo = lineDebugInfo.get(line);
            if (!line.scope || !moduleDebugInfo) continue;
            const location = this.findUserSourceLocation(moduleDebugInfo, line.scope);
            line.source = {
                file: this.getFileName(moduleDebugInfo, location),
                line: this.getSourceLineNumber(moduleDebugInfo, location),
                column: this.getSourceColumn(moduleDebugInfo, location),
            };
        }

        const irDemangler = options.demangle ? this.createIrDemangler() : undefined;
        if (irDemangler?.canDemangle()) {
            const demangled = await irDemangler.process({asm: result});
            return {
                asm: demangled.asm,
                languageId: 'llvm-ir',
            };
        }
        return {
            asm: result,
            languageId: 'llvm-ir',
        };
    }

    async processFromFilters(ir: string, filters: ParseFiltersAndOutputOptions): Promise<ParsedAsmResult> {
        if (isString(ir)) {
            return await this.processIr(ir, {
                filterDebugInfo: !!filters.debugCalls,
                filterIRMetadata: !!filters.directives,
                filterAttributes: false,
                filterComments: !!filters.commentOnly,
                filterDeclarations: false,
                filterLibraryFunctions: false,
                demangle: !!filters.demangle,
                // discard value names is handled earlier
            });
        }
        return {
            asm: [],
        };
    }

    async process(ir: string, irOptions: LLVMIrBackendOptions) {
        return await this.processIr(ir, irOptions);
    }

    isLlvmIr(code: string) {
        return code.includes('@llvm') && code.includes('!dbg') && this.debugMetaNodeLine.test(code);
    }
}
