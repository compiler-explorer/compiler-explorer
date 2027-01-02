// Copyright (c) 2023, Compiler Explorer Authors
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

import type {CompilerInfo} from '../../types/compiler.interfaces.js';
import type {InstructionSet} from '../../types/instructionsets.js';
import {BeamCFGParser} from './cfg-parsers/beam.js';
import {DexCFGParser} from './cfg-parsers/dex.js';
import {GolangCFGParser} from './cfg-parsers/golang.js';
import {HookCFGParser} from './cfg-parsers/hook.js';
import {IccCFGParser} from './cfg-parsers/icc.js';
import {AssemblyLine, BaseCFGParser, ClangCFGParser, Edge, getParserByKey, Node} from './cfg-parsers/index.js';
import {JavaCFGParser} from './cfg-parsers/java.js';
import {MicroPythonCFGParser} from './cfg-parsers/mpy.js';
import {OatCFGParser} from './cfg-parsers/oat.js';
import {PerlCFGParser} from './cfg-parsers/perl.js';
import {PtxCFGParser} from './cfg-parsers/ptx.js';
import {PythonCFGParser} from './cfg-parsers/python.js';
import {SassCFGParser} from './cfg-parsers/sass.js';
import {SpirvCFGParser} from './cfg-parsers/spirv.js';
import {BaseInstructionSetInfo} from './instruction-sets/base.js';
import {GolangInstructionSetInfo} from './instruction-sets/golang.js';
import {getInstructionSetByKey} from './instruction-sets/index.js';

// TODO(jeremy-rifkin):
// I've done some work to split out the compiler / instruction set logic
// We'll want to do some work to fill in information for instruction sets and other compilers
// A good comparison https://godbolt.org/z/8EvqoWhYo
// MSVC especially is a little weird, LLVM is also a much different structure than normal asm

// Many compilers built on LLVM don't say so in their version, e.g. flang, Intel's ifx and icx, nvc++ and zig cc, but
// they all label blocks the way LLVM does
function isLLVMBased({compilerType, version}: CompilerInfo, asm: AssemblyLine[]) {
    return (
        ClangCFGParser.hasBlockLabels(asm) ||
        version.includes('clang') ||
        version.includes('LLVM') ||
        version.includes('rustc') ||
        compilerType === 'spice' ||
        compilerType === 'swift' ||
        compilerType === 'zig' ||
        compilerType === 'ispc' ||
        compilerType === 'lean' ||
        compilerType === 'mojo' ||
        compilerType === 'snowball'
    );
}

// Bytecodes and intermediate languages look the same whichever compiler they come from
const parsersByInstructionSet: Partial<Record<InstructionSet, new (info: BaseInstructionSetInfo) => BaseCFGParser>> = {
    beam: BeamCFGParser,
    dex: DexCFGParser,
    hook: HookCFGParser,
    java: JavaCFGParser,
    mpy: MicroPythonCFGParser,
    perl: PerlCFGParser,
    ptx: PtxCFGParser,
    python: PythonCFGParser,
    sass: SassCFGParser,
    spirv: SpirvCFGParser,
};

function getParserForInstructionSet({instructionSet}: CompilerInfo, asmArr: AssemblyLine[]) {
    // ptxas takes PTX, but what it gives is SASS
    if (instructionSet === 'ptx' && !PtxCFGParser.isPtx(asmArr)) return SassCFGParser;
    return instructionSet ? parsersByInstructionSet[instructionSet] : undefined;
}

export type CFG = {
    nodes: Node[];
    edges: Edge[];
};

export async function generateStructure(compilerInfo: CompilerInfo, asmArr: AssemblyLine[], isLlvmIr: boolean) {
    // figure out what we're working with
    const isa = isLlvmIr ? 'llvm' : compilerInfo.instructionSet;
    const compilerGroup = isLlvmIr ? 'llvm' : isLLVMBased(compilerInfo, asmArr) ? 'clang' : compilerInfo.group;
    const instructionSet = new (getInstructionSetByKey(isa ?? 'base'))();

    // dex2oat is a special case because it can output different instruction
    // sets. Create an OAT parser instead of searching by ISA.
    let parser: BaseCFGParser;
    const bytecodeParser = isLlvmIr ? undefined : getParserForInstructionSet(compilerInfo, asmArr);
    if (bytecodeParser) parser = new bytecodeParser(instructionSet);
    else if (compilerGroup?.includes('dex2oat')) parser = new OatCFGParser(instructionSet);
    else if (compilerGroup?.startsWith('vc')) parser = new (getParserByKey('vc'))(instructionSet);
    else if (compilerInfo.compilerType === 'golang' && GolangCFGParser.isGcAssembly(asmArr))
        parser = new GolangCFGParser(new GolangInstructionSetInfo(isa));
    else if (IccCFGParser.hasBlockLabels(asmArr)) parser = new IccCFGParser(instructionSet);
    else parser = new (getParserByKey(compilerGroup))(instructionSet);

    const code = parser.filterData(asmArr);
    const functions = parser.splitToFunctions(code);
    const result: Record<string, CFG> = {};
    for (const fn of functions) {
        result[parser.getFnName(code, fn)] = parser.generateFunctionCfg(code, fn);
    }

    return result;
}
