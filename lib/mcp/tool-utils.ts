// Copyright (c) 2027, Compiler Explorer Authors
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

import {z} from 'zod';

import type {CompilerInfo} from '../../types/compiler.interfaces.js';
import type {LanguageKey} from '../../types/languages.interfaces.js';
import type {BaseCompiler} from '../base-compiler.js';
import type {ApiHandler} from '../handlers/api.js';

export const toolsSchema = z.array(
    z.object({
        id: z.string().describe('Tool ID from list_tools (e.g. "clangtidytrunk").'),
        args: z.string().optional().describe('Command-line arguments for the tool (e.g. "--checks=bugprone-*")'),
        stdin: z
            .string()
            .optional()
            .describe('Standard input for the tool, if `takesStdin` in list_tools says it reads any.'),
    }),
);

export type ToolRequest = z.infer<typeof toolsSchema>[number];

/** The tools this compiler can run. One that only a compiler on another server has comes as just its id. */
export function toolsOfCompiler(apiHandler: ApiHandler, info: CompilerInfo) {
    // For a compiler on another server this is an array.
    const ids = Array.isArray(info.tools) ? info.tools : Object.keys(info.tools);
    const known = new Map(apiHandler.getToolsAsArray(info.lang as LanguageKey).map(tool => [tool.id, tool]));
    return ids.map((id): Partial<ReturnType<ApiHandler['getToolsAsArray']>[number]> & {id: string} => ({
        ...known.get(id),
        id,
    }));
}

/** The error to report if this compiler can't run one of the tools, or a project build can't. */
export function checkTools(
    apiHandler: ApiHandler,
    compiler: BaseCompiler,
    tools: ToolRequest[],
    forProject: boolean,
): string | undefined {
    if (tools.length === 0) return undefined;
    const info = compiler.getInfo();
    const available = toolsOfCompiler(apiHandler, info);
    for (const {id, stdin} of tools) {
        const tool = available.find(tool => tool.id === id);
        if (!tool) return `Compiler "${info.id}" has no tool "${id}". Call list_tools to see the ones it has.`;
        if (stdin && tool.allowStdin === false) return `Tool "${id}" doesn't read standard input.`;
        if (forProject && tool.type === 'independent') {
            return `Tool "${id}" runs on a single source file, so it can't be used on a project. Use it with compile.`;
        }
    }
    return undefined;
}
