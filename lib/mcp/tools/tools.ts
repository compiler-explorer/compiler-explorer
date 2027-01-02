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

import type {McpServer} from '@modelcontextprotocol/sdk/server/mcp.js';
import {z} from 'zod';

import type {ApiHandler} from '../../handlers/api.js';
import type {CompileHandler} from '../../handlers/compile.js';
import {toolsOfCompiler} from '../tool-utils.js';
import {resolveCompiler, toolError} from './compile.js';

export function registerToolsTool(server: McpServer, compileHandler: CompileHandler, apiHandler: ApiHandler): void {
    server.tool(
        'list_tools',
        'List the tools, such as clang-tidy, include-what-you-use, llvm-mca and readelf, which compile and ' +
            'build_project can run with a compiler (their `tools` option). Those that are `compileOnly` ' +
            "can't be used with build_project. llvm-mca and OSACA read the compiler's assembly output, so only work with " +
            'compile. Tools for object files, such as readelf, need filters.binary or filters.binaryObject with ' +
            'compile, and work with build_project as it is, since it always makes a binary.',
        {
            language: z.string().describe('Language ID (e.g. "c++", "rust")'),
            compiler: z
                .string()
                .optional()
                .describe(
                    "Compiler ID from list_compilers, as each compiler has its own tools. If omitted, uses the language's " +
                        '`defaultCompiler` from list_languages.',
                ),
        },
        {
            title: 'List tools',
            readOnlyHint: true,
            destructiveHint: false,
            openWorldHint: false,
        },
        async ({language, compiler: compilerId}) => {
            const resolved = resolveCompiler(compileHandler, apiHandler, language, compilerId);
            if (!resolved.ok) return toolError(resolved.errorText);
            const tools = toolsOfCompiler(apiHandler, resolved.compiler.getInfo()).map(tool => ({
                id: tool.id,
                name: tool.name,
                takesStdin: tool.allowStdin,
                ...(tool.allowStdin && tool.stdinHint && {stdinHint: tool.stdinHint}),
                ...(tool.type === 'independent' && {compileOnly: true}),
                ...(tool.argChoices && {argChoices: tool.argChoices}),
            }));
            return {
                content: [{type: 'text', text: JSON.stringify({compiler: resolved.id, tools}, null, 2)}],
            };
        },
    );
}
