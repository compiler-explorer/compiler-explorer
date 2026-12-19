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

export type ServerCapability = 'canExecute' | 'supportsGccDump' | 'supportsOptOutput';

export interface ServerCapabilities {
    defaultCompilerId: string;
    compilerCount: number;
    supportsGccDump: boolean;
    supportsOptOutput: boolean;
    canExecute: boolean;
}

interface LanguageApiEntry {
    id: string;
    defaultCompiler?: string;
}

interface CompilerApiEntry {
    id: string;
    name?: string;
    supportsExecute?: boolean;
    supportsGccDump?: boolean;
    supportsOptOutput?: boolean;
}

let cachedCapabilities: ServerCapabilities | undefined;

/**
 * Probe the running Compiler Explorer instance once per spec to discover what
 * the local default C++ compiler and host environment actually support.
 */
export function getServerCapabilities(): Cypress.Chainable<ServerCapabilities> {
    if (cachedCapabilities) {
        return cy.wrap(cachedCapabilities, {log: false});
    }

    return cy
        .request<LanguageApiEntry[]>({
            url: '/api/languages?fields=id,defaultCompiler',
            headers: {Accept: 'application/json'},
            log: false,
        })
        .then(langRes => {
            const cpp = langRes.body.find(l => l.id === 'c++');
            return cy
                .request<CompilerApiEntry[]>({
                    url: '/api/compilers/c++?fields=id,name,supportsExecute,supportsGccDump,supportsOptOutput',
                    headers: {Accept: 'application/json'},
                    log: false,
                })
                .then(compRes => {
                    const compilers = compRes.body;
                    const defaultCompiler = compilers.find(c => c.id === cpp?.defaultCompiler) ?? compilers[0];
                    const defaultCompilerId = defaultCompiler?.id ?? 'gdefault';
                    const supportsGccDump = Boolean(defaultCompiler?.supportsGccDump);
                    const supportsOptOutput = Boolean(defaultCompiler?.supportsOptOutput);

                    if (!defaultCompiler?.supportsExecute) {
                        cachedCapabilities = {
                            defaultCompilerId,
                            compilerCount: compilers.length,
                            supportsGccDump,
                            supportsOptOutput,
                            canExecute: false,
                        };
                        return cy.wrap(cachedCapabilities, {log: false});
                    }

                    return cy
                        .request<{didExecute?: boolean; execResult?: {didExecute?: boolean}}>({
                            method: 'POST',
                            url: `/api/compiler/${encodeURIComponent(defaultCompilerId)}/compile`,
                            headers: {Accept: 'application/json'},
                            body: {
                                source: 'int main() { return 0; }',
                                compiler: defaultCompilerId,
                                options: {
                                    userArguments: '',
                                    executeParameters: {args: [], stdin: '', runtimeTools: []},
                                    compilerOptions: {executorRequest: true, skipAsm: true},
                                    filters: {execute: true},
                                    tools: [],
                                    libraries: [],
                                },
                                lang: 'c++',
                            },
                            failOnStatusCode: false,
                            log: false,
                        })
                        .then(execRes => {
                            const canExecute =
                                execRes.status === 200 &&
                                Boolean(execRes.body?.didExecute || execRes.body?.execResult?.didExecute);
                            cachedCapabilities = {
                                defaultCompilerId,
                                compilerCount: compilers.length,
                                supportsGccDump,
                                supportsOptOutput,
                                canExecute,
                            };
                            return cachedCapabilities;
                        });
                });
        });
}

/**
 * Skip the current Mocha test or suite when the target CE instance does not
 * advertise or support the required capability (e.g. GCC Tree/RTL dumps on
 * macOS Apple Clang, or native execution on hosts without an executor).
 */
export function requireCapability(
    context: Mocha.Context,
    capability: ServerCapability,
    reason: string,
): Cypress.Chainable<ServerCapabilities> {
    return getServerCapabilities().then(caps => {
        if (!caps[capability]) {
            cy.log(`Skipping: ${reason}`);
            context.skip();
        }
        return caps;
    });
}
