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

import {CAPABILITY_MODE_ENV_VAR, CAPABILITY_MODE_EXPOSE_KEY, parseExposedCapabilityMode} from './capability-policy.js';

export type ServerCapability = 'canExecute' | 'supportsGccDump' | 'supportsOptOutput';

export interface ServerCapabilities {
    defaultCompilerId: string;
    compilerCount: number;
    supportsGccDump: boolean;
    supportsOptOutput: boolean;
    canExecute: boolean;
    canExecuteDetail?: string;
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

interface ExecuteProbeResponse {
    code?: number;
    didExecute?: boolean;
    execResult?: {
        code?: number;
        didExecute?: boolean;
    };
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
                            canExecuteDetail: `compiler '${defaultCompilerId}' advertises supportsExecute=false`,
                        };
                        return cy.wrap(cachedCapabilities, {log: false});
                    }

                    return cy
                        .request<ExecuteProbeResponse>({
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
                            const didExecute = Boolean(
                                execRes.body?.didExecute || execRes.body?.execResult?.didExecute,
                            );
                            const canExecute = execRes.status === 200 && didExecute;
                            let canExecuteDetail: string | undefined;
                            if (execRes.status !== 200) {
                                canExecuteDetail = `execution probe returned HTTP ${execRes.status}`;
                            } else if (!didExecute) {
                                const code = execRes.body?.execResult?.code ?? execRes.body?.code;
                                canExecuteDetail = `execution probe returned didExecute=false (code=${code ?? 'unknown'})`;
                            }
                            cachedCapabilities = {
                                defaultCompilerId,
                                compilerCount: compilers.length,
                                supportsGccDump,
                                supportsOptOutput,
                                canExecute,
                                canExecuteDetail,
                            };
                            return cachedCapabilities;
                        });
                });
        });
}

/**
 * Enforce or skip the current Mocha test when the target CE instance does not
 * advertise or support the required capability. Fails closed in 'strict' mode
 * (CI and non-macOS local runs by default) and skips only in 'allow-skip' mode.
 */
export function requireCapability(
    context: Mocha.Context,
    capability: ServerCapability,
    reason: string,
): Cypress.Chainable<ServerCapabilities> {
    return getServerCapabilities().then(caps => {
        if (!caps[capability]) {
            const mode = parseExposedCapabilityMode(Cypress.expose(CAPABILITY_MODE_EXPOSE_KEY));
            if (mode === 'allow-skip') {
                cy.log(`Skipping: ${reason}`);
                context.skip();
                return caps;
            }
            const detail = capability === 'canExecute' && caps.canExecuteDetail ? ` (${caps.canExecuteDetail})` : '';
            throw new Error(
                `Required server capability '${capability}' is unavailable for compiler '${caps.defaultCompilerId}': ${reason}${detail}. ` +
                    `Set ${CAPABILITY_MODE_ENV_VAR}=allow-skip to skip unsupported capability tests locally.`,
            );
        }
        return caps;
    });
}
