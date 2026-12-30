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

export type CapabilityMode = 'strict' | 'allow-skip';

export const CAPABILITY_MODE_ENV_VAR = 'CE_CYPRESS_CAPABILITY_MODE';
export const CAPABILITY_MODE_EXPOSE_KEY = 'capabilityMode';

export interface CapabilityModeOptions {
    env: Readonly<Record<string, string | undefined>>;
    platform: string;
    defaultLocalMode?: CapabilityMode;
}

export function isCapabilityMode(value: unknown): value is CapabilityMode {
    return value === 'strict' || value === 'allow-skip';
}

export function parseExposedCapabilityMode(value: unknown): CapabilityMode {
    return isCapabilityMode(value) ? value : 'strict';
}

export function resolveCapabilityMode(options: CapabilityModeOptions): CapabilityMode {
    const raw = options.env[CAPABILITY_MODE_ENV_VAR]?.trim();
    if (raw) {
        if (isCapabilityMode(raw)) {
            return raw;
        }
        throw new Error(`Invalid ${CAPABILITY_MODE_ENV_VAR}="${raw}": expected "strict" or "allow-skip"`);
    }

    if (options.env.CI) {
        return 'strict';
    }

    if (options.defaultLocalMode !== undefined) {
        return options.defaultLocalMode;
    }

    return options.platform === 'darwin' ? 'allow-skip' : 'strict';
}
