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

import type {Language, LanguageKey} from '../../types/languages.interfaces.js';
import type {PropertyGetter} from '../properties.interfaces.js';
import type {CompilerProps} from '../properties.js';

/** Express `trust proxy` value: a hop count, a boolean, or a subnet list / keyword such as `loopback`. */
export type TrustProxySetting = boolean | number | string;

export interface AppConfiguration {
    // Core properties
    ceProps: PropertyGetter;
    compilerProps: CompilerProps;
    languages: Record<LanguageKey, Language>;

    // Environment settings
    staticMaxAgeSecs: number;
    maxUploadSize: string;
    extraBodyClass: string;
    siteLogo: string;
    favicon: string;
    storageSolution: string;
    httpRoot: string;
    staticRoot: string;
    staticUrl?: string;
    trustProxy: TrustProxySetting;
    httpKeepAliveTimeoutMs: number;
}
