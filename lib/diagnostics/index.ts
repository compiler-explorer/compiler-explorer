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

export {
    createDiagnosticExtractor,
    DEFAULT_DIAGNOSTIC_EXTRACTOR_SPEC,
    DiagnosticStream,
} from './diagnostic-stream.js';
export type {
    JsonFieldPath,
    JsonFixEditFieldMap,
    JsonFixFieldMap,
    JsonLocationFieldMap,
    JsonRelatedFieldMap,
    JsonSarifLevel,
    JsonToSarifFieldMap,
    JsonToSarifMapper,
} from './json-to-sarif.js';
export {defineJsonToSarifMapper, readJsonField} from './json-to-sarif.js';
export {
    CE_DEFAULT_PROBLEM_MATCHERS,
    canonicalizeProblemMatcherName,
    GCC_PROBLEM_MATCHER,
    GENERIC_CE_PROBLEM_MATCHER,
    GENERIC_PAREN_PROBLEM_MATCHER,
    getProblemMatcherByName,
    getRegisteredProblemMatcherNames,
    MSVC_PROBLEM_MATCHER,
    registerProblemMatcher,
    TSC_PROBLEM_MATCHER,
} from './matchers.js';
export {createProblemMatcherExtractor, parseProblemLocation} from './problem-matcher.js';
export {
    parseProblemMatcherProperty,
    resolveProblemMatcherConfig,
    validateProblemMatcherConfig,
} from './problem-matcher-config.js';
export type {SarifLog} from './sarif.js';
export {createSarifExtractor, isSarifLog, parseSarifDocument} from './sarif.js';
export {createStreamFnExtractor, enrichResultLinesWithDiagnostics} from './stream-adapters.js';
export type {
    AsyncDiagnosticStreamFn,
    DiagnosticExtractorSpec,
    DiagnosticParseContext,
    DiagnosticStreamExtractor,
    DiagnosticStreamFn,
    SyncDiagnosticExtractorSpec,
} from './types.js';
export {
    diagnosticToResultLineTag,
    MAX_DIAGNOSTIC_LINE_LENGTH,
    MAX_DIAGNOSTIC_URL_LENGTH,
    MAX_DIAGNOSTICS_PER_STREAM,
    MAX_STREAM_FN_BUFFER_BYTES,
    mapSeverityName,
    normalizeDiagnosticFile,
    remapDiagnosticFiles,
    sanitizeHttpsUrl,
} from './types.js';
