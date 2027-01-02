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

// Thin replacement for monaco-editor/esm/vs/internal/common/workers.js.
// Upstream's workers.js side-effect-imports all 64 Monaco editor features at the top of the file, which pulls
// trimmed features (inlineCompletions, colorPicker, stickyScroll, etc.) back into the bundle when TypeScript's
// workerManager imports createWebWorker. Keep only the createWebWorker factory here.

import {editor} from 'monaco-editor/editor/editor.api';

function createTrustedTypesPolicy(policyName, policyOptions) {
    const monacoEnvironment = globalThis.MonacoEnvironment;
    if (monacoEnvironment?.createTrustedTypesPolicy) {
        try {
            return monacoEnvironment.createTrustedTypesPolicy(policyName, policyOptions);
        } catch (err) {
            console.error(err);
            return undefined;
        }
    }
    try {
        return globalThis.trustedTypes?.createPolicy(policyName, policyOptions);
    } catch (err) {
        console.error(err);
        return undefined;
    }
}

let ttPolicy;
if (
    typeof self === 'object' &&
    self.constructor &&
    self.constructor.name === 'DedicatedWorkerGlobalScope' &&
    globalThis.workerttPolicy !== undefined
) {
    ttPolicy = globalThis.workerttPolicy;
} else {
    ttPolicy = createTrustedTypesPolicy('defaultWorkerFactory', {
        createScriptURL: value => value,
    });
}

function getWorker(descriptor) {
    const label = descriptor.label;
    const monacoEnvironment = globalThis.MonacoEnvironment;
    if (monacoEnvironment) {
        if (typeof monacoEnvironment.getWorker === 'function') {
            return monacoEnvironment.getWorker('workerMain.js', label);
        }
        if (typeof monacoEnvironment.getWorkerUrl === 'function') {
            const workerUrl = monacoEnvironment.getWorkerUrl('workerMain.js', label);
            return new Worker(ttPolicy ? ttPolicy.createScriptURL(workerUrl) : workerUrl, {
                name: label,
                type: 'module',
            });
        }
    }
    if (descriptor.createWorker) {
        return descriptor.createWorker();
    }
    throw new Error('You must define a function MonacoEnvironment.getWorkerUrl or MonacoEnvironment.getWorker');
}

export function createWebWorker(opts) {
    const worker = Promise.resolve(
        getWorker({
            label: opts.label ?? 'monaco-editor-worker',
            moduleId: opts.moduleId,
            createWorker: opts.createWorker,
        }),
    ).then(w => {
        w.postMessage('ignore');
        w.postMessage(opts.createData);
        return w;
    });
    return editor.createWebWorker({
        worker,
        host: opts.host,
        keepIdleModels: opts.keepIdleModels,
    });
}
