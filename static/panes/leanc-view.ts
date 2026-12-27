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
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.

import {Toggles} from '../widgets/toggles.js';
import {LeanCOptions, LeanCState} from './leanc-view.interfaces.js';
import {MonacoPaneState} from './pane.interfaces.js';
import {TextView, TextViewDescription} from './text-view.js';

export class LeanC extends TextView<LeanCState> {
    protected override readonly description: TextViewDescription = {
        name: 'leanC',
        title: 'Lean C',
        templateId: 'leanC',
        language: 'c',
        supportedBy: 'supportsLeanCView',
    };
    private options: Toggles;

    override initialize(state: LeanCState & MonacoPaneState): void {
        super.initialize(state);
        this.onOptionsChange();
    }

    override getDefaultPaneName(): string {
        return 'Lean C Output';
    }

    override registerButtons(state: LeanCState & MonacoPaneState): void {
        super.registerButtons(state);
        this.options = new Toggles(this.domRoot.find('.options'), state as unknown as Record<string, boolean>);
        this.options.on('change', this.onOptionsChange.bind(this));
    }

    override getCurrentState(): MonacoPaneState {
        return {
            ...super.getCurrentState(),
            ...this.options.get(),
        };
    }

    onOptionsChange(): void {
        const options = this.options.get() as LeanCOptions;
        this.updateState();
        this.showResults([{text: '<Compiling...>'}]);
        this.eventHub.emit('leanCViewOptionsUpdated', this.compilerInfo.compilerId, options, true);
    }
}
