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

import $ from 'jquery';

import {assert, unwrap} from '../../shared/assert.js';
import {
    CompilerOverrideNameAndOptions,
    CompilerOverrideString,
    CompilerOverrideType,
    ConfiguredOverride,
    ConfiguredOverrides,
    EnvVarOverrides,
} from '../../types/compilation/compiler-overrides.interfaces.js';
import {CompilerInfo} from '../../types/compiler.interfaces.js';
import * as BootstrapUtils from '../bootstrap-utils.js';
import {localStorage} from '../local.js';
import {compilersService} from '../services/compilers.service.js';

const FAV_OVERRIDES_STORE_KEY = 'favoverrides';

export type CompilerOverridesChangeCallback = () => void;

type FavOverride = {
    name: CompilerOverrideType;
    value: string;
    meta: string;
};

type FavOverrides = FavOverride[];

class IncompatibleState {
    constructor(reason: string) {
        this.reason = reason;
    }
    reason: string;
}
class InactiveState {}
class ActiveState {}
type OverrideState = IncompatibleState | InactiveState | ActiveState;

export class CompilerOverridesWidget {
    private readonly popupDomRoot: JQuery<HTMLElement>;
    private readonly envVarsInput: JQuery<HTMLElement>;
    private readonly dropdownButton: JQuery;
    private readonly onChangeCallback: CompilerOverridesChangeCallback;
    private configured: ConfiguredOverrides = [];
    private compiler: CompilerInfo | undefined;
    private readonly dirtyOverridesByLang = new Map<string, Set<string>>(); // Overrides that the user has touched, by language.

    constructor(dropdownButton: JQuery, onChangeCallback: CompilerOverridesChangeCallback) {
        this.popupDomRoot = $('#overrides-selection');
        this.dropdownButton = dropdownButton;
        this.envVarsInput = this.popupDomRoot.find('.envvars');
        this.onChangeCallback = onChangeCallback;
    }

    private loadStateFromUI(): ConfiguredOverrides {
        const overrides: ConfiguredOverrides = [];

        const envOverrides = this.getEnvOverrides();
        if (envOverrides.length > 0) {
            overrides.push({
                name: CompilerOverrideType.env,
                values: envOverrides,
            });
        }

        const selects = this.popupDomRoot.find('select, textarea');
        for (const select of selects) {
            const jqSelect = $(select);
            const name = jqSelect.attr('name') as CompilerOverrideType;
            const val = jqSelect.val();
            if (val && name !== CompilerOverrideType.env) {
                overrides.push({
                    name: name,
                    value: val.toString(),
                });
            }
        }

        return overrides;
    }

    private envvarsToString(envVars: EnvVarOverrides): string {
        return envVars.map(env => `${env.name}=${env.value}`).join('\n');
    }

    private stringToEnvvars(envVars: string): EnvVarOverrides {
        return envVars
            .split('\n')
            .map(env => {
                const firstEqPos = env.indexOf('=');
                if (firstEqPos !== -1) {
                    return {
                        name: env.substring(0, firstEqPos),
                        value: env.substring(firstEqPos + 1),
                    };
                }
                return false;
            })
            .filter(Boolean) as EnvVarOverrides;
    }

    private getEnvOverrides(): EnvVarOverrides {
        return this.stringToEnvvars(this.envVarsInput.val() as string);
    }

    private selectOverrideFromFave(event) {
        const elem = $(event.target).parent();
        const name = elem.data('ov-name');
        const value = elem.data('ov-value');

        const possibleOverride = this.compiler?.possibleOverrides?.find(ov => ov.name === name);
        if (possibleOverride && possibleOverride.type === 'options') {
            const override = possibleOverride.values.find(v => v.value === value);
            if (override) {
                const currentOverrides = this.loadStateFromUI();
                const configOv = currentOverrides.find(ov => ov.name === name);
                if (configOv) {
                    assert(configOv.name !== CompilerOverrideType.env);
                    // If it is already enabled, clear the value.
                    configOv.value = configOv.value === value ? '' : value;
                } else {
                    currentOverrides.push({
                        name: name,
                        value: value,
                    });
                }

                this.loadStateIntoUI(currentOverrides);
            }
        }
    }

    private newFavoriteOverrideDiv(fave: FavOverride, state: OverrideState) {
        const div = $('#overrides-favorite-tpl').children().clone();
        const prefix = fave.name + ': ';
        const btn = div.find('.overrides-name');
        btn.html(prefix + fave.value);
        if (state instanceof ActiveState) {
            btn.addClass('active');
        } else if (state instanceof IncompatibleState) {
            btn.prop('disabled', true);
            btn.prop('data-bs-toggle', 'tooltip');
            btn.prop('data-bs-placement', 'top');
            btn.prop('title', state.reason);
        }
        div.data('ov-name', fave.name);
        div.data('ov-value', fave.value);
        div.on('click', this.selectOverrideFromFave.bind(this));
        return div;
    }

    private loadFavoritesIntoUI() {
        const favoritesDiv = this.popupDomRoot.find('.overrides-favorites');
        favoritesDiv.html('');

        const faves = this.getFavorites();
        const current_overrides = this.get();

        for (const fave of faves) {
            let state: OverrideState = new IncompatibleState(
                'This override is not compatible with the current compiler.',
            );
            const possible = this.compiler?.possibleOverrides?.find(ov => ov.name === fave.name);
            if (possible && possible.type === 'options') {
                state = new InactiveState();
                if (!possible.values.find(ov => ov.value === fave.value)) {
                    state = new IncompatibleState(
                        'The value of this override is not compatible with the current compiler.',
                    );
                } else if (
                    current_overrides.find(ov => {
                        return ov.name !== CompilerOverrideType.env && ov.name === fave.name && ov.value === fave.value;
                    })
                ) {
                    state = new ActiveState();
                }
            }

            const div: any = this.newFavoriteOverrideDiv(fave, state);
            favoritesDiv.append(div);
        }
    }

    private addToFavorites(override: ConfiguredOverride) {
        if (override.name === CompilerOverrideType.env || !override.value) return;

        const faves = this.getFavorites();

        const fave: FavOverride = {
            name: override.name,
            value: override.value,
            meta: this.compiler?.baseName || this.compiler?.groupName || this.compiler?.name || this.compiler?.id || '',
        };

        faves.push(fave);

        this.setFavorites(faves);
    }

    private removeFromFavorites(override: ConfiguredOverride) {
        if (override.name === CompilerOverrideType.env || !override.value) return;

        const faves = this.getFavorites();
        const faveIdx = faves.findIndex(f => f.name === override.name && f.value === override.value);
        if (faveIdx !== -1) {
            faves.splice(faveIdx, 1);
            this.setFavorites(faves);
        }
    }

    private isAFavorite(override: ConfiguredOverride) {
        if (override.name === CompilerOverrideType.env || !override.value) return false;

        const faves = this.getFavorites();
        const fave = faves.find(f => f.name === override.name && f.value === override.value);
        return !!fave;
    }

    private loadStateIntoUI(configured: ConfiguredOverrides) {
        this.envVarsInput.val('');

        for (const config of configured) {
            if (config.name === CompilerOverrideType.env) {
                this.envVarsInput.val(this.envvarsToString(config.values));
            }
        }

        const container = this.popupDomRoot.find('.possible-overrides');
        container.html('');
        if (this.compiler?.possibleOverrides) {
            for (const possibleOverride of this.compiler.possibleOverrides) {
                if (possibleOverride.type === 'options') {
                    this.addPossibleOverrideOptionsToUI(possibleOverride, container, configured);
                } else {
                    this.addPossibleOverrideStringToUI(possibleOverride, container, configured);
                }
            }
        }

        this.configured = configured;
        this.loadFavoritesIntoUI();
    }

    private addPossibleOverrideOptionsToUI(
        possibleOverride: CompilerOverrideNameAndOptions,
        container: JQuery<HTMLElement>,
        configured: ConfiguredOverrides,
    ) {
        const card = $('#possible-override').children().clone();
        card.find('.override-name').html(possibleOverride.display_title);
        card.find('.override-description').html(possibleOverride.description);

        const select = card.find<HTMLSelectElement>('.override select');
        select.attr('name', possibleOverride.name);

        const faveButton = card.find('.override-fav-button');
        const faveStar = faveButton.find('.override-fav-btn-icon');
        faveButton.hide();

        const config = configured.find(c => c.name === possibleOverride.name);

        let option = $('<option />');
        select.append(option);

        for (const value of possibleOverride.values) {
            option = $('<option />');
            option.html(value.name);
            option.val(value.value);

            if (config && config.name !== CompilerOverrideType.env && config.value && config.value === value.value) {
                option.attr('selected', 'selected');

                if (this.isAFavorite(config)) {
                    faveStar.removeClass('far').addClass('fas');
                }

                faveButton.show();
            }

            select.append(option);
        }

        select.off('change').on('change', () => {
            const option = select.find('option:selected');
            if (option.length > 0) {
                const value = unwrap(option.val()).toString();
                const name = possibleOverride.name;
                assert(name !== CompilerOverrideType.env);

                const ov: ConfiguredOverride = {
                    name: name,
                    value: value,
                };

                if (this.isAFavorite(ov)) {
                    faveStar.removeClass('far').addClass('fas');
                } else {
                    faveStar.removeClass('fas').addClass('far');
                }

                if (ov.value !== '') {
                    faveButton.show();
                } else {
                    faveButton.hide();
                }
            }

            this.dirtyOverrides().add(possibleOverride.name);
            this.configured = this.loadStateFromUI();
            this.loadFavoritesIntoUI();
        });

        faveButton.on('click', () => {
            const option = select.find('option:selected');
            if (option.length > 0) {
                const value = unwrap(option.val()).toString();
                const name = possibleOverride.name;
                assert(name !== CompilerOverrideType.env);

                const ov: ConfiguredOverride = {name, value};
                if (this.isAFavorite(ov)) {
                    this.removeFromFavorites(ov);
                    faveStar.removeClass('fas').addClass('far');
                } else {
                    this.addToFavorites(ov);
                    faveStar.removeClass('far').addClass('fas');
                }
            }

            this.loadFavoritesIntoUI();
        });

        container.append(card);
    }

    private addPossibleOverrideStringToUI(
        possibleOverride: CompilerOverrideString,
        container: JQuery<HTMLElement>,
        configured: ConfiguredOverrides,
    ) {
        const card = $('.override-results').children().clone();
        card.find('.override-name').html(possibleOverride.display_title);
        card.find('.description').html(possibleOverride.description);

        const textarea = card.find<HTMLTextAreaElement>('textarea');
        textarea.attr('name', possibleOverride.name);

        const config = configured.find(c => c.name === possibleOverride.name);
        if (config && config.name !== CompilerOverrideType.env && config.value) {
            textarea.val(config.value);
        }

        textarea.off('input').on('input', () => {
            this.dirtyOverrides().add(possibleOverride.name);
            this.configured = this.loadStateFromUI();
        });

        container.append(card);
    }

    // Per language, as the panes keep the overrides themselves (infoByLang).
    private dirtyOverrides(): Set<string> {
        const lang = this.compiler?.lang ?? '';
        let dirty = this.dirtyOverridesByLang.get(lang);
        if (!dirty) {
            dirty = new Set();
            this.dirtyOverridesByLang.set(lang, dirty);
        }
        return dirty;
    }

    set(configured: ConfiguredOverrides) {
        this.configured = configured;
        this.updateButton();
    }

    // Only keep the overrides that apply to this compiler. Set the overrides to their
    // defaults if they are not configured. Without a compiler the applicable overrides are
    // unknown, so we keep the configuration as-is.
    private filterForCompiler(configured: ConfiguredOverrides, previous?: CompilerInfo): ConfiguredOverrides {
        if (!this.compiler) {
            return configured;
        }

        const filtered: ConfiguredOverrides = [];

        for (const ov of this.compiler.possibleOverrides ?? []) {
            if (ov.name === CompilerOverrideType.env) continue;
            const config = configured.find(config => config.name === ov.name);
            if (
                config &&
                config.name !== CompilerOverrideType.env &&
                this.shouldKeepValue(ov, config.value, previous)
            ) {
                filtered.push(config);
            } else if (!this.dirtyOverrides().has(ov.name) && ov.default) {
                filtered.push({
                    name: ov.name,
                    value: ov.default,
                });
            }
        }

        const config = configured.find(config => config.name === CompilerOverrideType.env);
        if (config) {
            filtered.push(config);
        }

        return filtered;
    }

    private shouldKeepValue(
        ov: CompilerOverrideNameAndOptions | CompilerOverrideString,
        value: string,
        previous?: CompilerInfo,
    ): boolean {
        if (ov.type === 'options' && !ov.values.some(v => v.value === value)) return false;
        // A value the user hasn't touched that equals the previous compiler's default was most likely
        // seeded from it, so it makes way for this compiler's default (if it has one).
        const previousDefault = previous?.possibleOverrides?.find(p => p.name === ov.name)?.default;
        return this.dirtyOverrides().has(ov.name) || value !== previousDefault;
    }

    async setCompiler(compilerId: string, languageId: string | undefined, signal: AbortSignal) {
        const previous = this.compiler;
        if (languageId) {
            const compilers = await compilersService.getCompilersForLang(languageId);

            if (signal.aborted) {
                return;
            }
            this.compiler = compilers[compilerId];
        } else {
            this.compiler = undefined;
        }

        // After a language switch, the panes have just restored that language's own overrides with
        // set(), so the previous compiler's defaults say nothing about them.
        const sameLang = previous !== undefined && previous.lang === this.compiler?.lang;
        this.configured = this.filterForCompiler(this.configured, sameLang ? previous : undefined);
        this.updateButton();
    }

    get(): ConfiguredOverrides {
        return this.configured;
    }

    private getFavorites(): FavOverrides {
        return JSON.parse(localStorage.get(FAV_OVERRIDES_STORE_KEY, '[]'));
    }

    private setFavorites(faves: FavOverrides) {
        localStorage.set(FAV_OVERRIDES_STORE_KEY, JSON.stringify(faves));
    }

    private updateButton() {
        const selected = this.get();
        if (selected.length > 0) {
            this.dropdownButton
                .addClass('btn-success')
                .removeClass('btn-light')
                .prop(
                    'title',
                    'Current overrides:\n' +
                        selected
                            .map(ov => {
                                let line = '- ' + ov.name;
                                if (ov.name !== CompilerOverrideType.env && ov.value) {
                                    line += ' = ' + ov.value;
                                }
                                return line;
                            })
                            .join('\n'),
                );
        } else {
            this.dropdownButton.removeClass('btn-success').addClass('btn-light').prop('title', 'Overrides');
        }
    }

    show() {
        this.loadStateIntoUI(this.configured);

        const lastOverrides = JSON.stringify(this.configured);

        // popup is shared, so clear the events first
        BootstrapUtils.setElementEventHandler(this.popupDomRoot, 'hidden.bs.modal', () => {
            this.configured = this.loadStateFromUI();

            const newOverrides = JSON.stringify(this.configured);

            if (lastOverrides !== newOverrides) {
                this.updateButton();
                this.onChangeCallback();
            }
        });

        BootstrapUtils.showModal(this.popupDomRoot);
    }
}
