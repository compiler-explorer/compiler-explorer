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

import {
    DEFAULT_LOCAL_PORT,
    LocalCompilersService,
    LocalConnectionSnapshot,
    parseLoopbackOrigin,
    queryLoopbackPermission,
} from '../services/local-compilers.service.js';

function extractPort(input: string): string {
    try {
        const origin = parseLoopbackOrigin(input);
        const url = new URL(origin);
        return url.port || String(DEFAULT_LOCAL_PORT);
    } catch {
        return String(DEFAULT_LOCAL_PORT);
    }
}

export class LocalCompilersModal {
    private readonly modalEl: HTMLElement | null;
    private readonly endpointInput: HTMLInputElement | null;
    private readonly nameInput: HTMLInputElement | null;
    private readonly tokenInput: HTMLInputElement | null;
    private readonly connectBtn: HTMLButtonElement | null;
    private readonly disconnectBtn: HTMLButtonElement | null;
    private readonly statusEl: HTMLElement | null;
    private readonly listSection: HTMLElement | null;
    private readonly listEl: HTMLElement | null;
    private readonly dockerCmdEl: HTMLElement | null;
    private readonly nodeCmdEl: HTMLElement | null;
    private readonly navbarBadgeEl: HTMLElement | null;

    constructor(private readonly service: LocalCompilersService) {
        this.modalEl = document.getElementById('local-compilers-modal');
        this.endpointInput = document.getElementById('local-compiler-endpoint') as HTMLInputElement | null;
        this.nameInput = document.getElementById('local-compiler-name-override') as HTMLInputElement | null;
        this.tokenInput = document.getElementById('local-compiler-token') as HTMLInputElement | null;
        this.connectBtn = document.getElementById('local-compiler-connect') as HTMLButtonElement | null;
        this.disconnectBtn = document.getElementById('local-compiler-disconnect') as HTMLButtonElement | null;
        this.statusEl = document.getElementById('local-compiler-status');
        this.listSection = document.getElementById('local-compiler-list-section');
        this.listEl = document.getElementById('local-compiler-list');
        this.dockerCmdEl = document.getElementById('local-compiler-docker-cmd');
        this.nodeCmdEl = document.getElementById('local-compiler-node-cmd');
        this.navbarBadgeEl = document.getElementById('local-compilers-badge');

        if (!this.modalEl) return;

        const stored = this.service.getStoredConfig();
        if (stored) {
            if (this.endpointInput) this.endpointInput.value = stored.origin;
            if (this.nameInput && stored.nameOverride) this.nameInput.value = stored.nameOverride;
            if (this.tokenInput && stored.token) this.tokenInput.value = stored.token;
        }

        this.connectBtn?.addEventListener('click', () => {
            void this.handleConnect();
        });
        this.disconnectBtn?.addEventListener('click', () => {
            this.service.disconnect(true);
            if (this.tokenInput) this.tokenInput.value = '';
        });
        this.endpointInput?.addEventListener('input', () => this.updateCommandSnippets());
        this.nameInput?.addEventListener('input', () => this.updateCommandSnippets());

        this.service.onChange(() => this.render(this.service.getSnapshot()));
        this.updateCommandSnippets();
        this.render(this.service.getSnapshot());
    }

    private updateCommandSnippets() {
        const port = extractPort(this.endpointInput?.value ?? '');
        const name = this.nameInput?.value.trim() || 'My LLVM Patch';
        const escapedName = name.replace(/"/g, '\\"');
        if (this.dockerCmdEl) {
            this.dockerCmdEl.textContent =
                `./packages/local-compiler/docker-run.sh \\\n` +
                `  --dir /path/to/linux-llvm-build \\\n` +
                `  --name "${escapedName}" \\\n` +
                `  --port ${port}`;
        }
        if (this.nodeCmdEl) {
            this.nodeCmdEl.textContent =
                `node packages/local-compiler/bin/cli.mjs \\\n` +
                `  --dir /path/to/macos-llvm-build \\\n` +
                `  --name "${escapedName}" \\\n` +
                `  --port ${port}`;
        }
    }

    private async handleConnect() {
        if (!this.connectBtn) return;
        this.connectBtn.disabled = true;
        this.setStatus('Connecting to local compiler bridge...', 'opacity-75');
        try {
            await this.service.connect({
                origin: this.endpointInput?.value ?? '',
                nameOverride: this.nameInput?.value ?? '',
                token: this.tokenInput?.value ?? '',
            });
        } catch (err) {
            const perm = await queryLoopbackPermission();
            const msg = err instanceof Error ? err.message : String(err);
            let hint = '';
            if (perm === 'denied') {
                hint = ' (Browser blocked loopback access — allow Local Network Access in site settings.)';
            } else if (/failed to fetch/i.test(msg)) {
                hint = ' (Is the local compiler bridge running on that port?)';
            }
            this.setStatus(`Connection failed: ${msg}${hint}`, 'text-danger');
        } finally {
            this.connectBtn.disabled = false;
        }
    }

    private setStatus(text: string, className: string) {
        if (!this.statusEl) return;
        this.statusEl.className = `small ms-2 ${className}`;
        this.statusEl.textContent = text;
    }

    private render(snapshot: LocalConnectionSnapshot) {
        if (this.navbarBadgeEl) {
            if (snapshot.connected && snapshot.compilers.length > 0) {
                this.navbarBadgeEl.textContent = String(snapshot.compilers.length);
                this.navbarBadgeEl.classList.remove('d-none');
            } else {
                this.navbarBadgeEl.textContent = '';
                this.navbarBadgeEl.classList.add('d-none');
            }
        }

        if (this.disconnectBtn) {
            this.disconnectBtn.classList.toggle('d-none', !snapshot.connected);
        }

        if (snapshot.connected) {
            const count = snapshot.compilers.length;
            this.setStatus(
                `Connected to ${snapshot.origin} (${count} compiler${count === 1 ? '' : 's'})`,
                'text-success',
            );
        } else if (snapshot.lastError) {
            this.setStatus(`Disconnected: ${snapshot.lastError}`, 'text-danger');
        } else {
            this.setStatus('Not connected', 'opacity-75');
        }

        if (this.listSection && this.listEl) {
            this.listEl.replaceChildren();
            if (snapshot.connected && snapshot.compilers.length > 0) {
                this.listSection.classList.remove('d-none');
                for (const c of snapshot.compilers) {
                    const li = document.createElement('li');
                    li.className = 'list-group-item d-flex align-items-center justify-content-between py-1 px-2';

                    const left = document.createElement('span');
                    const langBadge = document.createElement('span');
                    langBadge.className = 'badge bg-secondary me-2';
                    langBadge.textContent = c.lang;
                    left.append(langBadge, document.createTextNode(c.name));

                    const right = document.createElement('code');
                    right.className = 'opacity-75';
                    right.textContent = c.version || c.id;

                    li.append(left, right);
                    this.listEl.append(li);
                }
            } else {
                this.listSection.classList.add('d-none');
            }
        }
    }
}
