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

import {afterEach, describe, expect, it, vi} from 'vitest';

import {
    AnsiStreamParser,
    ParsedEvent,
    SourceLocationEvent,
    StreamingOutputRenderer,
    StyledRun,
    validateHttpsUrl,
} from '../ansi-stream-renderer.js';

function collectRuns(events: ParsedEvent[]): StyledRun[] {
    return events.filter((e): e is {type: 'run'; run: StyledRun} => e.type === 'run').map(e => e.run);
}

describe('AnsiStreamParser', () => {
    it('passes plain text through and strips bare carriage returns', () => {
        const parser = new AnsiStreamParser();
        const events = parser.push('line one\r\nline two\r');
        expect(events).toEqual([
            {type: 'run', run: expect.objectContaining({text: 'line one'})},
            {type: 'newline'},
            {type: 'run', run: expect.objectContaining({text: 'line two'})},
        ]);
    });

    it('parses standard 16-colour, bold/dim/italic/underline/inverse/strike and reset codes', () => {
        const parser = new AnsiStreamParser();
        const runs = collectRuns(
            parser.push('\x1b[1;2;3;4;7;9;31;42mstyled\x1b[22;23;24;27;29;39;49mplain\x1b[91;104mbright\x1b[0mreset'),
        );

        expect(runs).toHaveLength(4);
        expect(runs[0].text).toBe('styled');
        expect(runs[0].style).toMatchObject({
            fg: {kind: 'palette', index: 1},
            bg: {kind: 'palette', index: 2},
            bold: true,
            dim: true,
            italic: true,
            underline: true,
            inverse: true,
            strike: true,
        });

        expect(runs[1].text).toBe('plain');
        expect(runs[1].style).toMatchObject({
            fg: null,
            bg: null,
            bold: false,
            dim: false,
            italic: false,
            underline: false,
            inverse: false,
            strike: false,
        });

        expect(runs[2].text).toBe('bright');
        expect(runs[2].style).toMatchObject({
            fg: {kind: 'palette', index: 9},
            bg: {kind: 'palette', index: 12},
        });

        expect(runs[3].text).toBe('reset');
        expect(runs[3].style.fg).toBeNull();
        expect(runs[3].style.bg).toBeNull();
    });

    it('parses 256-colour and 24-bit RGB SGR codes with semicolon and ITU colon delimiters', () => {
        const parser = new AnsiStreamParser();
        const runs = collectRuns(
            parser.push(
                '\x1b[38;5;99mA' +
                    '\x1b[48;5;196mB' +
                    '\x1b[38;2;57;170;243mC' +
                    '\x1b[48;2;100;100;100mD' +
                    '\x1b[38:2::255:128:0mE' +
                    '\x1b[48:5:9mF',
            ),
        );

        expect(runs.map(r => r.text)).toEqual(['A', 'B', 'C', 'D', 'E', 'F']);
        expect(runs[0].style.fg).toEqual({kind: 'rgb', css: '#875fff'});
        expect(runs[1].style.bg).toEqual({kind: 'rgb', css: '#ff0000'});
        expect(runs[2].style.fg).toEqual({kind: 'rgb', css: '#39aaf3'});
        expect(runs[3].style.bg).toEqual({kind: 'rgb', css: '#646464'});
        expect(runs[4].style.fg).toEqual({kind: 'rgb', css: '#ff8000'});
        expect(runs[5].style.bg).toEqual({kind: 'palette', index: 9});
    });

    it('carries split CSI and OSC-8 sequences cleanly across arbitrary 1-byte chunk boundaries', () => {
        const input =
            'err[\x1b[1;31m\x1b]8;id=42;https://doc.rust-lang.org/error_codes/E0425.html\x1b\\E0425\x1b]8;;\x1b\\\x1b[0m]';
        const parser = new AnsiStreamParser();
        const allRuns: StyledRun[] = [];
        for (const ch of input) {
            allRuns.push(...collectRuns(parser.push(ch)));
        }

        const merged = allRuns.reduce<StyledRun[]>((acc, run) => {
            const prev = acc[acc.length - 1];
            if (prev && JSON.stringify(prev.style) === JSON.stringify(run.style)) {
                prev.text += run.text;
            } else {
                acc.push({text: run.text, style: run.style});
            }
            return acc;
        }, []);

        expect(merged.map(r => r.text)).toEqual(['err[', 'E0425', ']']);
        expect(merged[1].style.bold).toBe(true);
        expect(merged[1].style.fg).toEqual({kind: 'palette', index: 1});
        expect(merged[1].style.link).toBe('https://doc.rust-lang.org/error_codes/E0425.html');
        expect(merged[2].style.link).toBeNull();
    });

    it('bails out cleanly on an unclosed OSC-8 sequence when a raw newline is encountered', () => {
        const parser = new AnsiStreamParser();
        const events = parser.push('before\x1b]8;;https://example.com/unclosed\nafter');

        expect(events).toEqual([
            {type: 'run', run: expect.objectContaining({text: 'before'})},
            {type: 'newline'},
            {
                type: 'run',
                run: expect.objectContaining({
                    text: 'after',
                    style: expect.objectContaining({link: null}),
                }),
            },
        ]);
    });

    it('enforces the 2048-character OSC buffer cap and recovers cleanly after ST or BEL', () => {
        const parser = new AnsiStreamParser();
        const hugeUrl = 'https://example.com/' + 'a'.repeat(3000);
        const runs = collectRuns(parser.push(`pre\x1b]8;;${hugeUrl}\x07post\x1b]8;;\x07`));

        expect(runs.map(r => r.text)).toEqual(['pre', 'post']);
        expect(runs[1].style.link).toBeNull();
    });

    it.each([
        ['javascript:alert(1)', null],
        ['data:text/html,<script>alert(1)</script>', null],
        ['file:///etc/passwd', null],
        ['http://insecure.example.com/', null],
        ['not a valid url', null],
        [
            'https://gcc.gnu.org/onlinedocs/gcc/Warning-Options.html',
            'https://gcc.gnu.org/onlinedocs/gcc/Warning-Options.html',
        ],
    ])('validates OSC-8 URL %s -> %s', (rawUrl, expected) => {
        expect(validateHttpsUrl(rawUrl)).toBe(expected);
        const parser = new AnsiStreamParser();
        const runs = collectRuns(parser.push(`\x1b]8;;${rawUrl}\x07label\x1b]8;;\x07`));
        expect(runs).toHaveLength(1);
        expect(runs[0].text).toBe('label');
        expect(runs[0].style.link).toBe(expected);
    });

    it('handles pathological malformed CSI sequences linearly without catastrophic backtracking', () => {
        const parser = new AnsiStreamParser();
        const nasty = '\x1b[38;5;' + '9'.repeat(5000) + 'mTest';
        const runs = collectRuns(parser.push(nasty));
        expect(runs).toHaveLength(1);
        expect(runs[0].text).toBe('Test');
    });
});

describe('StreamingOutputRenderer', () => {
    afterEach(() => {
        document.body.replaceChildren();
        vi.restoreAllMocks();
    });

    function makeContainer(): HTMLPreElement {
        const pre = document.createElement('pre');
        document.body.appendChild(pre);
        return pre;
    }

    it('renders raw HTML payloads strictly as literal text nodes with zero innerHTML XSS', () => {
        const container = makeContainer();
        const renderer = new StreamingOutputRenderer({container});
        const payload = '<img src=x onerror=alert(1)><script>window.__xss=1</script>';
        renderer.appendLine(payload);
        renderer.appendLine('\x1b]8;;javascript:alert(1)\x07<svg onload=alert(1)>\x1b]8;;\x07');
        renderer.flush();

        expect(container.querySelectorAll('img, script, svg, a')).toHaveLength(0);
        expect(container.textContent).toContain(payload);
        expect(container.textContent).toContain('<svg onload=alert(1)>');
        renderer.dispose();
    });

    it('maps 0..15 ANSI colours to CSS classes and 256/RGB colours to inline styles', () => {
        const container = makeContainer();
        const renderer = new StreamingOutputRenderer({container});
        renderer.appendLine('\x1b[31;1mred-bold\x1b[0m \x1b[38;5;99mx256\x1b[0m \x1b[38;2;57;170;243mrgb\x1b[0m');
        renderer.flush();

        const spans = container.querySelectorAll<HTMLSpanElement>('span.ce-ansi-run');
        expect(spans).toHaveLength(3);
        expect(spans[0].classList.contains('ce-ansi-fg-1')).toBe(true);
        expect(spans[0].classList.contains('ce-ansi-bold')).toBe(true);
        expect(spans[0].style.color).toBe('');

        expect(spans[1].style.color).toBeTruthy();
        expect(spans[2].style.color).toBeTruthy();
        renderer.dispose();
    });

    it('wraps multi-coloured <source>:line:col and MSVC <source>(line,col) jump links across SGR spans', () => {
        const container = makeContainer();
        const renderer = new StreamingOutputRenderer({container});
        renderer.appendLine('\x1b[1m<source>\x1b[36m:12:5\x1b[0m: \x1b[31merror:\x1b[0m expected ;');
        renderer.appendLine('\x1b[1mfoo.cpp\x1b[33m(42,7)\x1b[0m: warning C4101');
        renderer.flush();

        const links = container.querySelectorAll<HTMLAnchorElement>('a.ce-source-link');
        expect(links).toHaveLength(2);

        expect(links[0].textContent).toBe('<source>:12:5');
        expect(links[0].dataset.file).toBe('<source>');
        expect(links[0].dataset.line).toBe('12');
        expect(links[0].dataset.col).toBe('5');
        expect(links[0].querySelectorAll('span.ce-ansi-run')).toHaveLength(2);

        expect(links[1].textContent).toBe('foo.cpp(42,7)');
        expect(links[1].dataset.file).toBe('foo.cpp');
        expect(links[1].dataset.line).toBe('42');
        expect(links[1].dataset.col).toBe('7');
        renderer.dispose();
    });

    it('never produces nested <a> elements when OSC-8 wraps a source location', () => {
        const container = makeContainer();
        const renderer = new StreamingOutputRenderer({container});
        renderer.appendLine('\x1b]8;;https://example.org/doc\x07<source>:12:5\x1b]8;;\x07');
        renderer.flush();

        expect(container.querySelectorAll('a a')).toHaveLength(0);
        const oscLinks = container.querySelectorAll<HTMLAnchorElement>('a.ce-osc8-link');
        expect(oscLinks).toHaveLength(1);
        expect(oscLinks[0].href).toBe('https://example.org/doc');
        expect(oscLinks[0].target).toBe('_blank');
        expect(oscLinks[0].rel).toBe('noopener noreferrer');
        expect(oscLinks[0].textContent).toBe('<source>:12:5');
        renderer.dispose();
    });

    it('keeps source jump links functional when ANSI colours are disabled', () => {
        const container = makeContainer();
        const renderer = new StreamingOutputRenderer({container, ansiColours: false});
        renderer.appendLine('\x1b[31m<source>:7:3: error\x1b[0m');
        renderer.flush();

        expect(container.classList.contains('ce-ansi-plain')).toBe(true);
        expect(container.querySelectorAll('span.ce-ansi-run')).toHaveLength(0);
        const link = container.querySelector<HTMLAnchorElement>('a.ce-source-link');
        expect(link).not.toBeNull();
        expect(link?.dataset.line).toBe('7');
        expect(link?.dataset.col).toBe('3');
        renderer.dispose();
    });

    it('groups lines into blocks of blockSize and enforces the soft maxLines cap with a truncation banner', () => {
        const container = makeContainer();
        const renderer = new StreamingOutputRenderer({container, blockSize: 10, maxLines: 25});
        for (let i = 1; i <= 40; i++) {
            renderer.appendLine(`line ${i}`);
        }
        renderer.flush();

        expect(renderer.getLineCount()).toBe(25);
        expect(renderer.isTruncated()).toBe(true);
        const blocks = container.querySelectorAll('.ce-output-block');
        expect(blocks).toHaveLength(3);
        expect(blocks[0].querySelectorAll('.ce-output-line')).toHaveLength(10);
        expect(blocks[1].querySelectorAll('.ce-output-line')).toHaveLength(10);
        expect(blocks[2].querySelectorAll('.ce-output-line')).toHaveLength(5);

        const banner = container.querySelector('.ce-output-truncated');
        expect(banner?.textContent).toContain('25');
        renderer.dispose();
    });

    it('delegates click, hover and leave callbacks and detaches cleanly on clear() and dispose()', () => {
        const container = makeContainer();
        const clicks: SourceLocationEvent[] = [];
        const hovers: SourceLocationEvent[] = [];
        let leaves = 0;

        const renderer = new StreamingOutputRenderer({
            container,
            onSourceLinkClick: loc => clicks.push(loc),
            onSourceLinkHover: loc => hovers.push(loc),
            onSourceLinkLeave: () => {
                leaves++;
            },
        });

        renderer.appendChunk('<source>:9:4: warning\n');
        renderer.flush();

        const link = container.querySelector<HTMLAnchorElement>('a.ce-source-link');
        expect(link).not.toBeNull();

        link!.dispatchEvent(new MouseEvent('mouseover', {bubbles: true}));
        link!.dispatchEvent(new MouseEvent('click', {bubbles: true, cancelable: true}));
        container.dispatchEvent(new MouseEvent('mouseleave', {bubbles: false}));

        expect(hovers).toEqual([{line: 9, column: 4, filename: '<source>', flow: undefined}]);
        expect(clicks).toEqual([{line: 9, column: 4, filename: '<source>', flow: undefined}]);
        expect(leaves).toBe(1);

        renderer.clear();
        expect(container.childNodes).toHaveLength(0);
        expect(renderer.getLineCount()).toBe(0);

        renderer.appendLine('<source>:10:1: note');
        renderer.flush();
        renderer.dispose();

        const postDisposeLink = container.querySelector<HTMLAnchorElement>('a.ce-source-link');
        postDisposeLink!.dispatchEvent(new MouseEvent('click', {bubbles: true, cancelable: true}));
        postDisposeLink!.dispatchEvent(new MouseEvent('mouseover', {bubbles: true}));
        expect(clicks).toHaveLength(1);
        expect(hovers).toHaveLength(1);
    });
});
