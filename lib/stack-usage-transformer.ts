// Copyright (c) 2023, Compiler Explorer Authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

type Path = string;

type StackInfo = {
    displayString: string;
};

export type StackUsageInfo = StackInfo & {
    DebugLoc: DebugLoc;
    Function: string;
    BytesUsed: number;
    Qualifier: 'static' | 'dynamic' | 'dynamic,bounded';
};

type DebugLoc = {
    File: Path;
    Line: number;
    Column: number;
};

// GCC writes `file:line:column:function`, and clang `file:line:function`
const locationRe = /^(?<file>.+?):(?<line>\d+):(?:\d+:)?(?<func>.*)$/;

export function parse(suText: string): StackUsageInfo[] {
    const output: StackUsageInfo[] = [];
    for (const line of suText.split('\n').filter(Boolean)) {
        const c = line.split('\t');
        // Clang leaves the line out for functions it makes up, such as __clang_call_terminate
        const location = c[0].match(locationRe)?.groups;
        if (!location) continue;
        const qualifier = c.at(-1);
        const bytesUsed = c.at(-2);
        const su = {
            DebugLoc: {File: location.file, Line: Number.parseInt(location.line, 10), Column: 0},
            Function: location.func,
            Qualifier: qualifier,
            BytesUsed: Number.parseInt(bytesUsed!, 10),
            displayString: `${bytesUsed} bytes, ${qualifier}`,
        };
        output.push(su as StackUsageInfo);
    }
    return output;
}
