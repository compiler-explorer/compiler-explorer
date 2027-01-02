// Copyright (c) 2022, Compiler Explorer Authors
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

export type LibraryVersion = {
    name?: string;
    staticliblink: string[];
    alias?: string;
    version?: string;
    dependencies: string[];
    liblink: string[];
    libpath: string[];
    path: string[];
    options: string[];
    packagedheaders?: boolean;
    sysroot?: string;
    dynamicLinker?: string;
};

export type Library = {
    id: string;
    versions: Record<string, LibraryVersion>;
    name?: string;
};

export const libraryBuildTypes = ['Debug', 'Release'] as const;
export type LibraryBuildType = (typeof libraryBuildTypes)[number];

export type SelectedLibraryVersion = {
    id: string;
    version: string;
    // Which prebuilt package to link. Absent means Debug, as it always has; send it only when it
    // isn't Debug so existing requests keep their cache keys. The library is reported as unavailable when it
    // has no Release package for the compiler (MSVC falls back to Debug).
    buildType?: LibraryBuildType;
};

/** A library as a saved state names it: `{name, ver}` today, `{id, version}` in older links. */
export interface StateLib {
    id?: string;
    name?: string;
    ver?: string;
    version?: string;
}
