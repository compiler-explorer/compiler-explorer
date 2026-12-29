Adding a library that is linked against:

- If the library is a C shared library, you should not use these instructions, use the `after_stage_script` instead to
  build the library during the installation
- Check what buildsystem is used.
  - If CMake, it's going to be relatively easy.
  - If something else, it's going to be complicated.
- If CMake
  - If the CMakeLists.txt is in the root folder, everything should be work
  - However, at least prefer to include make_targets property in the yaml to avoid any automagick confusion (it would
    test library name in all kinds of variants and when all fails do make all)
    - If there are multiple ways of generating libraries (shared/static), make a choice here

1. Add to bin/yaml/libraries.yaml

- There's a difference between nightly trunks' and versions, search for "nightly:" to find the nightlies
- Note: the name of the library in the yaml file needs to be the same as the name in the c++.amazon.properties file
- Add basic entry

```yaml
unifex:
  type: github
  method: nightlyclone
  repo: facebookexperimental/libunifex
  build_type: cmake
  make_targets:
    - unifex
  targets:
    - trunk
```

2. Test installing

- `bin/ce_install --enable nightly install 'unifex'`

3. Test building

- You'll need a compatible conan installed (e.g. 1.59) and on the path
- You'll need to hack a local setting for `g142` or whatever - the infra has `conan/switch-to-ce.sh` etc
- Make sure you have a compiler installed, for example via `bin/ce_install install 'gcc 14.2.0'`
- `bin/ce_install --debug --dry-run --keep-staging --enable nightly build --buildfor g142 'unifex'`
- check one of the buildfolders that are created and see if there are .so's or .a's and otherwise check the
  `cecmakelog.txt` and `cemakelog_X.txt` in the `/opt/compiler-explorer/staging/*/...`
- Iterate over this to make it work. You can `cd` to a build dir and hack on the `./cebuild.sh` to iterate

4. If a static link file has been produced:

- Add to the `c++.amazon.properties` in compiler-explorer in the libs properties for the new library a
  `libs.libraryname.staticliblink=libraryname`
  - libraryname here is without the 'lib' prefix of the .a file
- Example unifex

```ini
libs.unifex.name=libunifex
libs.unifex.versions=trunk
libs.unifex.staticliblink=unifex
libs.unifex.versions.trunk.version=trunk
libs.unifex.versions.trunk.path=/opt/compiler-explorer/libs/unifex/trunk/include
```

5. If a config header file has been generated based on the compiler configuration, we can only maybe support this if the
   header does NOT include any defines about the architecture.
6. Send PR's
7. Merge the amazon.properties to main
8. Build the library with the infra repository's
   [`lin-lib-build.yaml`](https://github.com/compiler-explorer/infra/blob/main/.github/workflows/lin-lib-build.yaml)
   workflow, or leave it to the scheduled builds (see [library_builder_logging.md](library_builder_logging.md)):

```bash
gh workflow run lin-lib-build.yaml -R compiler-explorer/infra -f library=libraries/c++/nightly/unifex
```

9. Await and check libraries @ https://conan.compiler-explorer.com/libraries.html and logs @
   https://conan.compiler-explorer.com/failedbuilds.html

- These pages are updated every few minutes, so a new library can take a little while to show up.
- For a failed build, `failedbuilds.html` also links to the build script and the end of its logs. To debug it, repeat
  step 3 on your own machine with the compiler that failed.
