The library build status is accessible from https://conan.compiler-explorer.com/

# build prerequisites

Libraries are built by GitHub Actions workflows in the infra repository, such as
[`scheduled-lin-lib-builds.yaml`](https://github.com/compiler-explorer/infra/blob/main/.github/workflows/scheduled-lin-lib-builds.yaml),
which the admin node's
[crontab](https://github.com/compiler-explorer/infra/blob/main/crontab.admin) starts. The build process has a couple of
safeguards to not build libraries allday everyday, namely:

- The compiler needs to have supportsBinary=true on in the current
  https://github.com/compiler-explorer/compiler-explorer/blob/main/etc/config/c%2B%2B.amazon.properties
- If all libraries are being built, only a commit hash change will result in a new build.
- If a particular compiler has failed to build a commit of the library, the failure is recorded and that build is not
  attempted again. For a library that follows a branch, it is retried once the library has moved on by
  `FAILURE_RETRY_INTERVAL_SECONDS` (in
  [`library_builder.py`](https://github.com/compiler-explorer/infra/blob/main/bin/lib/library_builder.py)).
- A library's `skip_compilers` setting in
  [`libraries.yaml`](https://github.com/compiler-explorer/infra/blob/main/bin/yaml/libraries.yaml) lists compilers that
  never attempt the build.
- You can build a library for one compiler, even if that failed before, by running the
  [`lin-lib-build.yaml`](https://github.com/compiler-explorer/infra/blob/main/.github/workflows/lin-lib-build.yaml)
  workflow with a compiler id as its `compiler` input. On the command line that is `ce_install build --buildfor`.
- If you want all compilers to try a certain library again, clear its recorded failures.

# clearing recorded failures

From a checkout of the infra repository:

```bash
bin/ce_install build-status list-failed --library unifex
bin/ce_install build-status clear-for-library unifex
```

`clear-for-compiler` does the same for one compiler id across all libraries.

The failures are kept in the conan server's database. You can find more info about it in
https://github.com/compiler-explorer/conanproxy/blob/main/build-logging.js
