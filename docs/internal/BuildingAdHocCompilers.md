## Brief notes on how to build a compiler

One-off builds run in GitHub Actions, through the "Custom compiler build" workflow (`bespoke-build.yaml`) in the
[infra repository](https://github.com/compiler-explorer/infra). For example, to build GCC 14.2.0:

```bash
gh workflow run bespoke-build.yaml -R compiler-explorer/infra -f image=gcc -f version=14.2.0 -f command=build.sh
```

- `image` picks the builder image (`compilerexplorer/<image>-builder`). It has to be one of the options listed in the
  workflow, so a new builder image needs adding there first. GCC 9 and older need the `gcc-old` image, which has an
  older glibc.
- `version` is passed to the build script. For the `gcc-cross` image it is the architecture and the version, for example
  `-f "version=msp430 14.4.0"`.
- The result is uploaded to `s3://compiler-explorer/opt/`.

To try a build on your own machine, run the same script in the image:

```bash
docker run --rm -ti -v/tmp/out:/dist compilerexplorer/gcc-builder bash build.sh 14.2.0 /dist
```
