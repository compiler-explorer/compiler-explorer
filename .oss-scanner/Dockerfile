# Build image for Anthropic's OSS Scanner (https://github.com/anthropics/oss-scanner).
# The scanner builds this with the repository as the build context and then runs it with no network,
# so everything needed to build, test and run Compiler Explorer is fetched here.
# The full (non-slim) node image already has gcc, g++, make, python3 and git, so a local instance
# started from this image has real compilers to run.
FROM node:22-bookworm

ENV DEBIAN_FRONTEND=noninteractive \
    CYPRESS_INSTALL_BINARY=0

# Production runs compilers and user programs under nsjail. Build Compiler Explorer's fork of it, and
# the dumb-init the sandbox config mounts, so the configs in etc/nsjail can be exercised as they are in
# production (see docs/NsjailSandbox.md).
RUN apt-get update && apt-get install -y --no-install-recommends \
      autoconf bison flex libprotobuf-dev libnl-route-3-dev libtool pkg-config protobuf-compiler \
      cgroup-tools rsync \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch ce https://github.com/compiler-explorer/nsjail /opt/nsjail \
    && make -C /opt/nsjail -j"$(nproc)" \
    && cp /opt/nsjail/nsjail /usr/local/bin/nsjail \
    && git clone --depth 1 --branch ce https://github.com/compiler-explorer/dumb-init /opt/dumb-init \
    && make -C /opt/dumb-init \
    && cp /opt/dumb-init/dumb-init /usr/local/bin/dumb-init

COPY . /src
WORKDIR /src

RUN npm ci && npm run webpack

# The quick test suite, as CI runs it. A failure is reported but does not fail the image.
RUN npm run test-min -- --reporter dot || echo "WARNING: test-min reported failures"

# To run a local instance (no sandbox, the default local config): npm run dev
# It listens on http://localhost:10240 and finds the system gcc and g++.
