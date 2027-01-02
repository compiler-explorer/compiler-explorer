#!/usr/bin/env sh
# Build and run the Compiler Explorer Local Compiler Docker bridge bound to 127.0.0.1.
#
# Usage:
#   ./docker-run.sh --dir /path/to/llvm-build [--name "My LLVM"] [--port 10240] [--lang c++] [--args "..."] [--token "..."]
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
IMAGE="${CE_LOCAL_IMAGE:-ce-local-compiler:local}"
COMPILER_DIR=""
COMPILER_NAME=""
COMPILER_ID=""
COMPILER_LANG=""
COMPILER_ARGS=""
COMPILER_EXE=""
PORT="${CE_LOCAL_PORT:-10240}"
TOKEN="${CE_LOCAL_TOKEN:-}"
GENERATE_TOKEN=""
PLATFORM="${CE_DOCKER_PLATFORM:-}"

while [ $# -gt 0 ]; do
    case "$1" in
        --dir) COMPILER_DIR="$2"; shift 2 ;;
        --exe) COMPILER_EXE="$2"; shift 2 ;;
        --name) COMPILER_NAME="$2"; shift 2 ;;
        --id) COMPILER_ID="$2"; shift 2 ;;
        --lang) COMPILER_LANG="$2"; shift 2 ;;
        --args) COMPILER_ARGS="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --token) TOKEN="$2"; shift 2 ;;
        --generate-token) GENERATE_TOKEN="1"; shift 1 ;;
        --platform) PLATFORM="$2"; shift 2 ;;
        --image) IMAGE="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,6p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

if [ -z "$COMPILER_DIR" ]; then
    echo "Error: --dir <path-to-compiler-build> is required" >&2
    exit 1
fi

ABS_DIR="$(CDPATH= cd -- "$COMPILER_DIR" && pwd)"

# Warn early on macOS if the mounted directory holds Mach-O binaries (which cannot run in a Linux container).
for candidate in "$ABS_DIR/bin/clang++" "$ABS_DIR/bin/clang" "$ABS_DIR/clang++" "$ABS_DIR/clang" "$ABS_DIR/bin/llc"; do
    if [ -x "$candidate" ] && command -v file >/dev/null 2>&1; then
        case "$(file -b "$candidate")" in
            *Mach-O*)
                echo "Warning: $candidate is a macOS Mach-O binary and cannot execute inside a Linux Docker container." >&2
                echo "For a native macOS LLVM build, run directly on the host instead:" >&2
                echo "  node \"$SCRIPT_DIR/bin/cli.mjs\" --dir \"$ABS_DIR\" --port \"$PORT\"${COMPILER_NAME:+ --name \"$COMPILER_NAME\"}" >&2
                exit 2
                ;;
        esac
        break
    fi
done

docker build -t "$IMAGE" "$SCRIPT_DIR"

set -- docker run --rm -it \
    --cap-drop=ALL \
    --security-opt=no-new-privileges \
    --pids-limit=256 \
    -p "127.0.0.1:${PORT}:10240" \
    -v "${ABS_DIR}:/compilers:ro"

[ -n "$PLATFORM" ] && set -- "$@" --platform "$PLATFORM"
[ -n "$COMPILER_NAME" ] && set -- "$@" -e "CE_COMPILER_NAME=${COMPILER_NAME}"
[ -n "$COMPILER_ID" ] && set -- "$@" -e "CE_COMPILER_ID=${COMPILER_ID}"
[ -n "$COMPILER_LANG" ] && set -- "$@" -e "CE_COMPILER_LANG=${COMPILER_LANG}"
[ -n "$COMPILER_ARGS" ] && set -- "$@" -e "CE_COMPILER_ARGS=${COMPILER_ARGS}"
[ -n "$COMPILER_EXE" ] && set -- "$@" -e "CE_COMPILER_EXE=${COMPILER_EXE}"
[ -n "$TOKEN" ] && set -- "$@" -e "CE_LOCAL_TOKEN=${TOKEN}"
[ -n "$GENERATE_TOKEN" ] && set -- "$@" -e "CE_LOCAL_GENERATE_TOKEN=1"

exec "$@" "$IMAGE"
