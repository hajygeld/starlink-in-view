#!/usr/bin/env bash
# Build cuGeo geometry (+ cugeo-proj) native libraries for the local GPU.
# Usage: 02_build_native.sh [JOBS] [STEP...]
#
# Workaround for a cuGeo build bug (commit d0a34a0): tools/abi_mirrors.py runs
# the bare command "cmake", but build_native.sh only provides CMake inside its
# conda env (<prefix>/env/bin) and never puts that on PATH. On a host without a
# system cmake, the cudf step fails with
#   abi_mirrors: contract digest helper cannot start: [Errno 2] No such file or directory: 'cmake'
# We expose only the env's own cmake (one symlink) on PATH, nothing else.
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
JOBS=${1:-6}; shift || true
SRC=$HOME/src/cugeo
PREFIX=$SRC/cugeo-geometry/build/geometry-local

for tc in "$SRC"/cugeo-geometry/rust-toolchain.toml "$SRC"/cugeo-proj/rust-toolchain.toml; do
  ch=$(sed -n 's/^channel *= *"\(.*\)"/\1/p' "$tc")
  rustup toolchain install "$ch" --profile minimal -c rustfmt -c clippy >/dev/null 2>&1 || true
done

if [ -x "$PREFIX/env/bin/cmake" ] && ! command -v cmake >/dev/null 2>&1; then
  mkdir -p "$HOME/.local/cugeo-cmake-shim"
  ln -sf "$PREFIX/env/bin/cmake" "$HOME/.local/cugeo-cmake-shim/cmake"
  export PATH="$HOME/.local/cugeo-cmake-shim:$PATH"
  echo "cmake shim -> $PREFIX/env/bin/cmake"
fi

cd "$SRC/cugeo-geometry"
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
echo "building for sm_$ARCH with $JOBS jobs: ${*:-default steps}"
start=$SECONDS
tools/build_native.sh --prefix "$PREFIX" --jobs "$JOBS" --arch "$ARCH" "$@"
echo "build_native finished in $((SECONDS - start)) s"
