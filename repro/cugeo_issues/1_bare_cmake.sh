#!/usr/bin/env bash
# cuGeo issue: the build fails without a system cmake on PATH (abi_mirrors.py calls bare "cmake").
#
#   bash 1_bare_cmake.sh static   # source checks only (seconds)
#   bash 1_bare_cmake.sh fail     # native build without cmake on PATH: expect exit != 0 and the abi_mirrors error
#   bash 1_bare_cmake.sh shim     # recovery build with only the env's cmake exposed: expect exit 0
#   bash 1_bare_cmake.sh uv       # uv sync without cmake (expect failure), then with the shim (expect success)
#
# Each stage prints PASS or FAIL and exits non-zero on FAIL. Compiling needs no GPU (set ARCH, e.g. 89);
# stages fail and shim need about 16 GB RAM, network access to conda.anaconda.org, github.com, crates.io
# and PyPI, and 30 to 60 minutes. Run on a host with no cmake on PATH (a fresh Ubuntu 24.04 container).
set -uo pipefail
STAGE=${1:-static}
WORK=${WORK:-$HOME/cugeo-review}
ARCH=${ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d . || true)}
ARCH=${ARCH:-89}
JOBS=${JOBS:-6}
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH" MAMBA_ROOT_PREFIX="$HOME/micromamba"
mkdir -p "$WORK"; cd "$WORK" || exit 1
[ -d cugeo ] || git clone -q https://github.com/NVIDIA/cugeo.git || exit 1
cd cugeo && git checkout -q d0a34a0 && echo "cugeo commit: $(git rev-parse HEAD)" && cd cugeo-geometry || exit 1
PREFIX="$PWD/build/review"
SHIM="$WORK/cmake-shim"
LIB="$PREFIX/cugeo-geometry-cudf-build/libcugeo_geometry_cudf.so"
ok=1
check() {  # check <description> <condition-result 0/1>
  if [ "$2" -eq 0 ]; then echo "PASS: $1"; else echo "FAIL: $1"; ok=0; fi
}
no_cmake() { ! command -v cmake >/dev/null 2>&1; }
make_shim() { mkdir -p "$SHIM" && ln -sf "$PREFIX/env/bin/cmake" "$SHIM/cmake"; }

case "$STAGE" in
static)
  grep -n 'command = \["cmake"' tools/abi_mirrors.py; check "abi_mirrors.py starts the helper as a bare \"cmake\"" $?
  grep -n "abi_mirrors.py" backends/cudf/CMakeLists.txt backends/cudf-interop/CMakeLists.txt tools/abi_build.rs
  ! grep -n -A6 "abi_mirrors.py" backends/cudf/CMakeLists.txt backends/cudf-interop/CMakeLists.txt | grep -q "CMAKE_COMMAND"
  check "neither CMake rule passes CMAKE_COMMAND to abi_mirrors.py" $?
  sed -n '120,126p' tools/build_native.sh
  grep -q "Every compiler" tools/build_native.sh && grep -q 'CMake, library and the CUDA toolkit' tools/build_native.sh
  check "build_native.sh documents that CMake comes from its env" $?
  sed -n '/## Check prerequisites/,/## Build the native library/p' docs/site/guide/how-to/install-geometry-for-the-interface-you-use.md
  ! sed -n '/## Check prerequisites/,/## Build the native library/p' docs/site/guide/how-to/install-geometry-for-the-interface-you-use.md | grep -qi "cmake"
  check "install guide prerequisites do not mention CMake" $?
  grep -n "cmake" tools/ci_image/install-base.sh | head -3
  grep -qw "cmake" tools/ci_image/install-base.sh; check "CI image recipe installs a system cmake" $?
  no_cmake; check "this host has no cmake on PATH (needed for stages fail and uv)" $?
  ;;
fail)
  no_cmake || { echo "FAIL: cmake is on PATH ($(command -v cmake)); use a host without it"; exit 2; }
  tools/build_native.sh --prefix "$PREFIX" --jobs "$JOBS" --arch "$ARCH" > "$WORK/B_build_without_cmake.log" 2>&1
  st=$?; echo "build_native.sh exit status: $st"
  [ "$st" -ne 0 ]; check "native build fails without cmake on PATH" $?
  grep -n "abi_mirrors: contract digest helper cannot start: \[Errno 2\] No such file or directory: 'cmake'" "$WORK/B_build_without_cmake.log"
  check "the failure is the abi_mirrors bare-cmake error" $?
  grep -n "\[build_native\]" "$WORK/B_build_without_cmake.log"
  ;;
shim)
  [ -x "$PREFIX/env/bin/cmake" ] || { echo "FAIL: run stage fail first (it creates the env)"; exit 2; }
  make_shim
  PATH="$SHIM:$PATH" tools/build_native.sh --prefix "$PREFIX" --jobs "$JOBS" --arch "$ARCH" cudf check > "$WORK/C_build_with_shim.log" 2>&1
  st=$?; echo "build_native.sh exit status: $st"
  [ "$st" -eq 0 ]; check "recovery build succeeds with only the env's cmake on PATH" $?
  grep -n "export CUGEO_GEOMETRY_CUDF_LIBRARY" "$WORK/C_build_with_shim.log"; check "the check step printed the library path" $?
  ;;
uv)
  [ -f "$LIB" ] || { echo "FAIL: run stage shim first"; exit 2; }
  no_cmake || { echo "FAIL: cmake is on PATH; use a host without it"; exit 2; }
  export CUGEO_GEOMETRY_CUDF_LIBRARY="$LIB"
  rm -rf .venv target/release/build/cugeo-geometry-*
  uv sync --locked --no-default-groups > "$WORK/D1_uv_without_cmake.log" 2>&1
  st=$?; echo "uv sync without cmake: exit $st"
  [ "$st" -ne 0 ]; check "uv sync fails without cmake on PATH" $?
  grep -n "contract digest helper cannot start" "$WORK/D1_uv_without_cmake.log" | head -3
  grep -q "abi_build.rs" "$WORK/D1_uv_without_cmake.log" && grep -q "contract digest helper cannot start" "$WORK/D1_uv_without_cmake.log"
  check "the failure is the same helper, reached from abi_build.rs" $?
  make_shim
  PATH="$SHIM:$PATH" uv sync --locked --no-default-groups > "$WORK/D2_uv_with_shim.log" 2>&1
  st=$?; echo "uv sync with the shim: exit $st"
  [ "$st" -eq 0 ]; check "uv sync succeeds with the env's cmake on PATH" $?
  .venv/bin/python -c 'from cugeo.geometry import build_identity; b = build_identity(); print(b.cuda_sdk.version, b.cuda_sdk.provider, b.cuda_sdk.profile)'
  check "the installed package loads the native library" $?
  ;;
*) echo "stages: static | fail | shim | uv"; exit 2 ;;
esac
[ "$ok" -eq 1 ] && echo "stage $STAGE: all checks passed" || { echo "stage $STAGE: some checks failed"; exit 1; }
