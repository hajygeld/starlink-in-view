#!/usr/bin/env bash
# Prerequisites for building NVIDIA cuGeo on Ubuntu 24.04 (WSL2).
# The CUDA toolkit, GCC, CMake and Python come from cuGeo's own conda lock,
# so no apt CUDA toolkit is needed. The Windows driver supplies libcuda.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

sudo -E apt-get install -y -qq git build-essential curl ca-certificates pkg-config unzip bzip2 \
  libproj-dev proj-bin proj-data libtiff-dev libclang-dev clang sqlite3 >/dev/null
echo "PROJ $(pkg-config --modversion proj)  libtiff $(pkg-config --modversion libtiff-4)"

mkdir -p "$HOME/.local/bin"
if ! command -v micromamba >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/micromamba" ]; then
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$HOME/.local" bin/micromamba
fi
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
fi
if [ ! -x "$HOME/.cargo/bin/rustup" ]; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --default-toolchain none --profile minimal >/dev/null 2>&1
fi

grep -q 'cugeo-env' "$HOME/.bashrc" || cat >> "$HOME/.bashrc" <<'EOF'
# cugeo-env
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
EOF
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
micromamba --version
uv --version
rustup --version 2>/dev/null | head -1
