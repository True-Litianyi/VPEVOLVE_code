#!/usr/bin/env bash
# Source from any cwd. No tools are started and no API calls are made.
_vpe_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export VPEVOLVE_PROJECT_ROOT="$_vpe_repo"
export VPEVOLVE_DATA_ROOT="$(cd -- "$_vpe_repo/data" && pwd)"
export TMPDIR="$VPEVOLVE_DATA_ROOT/cache/tmp"
export XDG_CACHE_HOME="$VPEVOLVE_DATA_ROOT/cache/xdg"
export UV_CACHE_DIR="$VPEVOLVE_DATA_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$VPEVOLVE_DATA_ROOT/envs/python"
export npm_config_cache="$VPEVOLVE_DATA_ROOT/cache/npm"
export PYTHONPYCACHEPREFIX="$VPEVOLVE_DATA_ROOT/cache/pycache"
export RUFF_CACHE_DIR="$VPEVOLVE_DATA_ROOT/cache/ruff"
export PIP_CACHE_DIR="$VPEVOLVE_DATA_ROOT/cache/pip"
export CONDA_ENVS_PATH="$VPEVOLVE_DATA_ROOT/envs"
export CONDA_REGISTER_ENVS=false
export XDG_CONFIG_HOME="$VPEVOLVE_DATA_ROOT/cache/config"
export XDG_DATA_HOME="$VPEVOLVE_DATA_ROOT/cache/share"
export CONDA_PKGS_DIRS="$VPEVOLVE_DATA_ROOT/cache/conda"
export HF_HOME="$VPEVOLVE_DATA_ROOT/cache/huggingface"
export HF_ENDPOINT=https://hf-mirror.com
export TORCH_HOME="$VPEVOLVE_DATA_ROOT/cache/torch"
export TORCH_EXTENSIONS_DIR="$VPEVOLVE_DATA_ROOT/cache/torch-extensions"
export FLASHINFER_WORKSPACE_BASE="$VPEVOLVE_DATA_ROOT/cache/flashinfer"
export TRITON_CACHE_DIR="$VPEVOLVE_DATA_ROOT/cache/triton"
export CUDA_CACHE_PATH="$VPEVOLVE_DATA_ROOT/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$VPEVOLVE_DATA_ROOT/cache/torchinductor"
export NUMBA_CACHE_DIR="$VPEVOLVE_DATA_ROOT/cache/numba"
export MPLCONFIGDIR="$VPEVOLVE_DATA_ROOT/cache/matplotlib"
export VLLM_CONFIG_ROOT="$VPEVOLVE_DATA_ROOT/cache/vllm-config"
export VLLM_CACHE_ROOT="$VPEVOLVE_DATA_ROOT/cache/vllm"
export CARGO_HOME="$VPEVOLVE_DATA_ROOT/cache/cargo"
export RUSTUP_HOME="$VPEVOLVE_DATA_ROOT/cache/rustup"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export RAY_TMPDIR="$VPEVOLVE_DATA_ROOT/cache/ray"
mkdir -p "$TMPDIR"
unset _vpe_repo
