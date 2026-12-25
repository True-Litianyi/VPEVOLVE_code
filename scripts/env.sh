#!/usr/bin/env bash
_vpe_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export VPEVOLVE_PROJECT_ROOT="$_vpe_repo"
export VPEVOLVE_DATA_ROOT="$(cd -- "$_vpe_repo/data" && pwd)"
export TMPDIR="$VPEVOLVE_DATA_ROOT/cache/tmp"
export XDG_CACHE_HOME="$VPEVOLVE_DATA_ROOT/cache/xdg"
export PIP_CACHE_DIR="$VPEVOLVE_DATA_ROOT/cache/pip"
export npm_config_cache="$VPEVOLVE_DATA_ROOT/cache/npm"
export PYTHONPYCACHEPREFIX="$VPEVOLVE_DATA_ROOT/cache/pycache"
mkdir -p "$TMPDIR"
unset _vpe_repo
