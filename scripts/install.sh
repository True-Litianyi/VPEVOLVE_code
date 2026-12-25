#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
node -e 'if (Number(process.versions.node.split(".")[0]) < 24) throw Error("Node.js >=24 required")'
default_python=$(command -v python3.12 || command -v python3)
"${VPEVOLVE_PYTHON:-$default_python}" -c 'import sys; assert sys.version_info >= (3, 12), "Python >=3.12 required"'
"${VPEVOLVE_PYTHON:-$default_python}" -m venv "$VPEVOLVE_DATA_ROOT/envs/vpevolve"
"$VPEVOLVE_DATA_ROOT/envs/vpevolve/bin/python" -m pip install \
  -r "$VPEVOLVE_PROJECT_ROOT/requirements/runtime.txt" -e "$VPEVOLVE_PROJECT_ROOT"
mkdir -p "$VPEVOLVE_DATA_ROOT/envs/pi-runtime"
cp "$VPEVOLVE_PROJECT_ROOT/package.json" "$VPEVOLVE_PROJECT_ROOT/package-lock.json" \
  "$VPEVOLVE_DATA_ROOT/envs/pi-runtime/"
npm ci --prefix "$VPEVOLVE_DATA_ROOT/envs/pi-runtime"
