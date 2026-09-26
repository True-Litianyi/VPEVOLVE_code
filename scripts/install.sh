#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
node -e 'if (Number(process.versions.node.split(".")[0]) < 24) throw Error("Node.js >=24 required")'
"${VPEVOLVE_PYTHON:-python3}" -c 'import sys; assert sys.version_info >= (3, 12), "Python >=3.12 required"'
"${VPEVOLVE_PYTHON:-python3}" -m venv "$VPEVOLVE_DATA_ROOT/envs/vpevolve"
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
  "$VPEVOLVE_DATA_ROOT/envs/vpevolve/bin/python" -m pip install \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  -r "$VPEVOLVE_PROJECT_ROOT/requirements/runtime.txt" -e "$VPEVOLVE_PROJECT_ROOT"
mkdir -p "$VPEVOLVE_DATA_ROOT/envs/pi-runtime"
cp "$VPEVOLVE_PROJECT_ROOT/package.json" "$VPEVOLVE_PROJECT_ROOT/package-lock.json" \
  "$VPEVOLVE_DATA_ROOT/envs/pi-runtime/"
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
  npm ci --prefix "$VPEVOLVE_DATA_ROOT/envs/pi-runtime" --registry=https://registry.npmmirror.com
