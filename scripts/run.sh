#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec "${VPEVOLVE_PYTHON:-$VPEVOLVE_DATA_ROOT/envs/vpevolve/bin/python}" \
  "$VPEVOLVE_PROJECT_ROOT/experiments/run.py" "$@"
