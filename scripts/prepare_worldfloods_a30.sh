#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"
export WORLDFLOODS_LMDB_DIR="${WORLDFLOODS_LMDB_DIR:?Set WORLDFLOODS_LMDB_DIR to the WorldFloods V2 LMDB directory}"

SCAN_FLAG=()
if [[ "${WORLDFLOODS_VERIFY_SCAN:-false}" == "true" ]]; then
  SCAN_FLAG=(--scan)
fi

python "${PROJECT_ROOT}/scripts/verify_worldfloods_lmdb_metadata.py" \
  --lmdb-dir "${WORLDFLOODS_LMDB_DIR}" \
  "${SCAN_FLAG[@]}"
