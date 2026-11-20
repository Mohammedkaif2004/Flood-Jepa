#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCHIVE="${1:-${PROJECT_ROOT}/Flood-JEPA_VIT-Small.zip}"

cd "${PROJECT_ROOT}"
zip -r "${ARCHIVE}" . \
  -x '.git/*' \
     '*/.git/*' \
     '.agents/*' \
     '.codex/*' \
     '.venv/*' \
     '.pytest_cache/*' \
     'Flood-JEPA-SIGReg-server/*' \
     'Flood-JEPA-SIGReg-server (2)/*' \
     '*/__pycache__/*' \
     '*.pyc' \
     'results/*' \
     '*.pt' \
     '*.pth' \
     '*.log' \
     '*.pid' \
     '*.zip' \
     'training_rank0.jsonl' \
     'pretraining_epoch_summary.csv'

echo "Created ${ARCHIVE}"
