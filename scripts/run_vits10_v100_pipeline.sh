#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PHASE="${1:-help}"

case "${PHASE}" in
  smoke)
    "${PROJECT_ROOT}/scripts/run_vits10_v100_pretrain.sh" smoke
    ;;
  pretrain)
    "${PROJECT_ROOT}/scripts/run_vits10_v100_pretrain.sh" pretrain
    ;;
  *)
    echo "Usage: $0 {smoke|pretrain}" >&2
    exit 2
    ;;
esac
