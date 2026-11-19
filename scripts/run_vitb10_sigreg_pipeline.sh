#!/usr/bin/env bash
set -euo pipefail

# Dedicated WorldFloods V2 ViT-B/16 + SIGReg experiment.
# Usage: ./scripts/run_vitb10_sigreg_pipeline.sh {smoke|pretrain}

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export PRETRAIN_CONFIG="${PROJECT_ROOT}/configs/pretrain_vitb16_256_10band_sigreg.yaml"
export SIGREG_ENABLED="${SIGREG_ENABLED:-true}"
export SIGREG_WEIGHT="${SIGREG_WEIGHT:-0.05}"
export SIGREG_NUM_PROJECTIONS="${SIGREG_NUM_PROJECTIONS:-256}"
export SIGREG_NUM_KNOTS="${SIGREG_NUM_KNOTS:-17}"
export SIGREG_T_MAX="${SIGREG_T_MAX:-3.0}"
export SIGREG_PROJECTOR_HIDDEN_DIM="${SIGREG_PROJECTOR_HIDDEN_DIM:-2048}"
export SIGREG_PROJECTOR_OUTPUT_DIM="${SIGREG_PROJECTOR_OUTPUT_DIM:-128}"
export PRETRAIN_BATCH_PER_GPU="${PRETRAIN_BATCH_PER_GPU:-8}"
export PRETRAIN_LR="${PRETRAIN_LR:-0.0001}"
export PRETRAIN_OUTPUT="${PRETRAIN_OUTPUT:-${PROJECT_ROOT}/results/vjepa21_vitb16_worldfloods_10band_256_sigreg/seed_${SEED:-42}}"
export SMOKE_OUTPUT="${SMOKE_OUTPUT:-${PROJECT_ROOT}/results/smoke_vitb16_worldfloods_10band_sigreg/seed_${SEED:-42}}"

exec "${PROJECT_ROOT}/scripts/run_vitb10_pipeline.sh" "${1:-pretrain}"
