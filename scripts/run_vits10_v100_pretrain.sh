#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PHASE="${1:-pretrain}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6,7}"
IFS=',' read -r -a GPU_ARRAY <<< "${GPU_IDS}"
WORLD_SIZE="${#GPU_ARRAY[@]}"
GLOBAL_BATCH_SIZE="${V100_PRETRAIN_GLOBAL_BATCH_SIZE:-64}"

if (( GLOBAL_BATCH_SIZE % WORLD_SIZE != 0 )); then
  echo "V100_PRETRAIN_GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE} must be divisible by ${WORLD_SIZE} GPUs" >&2
  exit 2
fi

export GPU_IDS
export WORLDFLOODS_LMDB_DIR="${WORLDFLOODS_LMDB_DIR:?Set WORLDFLOODS_LMDB_DIR to the WorldFloods V2 LMDB directory}"
export PRETRAIN_CONFIG="${PROJECT_ROOT}/configs/pretrain_vits16_256_10band_v100.yaml"
export MODEL_NAME=vit_small
export ENCODER_DIM=384
export PREDICTOR_DEPTH=12
export PREDICTOR_DIM=256
export PREDICTOR_HEADS=8
export PRETRAIN_BATCH_PER_GPU="$((GLOBAL_BATCH_SIZE / WORLD_SIZE))"
export PRETRAIN_DTYPE="${PRETRAIN_DTYPE:-float16}"
export ACTIVATION_CHECKPOINTING="${ACTIVATION_CHECKPOINTING:-true}"
export PRETRAIN_OUTPUT="${PRETRAIN_OUTPUT:-${PROJECT_ROOT}/results/v100/vjepa21_vits16_worldfloods_10band_256/pretrain/seed_${SEED:-42}}"
export SMOKE_OUTPUT="${SMOKE_OUTPUT:-${PROJECT_ROOT}/results/v100/smoke_vits16_worldfloods_10band_256/seed_${SEED:-42}}"

exec "${PROJECT_ROOT}/scripts/run_vitb10_pipeline.sh" "${PHASE}"
