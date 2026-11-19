#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PHASE="${1:-train}"
GPU_IDS="${GPU_IDS:-0}"
IFS=',' read -r -a GPU_ARRAY <<< "${GPU_IDS}"
WORLD_SIZE="${#GPU_ARRAY[@]}"
GLOBAL_BATCH_SIZE="${A30_FINETUNE_GLOBAL_BATCH_SIZE:-16}"

if (( GLOBAL_BATCH_SIZE % WORLD_SIZE != 0 )); then
  echo "A30_FINETUNE_GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE} must be divisible by ${WORLD_SIZE} GPUs" >&2
  exit 2
fi

export GPU_IDS
export WORLDFLOODS_LMDB_DIR="${WORLDFLOODS_LMDB_DIR:?Set WORLDFLOODS_LMDB_DIR to the WorldFloods V2 LMDB directory}"
export FINETUNE_WORLD_SIZE="${WORLD_SIZE}"
export FINETUNE_BATCH_PER_GPU="$((GLOBAL_BATCH_SIZE / WORLD_SIZE))"
export FLOOD_JEPA_FINETUNE_CONFIG="${PROJECT_ROOT}/configs/finetune_worldfloods_vitt10_a30.yaml"
export FLOOD_JEPA_PRETRAINED="${FLOOD_JEPA_PRETRAINED:-${PROJECT_ROOT}/results/a30/vjepa21_vitt16_worldfloods_10band_256/pretrain/seed_${SEED:-42}/checkpoints/epoch_100.pt}"
if [[ "${PHASE}" == "smoke" ]]; then
  export FINETUNE_EXPERIMENT_NAME="${FINETUNE_EXPERIMENT_NAME:-smoke_flood_jepa_vitt10_a30}"
  export FINETUNE_OUTPUT="${FINETUNE_OUTPUT:-${PROJECT_ROOT}/results/a30/smoke_vitt16_worldfloods_10band_256/finetune/seed_${SEED:-42}}"
else
  export FINETUNE_EXPERIMENT_NAME="${FINETUNE_EXPERIMENT_NAME:-flood_jepa_vitt10_256_seg_upernet128_a30}"
  export FINETUNE_OUTPUT="${FINETUNE_OUTPUT:-${PROJECT_ROOT}/results/a30/vjepa21_vitt16_worldfloods_10band_256/finetune/seed_${SEED:-42}}"
fi
export FINETUNE_DTYPE="${FINETUNE_DTYPE:-bfloat16}"
export FINETUNE_DECODER_LABEL="SegUPerNet-Lite"
export FINETUNE_DECODER_DIM=128

exec "${PROJECT_ROOT}/scripts/finetune_worldfloods.sh" "${PHASE}"
