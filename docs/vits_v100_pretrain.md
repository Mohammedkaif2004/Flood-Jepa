# Flood-JEPA ViT-S/16 Pretraining Pipeline for NVIDIA V100

## Purpose

This is the medium-size Flood-JEPA pretraining experiment selected after the
size study. It keeps the WorldFloods ten-band 256-pixel setup but reduces the
current ViT-B baseline to an official V-JEPA 2.1 ViT-S/16 encoder with a
12-block, width-256 predictor.

## Transformer Specification

| Property | Value |
| --- | ---: |
| Architecture | ViT-Small/16 |
| Input | 10 x 256 x 256 |
| Patch projection | 10 channels, 16 x 16 patches |
| Spatial token grid | 16 x 16 |
| Spatial tokens | 256 |
| Encoder blocks | 12 |
| Encoder width | 384 |
| Encoder heads | 6 |
| Encoder head dimension | 64 |
| Encoder MLP ratio / hidden width | 4 / 1536 |
| Feature blocks | 3, 6, 9, 12 |
| Predictor blocks | 12 |
| Predictor width | 256 |
| Predictor heads | 8 |
| Predictor head dimension | 32 |
| Predictor MLP ratio / hidden width | 4 / 1024 |
| Positional representation | rotary position embedding |
| Modality embedding | disabled |

## Parameter Accounting

| Component | Parameters | Trainable during pretraining |
| --- | ---: | ---: |
| Online/context ViT-S/16 | 22.28M | 22.28M |
| EMA target ViT-S/16 | 22.28M | 0 |
| 12-block width-256 predictor | 10.96M | 10.96M |
| Complete pretraining graph | 55.52M | 33.24M |

The predictor is discarded before segmentation. Downstream fine-tuning should
load the selected target encoder checkpoint and attach a decoder in a separate
experiment.

## V100 Runtime Policy

V100 GPUs do not provide native BF16 Tensor Core acceleration, so this launcher
defaults to FP16 AMP. The default global batch is 64 across all selected GPUs.
On eight GPUs that is batch 8 per GPU.

| V100 GPUs | Batch/GPU | Global batch |
| ---: | ---: | ---: |
| 1 | 64 | 64 |
| 2 | 32 | 64 |
| 4 | 16 | 64 |
| 8 | 8 | 64 |

If memory is tight, set `V100_PRETRAIN_GLOBAL_BATCH_SIZE=32`.

## Directories

```text
results/v100/
  vjepa21_vits16_worldfloods_10band_256/
    pretrain/seed_42/
  smoke_vits16_worldfloods_10band_256/
```

## Commands

Set `WORLDFLOODS_LMDB_DIR` to the WorldFloods V2 LMDB directory before launching.

```bash
cd /path/to/Flood-JEPA
export WORLDFLOODS_LMDB_DIR=/path/to/WorldFloodsv2/lmdb
conda activate sam2

export GPU_IDS=0,1,2,3,4,5,6,7
export PRETRAIN_DTYPE=float16
export TMPDIR=/tmp/flood-jepa-v100
mkdir -p "$TMPDIR"

./scripts/run_vits10_v100_pipeline.sh smoke
./scripts/run_vits10_v100_pipeline.sh pretrain
```

To package the codebase for transfer:

```bash
./scripts/package_vits10_v100.sh
```

By default this writes `Flood-JEPA_VIT-Small.zip` at the project root.
