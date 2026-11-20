# Flood-JEPA ViT-T/16 pipeline for NVIDIA A30

## Purpose

This is the size-reduced Flood-JEPA experiment. It preserves the ten-band,
256-pixel WorldFloods data contract and latent JEPA objective while replacing
the ViT-B encoder and SegUPerNet-512 decoder with a ViT-T encoder and
SegUPerNet-Lite-128. It is a separately named efficiency experiment; it does
not overwrite the ViT-B benchmark run.

## Transformer specification

### Online/context and EMA target encoders

| Property | Value |
| --- | ---: |
| Architecture | ViT-Tiny/16 |
| Input | 10 x 256 x 256 |
| Patch projection | 10 channels, 16 x 16 patches |
| Spatial token grid | 16 x 16 |
| Spatial tokens | 256 |
| Transformer blocks | 12 |
| Embedding width | 192 |
| Attention heads | 3 |
| Head dimension | 64 |
| MLP ratio / hidden width | 4 / 768 |
| Feature blocks | 3, 6, 9, 12 |
| Positional representation | rotary position embedding |
| Attention implementation | scaled dot-product attention |
| Modality embedding | disabled |
| Parameters per encoder | 5,831,616 |

The target encoder has the same topology, receives no gradients, remains in
evaluation mode, and is updated from the online encoder with EMA momentum
0.99925.

### Predictor

| Property | Value |
| --- | ---: |
| Blocks | 4 |
| Width | 192 |
| Attention heads | 6 |
| Head dimension | 32 |
| MLP ratio / hidden width | 4 / 768 |
| Deep prediction levels | 4 |
| Mask tokens | learned, one mask family |
| Predict masked and context tokens | yes |
| Parameters | 2,261,184 |

### Parameter accounting

| Component | Total | Trainable during pretraining |
| --- | ---: | ---: |
| Online/context encoder | 5,831,616 | 5,831,616 |
| EMA target encoder | 5,831,616 | 0 |
| Predictor | 2,261,184 | 2,261,184 |
| Complete pretraining graph | 13,924,416 | 8,092,800 |

## Downstream segmentation model

Four encoder outputs are reshaped to 16 x 16 maps and passed through the
PANGAEA-style learned Feature2Pyramid neck. It creates 64, 32, 16, and 8 pixel
feature levels. Pyramid pooling uses scales 1, 2, 3, and 6, followed by a
top-down FPN, width-128 fusion, dropout 0.1, a two-class classifier, and
bilinear output upsampling.

| Component | Parameters |
| --- | ---: |
| Frozen ViT-T encoder | 5,831,616 |
| Trainable SegUPerNet-Lite-128 | 2,463,426 |
| Deployed segmentation model | 8,295,042 |

The decoder has no raw-image skip. Segmentation quality must therefore come
through the pretrained representation.

## A30 runtime policy

The A30 has 24 GB HBM2 and supports BF16 Tensor Core execution. Both stages
therefore default to BF16 autocast. The launchers keep global batch size fixed
when the number of GPUs changes:

| A30 GPUs | Pretrain batch/GPU | Pretrain global | Fine-tune batch/GPU | Fine-tune global |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 32 | 16 | 16 |
| 2 | 16 | 32 | 8 | 16 |
| 4 | 8 | 32 | 4 | 16 |
| 8 | 4 | 32 | 2 | 16 |

Only GPU counts that divide the requested global batch are accepted. Override
the defaults with `A30_PRETRAIN_GLOBAL_BATCH_SIZE` and
`A30_FINETUNE_GLOBAL_BATCH_SIZE` after confirming memory with a smoke run.

## Hyperparameters

Pretraining uses 100 epochs, AdamW, LR 2e-4, ten warm-up epochs, final LR 1e-6,
weight decay 0.04 -> 0.4, gradient clipping 1.0, and the existing dense latent
prediction plus distance-weighted context objective. The predictor context
weight warms from 5% to 10% of training. Checkpoints are saved every ten
epochs.

Frozen-encoder segmentation uses 30 epochs, AdamW, decoder LR 2e-5, weight
decay 0.01, three warm-up epochs, per-step cosine decay to 1e-6, and
`CE + Dice + 0.5 Focal`. Validation runs after every epoch and `best.pt` is
selected only by validation global mIoU.

## Directories

```text
results/a30/
  vjepa21_vitt16_worldfloods_10band_256/
    pretrain/seed_42/
    finetune/seed_42/
  smoke_vitt16_worldfloods_10band_256/
```

## Commands

Set the WorldFloods V2 LMDB directory (required) and the GPU to use:

```bash
export WORLDFLOODS_LMDB_DIR=/path/to/WorldFloodsv2/lmdb
export GPU_IDS=0
```

Verify the train/val/test LMDB metadata and normalization values before
training:

```bash
./scripts/prepare_worldfloods_a30.sh
```

For a full tqdm record scan:

```bash
WORLDFLOODS_VERIFY_SCAN=true ./scripts/prepare_worldfloods_a30.sh
```

Change `GPU_IDS` to `0,1`, `0,1,2,3`, or `0,1,2,3,4,5,6,7` according to the
A30 server.

Run a complete five-step pretraining plus decoder smoke test:

```bash
./scripts/run_vitt10_a30_pipeline.sh smoke
```

Run only pretraining:

```bash
./scripts/run_vitt10_a30_pipeline.sh pretrain
```

After selecting a pretraining checkpoint, run decoder training without test:

```bash
export FLOOD_JEPA_PRETRAINED="$PWD/results/a30/vjepa21_vitt16_worldfloods_10band_256/pretrain/seed_42/checkpoints/epoch_100.pt"
./scripts/run_vitt10_a30_pipeline.sh finetune
```

Run fine-tuning followed by the single held-out test evaluation:

```bash
./scripts/run_vitt10_a30_pipeline.sh train-test
```

Run pretraining, fine-tuning, validation, and testing sequentially:

```bash
./scripts/run_vitt10_a30_pipeline.sh all
```

Package the repository for transfer:

```bash
./scripts/package_vitt10_a30.sh
```

By default this writes `Flood-JEPA_VIT-Tiny_A30.zip` at the project root.
