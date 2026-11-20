# Flood-JEPA ViT-B/16 pipeline (full reference)

> Moved from the original top-level README. The paper model is the ViT-T/16 variant; see [vitt_a30_pipeline.md](vitt_a30_pipeline.md).


Flood-JEPA adapts Meta's V-JEPA 2.1 dense self-supervised recipe to multispectral
flood imagery. The first experiment pretrains on label-free WorldFloods V2 train
imagery at 256 x 256 pixels. It uses all ten stored Sentinel-2 channels: B2, B3,
B4, B5, B6, B7, B8, B8A, B11, and B12.

The size-reduced NVIDIA A30 variant uses a 5.83M-parameter ViT-T/16 encoder,
a four-block width-192 predictor, and a SegUPerNet-Lite-128 decoder. Its
complete pretraining graph has 13.92M parameters (8.09M trainable), and the
deployed segmentation model has 8.30M parameters. See
[the ViT-T/A30 pipeline](vitt_a30_pipeline.md).

The medium NVIDIA V100 pretraining variant uses an official 22.28M-parameter
ViT-S/16 encoder and a 12-block width-256 predictor. Its complete pretraining
graph has about 55.52M parameters, with 33.24M trainable. It defaults to FP16
AMP and all eight V100 GPUs. See
[the ViT-S/V100 pretraining pipeline](vits_v100_pretrain.md).

The upstream implementation is cloned at `third_party/vjepa2` and pinned to
commit `204698b45b3712590f06245fbfba32d3be539812`. Flood-JEPA imports its encoder,
predictor, mask generator, and mask utilities rather than maintaining rewritten
copies.

## Initial architecture

```text
WorldFloods [B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12], 10 x 256 x 256
                   |
      shared initialization, then EMA updates
          +--------+--------+
          |                 |
  context ViT-B/16     target ViT-B/16
    visible tokens       all tokens, no grad
          |                 |
          +---- predictor --+
              latent L1

downstream only:
  frozen target encoder levels 3/6/9/12
                   |
   pinned PANGAEA SegUPerNet-512 reassembly (64/32/16/8)
                   |
    PSP + top-down FPN -> land/water logits at 256 x 256
```

- Context encoder: official V-JEPA 2.1 image ViT-B/16, 12 layers, 768 dimensions,
  12 heads, RoPE, and a ten-channel `Conv2d` patch projection. A 256-pixel input
  produces a 16 x 16 grid (256 tokens).
- Target encoder: an initially identical ViT-B/16 with gradients disabled and
  weights updated by EMA (`0.99925`). Four normalized layer outputs are the
  prediction targets.
- Predictor: official V-JEPA 2.1 ViT predictor, 12 layers, 384 dimensions, 12
  heads, learned mask tokens, deep self-supervision, and prediction of both
  masked and visible-context tokens.
- Segmentation head: kept outside pretraining. The benchmark SegUPerNet decoder
  reshapes frozen target-encoder layers 3, 6, 9, and 12 into 16 x 16 maps,
  uses the learned Feature2Pyramid neck to create a 64/32/16/8 pyramid, applies
  pyramid pooling and top-down FPN fusion, and upsamples two-class logits to
  256 x 256. It has no raw-image skip.

Exact instantiated parameter counts for this configuration are:

| Phase/component | Total parameters | Trainable parameters |
| --- | ---: | ---: |
| Online/context ViT-B/16 | 87,027,456 | 87,027,456 |
| EMA target ViT-B/16 | 87,027,456 | 0 |
| 12-block, width-384 predictor | 26,315,520 | 26,315,520 |
| Complete pretraining graph | 200,370,432 | 113,342,976 |
| Frozen target encoder + SegUPerNet | 126,372,354 | 39,344,898 |

The predictor is much smaller than an encoder because its hidden width is 384
instead of 768; most transformer projection and MLP parameters scale roughly
with the square of hidden width. It is used only to form the pretraining loss
and is discarded before segmentation.

See [the architecture decision](architecture.md) for the band-embedding
analysis and the WorldFloods-to-UFO protocol.

## Setup

Use a dedicated Python 3.11 or 3.12 cloud environment, as required by the cloned
upstream package, then run:

```bash
./scripts/setup_environment.sh
export WORLDFLOODS_LMDB_DIR=/path/to/worldfloods_lmdb
./scripts/verify_worldfloods.sh
```

The LMDB reader verifies that the input is the `train` split and deliberately
does not decode or return segmentation labels during self-supervised pretraining.

Launch on the eight-GPU server:

```bash
NPROC_PER_NODE=8 ./scripts/pretrain.sh
```

For a one-GPU smoke run, set `NPROC_PER_NODE=1` and temporarily lower the batch
size, worker count, and epoch count in a copied config. Checkpoints and JSONL
training logs are written below `results/`.

After selecting a JEPA checkpoint on WorldFloods validation, run a five-step
decoder smoke test and then the 30-epoch frozen-encoder decoder training in the
foreground:

```bash
export FLOOD_JEPA_PRETRAINED=/path/to/selected/pretrain/checkpoint.pt
GPU_IDS=0 ./scripts/finetune_worldfloods.sh smoke
GPU_IDS=0,1,2,4,5,6,7 ./scripts/finetune_worldfloods.sh train
```

After the protocol is locked, `train-test` performs the same 30-epoch run and
then evaluates its validation-selected `best.pt` once on WorldFloods test:

```bash
GPU_IDS=0,1,2,4,5,6,7 ./scripts/finetune_worldfloods.sh train-test
```

An explicit eight-GPU throughput variant is also supported. It is automatically
named `flood_jepa_vitb10_256_frozen_8gpu_global16` and written to a separate
directory because global batch 16 and 1,335 updates per epoch do not match the
locked seven-GPU/global-14 benchmark:

```bash
FINETUNE_WORLD_SIZE=8 \
GPU_IDS=0,1,2,3,4,5,6,7 \
./scripts/finetune_worldfloods.sh train-test
```

The controlled run uses FP16 AMP, weighted CE + Dice + focal loss, global batch
14 on seven GPUs, seed 42, and per-update cosine decay after three warm-up
epochs from zero. Validation runs after every epoch. Logs, `last.pt`,
checkpoints every five epochs, validation-selected `best.pt`, grouped metrics,
confusion matrices, runtime measurements, and provenance are written below
`results/flood_jepa_vitb10_256_frozen/seed_42/`.

Re-evaluate `best.pt` on validation while developing. Use `EVAL_SPLIT=test`
only once the experiment and checkpoint-selection policy are frozen:

```bash
export FLOOD_JEPA_SEGMENTER="$PWD/results/flood_jepa_vitb10_256_frozen/seed_42/checkpoints/best.pt"
EVAL_SPLIT=val GPU_IDS=0,1,2,4,5,6,7 ./scripts/evaluate_worldfloods.sh
```

The earlier trainable DPT-256 experiment remains available as
`configs/finetune_worldfloods_10band_dpt.yaml`; it is a model-specific ablation,
not the common frozen-encoder benchmark.

## Experiment variants

- `configs/pretrain_vitb16_256_10band.yaml` is the primary WorldFloods experiment
  and the default used by `scripts/pretrain.sh`.
- `configs/pretrain_vits16_256_10band_v100.yaml` is the medium-size ViT-S/16
  pretraining experiment for the eight-GPU V100 server.
- `configs/pretrain_vitb16_256_4band.yaml` is retained as the common-band
  WorldFloods-to-UFO transfer baseline.

Select a different config without editing the launcher:

```bash
FLOOD_JEPA_CONFIG="$PWD/configs/pretrain_vitb16_256_4band.yaml" ./scripts/pretrain.sh
```

## Split policy

1. Self-supervised pretraining: WorldFloods official train split, images only.
2. Segmentation fitting/model selection: WorldFloods train labels and validation
   split after pretraining. The predictor and EMA target are discarded.
3. In-domain report: WorldFloods test, evaluated once after model selection.
4. Cross-sensor report: use either a separately pretrained common four-band
   model or a frozen, train-only sensor adapter/distilled four-band student. A
   ten-channel model cannot directly consume four-channel UFO tensors.

The future UFO evaluation must not use UFO labels to train the bridge. It should
report both a 10 m/px harmonized condition and a native-resolution stress test.
A 256-pixel crop covers different physical areas at Sentinel-2 and PlanetScope
native resolutions, so silently mixing native scales would confound sensor
generalization with scale shift.

## Local verification

```bash
python -m compileall -q src tests
bash -n scripts/*.sh
pytest -q
```

The final command needs the project dependencies installed. Dataset integration
checks additionally need access to the cloud LMDBs.

## Pretraining hyperparameter launcher

All ViT-B/10-band pretraining hyperparameters are centralized in
`scripts/run_vitb10_pipeline.sh`. It defaults to physical GPUs `0,2,3,4,5,6`
and supports environment-variable overrides. The launcher deliberately supports
only `smoke` and `pretrain` in this phase:

```bash
export WORLDFLOODS_LMDB_DIR=/path/to/worldfloods_lmdb
./scripts/run_vitb10_pipeline.sh smoke
./scripts/run_vitb10_pipeline.sh pretrain
```

For example, lower the batch and learning rate without editing the file:

```bash
PRETRAIN_BATCH_PER_GPU=8 PRETRAIN_LR=0.0001 \
  ./scripts/run_vitb10_pipeline.sh pretrain
```

## SIGReg experiment

The optional SIGReg experiment keeps the V-JEPA 2.1 EMA target, masked latent
prediction loss, and distance-weighted context loss intact. It adds Sketched
Isotropic Gaussian Regularization to projected, mean-pooled online-encoder
features from all four deep-supervision levels:

```text
L_total = L_prediction + lambda_context * L_context
          + lambda_sigreg * L_sigreg
```

The original config keeps SIGReg disabled. The separate experiment config and
launcher make the ablation explicit:

```bash
export WORLDFLOODS_LMDB_DIR=/path/to/worldfloods_lmdb
GPU_IDS=0 ./scripts/run_vitb10_sigreg_pipeline.sh smoke
GPU_IDS=0,1,2,3,4,5 ./scripts/run_vitb10_sigreg_pipeline.sh pretrain
```

See `docs/sigreg_pretraining.md` for the architecture, logged diagnostics,
checkpoint/resume behavior, and complete new-server setup.
