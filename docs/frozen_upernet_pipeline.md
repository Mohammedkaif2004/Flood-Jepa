# Frozen Flood-JEPA + benchmark SegUPerNet-512 pipeline

## Objective

Measure how much flood-segmentation information is already present in the
pretrained Flood-JEPA representation without allowing WorldFloods pixel labels
to alter the encoder. The EMA target encoder from the validation-selected
pretraining checkpoint is frozen; only the locally implemented, pinned
PANGAEA SegUPerNet is optimized.

## Architecture

```text
10 Sentinel-2 bands, 256 x 256
               |
      frozen target ViT-B/16
       (12 blocks, width 768)
               |
   taps after blocks 3, 6, 9, 12
     four [B, 256, 768] tensors
               |
 reshape to four [B, 768, 16, 16] maps
               |
 pinned PANGAEA Feature2Pyramid
 learned 4x/2x upsampling, identity, max-pooling
               |
  reassembled 768-channel feature pyramid
  P1: 768 x 64 x 64   (stride 4)
  P2: 768 x 32 x 32   (stride 8)
  P3: 768 x 16 x 16   (stride 16)
  P4: 768 x  8 x  8   (stride 32)
               |
 P4 -> pyramid pooling at 1, 2, 3, 6 bins
               |
 top-down FPN: P4 -> P3 -> P2 -> P1
               |
 resize P1/P2/P3/P4 to 64 x 64 and concatenate
               |
 3 x 3 bottleneck: 2048 -> 512, SyncBatchNorm, ReLU
               |
       Dropout2d(0.1) + 1 x 1 classifier
               |
 bilinear upsample -> [B, 2, 256, 256]
               |
       land/water segmentation
```

There is no raw-image skip. This prevents a spectral shortcut in the decoder
from hiding weak encoder representations.

## Thirty-epoch training protocol

- Data: official WorldFloods train split, all ten bands, one random 256-pixel
  crop per tile. Ten attempts seek any supervised pixel, followed by a
  guaranteed supervised-pixel fallback; tiles are never substituted.
- Labels: land 0, water 1, cloud/invalid/no-data 255 ignored.
- Augmentation in raw-value space: D4 with probability 0.5 (identity included), plus a uniform rotation in
  [-90, 90] degrees with probability 0.2. Image interpolation is bilinear;
  mask interpolation is nearest-neighbor and newly exposed pixels are ignored.
  An augmentation that removes every supervised pixel is reverted.
- Encoder: EMA target encoder from pretraining epoch 100, frozen and in eval mode.
- Trainable module: pinned SegUPerNet-512 only.
- Loss: 1.0 weighted cross-entropy + 1.0 Dice + 0.5 focal; focal alpha
  0.25 and gamma 2.0; ignore index 255 for every term.
- Optimizer: AdamW, decoder LR 2e-5, weight decay 0.01, betas (0.9, 0.999),
  epsilon 1e-8.
- Schedule: optimizer-step-wise cosine decay to 1e-6 after a three-epoch
  linear warm-up from zero.
- Runtime: FP16 AMP, seven GPUs, batch 2/GPU, global batch 14, four workers/GPU.
- Seed: 42.
- Gradient clipping: global norm 1.0.
- Validation: every epoch on all 751 complete tiles, reconstructed from the
  four deterministic 256-pixel quadrants before metrics are computed.
- Selection: maximum validation global mIoU.
- Checkpoints: latest each epoch, periodic every five epochs, and best validation model.

The downstream model contains 126,372,354 parameters: 87,027,456 frozen
Flood-JEPA target-encoder parameters and 39,344,898 trainable SegUPerNet
parameters. Counts are regenerated from the instantiated run and saved to
`config/parameters.json`. Per-epoch validation metrics and all loss
components are saved in `metrics/training_history.csv`; complete grouped,
confusion, runtime, and provenance artifacts follow the executable benchmark
directory contract.

The WorldFloods test split is evaluated once using `best.pt`, only after the
checkpoint and protocol have been locked. UFO remains untouched during this
stage.

Use `./scripts/finetune_worldfloods.sh train` while developing. Once the
protocol is locked, `./scripts/finetune_worldfloods.sh train-test` runs training
and then evaluates the validation-selected `best.pt`, writing
`metrics/test_metrics.json` and `metrics/test_per_sample_metrics.csv` in the
same run directory. The checkpoint loader verifies
the expected ten-band ViT-B/16 pretraining contract and rejects evaluation with
a decoder or pretraining configuration that differs from the saved provenance.
