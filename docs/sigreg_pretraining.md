# Flood-JEPA + SIGReg pretraining

## What this experiment changes

This is a controlled auxiliary-loss experiment, not a full replacement of
V-JEPA 2.1 by LeJEPA. The online/target encoders, EMA update, 12-block predictor,
four-level deep supervision, structured masks, prediction loss, and context loss
remain unchanged.

For each context-mask view, the implementation:

1. splits the online context tensor into the four 768-dimensional encoder levels;
2. averages visible patch tokens independently at each level;
3. applies one shared `768 -> 2048 -> 128` MLP projector;
4. samples random unit directions in the 128-dimensional projection space;
5. compares each one-dimensional empirical characteristic function with that of
   a standard Gaussian using the Epps--Pulley statistic; and
6. averages the empirical moments across all DDP ranks before computing SIGReg.

The optimized loss is:

```text
L_total = L_V-JEPA2.1 + 0.05 * L_SIGReg
L_V-JEPA2.1 = L_prediction + lambda_context * L_context
```

The projector is used only during pretraining. Downstream segmentation loads the
online or EMA target encoder exactly as before and discards both predictor and
SIGReg projector.

## Important scientific interpretation

The reference LeJEPA method uses SIGReg as part of a different end-to-end recipe
without an EMA teacher. This repository intentionally tests a narrower question:
whether an auxiliary Gaussian-distribution constraint improves the existing
Flood-JEPA/V-JEPA 2.1 representation. Report it as **V-JEPA 2.1 + auxiliary
SIGReg**, not as a reproduction of LeJEPA.

## New-server setup

Clone/copy the repository and enter it:

```bash
cd /path/to/Flood-JEPA
```

Activate the server's PyTorch environment and install the project in editable
mode. The environment must contain a CUDA-enabled PyTorch build compatible with
the server driver:

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate sam2
python -m pip install -e .
```

Verify CUDA and imports:

```bash
python - <<'PY'
import torch
import flood_jepa
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("gpu count:", torch.cuda.device_count())
PY
```

Set the LMDB parent directory. It must contain
`worldfloods_train.lmdb`:

```bash
export WORLDFLOODS_LMDB_DIR=/absolute/path/to/WorldFloodsv2/lmdb
test -d "$WORLDFLOODS_LMDB_DIR/worldfloods_train.lmdb"
```

Use node-local temporary storage rather than a network filesystem:

```bash
export FLOOD_JEPA_TMPDIR=/tmp/flood-jepa-$USER
mkdir -p "$FLOOD_JEPA_TMPDIR"
```

## Required smoke test

Choose the physical GPU IDs available on the new server. This five-step run
checks the dataset, forward graph, SIGReg distributed path, backward graph, and
checkpoint writer:

```bash
GPU_IDS=0 \
SMOKE_STEPS=5 \
SMOKE_BATCH_PER_GPU=2 \
./scripts/run_vitb10_sigreg_pipeline.sh smoke
```

The progress bar must show finite `loss`, `pred`, `context`, and `sigreg` values.
The smoke checkpoint is written below
`results/smoke_vitb16_worldfloods_10band_sigreg/seed_42/checkpoints/`.

## Full pretraining

To make the comparison with the completed baseline controlled, keep its global
batch of 48 (`6 GPUs x 8 images/GPU`) when the new server permits it:

```bash
GPU_IDS=0,1,2,3,4,5 \
PRETRAIN_EPOCHS=100 \
PRETRAIN_BATCH_PER_GPU=8 \
PRETRAIN_LR=0.0001 \
./scripts/run_vitb10_sigreg_pipeline.sh pretrain
```

This runs in the foreground with the tqdm bar. The default output is:

```text
results/vjepa21_vitb16_worldfloods_10band_256_sigreg/seed_42/
```

It contains `resolved_config.json`, `training_rank0.jsonl`, and checkpoints every
10 epochs plus `latest.pt`. SIGReg checkpoints also store `sigreg_projector`, so
resume is exact.

If the new server has a different GPU count, record the resulting global batch
and treat that run as a joint SIGReg/batch-size ablation. Do not silently compare
it with the old run as though SIGReg were the only changed variable.

Resume from the latest checkpoint with the same GPU count and batch size:

```bash
GPU_IDS=0,1,2,3,4,5 \
PRETRAIN_BATCH_PER_GPU=8 \
PRETRAIN_LR=0.0001 \
PRETRAIN_RESUME="$PWD/results/vjepa21_vitb16_worldfloods_10band_256_sigreg/seed_42/checkpoints/latest.pt" \
./scripts/run_vitb10_sigreg_pipeline.sh pretrain
```

## Curves and checkpoint selection

Generate loss curves after or during the run:

```bash
RUN_DIR="$PWD/results/vjepa21_vitb16_worldfloods_10band_256_sigreg/seed_42"
python scripts/plot_pretrain_curves.py "$RUN_DIR/training_rank0.jsonl"
```

Do not select a checkpoint from total training loss alone. Use the existing
validation-only frozen linear-probe sweep, and compare the winning SIGReg encoder
against the original epoch-100 baseline under the identical probe protocol.

## First experiment and ablations

Keep every non-SIGReg setting identical to the completed baseline. Start with
`SIGREG_WEIGHT=0.05`. If the weighted SIGReg contribution dominates the JEPA
loss or training becomes unstable, test `0.01` and `0.02`; if it remains near
zero from initialization, also test `0.1`. Freeze the choice using validation
linear probes, never WorldFloods test or UFO labels.

## References

- Balestriero and LeCun, [LeJEPA: Provable and Scalable Self-Supervised Learning
  Without the Heuristics](https://arxiv.org/abs/2511.08544).
- The authors' [LeJEPA/SIGReg reference implementation](https://github.com/rbalestr-lab/lejepa).

The implementation in Flood-JEPA is an independent PyTorch implementation of
the published Epps--Pulley/SIGReg formulation adapted to the existing dense,
deeply supervised V-JEPA 2.1 graph.
