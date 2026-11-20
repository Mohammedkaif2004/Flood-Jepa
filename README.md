# Flood-JEPA: Dense Joint-Embedding Prediction for Multispectral Flood Mapping

**CODS 2026 · Oral presentation** · ACM India Joint International Conference on Data Science and Management of Data, Gandhinagar, India (Dec 13–16, 2026)

Vaibhav Verma, Mohammedkaif Mohammedrafiq Kalagond, Rajal Lunkad · IISER Bhopal

[**Paper (PDF)**](paper/Flood-JEPA_CODS2026.pdf) · [Architecture](#architecture) · [ViT-T pipeline](docs/vitt_a30_pipeline.md) · [Citation](#citation)

---

Flood-JEPA adapts the dense **V-JEPA 2.1** image recipe to ten-band Sentinel-2
imagery. A compact **ViT-Tiny/16** context encoder predicts, in latent space, the
features of an EMA target encoder at masked *and* visible tokens, with deep
self-supervision at four encoder levels. After pretraining on unlabeled
WorldFloods V2 tiles, the frozen target encoder is paired with a SegUPerNet
decoder for land/water segmentation.

## Architecture

<p align="center">
  <img src="assets/flood-jepa-architecture.png" alt="Flood-JEPA architecture: (a) self-supervised pretraining with context encoder, EMA target encoder and predictor; (b) frozen target encoder with SegUPerNet-512 decoder for flood segmentation" width="100%">
</p>

<p align="center"><sub><b>Figure 1.</b> Flood-JEPA architecture (<a href="assets/flood-jepa-architecture.pdf">vector PDF</a>).
<b>(a)</b> Self-supervised pretraining on unlabeled ten-band Sentinel-2 tiles. A 2D-convolution patch embedding maps each 16 × 16 patch from 10 bands to 192 channels. The context encoder receives only the visible tokens <i>C</i> of a block-masked view, and the EMA target encoder receives all 256 tokens. Features from blocks 3, 6, 9 and 12 are layer-normalized and concatenated. A fusion MLP projects the context features, learned mask tokens are inserted at <i>M</i>, and the predictor regresses the stop-gradient target features at masked (L<sub>pred</sub>) and visible (L<sub>ctx</sub>) locations.
<b>(b)</b> Downstream, only the frozen target encoder is kept, and its four-level features feed a trainable SegUPerNet-512 decoder that predicts a land/water mask.</sub></p>

| Component | Details |
| --- | --- |
| Input | 10 Sentinel-2 bands (B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12), 256 × 256 crop, per-band WorldFloods normalisation, D4 augmentation |
| Context / target encoder | ViT-Tiny/16: 12 blocks, width 192, 3 heads, MLP 768, RoPE; 5,831,616 parameters each |
| Masking | 10 block masks, aspect ratio [0.75, 1.5], spatial scale 0.15 |
| Predictor | Fusion MLP 768 → 192 → 192, then 4 Transformer blocks, width 192, 6 heads; 2,261,184 parameters |
| Targets | LayerNorm-ed features of target blocks 3, 6, 9, 12 concatenated (768-d per token) |
| Loss | L1 on masked tokens + distance-weighted L1 on visible tokens; λc ramps 0 → 0.5 over 5–10% of training |
| Downstream | Context encoder and predictor discarded; frozen EMA target encoder + trainable SegUPerNet-512 (no raw-image skip) |
| Segmentation loss | Weighted cross-entropy + Dice + 0.5 × focal (α = 0.25, γ = 2), label 255 ignored |

More detail: [architecture notes](docs/architecture.md) · [ViT-T pipeline](docs/vitt_a30_pipeline.md) · [frozen-decoder protocol](docs/frozen_upernet_pipeline.md).

## Results

WorldFloods V2 test set (841 held-out tiles). *Frozen* = pretrained encoder kept
fixed with the benchmark UPerNet-512 decoder; *Sup.* = trained end-to-end.
Encoder parameters exclude the decoder.

| Method | Enc. params (M) | Track | mIoU | Land IoU | Water IoU | Water P | Water R | Water F1 |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OLMoEarth-B | ~114.00 | Frozen | **86.90** | **91.77** | **82.03** | 91.25 | **89.04** | **90.13** |
| U-Net | 9.41 | Sup. | 86.76 | 91.76 | 81.76 | **92.06** | 87.96 | 89.97 |
| **Flood-JEPA ViT-T/16 (ours)** | **5.83** | Frozen | 86.48 | 91.57 | 81.38 | 91.81 | 87.75 | 89.74 |
| DOFA ViT-B | 111.31 | Frozen | 86.11 | 91.37 | 80.86 | 91.85 | 87.10 | 89.41 |
| CROMA-L Optical | 303.03 | Frozen | 86.03 | 91.32 | 80.74 | 91.84 | 86.98 | 89.34 |
| TerraMind-L | ~305.66 | Frozen | 85.95 | 91.28 | 80.62 | 91.90 | 86.79 | 89.27 |
| Random ViT-B/16 | 87.17 | Sup. | 85.72 | 91.04 | 80.40 | 90.68 | 87.64 | 89.13 |
| DeepLabV3+ R50 | 23.53 | Sup. | 80.23 | 87.46 | 73.00 | 86.35 | 82.52 | 84.39 |
| GFM-Swin | 86.73 | Frozen | 69.39 | 80.61 | 58.16 | 78.46 | 69.22 | 73.55 |
| Scale-MAE ViT-L | 303.30 | Frozen | 68.33 | 80.06 | 56.60 | 78.09 | 67.29 | 72.29 |

Flood-JEPA also reaches 93.84% overall accuracy and 92.67% macro-F1. It ranks
**second among frozen pretrained encoders** while being about
19.5× smaller than OLMoEarth-B and 52× smaller than CROMA-L.

## Repository layout

```text
Flood-JEPA/
├── paper/                      # Camera-ready CODS 2026 paper
├── assets/                     # Architecture figure (PNG for the README, vector PDF)
├── src/flood_jepa/
│   ├── data/                   # WorldFloods LMDB readers, masks, supervised dataset
│   ├── models/                 # V-JEPA 2.1 wrappers, segmentation decoders
│   └── training/               # pretraining, losses, segmentation training/eval
├── configs/                    # YAML configs (pretrain_*, finetune_*, probe_*)
├── scripts/                    # launchers: setup, pretrain, finetune, evaluate
├── tests/                      # unit tests for configs, data and model contracts
├── docs/                       # architecture notes and per-variant pipelines
│   └── reports/                # pretraining reports and WorldFloods benchmark protocol
├── third_party/vjepa2/         # official V-JEPA 2 (git submodule, pinned)
└── UPSTREAM_VJEPA2_COMMIT      # pinned upstream commit, recorded in run provenance
```

### Experiment variants

| Variant | Pretrain config | Launcher | Docs |
| --- | --- | --- | --- |
| **ViT-T/16, 10-band (paper)** | `pretrain_vitt16_256_10band_a30.yaml` | `scripts/run_vitt10_a30_pipeline.sh` | [vitt_a30_pipeline.md](docs/vitt_a30_pipeline.md) |
| ViT-S/16, 10-band | `pretrain_vits16_256_10band_v100.yaml` | `scripts/run_vits10_v100_pipeline.sh` | [vits_v100_pretrain.md](docs/vits_v100_pretrain.md) |
| ViT-B/16, 10-band | `pretrain_vitb16_256_10band.yaml` | `scripts/run_vitb10_pipeline.sh` | [vitb16_pipeline.md](docs/vitb16_pipeline.md) |
| ViT-B/16 + SIGReg | `pretrain_vitb16_256_10band_sigreg.yaml` | `scripts/run_vitb10_sigreg_pipeline.sh` | [sigreg_pretraining.md](docs/sigreg_pretraining.md) |
| ViT-B/16, 4-band (transfer baseline) | `pretrain_vitb16_256_4band.yaml` | `scripts/pretrain.sh` | [architecture.md](docs/architecture.md) |

The frozen-encoder downstream protocol is described in
[frozen_upernet_pipeline.md](docs/frozen_upernet_pipeline.md) and
[the WorldFloods V2 benchmark protocol](docs/reports/WorldFloodsV2_Benchmark_protocol.txt).

## Setup

```bash
git clone --recursive https://github.com/Mohammedkaif2004/Flood-Jepa.git
cd Flood-Jepa
# already cloned without --recursive?  git submodule update --init

./scripts/setup_environment.sh            # Python 3.11/3.12 environment
export WORLDFLOODS_LMDB_DIR=/path/to/WorldFloodsv2/lmdb
./scripts/verify_worldfloods.sh           # checks train/val/test LMDBs
```

The data loaders expect the packed WorldFloods V2 LMDBs
(`worldfloods_{train,val,test}.lmdb`: 21,364 / 751 / 841 tiles, 10 bands,
512 × 512). Pretraining reads images only; labels are never returned to the
pretraining graph.

## Usage (ViT-T/16, paper model)

```bash
export WORLDFLOODS_LMDB_DIR=/path/to/WorldFloodsv2/lmdb
export GPU_IDS=0

./scripts/prepare_worldfloods_a30.sh      # verify LMDB metadata + normalisation
./scripts/run_vitt10_a30_pretrain.sh      # self-supervised JEPA pretraining

./scripts/run_vitt10_a30_finetune.sh      # frozen encoder + segmentation decoder
./scripts/evaluate_vitt10_a30.sh          # evaluate the validation-selected checkpoint
```

Fine-tuning uses the epoch-100 pretraining checkpoint by default; set
`FLOOD_JEPA_PRETRAINED=/path/to/checkpoint.pt` to use another one. The whole
sequence is also available as `./scripts/run_vitt10_a30_pipeline.sh
{smoke|pretrain|finetune|train-test|all}`.

Checkpoints, JSONL logs, metrics and provenance are written under `results/`
(git-ignored). See [docs/vitt_a30_pipeline.md](docs/vitt_a30_pipeline.md) for all
options and environment-variable overrides.

## Tests

```bash
python -m compileall -q src tests
bash -n scripts/*.sh
pytest -q
```

## Acknowledgements

Built on Meta's [V-JEPA 2](https://github.com/facebookresearch/vjepa2) (V-JEPA 2.1
encoder, predictor and masking code are imported unmodified from the pinned
submodule) and the [WorldFloods](https://github.com/spaceml-org/ml4floods)
dataset. The segmentation decoder follows the PANGAEA SegUPerNet design.

## Citation

```bibtex
@inproceedings{verma2026floodjepa,
  title     = {Flood-JEPA: Dense Joint-Embedding Prediction for Multispectral Flood Mapping},
  author    = {Verma, Vaibhav and Kalagond, Mohammedkaif Mohammedrafiq and Lunkad, Rajal},
  booktitle = {Proceedings of the ACM India Joint International Conference on Data Science and Management of Data (CODS '26)},
  year      = {2026},
  address   = {Gandhinagar, India},
  publisher = {ACM}
}
```

## License

Code in this repository is released under the [MIT License](LICENSE). The V-JEPA 2
submodule keeps its own license (`third_party/vjepa2/LICENSE`).
