# DermFM: skin cancer detection

Does this clinical skin photo show a skin cancer? This repository fine-tunes **DermFM-Zero** to answer that. DermFM-Zero is PanDerm's ViT-L/16 (Yan et al., Nature Medicine 2025) trained further by the same authors on dermatology image-text pairs (Yan et al., arXiv 2602.10624, 2026). Its weights are gated and CC BY-NC-ND 4.0 and are never redistributed. The repository and the model were named PanDerm (`panderm`) until 7 Dec 2026.

This is a research prototype, not a diagnostic tool.

**Team:** Ankita Vemavarapu, Aeleni Deepak Reddy and Ranganaini Sai Ruchir. **Supervisor:** Dr. Anjli Varghese.

**Status: finished (7 Dec 2026).** The final model is `dermfm`. It now teaches a small network, SkinNet (skittlegit/SkinNet). The full research record is [DECISIONS.md](DECISIONS.md) (every rule, idea and result) and [docs/IDEAS.md](docs/IDEAS.md).

## The final model: `dermfm`

- **Recipe** (`configs/dermfm.yaml`): DermFM-Zero, the head trained alone for 3 epochs, then every layer with a learning rate that shrinks towards the input. Three seeds averaged, each predicting on the photo and its mirror images.
- **Data:** every dataset trained on is split 60 / 20 / 20 into training, validation and test (DECISIONS.md, section 10). 16,325 training photos from seven sources, with DDI-2 and Derm1M's mycosis fungoides photos and look-alike rashes (section 12).
- **Threshold:** the largest P(cancer) at which the sensitivities on `midas_val`, `ddi_val` and `milk10k_val`, each counting equally, average 90% (section 15).
- **Scores** (AUC, seed average, `results/dermfm/metrics.csv`; each test set scored once). "Previous" is the same recipe before DDI-2 and Derm1M joined training:

  | Test set | Photos (cancers) | AUC [95% CI] | Previous base |
  |---|---|---|---|
  | Our test split (seen in pretraining) | 3,591 (636) | 0.991 [0.987, 0.994] | 0.989 |
  | MILK10k test | 981 (724) | 0.898 [0.874, 0.919] | 0.900 |
  | MIDAS test | 277 (161) | 0.835 [0.758, 0.898] | 0.827 |
  | **DDI held out, DDI and DDI-2 combined** | 263 (50) | **0.771 [0.690, 0.845]** | 0.758 |
  | &nbsp;&nbsp;of which DDI | 133 (35) | 0.759 [0.665, 0.855] | 0.778 |
  | &nbsp;&nbsp;of which DDI-2 | 130 (15) | 0.788 [0.659, 0.919] | 0.739 |
  | Derm1M test (seen in pretraining) | 340 (170) | 0.810 [0.759, 0.859] | 0.684 |
  | DermaCon-IN | 65 (19) | 0.888 [0.699, 1.000] | 0.855 |
  | HIBA (seen in pretraining) | 279 (227) | 0.953 [0.926, 0.977] | 0.953 |
  | MED-NODE | 169 (70) | 0.930 [0.887, 0.964] | 0.917 |
  | MCR-SL | 663 (80) | 0.899 [0.777, 0.989] | 0.917 |
  | Derm7pt | 958 (294) | 0.864 [0.840, 0.890] | 0.845 |
  | Asan and Hallym | 12,144 (3,982) | 0.940 [0.935, 0.944] | 0.944 |
  | ISIC 2019 (2,138 seen in pretraining) | 4,995 (2,498) | 0.929 [0.923, 0.936] | 0.930 |


- **At the threshold, missed cancers / false alarms** (test): MIDAS 11.2% / 35.3%, combined DDI 20.0% / 44.1%, MILK10k 5.5% / 34.6%, Asan and Hallym 6.8% / 22.9%, ISIC 2019 12.5% / 17.8%. DermaCon-IN's 5,379 everyday conditions: 16.6% flagged.
- **Known weakness:** mycosis fungoides on dark skin. On DDI's skin types V–VI (10 cancers, 8 of them mycosis fungoides): 0.697 on `ddi_hold`.
- **Images it has already seen:** DermFM-Zero's pretraining included Fitzpatrick17k, all of HIBA and part of ISIC 2019. Scores there are optimistic and decided nothing (section 3).

## How it got here

What was tried, in order. Only more data of the kind the hard sets hold helped; no change of method did. The details are in DECISIONS.md.

| When | What | Result |
| --- | --- | --- |
| 24–27 Nov | DermFM-Zero chosen as the base and fine-tuned (sections 4 to 6); every dataset re-split 60 / 20 / 20 (section 10) | the base model |
| 25–27 Nov | Training longer (PA on the old splits, section 9) | worse on MIDAS: not kept |
| 27 Nov | Partial fine-tuning: only the top 2, 4 or 8 blocks train (PA, PB, PC; section 11) | no better on MIDAS, worse on DDI: not kept |
| 28–29 Nov | DDI-2 and Derm1M's mycosis fungoides photos join training (section 12) | combined DDI 0.758 to 0.771: kept, the final model |
| 29 Nov | DermFM-Zero's text side blended in; 24 test-time views (section 13) | neither helped |
| 29 Nov–1 Dec | Derm1M drawn half as often (PD; section 14) | better on validation only: dropped |
| 1 Dec | Three ways to set the threshold (section 15) | the per-set one kept: fewer missed cancers |
| 6–7 Dec | PanDerm's own fine-tuning recipe (PE; section 16) | stopped by the user after 9 of 50 epochs |
| 7 Dec | Finished (section 17); published DDI accuracies checked (section 18); renamed DermFM and cut to the final model (section 20) | |

The code, configs and runs of the ideas that were not kept are not in this repository's git history, which was trimmed on 24 Dec 2026 to the steps that led to the final model. They are in the backup folder `backups/panderm-before-dermfm-cleanup-2026-12-07/`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu && pip install -e . --no-deps
pytest                                                 # about a minute on CPU: synthetic data, a tiny ViT
```

`requirements.txt` pins the exact versions in use. The extra index gives the CPU build of PyTorch; with a GPU, install the matching torch and torchvision builds first.

**DermFM-Zero's weights:**
1. Accept the terms at huggingface.co/redlessone/DermFM-Zero and log in (`huggingface-cli login`).
2. Download `open_clip_pytorch_model.bin` to `data/weights/dermfm_zero/`.
3. Save its vision tower as `dermfm_zero_visual.pth`: the `visual.trunk.` tensors with the prefix removed and `head.` dropped. It loads into the ViT key for key ([models/panderm.py](src/skincancer/models/panderm.py)). Only this file is used afterwards, so the `.bin` can be deleted.

## Data

The label map, manifest, near-duplicate groups and splits are committed (`data/`) and frozen. The images are not in the repository: they go under `data/raw/` as laid out in [configs/data.yaml](configs/data.yaml). On this machine `data/raw`, `data/cache` and `data/extra` are links to one shared data folder.

| Dataset | Used for | Get it from |
| --- | --- | --- |
| Fitzpatrick17k | training, validation, test | github.com/mattgroh/fitzpatrick17k: `python -m skincancer.data.download_fitzpatrick17k` |
| PAD-UFES-20 | training, validation, test | Mendeley Data; merge `imgs_part_*` into `images/` |
| MRA-MIDAS | training, validation, test, by patient | Stanford AIMI on Redivis: `python -m skincancer.data.download_midas` |
| DDI | training, validation, test, by near-duplicate group | Stanford AIMI (request access); never shown in figures |
| DDI-2 | training, validation, test, by patient; joins DDI's validation and test parts | Stanford AIMI on Redivis (request access): `python -m skincancer.data.download_ddi2`, then `python -m skincancer.data.extra ddi2`; never shown in figures or shared |
| MILK10k (clinical close-ups) | training, validation, test | ISIC Archive, doi:10.34970/648456: `python -m skincancer.data.extra milk10k` |
| DermaCon-IN | test only | Harvard Dataverse: `python -m skincancer.data.download_dermacon_in` |
| HIBA, MED-NODE, MCR-SL, Derm7pt, Asan and Hallym, ISIC 2019 | test only, never trained on | `python -m skincancer.data.extra --help`, then `python -m skincancer.data.external` |
| Derm1M (mycosis fungoides and look-alike rashes) | training, validation (reported only), test | Hugging Face, gated: `python -m skincancer.data.download_derm1m`, then `python -m skincancer.data.derm1m` |

MILK10k, Derm1M and DDI-2 live in `data/extra/` (not committed) and are split 60 / 20 / 20 by `python -m skincancer.data.split_extra` into `data/extra_splits.csv`.

## Data

The label map, manifest, near-duplicate groups and splits are committed (`data/`) and frozen. The images are not in the repository: they go under `data/raw/` as laid out in [configs/data.yaml](configs/data.yaml). On this machine `data/raw`, `data/cache` and `data/extra` are links to one shared data folder.

| Dataset | Used for | Get it from |
| --- | --- | --- |
| Fitzpatrick17k | training, validation, test | github.com/mattgroh/fitzpatrick17k: `python -m skincancer.data.download_fitzpatrick17k` |
| PAD-UFES-20 | training, validation, test | Mendeley Data; merge `imgs_part_*` into `images/` |
| MRA-MIDAS | training, validation, test, by patient | Stanford AIMI on Redivis: `python -m skincancer.data.download_midas` |
| DDI | training, validation, test, by near-duplicate group | Stanford AIMI (request access); never shown in figures |
| DDI-2 | training, validation, test, by patient; joins DDI's validation and test parts | Stanford AIMI on Redivis (request access): `python -m skincancer.data.download_ddi2`, then `python -m skincancer.data.extra ddi2`; never shown in figures or shared |
| MILK10k (clinical close-ups) | training, validation, test | ISIC Archive, doi:10.34970/648456: `python -m skincancer.data.extra milk10k` |
| DermaCon-IN | test only | Harvard Dataverse: `python -m skincancer.data.download_dermacon_in` |
| HIBA, MED-NODE, MCR-SL, Derm7pt, Asan and Hallym, ISIC 2019 | test only, never trained on | `python -m skincancer.data.extra --help`, then `python -m skincancer.data.external` |
| Derm1M (mycosis fungoides and look-alike rashes) | training, validation (reported only), test | Hugging Face, gated: `python -m skincancer.data.download_derm1m`, then `python -m skincancer.data.derm1m` |

MILK10k, Derm1M and DDI-2 live in `data/extra/` (not committed) and are split 60 / 20 / 20 by `python -m skincancer.data.split_extra` into `data/extra_splits.csv`.

## Train and evaluate

```bash
bash scripts/train_base.sh                                          # the final model: 3 seeds, averaged, every test set once
python -m skincancer.train --config configs/dermfm.yaml --seed 0    # one seed
python -m skincancer.derive ensemble --exp dermfm --splits val midas_val ddi_val
python -m skincancer.evaluate --exp dermfm                          # results/dermfm/metrics.csv
python -m skincancer.plot_history --exp dermfm                      # results/dermfm/curves.png
```

A stopped seed resumes from its `last.pt`.

## Layout

```
configs/data.yaml            dataset paths and split settings
configs/dermfm.yaml          the final model
DECISIONS.md                 every rule and decision: the research record
docs/                        IDEAS (every idea and its result), DATA_PLAN, LABEL_MAP_REVIEW
src/skincancer/models/       panderm.py (PanDerm's ViT and DermFM-Zero's weights), __init__.py (the classifier head)
src/skincancer/train.py      training: head-only epochs, layer decay, early stopping
src/skincancer/predict.py    scoring a finished run; the test-set ledger
src/skincancer/evaluate.py   metrics with confidence intervals; the operating threshold
src/skincancer/derive.py     the seed average
src/skincancer/data/         label map, manifest, dedup, splits, outside sets, Derm1M, dataset and augmentation
scripts/train_base.sh        trains and scores the final model
tests/                       unit and pipeline tests; tests/configs/tiny_vit.yaml is their 4-block ViT
runs/dermfm/s<seed>/         best.pt  config.yaml  history.csv  summary.json  preds/   (local)
runs/final_ledger.csv        one row per (run, test-only set) ever scored; earlier ledgers beside it
results/dermfm/              metrics.csv: one row per set x subgroup x metric
checkpoints/dermfm/          the final model's weights (local)
```

`data/manifest.csv` has one row per image (cancer or not, type of lesion, dataset, group, split); [data/splits/SUMMARY.md](data/splits/SUMMARY.md) counts them.

## Rules the code enforces

- `val` picks the epoch; test splits never choose anything.
- The test-only sets are never scored during training. `predict --final` scores them, and refuses to score the same run on the same set twice.
- A near-duplicate group never spans two splits.
- Seeds 0, 1, 2. Results are the seed mean with a group-bootstrap 95% confidence interval.
