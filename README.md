# PanDerm: skin cancer detection

Skin cancer detection from clinical skin photos: the model tells whether a photo shows a skin cancer. This repository fine-tunes **DermFM-Zero** on clinical photos. DermFM-Zero is PanDerm's ViT-L/16 (Yan et al., Nature Medicine 2025) trained further by the same authors on dermatology image-text pairs (Yan et al., arXiv 2602.10624, 2026). Its weights are gated and CC BY-NC-ND 4.0, and they are never redistributed.

The model trains on about 16,300 photos from seven sources (60% of each). It is tested on:
- held-back photos from those sources;
- MIDAS (Stanford) and DDI (Stanford, all skin types; with DDI-2, Asian patients, as one DDI);
- DermaCon-IN (India);
- six outside sets it never trains on: HIBA (Argentina), MED-NODE (Netherlands), MCR-SL (Norway), Derm7pt (Italy), Asan and Hallym (Korea), ISIC 2019.

This is a research prototype, not a diagnostic tool.

**Team:** Ankita Vemavarapu, Aeleni Deepak Reddy and Ranganaini Sai Ruchir. **Supervisor:** Dr. Anjli Varghese.

**Read [DECISIONS.md](DECISIONS.md) before changing anything.** It holds the rules for labels, splits, training, evaluation and how ideas are judged, and the code enforces them.

## The current model

`panderm` (`configs/panderm.yaml`), the base model:
- **Recipe:** DermFM-Zero, the head trained alone for 3 epochs, then every layer with a learning rate that shrinks towards the input. Three seeds, averaged, predicting on each image and its mirror images.
- **Threshold:** set so that the sensitivities on `midas_val`, `ddi_val` and `milk10k_val`, each counting equally, average 90% (since 1 Dec; DECISIONS.md, section 15).
- **Training data:** every dataset trained on is split 60 / 20 / 20 into training, validation and test (27 Nov 2026; DECISIONS.md, section 10). Since 28–29 Nov (section 12) training also holds DDI-2 and Derm1M's mycosis fungoides photos and look-alike rashes: 16,325 training photos.
- **Scores** (AUC, seed average, `results/panderm/metrics.csv`; each test set scored once). The previous base model, which trained on neither DDI-2 nor Derm1M, is beside it:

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

  The previous base model's DDI-2 and Derm1M scores are on the same photos, scored afterwards from its kept weights.
- **Known weakness: mycosis fungoides on dark skin.** On DDI's skin types V–VI (42 photos, 10 cancers, 8 of them mycosis fungoides) the model is worse than the previous one: 0.659 against 0.806 on `ddi_val`, 0.697 against 0.759 on `ddi_hold`. Outside mycosis fungoides it is better (DDI's part of `ddi_val` without it: 0.839 against 0.783). The likely cause is Derm1M's web and atlas photos of mycosis fungoides, which look unlike DDI's clinic photos of it on dark skin (DECISIONS.md, section 12).
- **Partial fine-tuning (ideas PA, PB, PC; section 11):** none kept. Training only the top 2, 4 or 8 of 24 blocks was no better on MIDAS and clearly worse on DDI's held-out photos (PB 0.757, PC 0.739, against 0.778).
- **Derm1M drawn half as often (idea PD; section 14):** dropped. It looked better on validation (combined DDI 0.824 against 0.781, dark skin 0.856 against 0.659) but not on test (combined DDI 0.780, dark skin 0.697, both level), and Derm1M and Derm7pt fell by supported amounts. The dark-skin slice has only 10 cancers, too few to judge an idea on.
- **Checked without training:** a blend with DermFM-Zero's text side and 24 test-time views instead of 4 (section 13): neither used. Three ways of setting the threshold (section 15): none steadier; the lower one (with MILK10k, each set counting equally) is used since 1 Dec, because a missed cancer costs more than a false alarm.
- **Missed cancers / false alarms at the threshold** (seed average, test; before 1 Dec in brackets): MIDAS 11.2% / 35.3% (18.6% / 31.9%), combined DDI 20.0% / 44.1% (26.0% / 38.5%), MILK10k 5.5% / 34.6%, Asan and Hallym 6.8% / 22.9%, ISIC 2019 12.5% / 17.8%. DermaCon-IN's 5,379 everyday conditions: 16.6% flagged (12.5%). The validation cancers that set the threshold are easier than the test ones, so test sensitivity falls short of 90% on MIDAS and DDI.
- **PanDerm's own fine-tuning recipe (idea PE; section 16):** stopped after 9 of 50 epochs of one seed, no verdict.
- **Finished (7 Dec 2026; DECISIONS.md, section 17).** This is the final PanDerm model. Only more data of the kind the hard sets hold helped; no change of method did. Next: distilling it into SkinNet.

**Images it has already seen.** DermFM-Zero's pretraining included Fitzpatrick17k, all of HIBA and part of ISIC 2019 (DECISIONS.md, section 3). Scores on those are optimistic and decide nothing; for ISIC 2019, only its unseen images decide anything (section 8).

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
3. Save its vision tower as `dermfm_zero_visual.pth`: the `visual.trunk.` tensors with the prefix removed and `head.` dropped. It loads into the ViT key for key ([models/panderm.py](src/skincancer/models/panderm.py)).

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
python -m skincancer.train --config configs/panderm.yaml --seed 0     # one seed
python -m skincancer.derive ensemble --exp panderm --splits val midas_val ddi_val
python -m skincancer.evaluate --exp panderm                          # results/panderm/metrics.csv
python -m skincancer.compare --a panderm --b panderm-idea-b --splits val midas_val ddi_val
python -m skincancer.plot_history --exp panderm                      # results/panderm/curves.png
```

An idea, in two steps (DECISIONS.md, section 8):
1. **Step 1, validation sets only.** `bash scripts/run_idea.sh b` trains `configs/panderm-idea-b.yaml` (three seeds), averages them and compares with `panderm` on `val`, `midas_val` and `ddi_val`. Then `python scripts/step1_gate.py runs/panderm-idea-b/logs/compare_val.log` applies the rule.
2. **Step 2, test sets, once.** `bash scripts/step2.sh panderm-idea-b` scores an idea that passed on every test-only set, records each look, and compares it with `panderm` there.

A kept idea becomes the next checkpoint: `python scripts/adopt_checkpoint.py panderm-idea-b panderm-c1 "<why>"` renames it everywhere and copies its weights to `checkpoints/`.

The queue does both steps for several ideas in a row, detached from the terminal, and logs to `runs/queue.log`:

```bash
bash scripts/queue.sh start b c               # panderm-idea-b, then -c (example letters): step 1, its rule, step 2 if passed
bash scripts/queue.sh start c@panderm-c1      # against another reference (letter[@reference][:rule])
bash scripts/queue.sh start --wait b          # start once the SkinNet repository's queue has finished
bash scripts/queue.sh status                  # which seed and epoch, time left, the last results
bash scripts/queue.sh stop                    # stop it now; the same start command carries on later
```

Finished seeds are skipped and a stopped seed resumes from its `last.pt`, so nothing is lost by stopping. The queue never adopts or deletes anything.

`--set key=value` overrides any config field, for example `--set train.layer_decay=0.75 --set name=panderm_ld75`.

## Layout

```
configs/data.yaml            dataset paths and split settings
configs/panderm.yaml         the base model; ideas are panderm-idea-<letter>.yaml
docs/                        IDEAS, CHECKPOINTS, DATA_PLAN, LABEL_MAP_REVIEW
DECISIONS.md                 every rule and decision
src/skincancer/models/       panderm.py (the ViT and DermFM-Zero's weights), __init__.py (the classifier head)
src/skincancer/train.py      training: head-only epochs, layer decay, weight average, mixup/CutMix, accumulation
src/skincancer/predict.py    scoring a finished run; the test-set ledger
src/skincancer/evaluate.py   metrics with confidence intervals; the 90%-sensitivity operating point
src/skincancer/compare.py    paired comparison of two models on the same images
src/skincancer/derive.py     seed averages and blends of finished models
src/skincancer/data/         label map, manifest, dedup, splits, outside sets, Derm1M, dataset and augmentation
scripts/                     queue.sh (ideas in a row) and status.py, run_idea.sh (step 1), step1_gate.py (its rule), step2.sh (test sets, once), adopt_checkpoint.py
tests/                       unit and pipeline tests; tests/configs/tiny_vit.yaml is their 4-block ViT
runs/<name>/s<seed>/         best.pt  config.yaml  history.csv  summary.json  preds/   (local)
runs/final_ledger.csv        one row per (run, test-only set) ever scored
results/<name>/              metrics.csv: one row per set x subgroup x metric (local)
checkpoints/<name>/          kept models' weights (local)
```

`data/manifest.csv` has one row per image (cancer or not, type of lesion, dataset, group, split); [data/splits/SUMMARY.md](data/splits/SUMMARY.md) counts them. `runs/<name>/s<seed>/preds/<split>.csv` has the predicted class probabilities. Evaluation reads only those two.

## Rules the code enforces

- `val` picks the epoch; test splits never choose anything.
- The test-only sets are never scored during training. `predict --final` scores them, and refuses to score the same run on the same set twice.
- A near-duplicate group never spans two splits.
- Seeds 0, 1, 2. Results are the seed mean with a group-bootstrap 95% confidence interval.
