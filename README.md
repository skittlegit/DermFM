# PanDerm: skin cancer detection

Skin cancer detection from clinical skin photos: the model tells whether a photo shows a skin cancer. This repository fine-tunes **DermFM-Zero** on clinical photos. DermFM-Zero is PanDerm's ViT-L/16 (Yan et al., Nature Medicine 2025) trained further by the same authors on dermatology image-text pairs (Yan et al., arXiv 2602.10624, 2026). Its weights are gated and CC BY-NC-ND 4.0, and they are never redistributed.

The model trains on about 18,000 photos from five sources. It is tested on:
- held-back photos from those sources;
- MIDAS (Stanford) and DDI (Stanford, all skin types);
- DermaCon-IN (India);
- six outside sets it never trains on: HIBA (Argentina), MED-NODE (Netherlands), MCR-SL (Norway), Derm7pt (Italy), Asan and Hallym (Korea), ISIC 2019.

This is a research prototype, not a diagnostic tool.

**Team:** Ankita Vemavarapu, Aeleni Deepak Reddy and Ranganaini Sai Ruchir. **Supervisor:** Dr. Anjli Varghese.

**Read [DECISIONS.md](DECISIONS.md) before changing anything.** It holds the rules for labels, splits, training, evaluation and how ideas are judged, and the code enforces them.

## The current model

`panderm` (`configs/panderm.yaml`), the base model:
- **Recipe:** DermFM-Zero, the head trained alone for 3 epochs, then every layer with a learning rate that shrinks towards the input. Three seeds, averaged, predicting on each image and its mirror images.
- **Threshold:** its 90%-sensitivity threshold is fixed on `midas_val` and `ddi_val`.
- **Next:** every idea starts from it, and the first one kept becomes checkpoint 1.

| Set | Images (cancers) | AUC [95% interval] | Missed cancers | False alarms |
| --- | --- | --- | --- | --- |
| MIDAS test | 414 (241) | 0.863 [0.807, 0.907] | 11.2% | 35.8% |
| DDI, held-out half | 328 (86) | 0.787 [0.726, 0.839] | 14.0% | 49.6% |
| DermaCon-IN tumours | 65 (19) | 0.898 [0.730, 1.000] | 15.8% | 10.9% |
| HIBA (seen in pretraining) | 279 (227) | 0.955 [0.928, 0.977] | 9.7% | 13.5% |
| MED-NODE | 169 (70) | 0.951 [0.918, 0.976] | 4.3% | 28.3% |
| MCR-SL | 663 (80) | 0.901 [0.784, 0.985] | 30.0% | 1.0% |
| Derm7pt | 958 (294) | 0.875 [0.851, 0.900] | 6.1% | 50.6% |
| Asan and Hallym | 12,144 (3,982) | 0.950 [0.946, 0.953] | 3.9% | 28.0% |
| ISIC 2019 | 4,995 (2,498) | 0.934 [0.928, 0.941] | 8.4% | 22.3% |

Of DermaCon-IN's 5,379 everyday conditions, 17.0% are called cancer.

**Images it has already seen.** DermFM-Zero's pretraining included Fitzpatrick17k, all of HIBA and part of ISIC 2019 (DECISIONS.md, section 3).
- On our own `test` split (mostly Fitzpatrick17k) it scores 0.991. That score is optimistic, and decisions rest on the other sets.
- HIBA is in the table for completeness; it decides nothing.
- ISIC 2019 counts in the table, but only its 2,857 unseen images decide anything (DECISIONS.md, section 8).

**More epochs do not help** (idea PA, 26 Nov; DECISIONS.md, section 10). All 23 epochs, final weights kept, against the base model's early stopping: `val` −0.010 and `midas_val` −0.059, both supported, on one seed. Validation peaks at epoch 6, where early stopping already stops, so the base model keeps it.

**Against SkinNet**, the project's other model: our own small CNN, trained from random weights on the same photos and splits (`skittlegit/SkinNet`, checkpoint 6). Paired on the same images, seed averages:

| Set | SkinNet c6 | PanDerm | PanDerm − SkinNet [95% interval] |
| --- | --- | --- | --- |
| Our test split | 0.901 | 0.991 | +0.090 [+0.074, +0.108] |
| MIDAS test | 0.734 | 0.863 | +0.130 [+0.072, +0.191] |
| DDI, held-out half | 0.676 | 0.787 | +0.111 [+0.047, +0.180] |
| DermaCon-IN tumours | 0.846 | 0.898 | +0.053 [−0.033, +0.141], not supported |
| HIBA | 0.849 | 0.955 | +0.105 [+0.052, +0.164] |
| MED-NODE | 0.823 | 0.951 | +0.128 [+0.069, +0.192] |
| MCR-SL | 0.805 | 0.901 | +0.096 [−0.027, +0.189], not supported |
| Derm7pt | 0.712 | 0.875 | +0.163 [+0.130, +0.197] |
| Asan and Hallym | 0.793 | 0.950 | +0.157 [+0.148, +0.164] |
| ISIC 2019 | 0.729 | 0.934 | +0.206 [+0.193, +0.218] |

On the 2,857 ISIC 2019 images DermFM-Zero never saw, the gap is +0.173 [+0.156, +0.190]. PanDerm is ahead everywhere, by a supported amount on all but DermaCon-IN and MCR-SL (19 and 22 cancer lesions). The gap is largest on ISIC 2019's dermoscopy, Derm7pt and Asan.

Where to read:
- [docs/IDEAS.md](docs/IDEAS.md): every idea, kept and discarded.
- [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md): the base model and the checkpoints built on it.
- [docs/DATA_PLAN.md](docs/DATA_PLAN.md): the data, and what could be added.
- [docs/LABEL_MAP_REVIEW.md](docs/LABEL_MAP_REVIEW.md): the row-by-row review of the diagnosis labels.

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
| MRA-MIDAS | 40% training, 30% validation, 30% test, by patient | Stanford AIMI on Redivis: `python -m skincancer.data.download_midas` |
| DDI | a quarter training, a quarter validation, half test | Stanford AIMI (request access); never shown in figures |
| MILK10k (clinical close-ups) | training only | ISIC Archive, doi:10.34970/648456: `python -m skincancer.data.extra milk10k` |
| DermaCon-IN | test only | Harvard Dataverse: `python -m skincancer.data.download_dermacon_in` |
| HIBA, MED-NODE, MCR-SL, Derm7pt, Asan and Hallym, ISIC 2019 | test only, never trained on | `python -m skincancer.data.extra --help`, then `python -m skincancer.data.external` |
| Derm1M (mycosis fungoides and look-alike rashes) | built for training; its held-back part is test only | Hugging Face, gated: `python -m skincancer.data.download_derm1m`, then `python -m skincancer.data.derm1m` |

## Train and evaluate

```bash
python -m skincancer.train --config configs/panderm.yaml --seed 0     # one seed
python -m skincancer.derive ensemble --exp panderm --splits val midas_val ddi_val
python -m skincancer.evaluate --exp panderm                          # results/panderm/metrics.csv
python -m skincancer.compare --a panderm --b panderm-idea-a --splits val midas_val ddi_val
python -m skincancer.plot_history --exp panderm                      # results/panderm/curves.png
```

An idea, in two steps (DECISIONS.md, section 8):
1. **Step 1, validation sets only.** `bash scripts/run_idea.sh a` trains `configs/panderm-idea-a.yaml` (three seeds), averages them and compares with `panderm` on `val`, `midas_val` and `ddi_val`. Then `python scripts/step1_gate.py runs/panderm-idea-a/logs/compare_val.log` applies the rule.
2. **Step 2, test sets, once.** `bash scripts/step2.sh panderm-idea-a` scores an idea that passed on every test-only set, records each look, and compares it with `panderm` there.

A kept idea becomes the next checkpoint: `python scripts/adopt_checkpoint.py panderm-idea-a panderm-c1 "<why>"` renames it everywhere and copies its weights to `checkpoints/`.

The queue does both steps for several ideas in a row, detached from the terminal, and logs to `runs/queue.log`:

```bash
bash scripts/queue.sh start a b               # panderm-idea-a, then -b: step 1, its rule, step 2 if passed
bash scripts/queue.sh start b@panderm-c1      # against another reference (letter[@reference][:rule])
bash scripts/queue.sh start --wait a          # start once the SkinNet repository's queue has finished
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
src/skincancer/soup.py       weight soups of finished models
src/skincancer/data/         label map, manifest, dedup, splits, outside sets, Derm1M, dataset and augmentation
scripts/                     queue.sh (ideas in a row) and status.py, run_idea.sh (step 1), step1_gate.py (its rule), step2.sh (test sets, once), adopt_checkpoint.py
tests/                       unit and pipeline tests; tests/configs/tiny_vit.yaml is their 4-block ViT
archive/                     earlier models' docs, configs and test-set looks, kept as a record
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
