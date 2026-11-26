# Decisions

The rules this project runs by. The code enforces them. Changing a rule means changing it here, in the code, and re-running whatever it touches. New decisions are added as numbered sections at the end, written before the run they govern.

**Contents**

- [1. The task and the labels](#1-the-task-and-the-labels)
- [2. The data and the splits](#2-the-data-and-the-splits)
- [3. No leakage](#3-no-leakage)
- [4. The model: DermFM-Zero](#4-the-model-dermfm-zero)
- [5. Training: the base model](#5-training-the-base-model)
- [6. Evaluation](#6-evaluation)
- [7. The test-set ledger](#7-the-test-set-ledger)
- [8. How an idea is run and judged](#8-how-an-idea-is-run-and-judged)
- [9. Idea PB: PanDerm's own fine-tuning recipe (25 Nov 2026; was PA)](#9-idea-pb-panderms-own-fine-tuning-recipe-25-nov-2026-was-pa)
- [10. Idea PA: all 23 epochs, no early stopping (25 Nov 2026)](#10-idea-pa-all-23-epochs-no-early-stopping-25-nov-2026)
- [11. Discarded ideas' files deleted; the rule from now on (26 Nov 2026)](#11-discarded-ideas-files-deleted-the-rule-from-now-on-26-nov-2026)
- [12. Code of deleted experiments removed (26 Nov 2026)](#12-code-of-deleted-experiments-removed-26-nov-2026)

## 1. The task and the labels

**One task: skin cancer detection. Does this skin photo show a cancer?** Two classes, `cancer` and `not_cancer`.

Not part of this stage: which type of cancer it is, and whether darker skin needs a model of its own. Skin type is recorded in the manifest for that later question, and results are broken down by it where the sets allow.

| Class | What is in it |
| --- | --- |
| `cancer` | Basal cell carcinoma, squamous cell carcinoma (with Bowen's disease), melanoma, and rare skin cancers (Kaposi sarcoma, mycosis fungoides, DFSP, Merkel cell and others) |
| `not_cancer` | Skin conditions that are not tumours (psoriasis, eczema, acne, scabies, lupus and about a hundred more); benign tumours that resemble cancer (nevi, seborrheic keratosis, dermatofibroma, solar lentigo, pyogenic granuloma); other benign growths and birthmarks |

- **Actinic keratosis is in neither class.** It is precancerous, so it is never trained on. AK images form the `ak_side` set, where the share called cancer is reported.
- **Diagnosis mapping.** Ordered rules in `src/skincancer/labels.py` map each dataset's diagnosis strings to a tumour label. `data/label_map.csv` holds every (dataset, diagnosis) pair, was reviewed row by row ([docs/LABEL_MAP_REVIEW.md](docs/LABEL_MAP_REVIEW.md)), and is the source of truth. `build_manifest` turns it into `label_cancer`, the training target, and `label_fine` (BCC, melanoma, non-tumour and so on), used only to break results down.
- **Where "not a tumour" comes from.**
  - Fitzpatrick17k marks each diagnosis malignant, benign or non-neoplastic.
  - DDI, MIDAS and the outside sets use their biopsy results.
  - DermaCon-IN's everyday clinic conditions count as not cancer.
- **Excluded:**
  - images a dataset's own quality check marks as wrongly labelled or unusable;
  - MIDAS diagnoses that do not say cancer or not ("benign-other", "malignant-other", controls);
  - AK images of patients who also have another lesion in the data.

## 2. The data and the splits

Frozen in `data/manifest.csv` (`split` column), `data/external.csv` and `data/splits/`. Nobody re-splits.

| Split | Images | Cancer | What it is | Used for |
| --- | --- | --- | --- | --- |
| `train` | 12,562 | 2,220 | Fitzpatrick17k (11,466) and PAD-UFES-20 (1,096) | training |
| `val` | 2,695 | 478 | the same sources | choosing the epoch |
| `test` | 2,695 | 478 | the same sources | test |
| `midas_train` / `midas_val` / `midas_test` | 552 / 414 / 414 | 321 / 240 / 241 | MRA-MIDAS clinical photos (Stanford, biopsy-confirmed), 40 / 30 / 30 by patient | training / validation / test |
| `ddi_train` / `ddi_val` / `ddi_hold` | 164 / 164 / 328 | 43 / 42 / 86 | DDI (Stanford, biopsy-confirmed, skin types I–VI), a quarter / a quarter / half | training / validation / test |
| `dermacon_test` | 65 | 19 | DermaCon-IN (India), tumours | test |
| `dermacon_other` | 5,379 | 0 | DermaCon-IN, everyday conditions | test (share called cancer) |
| `ak_side` | 703 | – | actinic keratoses | share called cancer |
| `ext_hiba`, `ext_mednode`, `ext_mcrsl`, `ext_derm7pt`, `ext_asan`, `ext_isic2019` | 279, 169, 663, 958, 12,144, 4,995 | 227, 70, 80, 294, 3,982, 2,498 | outside sets: Argentina, the Netherlands, Norway, Italy, Korea, ISIC dermoscopy | test only, never trained on |
| `derm1m_test` | 536 | 274 | Derm1M's held-back mycosis fungoides photos and look-alike rashes, matched by source and skin tone | test only |

- **The split.** `train` / `val` / `test` is a 70 / 15 / 15 split, stratified by type of lesion and by dataset (17.7% cancer in each).
- **DDI** is split by near-duplicate group, stratified by cancer and skin type.
- **Extra training-only sets** (`data/extra/`, `data.extra_train`):
  - **In use:** MILK10k's biopsied clinical close-ups, 5,240 photos from five centres.
  - **Built and available:** Derm1M's caption-labelled mycosis fungoides photos and matched rashes (`derm1m_mf`; 574 / 586, each photo looked at, `data/derm1m_review.csv`). Their held-back part is `derm1m_test`.
- **Known limits:**
  - 70% of PAD-UFES-20 photos are cancer against 13% of Fitzpatrick17k's, and the two are different kinds of photo (smartphone against atlas). A network can score well by recognising the kind of photo. So `val` is scored within each source (section 6), and the outside sets are the real check.
  - Most `not_cancer` images are rashes, which look little like a tumour. The breakdown by lesion type shows the hard part: a cancer against a benign tumour that resembles it.
- **DDI images never appear in a figure** (licence terms). The repository stays private because the manifest carries DDI metadata.

## 3. No leakage

- Near-duplicate images (perceptual hash distance ≤ 2, or embedding cosine ≥ 0.90) and images of the same patient form a group. A group never spans two splits; `make_splits` asserts it.
- Every extra and outside set was searched for near-duplicates of every split. Matches were dropped from the extra sets, and from the outside sets where they matched training images.
- **What the base model has already seen.** DermFM-Zero's pretraining (section 4) included:
  - Fitzpatrick17k: all of it is treated as seen, which is most of `val` and `test`;
  - all 280 HIBA images;
  - 2,141 of the 5,000 ISIC 2019 images (its published ISIC list; ours in `data/weights/dermfm_zero/seen_image_ids.txt`).

  Not in its pretraining: MIDAS, DDI, DermaCon-IN, MED-NODE, MCR-SL, Derm7pt, Asan and Hallym, PAD-UFES-20.
- **Seen sets are reported but decide nothing.** Decisions rest on the unseen ones (section 8).

## 4. The model: DermFM-Zero

- **The encoder.** DermFM-Zero's vision encoder (Yan et al., arXiv 2602.10624, 2026): the ViT-L/16 of PanDerm (Yan et al., Nature Medicine 2025), trained further by the same authors on dermatology image-text pairs. 304 million parameters, 24 blocks, 1024-d class token after the final norm.
- **Weights.** Gated on Hugging Face (`redlessone/DermFM-Zero`), CC BY-NC-ND 4.0: non-commercial research only, never redistributed, not a medical device.
  - The vision tower is `data/weights/dermfm_zero/dermfm_zero_visual.pth` (the checkpoint's `visual.trunk.` tensors, prefix removed, text-projection head dropped).
  - It loads into timm's BEiT-L key for key (`src/skincancer/models/panderm.py`). The position embedding is the fixed 2-D sin-cos one and stays frozen.
- **Input.** 224 × 224, normalised with mean and standard deviation 0.5 per channel, as DermFM-Zero was trained.
- **Head.** Dropout 0.3, then one linear layer to the two classes.

## 5. Training: the base model

The base model is `panderm` (`configs/panderm.yaml`). Every idea starts from its config and is compared with it.

| Setting | Value |
| --- | --- |
| Data | `train` + `midas_train` + `ddi_train` + MILK10k, 18,186 photos |
| Sampling | inside each dataset, cancer and not cancer are drawn equally often, so the kind of photo does not predict the class; each dataset keeps its share of the draws |
| Head first | 3 epochs training the head alone, learning rate 1e-3 |
| Then | every layer, AdamW, weight decay 0.05; learning rate 1e-4 at the top, each block below at 0.86 times the one above; 2 epochs of warm-up, then cosine decay |
| Stopping | the epoch with the best within-source AUC on `val` is kept; stop 4 epochs after it |
| Loss | cross-entropy, label smoothing 0.1 |
| Batch | 32, mixed precision, gradient checkpointing (fits 8 GB) |
| Augmentation | random resized crop (40–100%), flips, 90° turns, rotation ±30°, brightness and contrast ±20%, light blur, 1–3 erased patches; no hue or saturation changes, which change apparent skin tone |
| Prediction | the image and its three mirror images, averaged |
| Seeds | 0, 1, 2; the reported model is their average |

## 6. Evaluation

- **AUC** for cancer against not cancer, on every set that holds both.
- **Within-source AUC** on `val` and `test`: the AUC inside each dataset, averaged. Telling datasets apart cannot raise it, so it is the score that chooses epochs.
- **The operating point.**
  - Per seed, the threshold on P(cancer) that catches 90% of cancers in `midas_val` and `ddi_val` pooled (`eval.op_splits`), applied unchanged to every set.
  - These are sets DermFM-Zero never saw. Fixed on `val` instead, the threshold is too strict for new hospitals: it missed 35% of MIDAS cancers instead of 11%.
  - Reported: missed cancers (cancers below it) and false alarms (non-cancers at or above it).
- **Breakdowns:** per type of lesion on `test`, MIDAS and DermaCon-IN; on `ak_side` and `dermacon_other`, the share called cancer.
- **Statistics:**
  - Every number is the seed average.
  - Its 95% confidence interval comes from 1,000 bootstrap resamples of groups, not single images. Subgroups under 10 images are not reported.
- **Comparing two models** (`skincancer.compare`):
  - Both are scored on the same bootstrap resamples, and the difference gets its own 95% interval (2,000 resamples).
  - A difference is **supported** when that interval excludes zero.
  - `--positives` keeps one kind of cancer (for example mycosis fungoides) against every non-cancer; `--exclude-ids` leaves out images a model has seen.

## 7. The test-set ledger

- Test-only sets are never scored during training: `ddi_hold`, `midas_test`, `dermacon_test`, `dermacon_other`, `derm1m_test` and every `ext_*` set.
- `predict --final` scores them, and `derive … --final` averages them. Each look is recorded in `runs/final_ledger.csv`, one row per run and set, and a second look is refused.
- The ledger starts on 25 Nov 2026 with the base model's 40 rows. These test sets were also scored by earlier models, so they are not untouched. That first series' decisions, docs, configs and ledger were in `archive/panderm-v1/` until 26 Nov 2026; they are in git history (commit `e9ec735`) and, on this machine, in `skincancer/backups/panderm-archive-v1/`.

## 8. How an idea is run and judged

Each idea gets a letter (PA, PB, …), a config `configs/panderm-idea-<letter>.yaml` that changes one thing in the base model's, and a section here written before it trains.

1. **Step 1, validation only** (`scripts/run_idea.sh <letter>`).
   - Three seeds are trained and averaged, then compared with the reference on `val`, `midas_val` and `ddi_val`.
   - **The rule** (`scripts/step1_gate.py`): it passes if it is higher on all three and lower on none by a supported amount.
   - An idea that fails is not scored on any test set.
2. **Step 2, test sets, once** (`scripts/step2.sh <idea>`).
   - Every test-only set is scored and recorded in the ledger, then compared with the reference.
   - The sets that decide: `midas_test`, `ddi_hold`, `dermacon_test`, MED-NODE, MCR-SL, Derm7pt, Asan and Hallym, the unseen ISIC 2019 images, and the PAD-UFES-20 part of `test`.
3. **Kept** if nothing that decides is lower by a supported amount and at least one is higher by a supported amount.
   - Whether a kept idea becomes the next checkpoint is the user's decision.
   - The first becomes checkpoint 1 (`panderm-c1`), the next `panderm-c2`, and so on. `scripts/adopt_checkpoint.py` renames the idea everywhere (config, runs, results, ledger) and copies its weights to `checkpoints/`.
   - Later ideas are compared with the latest checkpoint.
4. **Recording.** Ideas that are not kept are recorded in [docs/IDEAS.md](docs/IDEAS.md) and here, and their files are deleted once the user has seen the result (section 11).

**Names:** one name per model, the same for its config, run folder and result folder: `panderm` (the base), `panderm-c<n>` (checkpoints), `panderm-idea-<letter>` (ideas).

## 9. Idea PB: PanDerm's own fine-tuning recipe (25 Nov 2026; was PA)

**Decided by the user** (25 Nov): this recipe is to run on DermFM-Zero. Written before training.

**Renamed PB on 25 Nov, before it trained:** the user asked for the epochs question (section 10) first, and it took the letter PA.

**What changes** (`configs/panderm-idea-b.yaml`): the recipe of PanDerm's authors (github.com/SiyuanYan1/PanDerm, `finetune_train.sh`) on the base model's data.

| Setting | Base model | Idea PB |
| --- | --- | --- |
| Batch | 32 | 128 (4 batches of 32 accumulated) |
| Learning rate, top | 1e-4 | 5e-4 |
| Layer decay | 0.86 | 0.65 |
| Epochs | up to 23, early stopping | 50, best epoch on `val`, no early stopping |
| Warm-up | 3 head-only + 2 | 10, no head-only epochs |
| Drop path | 0 | 0.2 |
| Mixup / CutMix | none | 0.8 / 1.0, on every batch |

- **Our sampling stays:** cancer and not cancer drawn equally within each dataset. It plays the role of their weighted sampler, and it guards against the photo-type shortcut (section 2).
- **Judged by section 8** against `panderm`.
- **Cost:** about 8 hours a seed.
- **Expectation:** uncertain. Mixing and long training suit their larger benchmarks; we have about 18,000 photos.

## 10. Idea PA: all 23 epochs, no early stopping (25 Nov 2026)

**Asked for by the user** (25 Nov): does the base model get better with more epochs? Written before training.

**Why it is a question.** The base model's `val` score peaks at epoch 3 to 6 (just after the head-only epochs), and early stopping ends training 4 epochs later, at epoch 8 to 11 of 23. But `val` is mostly Fitzpatrick17k, which DermFM-Zero saw in pretraining, and its score is saturated (0.988). Early stopping on it may stop too early for the hospitals the model never saw.

**What changes** (`configs/panderm-idea-a.yaml`): early stopping off; all 23 epochs run (3 head-only, then 20 with the cosine schedule down to zero); the **final** weights are kept (`train.keep: last`), not the best `val` epoch. Nothing else changes.

**Watched, not used:** every epoch also records the AUC on `midas_val` and `ddi_val` in `history.csv` (`eval.watch_splits`). They never pick the epoch or stop training. They show how the never-seen hospitals move with more training.

**Order.** One seed first (about 4 hours; the user's choice). Its curve decides whether seeds 1 and 2 run. With one seed there is no step 1 verdict and no test set is scored. With three, it is judged by section 8 against `panderm`.

### Idea PA: the result (26 Nov 2026)

Seed 0 trained all 23 epochs (25 to 26 Nov, paused once and resumed from `last.pt`). Against the base model's seed 0, on the same images (paired bootstrap, b minus a, 95% interval; seed 0 against seed 0, since an average of three seeds against one would not be fair to PA):

| Split | `panderm` s0 | PA s0 | Difference |
| --- | --- | --- | --- |
| `val`, within-source AUC | 0.988 | 0.978 | −0.010 [−0.020, −0.001], supported |
| `midas_val` | 0.875 | 0.816 | −0.059 [−0.106, −0.013], supported |
| `ddi_val` (164 images) | 0.748 | 0.780 | +0.032 [−0.040, +0.102], not supported |

**The curve** (`history.csv`, without test-time augmentation): `val` peaks at epoch 6 (0.990), the same epoch at which the base model's seed 0 stopped. `midas_val` swings by up to 0.04 between neighbouring epochs (0.839, 0.876, 0.836 at epochs 13 to 15) and ends at 0.806; only `ddi_val` drifts up, within its noise.

**Decision (the user, 26 Nov):** PanDerm stays as it is, with early stopping on `val`. Seeds 1 and 2 are not run, and no test set was scored. A fixed 14 epochs (the `midas_val` peak) was considered and set aside: epoch 14 is a one-epoch spike between much lower ones, at its best it only ties the base model, a 14-epoch run's schedule would end somewhere else, and 14 was read off `midas_val`, so that set could not judge it.

## 11. Discarded ideas' files deleted; the rule from now on (26 Nov 2026)

**Decided by the user (26 Nov).**
- **Deleted:** idea PA's config (`configs/panderm-idea-a.yaml`, still in git history before this commit) and its run folder (1.2 GB), and the obsolete `runs/lane_queue.sh` of the first series. PA's result stays in section 10 and in [docs/IDEAS.md](docs/IDEAS.md).
- **The rule from now on:** when an idea is discarded, its result is written up here and in `docs/IDEAS.md` and reported to the user. Once the user has seen it, its config, runs and results are deleted. Its ledger rows always stay.

## 12. Code of deleted experiments removed (26 Nov 2026)

**Decided by the user (26 Nov).** Code that only served deleted or discarded experiments is removed. No kept config uses any of it.
- **`data.exclude_datasets`** in `train.py`: the leave-one-dataset-out option (SkinNet's DECISIONS.md, section 27). Its runs are deleted.
- **`train.dataset_weight`** in `train.py` (`sample_weights`): the per-dataset sampling weight of SkinNet's idea R (SkinNet's section 21). Balanced drawing inside each dataset (`train.sampling: source_class`) stays. Its test keeps the balanced-drawing checks; only the `dataset_weight` checks are removed.
- **The weight-soup tool** (`src/skincancer/soup.py`), its test and its line in the README's layout: PanDerm's weight soups. No kept model is a soup.
- **The SCIN loaders** in `data/extra.py` (`scin_table`, `scin_rows`, `scin_download` and the `scin` choice of its command line): SkinNet's idea I (SkinNet's section 13). The SCIN photos stay on disk (`data/raw/scin`), and so does the local table `data/extra/scin.csv`.

The code is in git history before this commit.
