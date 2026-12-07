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
- [9. Discarded ideas: what is deleted (26 Nov 2026)](#9-discarded-ideas-what-is-deleted-26-nov-2026)
- [10. Every dataset trained on is split 60 / 20 / 20 (27 Nov 2026)](#10-every-dataset-trained-on-is-split-60--20--20-27-nov-2026)
- [11. Partial fine-tuning: ideas PA, PB and PC on the new splits (27 Nov 2026)](#11-partial-fine-tuning-ideas-pa-pb-and-pc-on-the-new-splits-27-nov-2026)
- [12. DDI-2 and Derm1M join training; DDI and DDI-2 are one DDI (28 Nov 2026)](#12-ddi-2-and-derm1m-join-training-ddi-and-ddi-2-are-one-ddi-28-nov-2026)
- [13. Two checks without training: the text-side blend and more test-time views (29 Nov 2026)](#13-two-checks-without-training-the-text-side-blend-and-more-test-time-views-29-nov-2026)
- [14. Idea PD: Derm1M drawn half as often (29 Nov 2026)](#14-idea-pd-derm1m-drawn-half-as-often-29-nov-2026)
- [15. A steadier operating threshold (1 Dec 2026)](#15-a-steadier-operating-threshold-1-dec-2026)
- [16. Idea PE: PanDerm's own fine-tuning recipe (6 Dec 2026)](#16-idea-pe-panderms-own-fine-tuning-recipe-6-dec-2026)
- [17. PanDerm is finished (7 Dec 2026)](#17-panderm-is-finished-7-dec-2026)
- [18. Published DDI accuracies are not comparable (7 Dec 2026)](#18-published-ddi-accuracies-are-not-comparable-7-dec-2026)
- [19. SkinNet-KD: PanDerm distilled into SkinNet (7 Dec 2026)](#19-skinnet-kd-panderm-distilled-into-skinnet-7-dec-2026)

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

Frozen in `data/manifest.csv` (`split` column), `data/extra_splits.csv`, `data/external.csv` and `data/splits/`. Nobody re-splits without a numbered section here; the last re-split is section 10 (27 Nov 2026).

| Split | Images | Cancer | What it is | Used for |
| --- | --- | --- | --- | --- |
| `train` | 10,769 | 1,904 | Fitzpatrick17k (9,829) and PAD-UFES-20 (940) | training |
| `val` | 3,592 | 636 | the same sources | choosing the epoch |
| `test` | 3,591 | 636 | the same sources | test |
| `midas_train` / `midas_val` / `midas_test` | 825 / 278 / 277 | 479 / 162 / 161 | MRA-MIDAS clinical photos (Stanford, biopsy-confirmed), by patient | training / validation / test |
| `ddi_train` / `ddi_val` / `ddi_hold` | 391 / 132 / 133 | 101 / 35 / 35 | DDI (Stanford, biopsy-confirmed, skin types I–VI), by near-duplicate group; DDI-2's parts are added to `ddi_val` and `ddi_hold` (261 and 263 photos, 50 cancers each; section 12) | training / validation / test |
| `train_extra` (MILK10k) / `milk10k_val` / `milk10k_test` | 2,939 / 981 / 981 | 2,170 / 724 / 724 | MILK10k's biopsied clinical close-ups from five centres, by lesion (`data/extra_splits.csv`) | training / validation / test |
| `dermacon_test` | 65 | 19 | DermaCon-IN (India), tumours | test |
| `dermacon_other` | 5,379 | 0 | DermaCon-IN, everyday conditions | test (share called cancer) |
| `ak_side` | 703 | – | actinic keratoses | share called cancer |
| `ext_hiba`, `ext_mednode`, `ext_mcrsl`, `ext_derm7pt`, `ext_asan`, `ext_isic2019` | 279, 169, 663, 958, 12,144, 4,995 | 227, 70, 80, 294, 3,982, 2,498 | outside sets: Argentina, the Netherlands, Norway, Italy, Korea, ISIC dermoscopy | test only, never trained on |
| `ext_ddi2` | – | – | DDI-2 was an outside set from 28 Nov 2026 (645 photos, 70 cancers; base model 0.756) until it joined training the same day (section 12) | – |
| `derm1m_val` / `derm1m_test` | 340 / 340 | 170 / 170 | Derm1M's mycosis fungoides photos and look-alike rashes, matched by source and skin tone; its training part is 1,016 photos (section 12) | validation (reported, decides nothing) / test |

- **The split.** Every dataset trained on is split 60 / 20 / 20 into training, validation and test (section 10). `train` / `val` / `test` is stratified by type of lesion and by dataset.
- **DDI** is split by near-duplicate group, stratified by cancer and skin type.
- **Extra training-only sets** (`data/extra/`, `data.extra_train`):
  - **In use:** MILK10k's biopsied clinical close-ups from five centres: its training part (2,939 photos; section 10). Since 28 Nov (section 12) also DDI-2's (385) and Derm1M's caption-labelled mycosis fungoides photos and matched rashes (`derm1m_mf`, 1,016; each photo looked at, `data/derm1m_review.csv`).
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

  Not in its pretraining: MIDAS, DDI, DDI-2, DermaCon-IN, MED-NODE, MCR-SL, Derm7pt, Asan and Hallym, PAD-UFES-20 (DermFM-Zero's model card lists its sources: ISIC, BCN20000, MSKCC, DermNet, Fitzpatrick17k, Derm12345, HIBA and Derm1M's web and literature sources).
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
| Data | `train` + `midas_train` + `ddi_train` + MILK10k's training part, 14,924 photos |
| Sampling | inside each dataset, cancer and not cancer are drawn equally often, so the kind of photo does not predict the class; each dataset keeps its share of the draws |
| Head first | 3 epochs training the head alone, learning rate 1e-3 |
| Then | every layer, AdamW, weight decay 0.05; learning rate 1e-4 at the top, each block below at 0.86 times the one above; 2 epochs of warm-up, then cosine decay |
| Stopping | the epoch with the best within-source AUC on `val` and `milk10k_val` is kept; stop 4 epochs after it |
| Loss | cross-entropy, label smoothing 0.1 |
| Batch | 32, mixed precision, gradient checkpointing (fits 8 GB) |
| Augmentation | random resized crop (40–100%), flips, 90° turns, rotation ±30°, brightness and contrast ±20%, light blur, 1–3 erased patches; no hue or saturation changes, which change apparent skin tone |
| Prediction | the image and its three mirror images, averaged |
| Seeds | 0, 1, 2; the reported model is their average |

## 6. Evaluation

- **AUC** for cancer against not cancer, on every set that holds both.
- **Within-source AUC** on `val` and `test`: the AUC inside each dataset, averaged. Telling datasets apart cannot raise it, so it is the score that chooses epochs.
- **The operating point.**
  - Per seed, the threshold on P(cancer) at which the sensitivities of `midas_val`, combined `ddi_val` and `milk10k_val`, each counting equally, average 90% (`eval.op_splits`, `eval.op_weighting: per_set`; section 15, 1 Dec). It is applied unchanged to every set. Until 1 Dec it caught 90% of the cancers in `midas_val` and `ddi_val` pooled.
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
4. **Recording.** Ideas that are not kept are recorded in [docs/IDEAS.md](docs/IDEAS.md) and here, and their files are deleted once the user has seen the result (section 9).

**Names:** one name per model, the same for its config, run folder and result folder: `panderm` (the base), `panderm-c<n>` (checkpoints), `panderm-idea-<letter>` (ideas).

## 9. Discarded ideas: what is deleted (26 Nov 2026)

**Decided by the user (26 Nov).**
- When an idea is discarded, its result is written up here and in [docs/IDEAS.md](docs/IDEAS.md) and reported to the user. Once the user has seen it, its config, runs and results are deleted. Its ledger rows always stay.
- Code that only served deleted or discarded experiments is removed as well.
- The ideas of the splits before section 10, and the code removed for them, are recorded outside the repository, on this machine in `skincancer/backups/panderm-old-splits-2026-11-27/OLD_IDEAS.md` (the user, 27 Nov), and in git history.

## 10. Every dataset trained on is split 60 / 20 / 20 (27 Nov 2026)

**Decided by the user (27 Nov):** "if we have any datasets in training the distribution should always be 80 percent (in this 75 percent training, 25 percent validation) and 20 percent testing". So every dataset that goes into training is split 60 / 20 / 20 into training, validation and test, by patient or near-duplicate group as before. This replaces the frozen splits of section 2. Test-only sets (DermaCon-IN and the six outside sets) stay test-only.

| Dataset | Before | Now: training / validation / test (cancers) |
| --- | --- | --- |
| Fitzpatrick17k | 70 / 15 / 15 | 9,829 (1,251) / 3,278 (418) / 3,277 (418) |
| PAD-UFES-20 | 70 / 15 / 15 | 940 (653) / 314 (218) / 314 (218) |
| MIDAS | 40 / 30 / 30 | 825 (479) / 278 (162) / 277 (161) |
| DDI | 25 / 25 / 50 | 391 (101) / 132 (35) / 133 (35) |
| MILK10k | all training | 2,939 (2,170) / 981 (724) / 981 (724) |

- **How.** `configs/data.yaml` (`splits`) holds the fractions, and `python -m skincancer.data.make_splits` re-split the manifest with the same seed and the same group and stratification rules. DDI is split 80 / 20 into `ddi_train` / `ddi_hold`, then `ddi_train` 75 / 25 into `ddi_train` / `ddi_val`.
- **MILK10k** gets a validation part, `milk10k_val`, and a test part, `milk10k_test`. Its shared table in `data/extra/` (also read by the SkinNet repository) is not changed. This repository's split of it is `data/extra_splits.csv` (`python -m skincancer.data.split_extra`), split by lesion and stratified by type of lesion. A MILK10k photo that near-duplicates a manifest validation or test image is excluded. One that near-duplicates a manifest training image stays in training, so no near-duplicate pair spans training and a MILK10k validation or test part (7 excluded, 3 kept in training).
  - DermFM-Zero's pretraining saw none of MILK10k (none of its ISIC IDs are on the list of section 3), so `milk10k_test` is a deciding test set (section 8).
  - `milk10k_val` joins `val` for early stopping (`data.val_splits: [val, milk10k_val]`, within-source AUC). `val` alone is mostly Fitzpatrick17k, which DermFM-Zero saw, and its score was saturated (0.988 for the old base model).
  - In step 1 it is reported beside `val`, `midas_val` and `ddi_val`. It is a guard (`scripts/step1_gate.py`): it must not be lower by a supported amount, but it need not be higher.
- **The outside sets** were checked again against the new training images (`python -m skincancer.data.external --recheck`): none of the 19,208 outside photos near-duplicates one of the new training images, so the six outside sets are exactly the same photos as before (the 43 excluded earlier stay excluded).
- **What it costs.**
  - DDI's test part falls from 328 photos (86 cancers) to 133 (35): a DDI AUC now has a 95% interval of roughly ±0.08, and most differences there will not be supported. The user weighed this and chose the same ratio everywhere (27 Nov): "ddi matters but staying consistent with the split ratio is better".
  - Training loses 1,969 MILK10k photos and 1,637 Fitzpatrick17k photos. The Fitzpatrick17k loss matters little to PanDerm, which saw all of Fitzpatrick17k in pretraining.
- **Everything is retrained.** The old base model trained on photos that are now in the new test parts, so none of its scores carry over.
  - Its runs, results and weights moved to `skincancer/backups/panderm-old-splits-2026-11-27/` on this machine.
  - Its 40 ledger rows are kept in `runs/final_ledger_old_splits.csv`. The ledger `runs/final_ledger.csv` starts again, since the new test parts are other sets of photos.
  - The base model `panderm` is retrained on the new splits with the recipe of section 5 (`scripts/train_base.sh`, the queue's `base` item) and scored once on every test-only set.
- **The SkinNet repository** has not been re-split. It is paused until PanDerm is finished (the user, 27 Nov), and is re-split the same way before it trains again.

## 11. Partial fine-tuning: ideas PA, PB and PC on the new splits (27 Nov 2026)

**Letters start again** on the new splits (the user, 27 Nov: "we are starting from scratch so the ideas should be pa, pb, pc"). The old splits' ideas are recorded in backups (section 9).

**Asked for by the user (27 Nov):** "finetune the DermFM-zero for the best results by changing couple of layers not full training". Written before training.

**What changes** (`model.train_blocks: k`; `configs/panderm-idea-a.yaml`, `-b`, `-c`): only the top k of DermFM-Zero's 24 blocks, the final norm and the head train. The patch embedding, the class token and the blocks below stay exactly as pretrained (`PanDermViT.train_only_top`). Nothing else changes: the head alone for 3 epochs, then the trainable blocks with layer decay 0.86 from 1e-4 at the top, early stopping as in section 5.

| Idea | Blocks that train | Time per training step (batch 32, measured) |
| --- | --- | --- |
| base `panderm` | all 24 | 0.91 s (gradient checkpointing on) |
| PA | top 2 | 0.24 s |
| PB | top 4 | 0.29 s |
| PC | top 8 | 0.38 s |

Gradient checkpointing is off for the three ideas: with the lower blocks frozen, autograd keeps no activations there and they fit in 8 GB (peak 2.7 to 4.1 GB). It changes no number, only memory and time.

**Why it might help.** Full fine-tuning on our ~15,000 photos can move the lower blocks, which hold general skin features learned from about 2 million images, towards our own sources. Keeping them fixed may hold up better on hospitals never trained on, at some cost at home.

**Judged by the step 1 rule `unseen`, not `gain`.** The user (27 Nov): "we need outside hospital test results more so partial is better". So an idea passes step 1 when it is higher on at least one of `midas_val` and `ddi_val`, and lower on neither by a supported amount. `val` and `milk10k_val` are reported but do not decide. Step 2 and the keep rule are as in section 8, against the retrained base model.

**Order** (`bash scripts/queue.sh start base a:unseen b:unseen c:unseen`): the base model first (section 10), then PA, PB and PC, three seeds each. About 2 hours of training per idea, plus step 2 for each that passes.

**PanDerm's own fine-tuning recipe** (full fine-tuning, never run; in the backups of section 9) is on hold: the user chose partial fine-tuning first.

**Results (28 Nov 2026).** None is kept. PA failed step 1 (`midas_val` -0.005, `ddi_val` -0.014). PB (`midas_val` +0.003, `ddi_val` -0.018) and PC (`midas_val` -0.007, `ddi_val` +0.029) passed it with gains inside the noise, and were scored on the test sets once. With the seed-range reading (a change is clear only when every seed of one model is on the same side of every seed of the other), both are clearly lower than the base model on `ddi_hold` (PB 0.757, PC 0.739, base 0.778); PB is also clearly lower on `milk10k_test` (0.885 against 0.900) and clearly higher on MED-NODE (0.942 against 0.917). Everything else is within the spread between seeds. The base model's lower blocks barely move in full fine-tuning (0.04 to 0.18% of their size, against 0.35% for the top block), so freezing them changes little. Their runs are kept.

## 12. DDI-2 and Derm1M join training; DDI and DDI-2 are one DDI (28 Nov 2026)

**Decided by the user (28 Nov):** "if we are adding derm1m, milk10k, ddi-2 i think itll be better if we maintain 60/20/20 split its fine if it reduces the test set; combine ddi and ddi2 as a single ddi". The aim is DDI, where the base model is weakest: on `ddi_val` it gave DDI's cancers a mean probability of 0.54 against 0.85 for MIDAS's, and a third of DDI's cancers are rare cancers (mycosis fungoides, Kaposi sarcoma) that training held only about 220 of.

| Set | Training (cancers) | Validation | Test |
| --- | --- | --- | --- |
| DDI-2 (data/extra/ddi2.csv), by patient, stratified by cancer x skin type | 385 (40) | 129 (15), in `ddi_val` | 130 (15), in `ddi_hold` |
| Derm1M mycosis fungoides and matched rashes (data/extra/derm1m_mf.csv), by source group, stratified by cancer x skin tone | 1,016 (508) | 340 (170), `derm1m_val` | 340 (170), `derm1m_test` |
| MILK10k | unchanged: 2,939 / 981 / 981 | | |

- **One DDI.** DDI's own split is unchanged (391 / 132 / 133). DDI-2 is split 60 / 20 / 20 by patient and its validation and test parts are added to `ddi_val` and `ddi_hold`, which now hold 261 photos (50 cancers) and 263 (50). Both are reported by dataset too. **Decided by the user (28 Nov):** "lets keep it combined itself and even the test result should be combined". The combined `ddi_val` decides step 1 and the combined `ddi_hold` is the DDI test score; the DDI and DDI-2 parts are shown beside them only so that an idea clearly worse on one part is flagged to the user, not called a gain. DDI-2 keeps `dataset: ddi2`, so the sampling balances cancer and not cancer inside each of the two.
- **DDI-2 is no longer an outside set.** `ext_ddi2` is gone from data/external.csv; its one score (base model, 0.756) is in section 2's history. Two DDI-2 photos near-duplicate MIDAS validation or test photos and are excluded; one near-duplicates a DDI training photo and is excluded too (the extra-set check counts DDI's and MIDAS's training parts as evaluation images, which only costs that photo). 19 actinic keratoses stay out.
- **Derm1M.** Its photos already passed the near-duplicate checks against every training, validation and test image when it was built; `derm1m_spare` (unmatched rashes) stays unused. Derm1M's web and literature sources were in DermFM-Zero's pretraining (section 3), so `derm1m_val` and `derm1m_test` are optimistic and decide nothing; `derm1m_val` is reported in step 1 but does not stop training. Labels come from captions, not biopsies.
- **How.** `python -m skincancer.data.extra ddi2` builds DDI-2's table from `external.ddi2_rows`; `python -m skincancer.data.split_extra` splits all three extra sets (data/extra_splits.csv; MILK10k's rows came out identical); `python -m skincancer.data.external --recheck` excludes outside photos that near-duplicate a new training photo: none of the 19,208 does (16,457 training images compared), so the six outside sets are the same photos as before. `data.extra_train: [milk10k, derm1m_mf, ddi2]`.
- **What it costs.** The licence of DDI-2 allows research use only and forbids sharing; training on it is the user's call (28 Nov). Its metadata stays on this machine: data/extra/ddi2.csv is never committed.
- **Everything is retrained.** The base model trained without DDI-2 and Derm1M, and `ddi_val` and `ddi_hold` are other photos now, so its scores do not carry over. As in section 10, the old base model and the ideas PA, PB and PC move to backups, the ledger starts again (the old one kept), and `panderm` is retrained and scored once on every test-only set, `derm1m_test` included.
- **Result (29 Nov), kept by the user: "yeah update the new model as the base".** The retrained `panderm` (best epochs 3, 4, 4) against the previous base model, seed averages, AUC; validation first, then each test set scored once:

  | Set | Photos (cancers) | Retrained | Previous | Half-and-half average |
  | --- | --- | --- | --- | --- |
  | `ddi_val`, combined | 261 (50) | 0.781 | 0.765 | 0.790 |
  | DDI's part / DDI-2's part | 132 (35) / 129 (15) | 0.780 / 0.808 | 0.803 / 0.746 | 0.818 / 0.791 |
  | DDI's part, skin types V–VI | 42 (10) | 0.659 | 0.806 | 0.797 |
  | DDI's part without mycosis fungoides | 123 (26) | 0.839 | 0.783 | 0.826 |
  | `midas_val` / `milk10k_val` / `val` | | 0.901 / 0.906 / 0.991 | 0.899 / 0.907 / 0.988 | 0.903 / 0.909 / 0.991 |
  | `derm1m_val` | 340 (170) | 0.820 | 0.741 | 0.799 |
  | `ddi_hold`, combined | 263 (50) | 0.771 | 0.758 | 0.772 |
  | DDI's part / DDI-2's part | 133 (35) / 130 (15) | 0.759 / 0.788 | 0.778 / 0.739 | 0.779 / 0.770 |
  | DDI's part, skin types V–VI | 42 (10) | 0.697 | 0.759 | 0.738 |
  | `midas_test` / `milk10k_test` / `derm1m_test` | | 0.835 / 0.898 / 0.810 | 0.827 / 0.900 / 0.684 | 0.831 / 0.902 / 0.770 |

  - **Better on the sets that decide:** combined `ddi_val` (0.781 against 0.765) and `midas_val` (level), and on DDI-2, Derm1M, DermaCon-IN, Derm7pt and MED-NODE; lower on MCR-SL (0.899 against 0.917).
  - **Worse on mycosis fungoides on dark skin.** On DDI's skin types V–VI, 8 of the 10 cancers are mycosis fungoides; the retrained model ranks three of them below almost every benign photo, where the previous one ranked five of the eight at or near the top. All three seeds score below all three previous seeds there (0.622, 0.578, 0.716 against 0.756 to 0.787). The likely cause is Derm1M: its 508 training photos of mycosis fungoides are web and atlas pictures paired with psoriasis, lichen planus and eczema, unlike DDI's clinic photos of it on dark skin. Ten cancers make the size of the drop uncertain, not its direction.
  - **The half-and-half average** of the two models (probabilities, weight fixed before it was scored) recovers the dark-skin photos but gives back part of the gain on DDI-2 and Derm1M, is level on combined `ddi_hold` (0.772 against 0.771) and needs six ViT-L models. Not used.
  - The previous base model's weights stay in backups/panderm-before-ddi2-2026-11-28; its `derm1m_val` and `derm1m_test` were scored afterwards (ledger) and its DDI-2 scores are its `ext_ddi2` predictions on the same photos.
  - Seed 2 was lost once to a restart of the machine at 19:18 on 28 Nov and trained again from the start; seeds 0 and 1 were kept.
- **DermFM-Zero's text side** (zero-shot: the photo against descriptions of 12 cancers and 20 conditions that are not, fixed before any score was seen) was scored on the validation sets: 0.734 on `midas_val`, 0.663 on DDI's part of `ddi_val`, below the base model everywhere. Blended at a fixed 20% (standardised logits) with the retrained base model, it was checked on 29 Nov and is not used (section 13).

## 13. Two checks without training: the text-side blend and more test-time views (29 Nov 2026)

Both on the validation sets only, against the retrained `panderm` (seed average); no test set was scored. Both were fixed before any score was seen.

| Validation set (cancers) | `panderm` | Text-side blend | More test-time views |
| --- | --- | --- | --- |
| `midas_val` (162) | 0.901 | 0.902 | 0.897 |
| `ddi_val`, combined (50) | 0.781 | 0.780 | 0.785 |
| DDI's part / DDI-2's part (35 / 15) | 0.780 / 0.808 | 0.782 / 0.782 | 0.786 / 0.801 |
| DDI's part, skin types V–VI (10) | 0.659 | 0.644 | 0.631 |
| `milk10k_val` (724) | 0.906 | 0.907 | 0.907 |
| `derm1m_val` (170) | 0.820 | 0.850 | 0.821 |

- **The text-side blend** (section 12: DermFM-Zero's zero-shot score, 20% on logits standardised once over all validation sets): no gain on `midas_val` (+0.002, [−0.012, +0.016]) or combined `ddi_val` (−0.001, [−0.024, +0.022]), and lower on DDI-2's part (−0.026) and on dark skin. On its own the text side is near chance there (0.564 on DDI-2's part, 0.525 on dark skin). Its one gain, `derm1m_val` (+0.030), does not count: DermFM-Zero's text side was trained on Derm1M's own image–caption pairs. **Dropped by the user (29 Nov): "drop it too much loss on ddi".**
- **More test-time views:** the 8 orientations (the 4 flips in use, and the same after a 90-degree turn) at three scales (shorter side 224, 256 and 288, then the 224 centre crop), 24 views against the 4 in use. Re-scoring with the 4 views in use reproduced the saved predictions exactly. No gain: `midas_val` −0.004 [−0.011, +0.004], combined `ddi_val` +0.004 [−0.012, +0.020], seed by seed inside the spread of the runs; at the 90% threshold it raises false alarms (`midas_val` 32.8% to 36.2%, `ddi_val` 36.0% to 39.8%) with the same missed cancers. The turned views lower dark skin (0.659 to 0.631); clinical photos keep their orientation and training never turns them. The flips alone at three scales were not chosen beforehand and are within 0.001 of the 4 views on the sets that decide. **The 4 flips stay.**

## 14. Idea PD: Derm1M drawn half as often (29 Nov 2026)

**Asked for by the user (29 Nov):** a way to win back mycosis fungoides on dark skin (section 12) without removing Derm1M, keeping the 60 / 20 / 20 split ("i want this split ratio to stay"); then "yeah do it". Written before training.

- **What changes** (`configs/panderm-idea-d.yaml`): `train.dataset_weight: {derm1m: 0.5}`. Derm1M's share of each epoch's draws falls from 6.2% to 3.2%; the other datasets take up the rest in proportion (Fitzpatrick17k 60.2% to 62.1%, MILK10k 18.0% to 18.6%, DDI and DDI-2 about 2.4% each). Cancer and not cancer stay balanced inside every dataset.
- **What does not change:** the split. All 1,016 of Derm1M's training photos stay in training and can be drawn every epoch; its 340 validation and 340 test photos are the same, so every comparison is photo for photo.
- **The code** (deleted with the idea, 1 Dec): `train.dataset_weight` was back in `train.sample_weights` (removed on 26 Nov as dead code; section 9 of the old splits). It refused a dataset not in training, a factor of 0 or below (a photo would leave training), and use without `train.sampling: source_class`.
- **Judged by section 8** against `panderm`, step 1 rule `unseen` (as for PA, PB and PC: `midas_val` and combined `ddi_val`). Also reported, deciding nothing: DDI's part of `ddi_val` on skin types V–VI (10 cancers, 8 of them mycosis fungoides), DDI-2's part and `derm1m_val`.
- **Why 0.5:** half is the smallest change that should show; there is no principled value, and the user is asked before any other.
- **Cost:** three seeds, about 5 hours; if step 1 passes, every test set once (about 2 hours).
- **Result (29 Nov), dropped by the user (1 Dec): "fine close pd(drop it)".** Best epochs 4, 6, 5. AUC, seed average against the base model:

  | Set | Base | PD | Difference [95% CI] |
  | --- | --- | --- | --- |
  | `midas_val` | 0.901 | 0.905 | +0.004 [−0.024, +0.032] |
  | `ddi_val`, combined | 0.781 | 0.824 | +0.043 [+0.005, +0.083], supported |
  | DDI's part of `ddi_val`, skin types V–VI (10 cancers) | 0.659 | 0.856 | every PD seed above every base seed |
  | `ddi_hold`, combined | 0.771 | 0.780 | +0.008 [−0.028, +0.045] |
  | DDI's part of `ddi_hold`, skin types V–VI (10 cancers) | 0.697 | 0.697 | 0 |
  | `midas_test` / `milk10k_test` | 0.835 / 0.898 | 0.834 / 0.898 | level |
  | `derm1m_test` | 0.810 | 0.786 | −0.024 [−0.044, −0.003], supported |
  | Derm7pt | 0.864 | 0.843 | −0.021 [−0.033, −0.010], supported |
  | Asan and Hallym / ISIC 2019 | 0.940 / 0.929 | 0.947 / 0.935 | +0.007 / +0.006, supported |

  - Step 1 passed; on the test sets the gain on DDI did not hold, and Derm1M and Derm7pt are lower by supported amounts.
  - **Why validation and test disagree on dark skin.** 8 of the 10 cancers on validation are mycosis fungoides, 6 of the 10 on test. Mycosis fungoides rose on both (the share of benign dark-skin photos each one outscores, averaged: 0.62 to 0.85 on validation, 0.71 to 0.78 on test), but on test an acral lentiginous melanoma fell from 0.66 to 0.19 and cancelled it. With 10 cancers the base model's own 95% interval there is 0.44 to 0.91: a 42-photo slice cannot steer the model, and later ideas are not judged on it.
  - Its config, runs, results and the `train.dataset_weight` code are deleted (section 9); its ledger rows stay.

## 15. A steadier operating threshold (1 Dec 2026)

**Asked for by the user (1 Dec):** "do the second one" (a steadier threshold, no training). Written before any number was computed.

**The problem.** The 90%-sensitivity threshold (section 6) is set on `midas_val` and combined `ddi_val` pooled: 212 cancers, three quarters of them MIDAS's. It moved from 0.25 to 0.42 when the base model was retrained (section 12), and missed cancers on test ranged from about 7% to over 20% between sets.

**Three ways of setting it**, each on the seed average and on each seed:

| | Op splits | Weighting |
| --- | --- | --- |
| A (now) | `midas_val`, `ddi_val` | pooled, every cancer counts once |
| B | `midas_val`, `ddi_val`, `milk10k_val` | pooled (MILK10k's 724 cancers dominate) |
| C | `midas_val`, `ddi_val`, `milk10k_val` | each set weighted equally: the threshold where the three sets' sensitivities average 90% |

**What is measured.**
- **Steadiness:** the spread of the threshold over 1,000 group-bootstrap resamples of the op splits, over the three seeds, and between the base model and the three seeds of idea PD (a close variant of the same recipe, measured before PD's files are deleted).
- **On every test set** (saved predictions; nothing is scored again): missed cancers and false alarms at each threshold, and how far each set's sensitivity falls from 90%.

**Rule.** Nothing is chosen automatically; the results go to the user. The case for changing the threshold is a clearly smaller spread with missed cancers on MIDAS and combined DDI no worse than now.

**Result (1 Dec).** The threshold on P(cancer), base model's seed average, and its spread:

| | A (now) | B | C |
| --- | --- | --- | --- |
| Threshold | 0.415 | 0.463 | 0.366 |
| 95% over 1,000 resamples of the op splits | 0.29–0.48 | 0.40–0.52 | 0.26–0.45 |
| Six single seeds (base and PD) | 0.17–0.40 | 0.22–0.49 | 0.12–0.40 |

Missed cancers / false alarms on the test sets at each threshold (%):

| Test set (cancers) | A | B | C |
| --- | --- | --- | --- |
| `midas_test` (161) | 18.6 / 31.9 | 20.5 / 29.3 | 11.2 / 35.3 |
| `ddi_hold`, combined (50) | 26.0 / 38.5 | 28.0 / 31.0 | 20.0 / 44.1 |
| `milk10k_test` (724) | 6.8 / 32.7 | 7.9 / 31.1 | 5.5 / 34.6 |
| `derm1m_test` (170) | 32.4 / 20.0 | 35.9 / 18.2 | 27.1 / 24.7 |
| DermaCon-IN (19) | 15.8 / 6.5 | 15.8 / 6.5 | 15.8 / 13.0 |
| Asan and Hallym (3,982) | 8.1 / 19.5 | 9.5 / 16.8 | 6.8 / 22.9 |
| ISIC 2019 (2,498) | 15.4 / 13.4 | 19.1 / 10.1 | 12.5 / 17.8 |

- **B** is steadier over resamples only because MILK10k's 724 cancers outweigh the rest; it misses more cancers on MIDAS and DDI, so it fails the rule.
- **C** is no steadier than A. It is a lower threshold, so it misses fewer cancers everywhere and raises more false alarms everywhere: a different operating point, not a steadier one.
- **Where the spread comes from:** between trainings (each model gets its own threshold anyway), and between the validation and test parts of the same hospital. At A, MIDAS misses 7.4% of `midas_val`'s cancers and 18.6% of `midas_test`'s; DDI 18% and 26%. 162 and 50 validation cancers fix the threshold, and both validation parts happen to be easier than their test parts (MIDAS AUC 0.901 against 0.835).
- Catching more cancers means choosing a lower threshold and accepting more false alarms; that is the user's call.

**Decided by the user (1 Dec): C** ("yeah if you think this is better go ahead"). For a screening tool a missed cancer costs more than a false alarm, and A missed far more than the 10% aimed for on the hospitals that matter (MIDAS 18.6%, combined DDI 26.0%); C brings MIDAS to 11.2% and DDI to 20.0%. The cost: DermaCon-IN's everyday conditions flagged rise from 12.5% to 16.6%, and false alarms by 3 to 6 points on most test sets. C was chosen after the test sets were seen. Because a lower threshold trades the two errors the same way on every set, validation included, this is a choice of which error to prefer, not a fit to the test photos; it is recorded here so it is not mistaken for one.
- **How:** `eval.op_splits: [midas_val, ddi_val, milk10k_val]` with `eval.op_weighting: per_set` (`metrics.sensitivity_threshold_per_set`, tested). The saved configs of `runs/panderm` and `checkpoints/panderm` carry the same two settings; `results/panderm/metrics.csv` was recomputed from the saved predictions, nothing scored again. Every later model uses C.

## 16. Idea PE: PanDerm's own fine-tuning recipe (6 Dec 2026)

**Asked for by the user (6 Dec):** "yeah do it", to the plan of one last training bet: the recipe of PanDerm's authors, seed 0 first. It was planned as idea PB on the old splits (25 Nov), put on hold for partial fine-tuning (section 11) and never run. Written before training.

**What changes** (`configs/panderm-idea-e.yaml`; github.com/SiyuanYan1/PanDerm, `finetune_train.sh`):

| Setting | Base model | Idea PE |
| --- | --- | --- |
| Batch | 32 | 128 (4 batches of 32 accumulated) |
| Learning rate, top | 1e-4 | 5e-4 |
| Layer decay | 0.86 | 0.65 |
| Epochs | up to 23, early stopping | 50, no early stopping; the best epoch on `val` + `milk10k_val` kept |
| Warm-up | 3 head-only + 2 | 10, no head-only epochs |
| Drop path | 0 | 0.2 |
| Mixup / CutMix | none | 0.8 / 1.0, on every batch, half the time each |

- **What stays:** the data, the 60 / 20 / 20 split, the sampling (cancer and not cancer drawn equally inside each dataset), label smoothing 0.1, the augmentation, the threshold (section 15).
- **Watched, not used:** `midas_val` and `ddi_val` are recorded every epoch in `history.csv` (`eval.watch_splits`); they never pick the epoch.
- **Why it might help:** much stronger regularisation (drop path, mixing) and a steeper layer decay that keeps the lower blocks closer to the pretrained ones. **Why it might not:** training longer cost `midas_val` 0.059 on the old splits (idea PA, section 9), and the recipe was tuned on larger benchmarks.
- **Seed 0 first** (about 8 hours): `bash scripts/queue.sh start e:unseen/0`. If it is below all three base seeds on both `midas_val` (0.875 to 0.897) and combined `ddi_val` (0.754 to 0.774), seeds 1 and 2 do not run. Otherwise they do (about 16 hours, `bash scripts/queue.sh start e:unseen`), and PE is judged by section 8 against `panderm` with step 1 rule `unseen`, as PD was. The dark-skin slice is reported and decides nothing (section 14).
- **Stopped by the user (7 Dec), with no verdict:** "just stop it here we are not improving anyway". Seed 0 ran 9 of 50 epochs on 7 Dec (a first start on 6 Dec ran on the CPU because the laptop's GPU mode had switched the NVIDIA GPU off; it was stopped before its first epoch, and `scripts/queue.sh` now refuses to train without a CUDA GPU). Its single-view watch scores at epoch 8, `midas_val` 0.902 and `ddi_val` 0.781, are not comparable with the base model's (no test-time flips, no epoch chosen, one seed). No test set was scored; the ledger has no rows for it.

## 17. PanDerm is finished (7 Dec 2026)

**Decided by the user (7 Dec):** "just stop it here we are not improving anyway".

- **The final model** is `panderm` as retrained on 28–29 Nov (section 12): DermFM-Zero fine-tuned on 16,325 photos, three seeds averaged, four flips at prediction, the threshold of section 15. Its scores are in the README and `results/panderm/metrics.csv`; its weights are in `checkpoints/panderm/`.
- **What helped:** only more data of the kind the hard sets hold (DDI-2 and Derm1M, section 12). Every change of method was within the spread between seeds or worse: training longer (section 9), partial fine-tuning (section 11), the text-side blend and more test-time views (section 13), Derm1M drawn half as often (section 14). Idea PE (section 16) was stopped before a verdict.
- **Known limits:** combined DDI 0.771 on test; at the threshold, 20% of DDI's and 11% of MIDAS's test cancers are missed; mycosis fungoides on dark skin, where 10 cancers per part are too few to measure a fix. No public set of biopsy-proven cancers on dark skin beyond DDI was found (6 Dec).
- **Next:** distilling PanDerm into SkinNet, which was paused until PanDerm was finished (section 10). SkinNet is re-split 60 / 20 / 20 first. Nothing trains until the user says so.

## 18. Published DDI accuracies are not comparable (7 Dec 2026)

**Decided by the user (7 Dec):** "ok note this done we wont go with it". We do not rerun other papers' DDI protocols.

- **What was checked.** The highest DDI figures found are accuracies, not AUCs: cgDDI 90.9% (Carrión and Norouzi, MICCAI 2026, arXiv 2607.12987) and PatchAlign 87.4% (MICCAI 2024, arXiv 2409.04975), DDI alone, cancer against not cancer, ViT-B/16. A "Bias-Aware Transfer Framework" quoted at 91.2% accuracy and 0.919 AUC was not found anywhere, and as described (trained and tested on ISIC and DDI together) it would not be a DDI score.
- **Why they are not comparable.** PatchAlign's public code (github.com/aayushmanace/PatchAlign24, `train_PatchAlign_DDI_InDomain.py`, lines 286–306) splits DDI 80 / 20 with no validation part, scores the 20% after every epoch and keeps the epoch with the best accuracy on it; cgDDI adopts PatchAlign's protocol. The reported number is the best of many looks at about 131 test photos, where one photo is 0.76 points: optimistic by an unknown amount. Section 7 forbids exactly this.
- **The cleanest published comparison** remains the DDI paper (Daneshjou et al., Science Advances 2022): models fine-tuned on DDI, epoch chosen on validation loss, 20 random 60 / 20 / 20 splits, AUC 0.72–0.74 on skin types I–II and 0.74–0.77 on V–VI. Ours on DDI's part of `ddi_hold`: 0.759 on all skin types, 0.697 on V–VI (10 cancers).
- **Accuracy on DDI** says little about catching cancer: calling every photo benign scores 73.7% on DDI's part of `ddi_hold`. Ours is 71.4% at P(cancer) 0.5 and 60.2% at the threshold of section 15, which is set to miss fewer cancers.

## 19. SkinNet-KD: PanDerm distilled into SkinNet (7 Dec 2026)

**Asked for by the user (7 Dec):** "well do a proper distill into skinnet to get a great model which is small", then "start with writing the plan first". Written before any code or training. SkinNet's own repository (skittlegit/SkinNet, private since 7 Dec) planned this as a separately named model, `skinnet-kd`, never mixed into SkinNet's checkpoints (its DECISIONS, sections 32 and 33).

**The goal.** A model about 100 times smaller than PanDerm (2.8 million parameters against 304 million) that keeps as much of PanDerm's score on the unseen hospitals as it can.

**Where it runs: here, on PanDerm's data and splits.**
- The teacher must never have trained on a photo the student is tested on. PanDerm trained on this repository's 60 / 20 / 20 splits; SkinNet's own splits are different (and not yet 60 / 20 / 20), so a student trained there would be tested on photos PanDerm learned. Here the student's test photos are PanDerm's test photos, which PanDerm never saw.
- The student trains on exactly PanDerm's 16,325 training photos (section 12) and is chosen on the same `val` + `milk10k_val`. The test sets, the ledger and section 8's steps are PanDerm's.
- SkinNet's checkpoint 5 is not comparable: it was trained on its own splits, some of whose training photos are in this repository's test sets. It is not scored here.

**The student.** SkinNet, the residual network of SkinNet's repository (`models/skinnet.py`, width 32, blocks [2, 2, 2, 2], 2.8 million parameters), copied in unchanged, from random weights: nothing in it is pretrained. Trained with SkinNet's checkpoint 5 recipe:

| Setting | Value |
| --- | --- |
| Epochs | 60, warm-up 3, no early stopping; the best epoch on `val` + `milk10k_val` kept |
| Optimiser | AdamW, learning rate 1e-3, weight decay 0.05, batch 32, cosine schedule |
| Flat minima | SAM, rho 0.05; running average of the weights, decay 0.9995 (validated and kept) |
| Sampling | cancer and not cancer drawn equally inside each dataset (`source_class`), as PanDerm |
| Augmentation, image size | PanDerm's, the same as SkinNet's (crop 224, flips, rotation, brightness and contrast, blur, cut-outs; no colour shifts), normalised with ImageNet's mean and std as SkinNet |
| Prediction | four flips averaged; the threshold by section 15's rule on the student's own `midas_val`, `ddi_val` and `milk10k_val` |

**Two models, one difference.**
1. **`skinnet-labels`, the baseline:** the student trained on the labels alone (cross-entropy, label smoothing 0.1). What SkinNet reaches on this data without PanDerm.
2. **`skinnet-kd`:** the same, with the teacher added. Everything else is identical, seed for seed.

**The teacher** (Beyer et al., "Knowledge distillation: A good teacher is patient and consistent", CVPR 2022):
- **Who:** the final PanDerm (section 17), its three seeds' probabilities averaged, frozen, in half precision. No flips: the student's view is already augmented.
- **Consistent:** the teacher scores the very crop the student is trained on that step (the student's normalisation undone and DermFM-Zero's applied), not a fixed clean copy of the photo. So the student learns PanDerm's answer on every view it sees.
- **Cost, measured on this laptop (7 Dec):** the three seeds together score 59 photos a second and use 2.1 GB of the GPU's 8, so the teacher adds about 4.6 minutes per epoch.

**The loss of `skinnet-kd`:** half the labels, half the teacher.
- 0.5 × cross-entropy with the labels (label smoothing 0.1) + 0.5 × KL divergence from the teacher's probabilities to the student's, temperature 1.
- **Why not the teacher alone,** as Beyer et al. do: PanDerm trained on these same photos, so on them it is surer than it is on new photos, and the labels guard against its mistakes. **Why 0.5:** set here once, not tuned; another weight would be a new idea.

**How it is judged.**
- **Step 1 (section 8, rule `unseen`, as for PD and PE):** `skinnet-kd` against `skinnet-labels`, three seeds each. It passes if it is higher on at least one of `midas_val` and combined `ddi_val`, and lower on neither by a supported amount. `val` and `milk10k_val` are reported and decide nothing.
- **Step 2:** if it passes, both models are scored once on every test set, recorded in the ledger, and kept by section 8's rule. If it fails, neither is scored on a test set.
- **Also reported, deciding nothing:** the gap to PanDerm on each set, the missed-cancer rates at the threshold, and size and speed (parameters, megabytes on disk, milliseconds per photo on the laptop's CPU and GPU).
- **What happens to the result** is the user's decision: whether `skinnet-kd` becomes the small model, and whether it is copied back to SkinNet's repository.

**Order and time** (each step waits for the one before; a status after every seed):
1. Code and tests: the student and SAM copied from SkinNet's repository, the teacher and the loss in `train.py`, configs `configs/skinnet-labels.yaml` and `configs/skinnet-kd.yaml`. Committed before training.
2. `skinnet-labels`, three seeds: about 3 hours.
3. `skinnet-kd` seed 0: about 6 hours (60 epochs at about 5.6 minutes). If it is below all three `skinnet-labels` seeds on both `midas_val` and `ddi_val`, seeds 1 and 2 do not run, as for PE.
4. Otherwise `skinnet-kd` seeds 1 and 2: about 12 hours, then step 1 and, if it passes, step 2.

**Not in this plan, for later if the first one helps:** a longer schedule (Beyer et al. find distillation keeps improving for hundreds of epochs); mixup with the teacher scoring the mixed image ("function matching"); and Derm1M's unlabelled photos labelled by the teacher alone, leaving out every photo in a Derm1M validation or test part. Each would be planned here first.
