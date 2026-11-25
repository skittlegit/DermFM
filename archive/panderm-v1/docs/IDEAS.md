# Ideas: PanDerm track

Every idea on the PanDerm track, kept or discarded. Rules for each are written in [DECISIONS.md](../../DECISIONS.md) before it is run. Full numbers are in [RESULTS.md](RESULTS.md); kept models in [CHECKPOINTS.md](CHECKPOINTS.md). The from-scratch track's ideas: [SkinNet ideas](https://github.com/skittlegit/SkinNet/blob/main/docs/skinnet/IDEAS.md).

## PanDerm reference

- **What:** PanDerm's ViT-B/16 (Nature Medicine 2025; pretrained on about 2.1 million skin images), trained on checkpoint 4's data at learning rate 5e-5 for 20 epochs. A reference like idea P, never a checkpoint.
- **Result (16 Nov):** against checkpoint 4, within-source AUC on `test` 0.907 → 0.971 and MIDAS test 0.750 → 0.811, both supported gains; MIDAS validation 0.818 → 0.835 and DermaCon-IN 0.818 → 0.880, not supported; DDI 0.650 → 0.650, level. Against the ImageNet ResNet-18: level at home, +0.06 to +0.07 on MIDAS, supported.
- **Outcome:** a measurement, recorded in DECISIONS.md, section 23. Skin pretraining helps on MIDAS where ImageNet's did not, and does nothing for DDI.
- **Caution:** its pretraining data includes unnamed educational photo collections, so its score on our `test` split may be inflated; MIDAS, DDI and DermaCon-IN are much less exposed.
## PanDerm track (from 17 Nov)

The team made PanDerm a second track beside the from-scratch one (DECISIONS.md, section 24): both are kept, and one is picked at the end. Its ideas are judged by the same rule against `panderm`.

| Idea | What | Status |
| --- | --- | --- |
| PA | Gentler fine-tuning: head alone for 3 epochs, then a learning rate that shrinks towards the early layers | Passed step 1; on the test sets MIDAS test 0.811 → 0.848 (supported), DDI level, `test` −0.002 (not supported): a narrow miss. Its recipe is the one PC (PanDerm checkpoint 1) is built on |
| PB | 384 px input | Deferred (17 Nov): does not fit the 8 GB GPU at PA's batch size; about 13 hours at half the batch |
| PC | PanDerm Large (ViT-L/16, the paper's network) on PA's recipe | **PanDerm checkpoint 1** (17 Nov): higher on every set but DermaCon-IN; DDI 0.650 → 0.686, the first supported DDI gain |
| PN | DermFM-Zero (PanDerm's ViT-L/16 trained further on image-text pairs, Feb 2026) in place of PanDerm, checkpoint 2's recipe | Meets the user's rule (25 Nov): on the sets it never saw, `ddi_hold` +0.054, Derm7pt +0.052, Asan +0.030, unseen ISIC 2019 +0.111 (all supported), nothing lower by a supported amount; threshold must come from `midas_val`/`ddi_val`. Replacement waits for the user (DECISIONS.md, section 33) |
| PL | Greedy weight soup of 12 fine-tuned PanDerm-Large seeds (checkpoints 1 and 2, PI, PJ); one model, no training | Failed step 1 (25 Nov), no test set scored: `val` +0.004 (supported; `val` chose it), `midas_val` +0.002, `ddi_val` −0.022 (not supported); one model at a third of the cost (DECISIONS.md, section 33) |
| PM | PanDerm's own fine-tuning recipe: batch 128, lr 5e-4, layer decay 0.65, 50 epochs, drop path 0.2, mixup/CutMix | Queued (24 Nov); section 26's rule (DECISIONS.md, section 33) |
| PK | PanDerm checkpoint 2 and idea PI averaged, equal weights, no training (`derive blend`): to keep PI's MF gain and recover its outside losses | Passed step 1 (`val` +0.002, supported); on the test sets MF higher on `ddi_hold` (+0.050) and `test` (+0.009), both supported, `ddi_hold` +0.013 and Asan +0.004 supported, but `ext_mednode` −0.008 and `ext_derm7pt` −0.014 lower (supported): a narrow miss, put to the user (DECISIONS.md, section 32) |
| PJ | PanDerm checkpoint 2 with the learning rate shrinking faster towards the input (layer decay 0.75 instead of 0.86): the lower half of the network barely moves | Failed step 1 (24 Nov), no test set scored: level on all three (`val` +0.000, `midas_val` −0.001, `ddi_val` +0.008, none supported); kept for the user (DECISIONS.md, section 30) |
| PI | PanDerm checkpoint 2 with Derm1M's mycosis fungoides photos and look-alike rashes added to training, as idea V | Passed step 1; MF gains supported on `ddi_hold` (+0.100) and `test` (+0.011), but not kept by section 29's rule: lower on `ext_mednode` (−0.023), `ext_derm7pt` (−0.040) and `ext_isic2019` (−0.010), all supported; a trade for the user (DECISIONS.md, section 29) |
| PH | PanDerm checkpoint 1's recipe with a quarter of DDI in training and `ddi_val` in step 1, as idea U; compared with PG on `ddi_hold` | **PanDerm checkpoint 2** (`panderm-c2`, the user's decision, 22 Nov): step 1 failed on `val` alone; `ddi_val` +0.086, `ddi_hold` 0.691 → 0.733 (both supported); below PG (0.785) by a supported amount, where section 26's rule would have kept PG; the user chose the three-way split |
| PG | PanDerm checkpoint 1's recipe with half of DDI (`ddi_train`) in training, as idea T; DDI scored on `ddi_hold` | Failed step 1 (21 Nov); retrained for a look: `ddi_hold` 0.691 → 0.785 (supported); **kept: PanDerm checkpoint 2's all-DDI version** (user, 22 Nov); new ideas are compared with PanDerm checkpoint 2 |
| PF | PanDerm checkpoint 1's recipe, validated and kept as a running average of its weights | Discarded on the test sets (20 Nov): passed step 1, level at home and on MIDAS test, DDI 0.686 → 0.668 (a supported loss) |
| PE | PanDerm checkpoint 1's recipe with stochastic depth (drop path 0.2), as in PanDerm's own fine-tuning | Discarded at step 1 (18 Nov): `val` within-source AUC 0.983 → 0.980, MIDAS validation 0.856 → 0.869, neither supported |
| PD | PA's recipe with colour augmentation aimed at skin tone and lighting | Discarded at step 1 (17 Nov): flat at home, MIDAS validation 0.842 → 0.835 |

## Keeping this file up to date

When an idea is specified, add it here with its status. When it finishes, fill in what it was compared on, the result and the outcome, and update the table at the top. New ideas take the next unused letter (the next is V; on the PanDerm track, PI).
