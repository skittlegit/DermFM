# Ideas

Every idea, by letter, in the order it was run. Each starts from the base model `panderm` (DermFM-Zero, fine-tuned), or from the latest checkpoint once there is one, and changes one thing. Its rule is written in [DECISIONS.md](../DECISIONS.md) before it runs. The first idea kept becomes checkpoint 1 (`panderm-c1`).

Letters start again at PA on the 60 / 20 / 20 splits of 27 Nov 2026 (DECISIONS.md, sections 10 and 11). Every idea here is compared with the base model retrained on these splits. The ideas of the earlier splits are recorded outside the repository (DECISIONS.md, section 9).

| Idea | What | Status |
| --- | --- | --- |
| PA | Partial fine-tuning: only the top 2 of 24 blocks (with the final norm) and the head train | Not kept (28 Nov 2026): failed step 1; DECISIONS.md, section 11 |
| PB | Partial fine-tuning: the top 4 blocks | Not kept (28 Nov): passed step 1, clearly lower on `ddi_hold` and `milk10k_test`; section 11 |
| PC | Partial fine-tuning: the top 8 blocks | Not kept (28 Nov): passed step 1, clearly lower on `ddi_hold`; section 11 |
| PD | Derm1M's training photos drawn half as often (the 60 / 20 / 20 split unchanged) | Dropped (1 Dec 2026): passed step 1; on test no gain on combined DDI or dark skin, supported drops on Derm1M and Derm7pt; section 14 |
| PE | PanDerm's own fine-tuning recipe: batch 128, lr 5e-4, layer decay 0.65, drop path 0.2, mixup and CutMix, 50 epochs | Stopped by the user after 9 of 50 epochs of seed 0, no verdict (7 Dec 2026); section 16 |

## How to read the scores

- **AUC:** how well the model ranks cancers above non-cancers. 0.5 is chance, 1.0 is perfect.
- **Supported:** the paired comparison's 95% interval for the difference excludes zero.
- **Seen:** DermFM-Zero's pretraining included Fitzpatrick17k, HIBA and part of ISIC 2019. Scores there are reported. Decisions rest on the sets it never saw: MIDAS, DDI, DermaCon-IN, MED-NODE, MCR-SL, Derm7pt, Asan and Hallym, the rest of ISIC 2019, and PAD-UFES-20.
