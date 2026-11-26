# Ideas

Every idea, by letter, in the order it was run. Each starts from the base model `panderm` (DermFM-Zero, fine-tuned), or from the latest checkpoint once there is one, and changes one thing. Its rule is written in [DECISIONS.md](../DECISIONS.md) before it runs. The first idea kept becomes checkpoint 1 (`panderm-c1`).

| Idea | What | Status |
| --- | --- | --- |
| PA | All 23 epochs, no early stopping, final weights kept: does more training help on the hospitals never seen? | Not kept (26 Nov 2026): seed 0 against the base's seed 0, `val` −0.010 and `midas_val` −0.059 (both supported), `ddi_val` +0.032; early stopping stays (the user's decision); DECISIONS.md, section 10 |
| PB | PanDerm's own fine-tuning recipe: batch 128, lr 5e-4, layer decay 0.65, 50 epochs, drop path 0.2, mixup/CutMix | Waiting (was PA); DECISIONS.md, section 9 |

## How to read the scores

- **AUC:** how well the model ranks cancers above non-cancers. 0.5 is chance, 1.0 is perfect.
- **Supported:** the paired comparison's 95% interval for the difference excludes zero.
- **Seen:** DermFM-Zero's pretraining included Fitzpatrick17k, HIBA and part of ISIC 2019. Scores there are reported. Decisions rest on the sets it never saw: MIDAS, DDI, DermaCon-IN, MED-NODE, MCR-SL, Derm7pt, Asan and Hallym, the rest of ISIC 2019, and PAD-UFES-20.
