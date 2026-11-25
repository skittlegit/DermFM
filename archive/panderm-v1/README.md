# PanDerm v1 (archived 25 Nov 2026)

The first PanDerm series ran from 15 to 25 Nov 2026. It fine-tuned PanDerm's ViT-B/16 and then its ViT-L/16, from PanDerm's own weights (Yan et al., Nature Medicine 2025). On 25 Nov the user made DermFM-Zero the base model and had this series deleted; the repository was restarted.

This folder keeps what the record needs; the old weights, run folders and configs in use are gone.

| Here | What it is |
| --- | --- |
| `DECISIONS_history.md` | The decisions file as it was on 25 Nov 2026, sections 1 to 34: every rule, idea and outcome of this series and, before 24 Nov, of the project's other track |
| `docs/` | The old IDEAS, RESULTS and CHECKPOINTS, and the cross-track CHECKPOINTS and COMPARISON as they were at the split into two repositories |
| `configs/` | Every old config, for reference only (they extended each other; nothing runs them now) |
| `panderm-c2/` | Old checkpoint 2's seed-average predictions (`preds/`), its resolved config and its score tables. DermFM-Zero replaced PanDerm by beating this model (DECISIONS_history.md, section 33), so the comparison can still be checked |
| `final_ledger_v1.csv` | The test-set ledger as it was on 25 Nov: every look at a test set by every model of both tracks, before the split and after. The live `runs/final_ledger.csv` starts again on 25 Nov 2026 |

**Names.** In these files, `panderm`, `panderm-c1`, `panderm-c2` and `panderm-idea-a` … `panderm-idea-n` are this old series. In the repository's current files the same names belong to the models on DermFM-Zero.

**The old checkpoints:**

| Name | What |
| --- | --- |
| `panderm-c1` | PanDerm-Large, gentle fine-tuning (head first, layer decay) |
| `panderm-c2` | `panderm-c1` with a quarter of DDI in training and `ddi_val` in step 1 |
| `panderm-idea-g` | `panderm-c2` with all trainable DDI, kept by the user as the all-DDI version |

All details are in `docs/`.
