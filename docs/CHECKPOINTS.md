# Base model and checkpoints

A checkpoint is a model we keep and build on. Each idea starts from the latest one and has to beat it to become the next (DECISIONS.md, section 8).

| Model | Name | Config | Weights (local) |
| --- | --- | --- | --- |
| **Base model** (retrained 28–29 Nov 2026, DECISIONS.md section 12) | `panderm` | `configs/panderm.yaml` | `checkpoints/panderm/` |

The first idea kept becomes `panderm-c1`. `scripts/adopt_checkpoint.py` renames its config, runs and results and copies its weights here.

## The base model

- **Network:** DermFM-Zero's vision encoder (ViT-L/16, 304 million parameters).
- **Training:**
  - fine-tuned on 16,325 photos (60% of every dataset trained on, DDI-2 and Derm1M's mycosis fungoides set included);
  - the head alone for 3 epochs, then every layer with a learning rate that shrinks by 0.86 per block towards the input;
  - early stopping on `val` and `milk10k_val`, each scored within its source;
  - three seeds, averaged, each predicting on the image and its mirror images.
- **Operating point:** the 90%-sensitivity threshold is fixed on `midas_val` and `ddi_val`. Fixed on `val`, which DermFM-Zero saw in pretraining, it would miss 35% of MIDAS cancers instead of 11%.

Its scores on every test set are in the [README](../README.md). The previous base model's weights are in `backups/panderm-before-ddi2-2026-11-28/` (outside the repository).
