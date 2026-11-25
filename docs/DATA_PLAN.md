# Data: what is used, and what could be added

## In use

| Source | What it is | Role | Images (cancers) |
| --- | --- | --- | --- |
| Fitzpatrick17k | dermatology atlas photos, skin types I–VI | training, validation, test | 16,384 (2,087) across `train` / `val` / `test` |
| PAD-UFES-20 | smartphone photos of skin lesions, Brazil | training, validation, test | 1,568 (1,089) across `train` / `val` / `test` |
| MRA-MIDAS | clinical photos, Stanford, biopsy-confirmed | 40 / 30 / 30 by patient | 1,380 (802) |
| DDI | clinical photos, Stanford, biopsy-confirmed, balanced across skin types | a quarter / a quarter / half | 656 (171) |
| MILK10k | biopsied clinical close-ups from five centres (ISIC) | training only | 5,240 |
| DermaCon-IN | clinic photos, India | test only | 65 tumours (19 cancers), 5,379 everyday conditions |
| HIBA | clinical photos, Buenos Aires | test only | 279 (227) |
| MED-NODE | clinical photos, Groningen | test only | 169 (70) |
| MCR-SL | clinical photos, University Hospital of North Norway | test only | 663 (80) |
| Derm7pt | clinical photos, Italy | test only | 958 (294) |
| Asan and Hallym | clinical photos (99 px thumbnails), Korea | test only | 12,144 (3,982) |
| ISIC 2019 | dermoscopy, one image per lesion, balanced subsample | test only | 4,995 (2,498) |
| Derm1M | mycosis fungoides photos and matched look-alike rashes, labelled from captions, each photo looked at | built for training; the held-back part is test only | 1,160 for training, 536 held back |

Every added set went through the same checks: diagnoses mapped through the label map, a near-duplicate search against every split, and splits by patient where patients are known.

## What could be added

The model's weakest results are on DDI, where mycosis fungoides on darker skin is a large share of the cancers, and on MIDAS's benign lookalikes.

| Source | What it is | Licence and access | Status |
| --- | --- | --- | --- |
| Mycosis fungoides, PUMCH and Beihang (Br J Dermatol 2025, doi 10.1093/bjd/ljaf212) | 1,157 cases, 2,452 clinical photos, with the inflammatory lookalikes | Not public; request to the corresponding authors (Prof. Fengying Xie, Beihang University; Dr. Jie Liu, PUMCH) from an institutional email | The largest known set; parked by the user |
| Dermofit (Edinburgh) | 1,300 clinical close-ups in 10 classes, all with a confirmed diagnosis | £75 academic licence, requested from an institutional email | Needs the team or supervisor to apply |
| Asan and Hallym, full size | the test set above at full resolution | request to Asan's ethics committee | The thumbnails are used as a test set only |
| PASSION (MICCAI 2024) | 4,901 photos from 1,653 patients in Sub-Saharan Africa, skin types IV–VI | PASSION data licence, on request | No cancers (eczema, fungal infections, scabies, impetigo); could help false alarms on darker skin |
| SLICE-3D (ISIC 2024) | 401,059 crops from 3-D total-body photography, 393 cancers | CC BY-NC (a CC BY subset exists) | A different kind of image with very few cancers |

## Not covered

Skin tone as a question of its own. DDI and the Derm1M rashes are matched or balanced by skin tone, and results can be broken down by it. Whether darker skin needs a model of its own is the next stage's question (DECISIONS.md, section 1).
