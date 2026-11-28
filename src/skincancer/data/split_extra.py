"""Split the extra training sets 60 / 20 / 20, like every dataset trained on (DECISIONS.md, section 10).

    python -m skincancer.data.split_extra            # writes data/extra_splits.csv

The shared tables in data/extra/ (also read by the SkinNet repository) stay untouched: this
repository's split of them is data/extra_splits.csv (image_id, split, reason), which
`load_extra` and `runs.read_manifest` apply. For each set:
- a photo that near-duplicates a validation or test image of the manifest is excluded;
- a photo that near-duplicates a training image (train, midas_train, ddi_train) stays in
  training, so no near-duplicate pair spans training and a validation or test part;
- the rest is split by group into training / validation / test (configs/data.yaml, splits.<set>):
  - MILK10k by lesion into train_extra / milk10k_val / milk10k_test, stratified by type of lesion;
  - Derm1M's mycosis fungoides photos and matched rashes (train_extra and derm1m_test of its table,
    not derm1m_spare) by source group into train_extra / derm1m_val / derm1m_test, stratified by
    cancer x skin tone (section 12);
  - DDI-2 by patient into train_extra / ddi_val / ddi_hold, stratified by cancer x skin type like
    DDI: its validation and test parts join DDI's, so DDI and DDI-2 are one DDI (section 12).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_data_config
from .make_splits import grouped_split

OUT = Path("data/extra_splits.csv")
# set -> (split names, rows of its shared table that are used, strata)
SETS = {
    "milk10k": (("train_extra", "milk10k_val", "milk10k_test"), {"train_extra"}, lambda d: d["label_fine"]),
    "derm1m_mf": (("train_extra", "derm1m_val", "derm1m_test"), {"train_extra", "derm1m_test"},
                  lambda d: d["label_cancer"].fillna("none") + " " + d["tone"].fillna("none")),
    "ddi2": (("train_extra", "ddi_val", "ddi_hold"), {"train_extra"},
             lambda d: d["label_cancer"].fillna("none") + " " + d["fst_bucket"].fillna("none")),
}
TRAINING = {"train", "midas_train", "ddi_train"}


def manifest_features(manifest: pd.DataFrame, root: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The manifest's usable images with their perceptual hashes and embeddings, computed once for every set."""
    from .dedup import embed, phash_ints
    other = manifest[manifest["split"] != "excluded"].reset_index(drop=True)
    paths = [root / p for p in other["path"]]
    return other, phash_ints(paths), embed(paths)


def near_duplicates(extra: pd.DataFrame, features: tuple, root: Path, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """-> (duplicates a manifest validation / test image, duplicates a manifest training image)."""
    from .dedup import cosine_pairs, embed, hash_pairs, phash_ints
    other, h_other, e_other = features
    paths = [root / p for p in extra["path"]]
    n = len(extra)
    in_training = other["split"].isin(TRAINING).to_numpy()
    dup_eval, dup_train = np.zeros(n, bool), np.zeros(n, bool)

    def mark(pairs):
        for i, j in pairs:
            if i < n <= j:
                (dup_train if in_training[j - n] else dup_eval)[i] = True

    mark(hash_pairs(np.concatenate([phash_ints(paths), h_other]), cfg["dedup"]["phash_max_distance"]))
    mark(cosine_pairs(np.concatenate([embed(paths), e_other]), cfg["dedup"]["embed_min_cosine"]))
    return dup_eval, dup_train


def split_set(extra: pd.DataFrame, names: tuple[str, str, str], fractions: list[float], seed: int,
              dup_eval: np.ndarray, dup_train: np.ndarray, strata=lambda d: d["label_fine"]) -> pd.DataFrame:
    """extra: the usable rows of one set. -> image_id, split, reason."""
    out = pd.DataFrame({"image_id": extra["image_id"], "split": names[0], "reason": ""})
    out.loc[dup_train, "reason"] = "dup_of_train"            # stays in training
    out.loc[dup_eval, ["split", "reason"]] = ["excluded", "dup_of_eval"]
    free = (~dup_eval & ~dup_train)
    if free.any():
        rows = extra[free]
        out.loc[free, "split"] = grouped_split(rows, list(names), fractions, seed, strata(rows)).to_numpy()
    groups = pd.DataFrame({"g": extra["group_id"], "s": out["split"]})
    assert groups[groups["s"] != "excluded"].groupby("g")["s"].nunique().max() <= 1, "a lesion spans two splits"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-config", default="configs/data.yaml")
    args = ap.parse_args(argv)
    cfg = load_data_config(args.data_config)
    from .extra import EXTRA_DIR
    manifest = pd.read_csv(cfg["manifest"], low_memory=False)
    features = manifest_features(manifest, Path(cfg["data_root"]))
    parts = []
    for name, (names, usable, strata) in SETS.items():
        df = pd.read_csv(EXTRA_DIR / f"{name}.csv", low_memory=False)
        df = df[df["split"].isin(usable)].reset_index(drop=True)     # usable rows of the shared table
        dup_eval, dup_train = near_duplicates(df, features, Path(cfg["data_root"]), cfg)
        out = split_set(df, names, cfg["splits"][name], cfg["splits"]["seed"], dup_eval, dup_train, strata)
        print(f"{name}: {dup_eval.sum()} excluded (near-duplicate of a validation or test image), "
              f"{dup_train.sum()} kept in training (near-duplicate of a training image)")
        print(pd.crosstab(out["split"], df["label_cancer"], margins=True).to_string())
        parts.append(out)
    pd.concat(parts, ignore_index=True).to_csv(OUT, index=False)


if __name__ == "__main__":
    main()
