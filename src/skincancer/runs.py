"""Shared plumbing for training / prediction: seeding, run directories, split selection,
loaders, checkpoint loading and the prediction-file format."""
from __future__ import annotations

import json
import os
import random
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from .data.dataset import ImageLoader, SkinDataset, eval_transform, train_transform
from .labels import CLASSES
from .models import Classifier
from .paths import exp_dir


def _seed_worker(worker_id: int, base: int) -> None:
    np.random.seed(base * 100 + worker_id)
    random.seed(base * 100 + worker_id)
    cv2.setNumThreads(0)   # workers only decode and augment; see make_loader for the thread pools


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_dir(cfg: dict) -> Path:
    return exp_dir(cfg["name"], cfg["runs_dir"]) / f"s{cfg['seed']}"   # runs/<name>/s<seed>


def classes_of(cfg: dict) -> list[str]:
    return CLASSES[cfg["data"]["label_col"]]


EXTERNAL = Path("data/external.csv")   # outside test sets, split ext_<name> (data/external.py)
# extra sets whose validation and test parts are evaluated (data/split_extra.py): MILK10k's milk10k_val
# and milk10k_test, Derm1M's derm1m_val and derm1m_test, DDI-2's ddi_val and ddi_hold (section 12)
EXTRA_EVALUATED = [Path("data/extra/milk10k.csv"), Path("data/extra/derm1m_mf.csv"), Path("data/extra/ddi2.csv")]
NOT_EVALUATED = {"train_extra", "excluded", "derm1m_spare"}
TEST_ONLY = {"ddi_test", "ddi_hold", "dermacon_test", "dermacon_other", "midas_test", "derm1m_test", "milk10k_test"}


def is_test_only(split: str) -> bool:
    return split in TEST_ONLY or split.startswith("ext_")


def read_manifest(path) -> pd.DataFrame:
    """The manifest, with the outside test sets (data/external.csv) and the validation and test parts
    of the extra sets (EXTRA_EVALUATED, split by data/split_extra.py) appended when they exist. The
    extra sets' training parts stay out: they are loaded by data.extra_train."""
    from .data.extra import with_extra_splits
    parts = [pd.read_csv(path, low_memory=False)]
    if EXTERNAL.exists():
        parts.append(pd.read_csv(EXTERNAL, low_memory=False))
    for table in EXTRA_EVALUATED:
        if table.exists():
            d = with_extra_splits(pd.read_csv(table, low_memory=False))
            parts.append(d[~d["split"].isin(NOT_EVALUATED)])
    return pd.concat(parts, ignore_index=True)


def split_rows(manifest: pd.DataFrame, split) -> pd.DataFrame:
    """Rows of one split, or of several (a list of split names)."""
    names = [split] if isinstance(split, str) else list(split)
    return manifest[manifest["split"].isin(names)].reset_index(drop=True)


def labelled(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    return df[df[cfg["data"]["label_col"]].isin(classes_of(cfg))].reset_index(drop=True)


def image_loader(cfg: dict) -> ImageLoader:
    return ImageLoader(cfg["data_root"], cfg.get("cache_dir"))


def make_loader(df: pd.DataFrame, cfg: dict, train: bool, seed: int = 0, drop_last: bool = False,
                persistent: bool = True, sample_weights=None) -> DataLoader:
    """persistent=False for one-shot inference, so worker processes exit when it is done.
    sample_weights: draw each epoch's images at random in proportion to these weights (with
    replacement), instead of one pass over every image."""
    d = cfg["data"]
    norm = d.get("norm", "imagenet")   # "half" for DermFM-Zero
    tf = (train_transform(d["img_size"], d.get("colour_aug", False), norm) if train
          else eval_transform(d["img_size"], d["resize_short"], norm))
    ds = SkinDataset(df, image_loader(cfg), tf, classes_of(cfg), d["label_col"])
    g = torch.Generator().manual_seed(seed)
    nw = cfg["train"]["num_workers"]
    if nw > 0:
        # Spawned workers reserve full OpenMP/MKL thread pools when they import torch (~1.7 GB
        # committed each). They inherit these variables, so set them before
        # the workers start; the main process keeps its own thread count.
        n = torch.get_num_threads()
        os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        torch.set_num_threads(n)
    sampler = None
    if sample_weights is not None:
        sampler = WeightedRandomSampler(torch.as_tensor(sample_weights, dtype=torch.double), len(ds),
                                        replacement=True, generator=g)
    return DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=train and sampler is None,
                      sampler=sampler, drop_last=drop_last, num_workers=nw, generator=g, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=partial(_seed_worker, base=seed), persistent_workers=persistent and nw > 0)


def build_model(cfg: dict, init_weights: bool = True) -> Classifier:
    """init_weights=False skips loading DermFM-Zero's weights when a saved best.pt is loaded next."""
    m = cfg["model"]
    weights = m.get("weights", "none")
    arch = m.get("arch", "panderm_large")
    allowed = {"panderm_large": ("none", "dermfm_zero"), "panderm_tiny": ("none",), "skinnet": ("none",)}
    if weights not in allowed.get(arch, ()):
        raise ValueError(f"model.weights {weights!r} does not go with model.arch {arch!r}")
    if arch == "skinnet" and (m.get("grad_checkpointing") or m.get("train_blocks") is not None or m.get("drop_path")):
        raise ValueError("model.grad_checkpointing, train_blocks and drop_path are for PanDerm's ViTs only")
    model = Classifier(len(classes_of(cfg)), m["drop"], arch=arch, pretrained=init_weights and weights != "none",
                       img_size=cfg["data"]["img_size"], drop_path=m.get("drop_path", 0.0),
                       width=m.get("width", 32), depths=m.get("depths", (2, 2, 2, 2)))
    if m.get("train_blocks") is not None:   # partial fine-tuning: only the top k blocks train (section 11)
        model.backbone.train_only_top(int(m["train_blocks"]))
    if m.get("grad_checkpointing"):   # the same numbers for less GPU memory and more time
        model.backbone.net.set_grad_checkpointing(True)
    return model


def save_config(cfg: dict, path: Path) -> None:
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def load_run(rdir: str | Path):
    """-> (model on device, eval mode; resolved config)."""
    rdir = Path(rdir)
    cfg = yaml.safe_load((rdir / "config.yaml").read_text(encoding="utf-8"))
    model = build_model(cfg, init_weights=False)
    model.load_state_dict(torch.load(rdir / "best.pt", map_location="cpu"))
    return model.to(device()).eval(), cfg


@torch.no_grad()
def infer(model, loader, with_features: bool = False, tta: bool = False):
    """tta: average softmax over identity, horizontal, vertical and both flips (features stay
    from the identity view). Off for early stopping; set by eval.tta for saved predictions."""
    dev = next(model.parameters()).device
    probs, feats = [], []
    for x, _ in loader:
        x = x.to(dev, non_blocking=True)
        logits, f = model(x, return_features=True)
        p = torch.softmax(logits.float(), 1)
        if tta:
            for dims in ([3], [2], [2, 3]):
                p = p + torch.softmax(model(torch.flip(x, dims), return_features=True)[0].float(), 1)
            p = p / 4
        probs.append(p.cpu().numpy())
        if with_features:
            feats.append(f.float().cpu().numpy())
    P = np.concatenate(probs) if probs else np.zeros((0, model.head[-1].out_features))
    return (P, np.concatenate(feats)) if with_features else P


def prediction_frame(df: pd.DataFrame, P: np.ndarray, classes: list[str], cfg: dict) -> pd.DataFrame:
    """The one prediction format every analysis reads."""
    out = pd.DataFrame({"image_id": df["image_id"].to_numpy(), "exp": cfg["name"], "seed": cfg["seed"]})
    for k, c in enumerate(classes):
        out[f"p_{c}"] = P[:, k]
    return out


def write_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
