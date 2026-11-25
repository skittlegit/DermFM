"""A model soup: one model whose weights are the average of several fine-tuned PanDerm models
that started from the same pretrained weights (Wortsman et al., ICML 2022). One model at prediction time, not an ensemble of several.

    python -m skincancer.soup --name panderm-idea-x --from panderm panderm-idea-a

Greedy recipe: the ingredients (every seed of every listed model) are ranked by their own
validation score; the best starts the soup, and each next one is kept only if the soup's
validation score does not fall. Validation is `val` only (train.select_metric, with test-time
flips as configured), the set that chooses checkpoints; `midas_val` and `ddi_val` stay unseen
for step 1. Writes runs/<name>/s0/ (best.pt, config.yaml, summary.json, soup.csv) and
its predictions on the config's eval splits.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from . import runs
from .labels import CLASSES
from .paths import exp_dir
from .train import selection_score


def ingredient_dirs(models: list[str], runs_dir: str = "runs") -> list[Path]:
    out = []
    for m in models:
        seeds = sorted(p for p in exp_dir(m, runs_dir).glob("s[0-9]*") if (p / "best.pt").exists())
        if not seeds:
            raise FileNotFoundError(f"{m}: no finished seeds")
        out += seeds
    return out


def own_score(sdir: Path, cfg: dict, manifest: pd.DataFrame) -> float:
    """An ingredient's validation score from the predictions it already has."""
    f = pd.read_csv(sdir / "preds" / "val.csv")
    meta = manifest.set_index("image_id").loc[f["image_id"]]
    classes = CLASSES[cfg["data"]["label_col"]]
    y = meta[cfg["data"]["label_col"]].map({c: i for i, c in enumerate(classes)})
    ok = y.notna().to_numpy()                       # unlabelled rows are not scored
    return selection_score(y.to_numpy()[ok].astype(int), f["p_cancer"].to_numpy()[ok], meta["dataset"].to_numpy()[ok],
                           cfg["train"].get("select_metric", "auc"))


def average(state_dicts: list[dict]) -> dict:
    out = {}
    for k in state_dicts[0]:
        v = state_dicts[0][k]
        out[k] = (torch.stack([sd[k].float() for sd in state_dicts]).mean(0).to(v.dtype)
                  if v.is_floating_point() else v.clone())
    return out


class Scorer:
    """Validation score of a set of weights, on `val`, as training selects checkpoints."""

    def __init__(self, cfg: dict, manifest: pd.DataFrame):
        self.cfg = cfg
        self.model = runs.build_model(cfg, init_weights=False).to(runs.device()).eval()
        df = runs.labelled(runs.split_rows(manifest, cfg["data"]["val_splits"]), cfg)
        self.loader = runs.make_loader(df, cfg, train=False, persistent=False)
        self.y = np.asarray(self.loader.dataset.labels)
        self.source = df["dataset"].to_numpy()

    def __call__(self, sd: dict) -> float:
        self.model.load_state_dict(sd)
        P = runs.infer(self.model, self.loader, tta=self.cfg["eval"].get("tta", False))
        return selection_score(self.y, P[:, 1], self.source, self.cfg["train"].get("select_metric", "auc"))


def greedy_soup(models: list[str], name: str, runs_dir: str = "runs") -> Path:
    dirs = ingredient_dirs(models, runs_dir)
    cfg = yaml.safe_load((dirs[0] / "config.yaml").read_text(encoding="utf-8"))
    manifest = runs.read_manifest(cfg["manifest"])
    for d in dirs[1:]:
        c = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
        if c["model"]["arch"] != cfg["model"]["arch"] or c["data"]["img_size"] != cfg["data"]["img_size"]:
            raise SystemExit(f"{d}: a different network; a soup needs the same one throughout")
    ranked = sorted(dirs, key=lambda d: own_score(d, cfg, manifest), reverse=True)
    score = Scorer(cfg, manifest)
    load = lambda d: torch.load(d / "best.pt", map_location="cpu", weights_only=True)
    kept, total = [ranked[0]], {k: v.float().clone() for k, v in load(ranked[0]).items()}
    best = score(average([total]))
    log = [{"ingredient": ranked[0].as_posix(), "val_score": best, "kept": True}]
    print(f"start {ranked[0]}: {best:.4f}", flush=True)
    for d in ranked[1:]:
        sd = load(d)
        trial = {k: (total[k] + sd[k].float()) for k in total}
        s = score({k: (v / (len(kept) + 1)).to(sd[k].dtype) if sd[k].is_floating_point() else sd[k]
                   for k, v in trial.items()})
        keep = s >= best
        print(f"{'keep' if keep else 'skip'} {d}: {s:.4f} (soup so far {best:.4f})", flush=True)
        log.append({"ingredient": d.as_posix(), "val_score": s, "kept": keep})
        if keep:
            kept.append(d)
            total, best = trial, s
        del sd, trial
    ref = load(ranked[0])
    soup = {k: (v / len(kept)).to(ref[k].dtype) if ref[k].is_floating_point() else ref[k] for k, v in total.items()}
    out = exp_dir(name, runs_dir) / "s0"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(soup, out / "best.pt")
    cfg.update(name=name, seed=0, soup_of=[d.as_posix() for d in kept])
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    pd.DataFrame(log).to_csv(out / "soup.csv", index=False)
    runs.write_json({"best": {"val_auc": best}, "select_metric": cfg["train"].get("select_metric", "auc"),
                     "soup_of": cfg["soup_of"], "n_ingredients_tried": len(ranked)}, out / "summary.json")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--from", dest="models", nargs="+", required=True, help="finished models whose seeds are the ingredients")
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args(argv)
    print(f"wrote {greedy_soup(args.models, args.name, args.runs_dir)}")


if __name__ == "__main__":
    main()
