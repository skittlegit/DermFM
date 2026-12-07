"""The seed average: one prediction per image, the mean of the seeds' probabilities, written to
runs/<exp>/avg/ next to the seeds; evaluate then uses it.

    python -m skincancer.derive ensemble --exp dermfm --splits val midas_val ddi_val

Averaging predictions on a test-only set is a new look at that set: it needs --final and is
recorded in the ledger like any other.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .labels import CLASSES
from .predict import LEDGER, append_ledger, check_ledger
from .runs import is_test_only, read_manifest
from .paths import exp_dir


def make_ensemble(exp: str, name: str | None, splits: list[str], runs_dir: str = "runs", final: bool = False,
                  force: bool = False, ledger: Path = LEDGER) -> Path:
    """force: rebuild predictions on a test-only set that the ledger already lists for this
    model (a reproduction, not a new look); nothing is added to the ledger."""
    name = name or exp
    src = sorted(exp_dir(exp, runs_dir).glob("s[0-9]*"))
    if not src:
        raise FileNotFoundError(f"no runs under {exp_dir(exp, runs_dir)}")
    dst = exp_dir(name, runs_dir) / "avg"
    test_only = [s for s in splits if is_test_only(s)]
    if test_only and not final:
        raise SystemExit(f"{test_only} are test-only: pass --final (scored once per model)")
    if final:
        check_ledger(dst.as_posix(), test_only, force, ledger)
    cfg = yaml.safe_load((src[0] / "config.yaml").read_text(encoding="utf-8"))
    cols = [f"p_{c}" for c in CLASSES[cfg["data"]["label_col"]]]
    cfg.update(name=name, seed=0, ensemble_of=[s.as_posix() for s in src])
    (dst / "preds").mkdir(parents=True, exist_ok=True)
    (dst / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    for split in splits:
        frames = [pd.read_csv(s / "preds" / f"{split}.csv") for s in src]
        ids = frames[0]["image_id"]
        for f in frames[1:]:
            assert set(f["image_id"]) == set(ids), f"{split}: seeds scored different images"
        P = np.mean([f.set_index("image_id").loc[ids, cols].to_numpy() for f in frames], axis=0)
        out = pd.DataFrame(P, columns=cols)
        out.insert(0, "image_id", ids.to_numpy())
        out.insert(1, "exp", name)
        out.insert(2, "seed", 0)
        out.to_csv(dst / "preds" / f"{split}.csv", index=False)
    if final and not force:
        append_ledger(dst.as_posix(), test_only, ledger)
    return dst


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["ensemble"])
    ap.add_argument("--exp", help="the finished model whose seeds are averaged")
    ap.add_argument("--name", help="name of the derived experiment (defaults to --exp)")
    ap.add_argument("--splits", nargs="+", default=["val"])
    ap.add_argument("--final", action="store_true", help="required for test-only sets")
    ap.add_argument("--force", action="store_true", help="rebuild sets the ledger already lists")
    ap.add_argument("--runs-dir", default="runs")
    args = ap.parse_args(argv)
    if not args.exp:
        ap.error("ensemble needs --exp")
    print(f"wrote {make_ensemble(args.exp, args.name, args.splits, args.runs_dir, args.final, args.force)}")


if __name__ == "__main__":
    main()
