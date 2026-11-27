"""Step 1 verdict from a compare log (DECISIONS.md, section 8). Exit 0 = passed.

    python scripts/step1_gate.py runs/<idea>/logs/compare_val.log gain
    gain:  higher on all three of val (within-source AUC), midas_val and ddi_val, and lower on none
           by a supported amount (the rule for an idea)
    guard: only "lower on none by a supported amount"
    unseen: midas_val and ddi_val only, lower on neither by a supported amount and higher on at
            least one (for a new pretrained model that has seen `val`, which is mostly Fitzpatrick17k)
milk10k_val (section 10), when the log has it, is a guard in the gain and guard modes: it must not be
lower by a supported amount, but it need not be higher. The unseen mode looks at midas_val and ddi_val only.
"""
import sys

import pandas as pd


def verdict(log: str, mode: str = "gain") -> tuple[bool, str]:
    t = pd.read_csv(log, sep=r"\s+", skiprows=1)                 # the table compare.py prints
    rows = {("midas_val", "auc"), ("ddi_val", "auc")} | (set() if mode == "unseen" else {("val", "source_auc")})
    guard = t[(t["split"] == "milk10k_val") & (t["metric"] == "auc")] if mode != "unseen" else t.iloc[:0]
    t = t[[(s, m) in rows for s, m in zip(t["split"], t["metric"])]]
    if len(t) != len(rows):
        raise ValueError(f"{log}: expected {sorted(s for s, _ in rows)}, found {len(t)} rows")
    lower = ((t["supported"] == "yes") & (t["diff"] < 0)).any() or ((guard["supported"] == "yes") & (guard["diff"] < 0)).any()
    if mode == "unseen":
        ok = bool(not lower and (t["diff"] > 0).any())
    else:
        ok = bool(not lower and (mode == "guard" or (t["diff"] > 0).all()))
    detail = ", ".join(f"{s} {d:+.4f}{'*' if sp == 'yes' else ''}"
                       for s, d, sp in zip(pd.concat([t, guard])["split"], pd.concat([t, guard])["diff"],
                                           pd.concat([t, guard])["supported"]))
    return ok, f"{'PASSED' if ok else 'FAILED'} ({mode}): {detail}"


if __name__ == "__main__":
    ok, text = verdict(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "gain")
    print(text)
    sys.exit(0 if ok else 1)
