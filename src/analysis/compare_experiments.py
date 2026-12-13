"""Issue #16 — Experiment A vs B comparison (no fabrication of unrun results).

If Experiment B outputs are absent, B columns are reported as "not_run" and no numbers are
invented. Comparisons use the same Test split + evaluation code as Experiment A.
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

OVERALL_METRICS = ["precision", "recall", "f1", "AP50", "AP75", "mAP50_95",
                   "TP", "FP", "FN", "miss_rate"]


def _load_csv(d, name):
    f = Path(d) / name
    return pd.read_csv(f) if f.exists() else None


def compare_overall(a_dir, b_dir):
    a = _load_csv(a_dir, "overall_metrics.csv")
    b = _load_csv(b_dir, "overall_metrics.csv")
    ar = a.iloc[0].to_dict() if a is not None else {}
    br = b.iloc[0].to_dict() if b is not None else None
    rows = []
    for m in OVERALL_METRICS:
        av = ar.get(m)
        if br is None:
            bv, delta = "not_run", "n/a"
        else:
            bv = br.get(m)
            delta = round(bv - av, 4) if isinstance(av, (int, float)) and isinstance(bv, (int, float)) else "n/a"
        rows.append({"metric": m, "experiment_A": av, "experiment_B": bv, "delta_B_minus_A": delta})
    return pd.DataFrame(rows), (br is not None)


def compare_occlusion(a_dir, b_dir):
    a = _load_csv(a_dir, "occlusion_metrics.csv")
    b = _load_csv(b_dir, "occlusion_metrics.csv")
    if a is None:
        return None
    cols = ["group", "recall", "miss_rate", "ap50"]
    out = a[cols].rename(columns={c: f"A_{c}" for c in cols if c != "group"})
    if b is not None:
        bm = b[cols].rename(columns={c: f"B_{c}" for c in cols if c != "group"})
        out = out.merge(bm, on="group", how="left")
        for c in ("recall", "miss_rate", "ap50"):
            out[f"delta_{c}"] = (out[f"B_{c}"] - out[f"A_{c}"]).round(4)
    else:
        for c in ("recall", "miss_rate", "ap50"):
            out[f"B_{c}"] = "not_run"
    return out
