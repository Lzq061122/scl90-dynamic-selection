"""P5 附录：动态停止与公平化固定短表的配对差异。

两边都只用验证集选参（动态只有停止参数来自 val，固定短表在内层 CV 上选 K 与阈值），
逐种子配对后比较题量与指标。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from p21.config import OUTPUT_DIR  # noqa: E402

N_BOOT = 10000
METRICS = ("test_cost_mean", "test_recall", "test_specificity", "test_balanced_accuracy")


def _ci(diff: np.ndarray, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    p1 = pd.read_csv(OUTPUT_DIR / "p1_policy_summary_rob.csv")
    p4 = pd.read_csv(OUTPUT_DIR / "p4_fair_fixed.csv")
    rows = []
    for target in (0.90, 0.95):
        dyn = p1[
            (p1["traj"] == "dynamic")
            & (p1["mode"] == "S3")
            & (p1["target"] == target)
            & p1["feasible_val"]
        ][["seed", *METRICS]]
        fair = p4[(p4["target"] == target) & p4["feasible_val"]][["seed", *METRICS]]
        merged = dyn.merge(fair, on="seed", suffixes=("_dyn", "_fair"))
        if merged.empty:
            rows.append(
                {
                    "target": target,
                    "metric": "none",
                    "n_pairs": 0,
                    "diff_mean": np.nan,
                    "ci_lo": np.nan,
                    "ci_hi": np.nan,
                    "crosses_zero": False,
                }
            )
            continue
        for metric in METRICS:
            diff = (merged[f"{metric}_dyn"] - merged[f"{metric}_fair"]).to_numpy(dtype=float)
            mean, lo, hi = _ci(diff, seed=hash((target, metric)) % (2**32))
            rows.append(
                {
                    "target": target,
                    "metric": metric,
                    "n_pairs": len(diff),
                    "diff_mean": mean,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "crosses_zero": bool(lo <= 0 <= hi),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUT_DIR / "p5_dynamic_vs_fair_fixed.csv", index=False, encoding="utf-8-sig")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
