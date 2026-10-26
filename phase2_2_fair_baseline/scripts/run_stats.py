"""聚合与配对统计：把 fair_runs.csv 变成可写进报告的表格。

只输出聚合量与种子级配对差值，不输出任何逐人预测。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

P22_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = P22_ROOT / "outputs"

PAIRS = (
    ("D", "F_greedy"),
    ("D", "B1"),
    ("D", "F_auc"),
    ("D0", "B1"),
    ("D0", "F_greedy"),
    ("F_greedy", "B1"),
    ("F_auc", "B1"),
    ("G", "B1"),
    ("B2", "B1"),
)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["status"].isin(["test_meets", "test_below_target"])].copy()
    rows = []
    for (target, method), g in df.groupby(["target", "method"]):
        gg = ok[(ok["target"] == target) & (ok["method"] == method)]
        rows.append(
            {
                "target": target,
                "method": method,
                "n_seeds": len(g),
                "n_feasible": len(gg),
                "n_meets": int(gg["meets_recall"].sum()) if len(gg) else 0,
                "cost_mean": gg["test_cost_mean"].mean(),
                "cost_sd": gg["test_cost_mean"].std(ddof=1) if len(gg) > 1 else np.nan,
                "cost_median": gg["test_cost_mean"].median(),
                "cost_min": gg["test_cost_mean"].min(),
                "cost_max": gg["test_cost_mean"].max(),
                "recall_mean": gg["test_recall"].mean(),
                "specificity_mean": gg["test_specificity"].mean(),
                "balanced_accuracy_mean": gg["test_balanced_accuracy"].mean(),
                "fn_total": gg["fn"].sum(),
                "fp_total": gg["fp"].sum(),
            }
        )
    return pd.DataFrame(rows).sort_values(["target", "cost_mean"])


def _paired(df: pd.DataFrame, target: float, a: str, b: str, col: str) -> np.ndarray:
    pa = df[(df["target"] == target) & (df["method"] == a)][["seed", col]].dropna()
    pb = df[(df["target"] == target) & (df["method"] == b)][["seed", col]].dropna()
    m = pa.merge(pb, on="seed", suffixes=("_a", "_b"))
    return (m[f"{col}_a"] - m[f"{col}_b"]).to_numpy(dtype=float)


def bootstrap_ci(diff: np.ndarray, n_boot: int = 10000, seed: int = 0) -> tuple[float, float]:
    if len(diff) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def paired_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for target in sorted(df["target"].unique()):
        for a, b in PAIRS:
            for col, label in (("test_cost_mean", "cost"), ("test_recall", "recall")):
                diff = _paired(df, target, a, b, col)
                lo, hi = bootstrap_ci(diff)
                rows.append(
                    {
                        "target": target,
                        "comparison": f"{a} - {b}",
                        "metric": label,
                        "n_pairs": len(diff),
                        "mean_diff": float(diff.mean()) if len(diff) else np.nan,
                        "ci_low": lo,
                        "ci_high": hi,
                        "n_a_better": int((diff < 0).sum()) if label == "cost" else int((diff > 0).sum()),
                        "n_worse": int((diff > 0).sum()) if label == "cost" else int((diff < 0).sum()),
                        "n_tie": int((diff == 0).sum()),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(OUTPUT_DIR / "fair_runs.csv"))
    args = ap.parse_args()

    df = pd.read_csv(args.runs)
    summary = summarize(df)
    paired = paired_table(df)
    summary.to_csv(OUTPUT_DIR / "fair_summary.csv", index=False, encoding="utf-8-sig")
    paired.to_csv(OUTPUT_DIR / "fair_paired.csv", index=False, encoding="utf-8-sig")

    print(summary.round(3).to_string(index=False))
    print()
    print(paired.round(3).to_string(index=False))

    # 供报告直接引用的关键数字
    key = {}
    for target in sorted(df["target"].unique()):
        sub = summary[summary["target"] == target]
        key[str(target)] = {
            row["method"]: {
                "feasible": int(row["n_feasible"]),
                "meets": int(row["n_meets"]),
                "cost_mean": None if pd.isna(row["cost_mean"]) else round(float(row["cost_mean"]), 2),
                "recall_mean": None if pd.isna(row["recall_mean"]) else round(float(row["recall_mean"]), 4),
                "spec_mean": None
                if pd.isna(row["specificity_mean"])
                else round(float(row["specificity_mean"]), 4),
                "fn_total": int(row["fn_total"]),
            }
            for _, row in sub.iterrows()
        }
    with open(OUTPUT_DIR / "fair_key_numbers.json", "w", encoding="utf-8") as fh:
        json.dump(key, fh, ensure_ascii=False, indent=2)
    print(f"\nwrote {OUTPUT_DIR / 'fair_summary.csv'}")


if __name__ == "__main__":
    main()
