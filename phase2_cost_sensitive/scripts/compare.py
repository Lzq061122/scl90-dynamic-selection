"""把各实验输出合并成可引用的对照表与配对差。

输入（全部由前面的脚本生成）：
- outputs/robustness_seeds.csv    10 种子 × {D_dynamic_stop, A_fixed_k_l1, B1_fixed_lr}
- outputs/greedy_baseline.csv     10 种子 × {greedy, l1} 固定短表
- outputs/extended_targets.csv    3 种子 × 3 标签口径 × 4 方法（40 题预算）

输出：
- outputs/final_comparison.csv    方法 × 目标的均值/标准差/可行种子数
- outputs/final_pairs.csv         同种子配对差与 95% CI
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
METRICS = ("cost_mean", "recall", "specificity", "balanced_accuracy")


def _norm_robustness() -> pd.DataFrame:
    d = pd.read_csv(OUTPUT_DIR / "robustness_seeds.csv")
    return d.rename(columns={"sensitivity": "recall"})[
        ["seed", "target", "method", "cost_mean", "recall", "specificity", "balanced_accuracy"]
    ]


def _norm_greedy() -> pd.DataFrame:
    d = pd.read_csv(OUTPUT_DIR / "greedy_baseline.csv")
    d = d[d["feasible"]]
    d = d.rename(columns={"order": "order_kind"})
    d["method"] = np.where(d["order_kind"] == "greedy", "G_fixed_greedy", "B2_fixed_lr_l1order")
    return d[["seed", "target", "method", "cost_mean", "recall", "specificity", "balanced_accuracy"]]


def _norm_extended(version: str = "R0") -> pd.DataFrame:
    d = pd.read_csv(OUTPUT_DIR / "extended_targets.csv")
    d = d[(d["label_version"] == version) & (d["feasible"])]
    return d[["seed", "target", "method", "cost_mean", "recall", "specificity", "balanced_accuracy"]]


def label_version_summary() -> pd.DataFrame:
    d = pd.read_csv(OUTPUT_DIR / "extended_targets.csv")
    rows = []
    for (version, target, method), sub in d.groupby(["label_version", "target", "method"]):
        feas = sub[sub["feasible"]]
        row = {
            "label_version": version,
            "target": target,
            "method": method,
            "n_seeds": int(len(sub)),
            "n_feasible": int(len(feas)),
        }
        for m in METRICS:
            row[f"{m}_mean"] = float(feas[m].mean()) if len(feas) else float("nan")
            row[f"{m}_sd"] = (
                float(feas[m].std(ddof=1)) if len(feas) > 1 else float("nan")
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["target", "label_version", "method"])


def summarize(table: pd.DataFrame, seeds_total: int) -> pd.DataFrame:
    rows = []
    for (target, method), sub in table.groupby(["target", "method"]):
        row = {
            "target": target,
            "method": method,
            "n_seeds": len(sub),
            "feasible_rate": len(sub) / seeds_total,
        }
        for m in METRICS:
            row[f"{m}_mean"] = float(sub[m].mean())
            row[f"{m}_sd"] = float(sub[m].std(ddof=1)) if len(sub) > 1 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["target", "cost_mean_mean"])


def paired(table: pd.DataFrame, pairs) -> pd.DataFrame:
    rows = []
    for target in sorted(table["target"].unique()):
        sub = table[table["target"] == target]
        for a, b in pairs:
            da = sub[sub["method"] == a].set_index("seed")
            db = sub[sub["method"] == b].set_index("seed")
            common = da.index.intersection(db.index)
            if len(common) < 2:
                continue
            for m in METRICS:
                diff = (da.loc[common, m] - db.loc[common, m]).to_numpy(dtype=float)
                se = diff.std(ddof=1) / np.sqrt(len(diff))
                rows.append(
                    {
                        "target": target,
                        "comparison": f"{a}_minus_{b}",
                        "metric": m,
                        "n": int(len(diff)),
                        "mean_diff": float(diff.mean()),
                        "ci95_low": float(diff.mean() - 1.96 * se),
                        "ci95_high": float(diff.mean() + 1.96 * se),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    parts = [_norm_robustness(), _norm_greedy()]
    table = pd.concat(parts, ignore_index=True)
    table.to_csv(OUTPUT_DIR / "final_table.csv", index=False, encoding="utf-8-sig")

    seeds_total = int(table["seed"].nunique())
    summary = summarize(table, seeds_total)
    summary.to_csv(OUTPUT_DIR / "final_comparison.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    pairs = paired(
        table,
        [("D_dynamic_stop", "G_fixed_greedy"), ("D_dynamic_stop", "A_fixed_k_l1"),
         ("D_dynamic_stop", "B2_fixed_lr_l1order"), ("D_dynamic_stop", "B1_fixed_lr")],
    )
    pairs.to_csv(OUTPUT_DIR / "final_pairs.csv", index=False, encoding="utf-8-sig")
    print()
    print(pairs.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    ext = _norm_extended("R0")
    if len(ext):
        alt = summarize(ext, seeds_total=ext["seed"].nunique())
        alt.to_csv(OUTPUT_DIR / "final_comparison_40budget.csv", index=False, encoding="utf-8-sig")
        print()
        print("[40 题预算, R0, 3 种子]")
        print(alt.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    lab = label_version_summary()
    lab.to_csv(OUTPUT_DIR / "label_version_summary.csv", index=False, encoding="utf-8-sig")
    print()
    print("[标签口径]")
    print(
        lab[lab["target"] == 0.90][
            ["label_version", "method", "n_feasible", "cost_mean_mean",
             "recall_mean", "specificity_mean", "balanced_accuracy_mean"]
        ].to_string(index=False, float_format=lambda v: f"{v:.4f}")
    )


if __name__ == "__main__":
    sys.exit(main())
