"""主对照图：动态停止 vs 固定短表（含贪心固定短表）的题量与平衡准确率。"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from p2.config import FIG_DIR, OUTPUT_DIR  # noqa: E402

LABEL = {
    "D_dynamic_stop": "dynamic select + dynamic stop",
    "G_fixed_greedy": "fixed greedy short table",
    "B1_fixed_lr": "fixed AUC-order LR",
    "B2_fixed_lr_l1order": "fixed L1-order LR",
    "A_fixed_k_l1": "fixed L1-order + HGB",
}
COLOR = {
    "D_dynamic_stop": "tab:red",
    "G_fixed_greedy": "tab:purple",
    "B1_fixed_lr": "tab:green",
    "B2_fixed_lr_l1order": "tab:olive",
    "A_fixed_k_l1": "tab:blue",
}
SD = {"cost_mean_mean": "cost_mean_sd", "balanced_accuracy_mean": "balanced_accuracy_sd"}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t = pd.read_csv(OUTPUT_DIR / "final_comparison.csv")
    targets = [0.90, 0.95]
    fig, axes = plt.subplots(len(targets), 2, figsize=(12, 7.2))
    for row, target in enumerate(targets):
        sub = t[t["target"] == target].sort_values("cost_mean_mean")
        for col, ax in zip(("cost_mean_mean", "balanced_accuracy_mean"), axes[row]):
            if sub.empty:
                ax.set_visible(False)
                continue
            x = range(len(sub))
            ax.bar(
                list(x),
                sub[col],
                yerr=sub[SD[col]].fillna(0),
                capsize=3,
                width=0.62,
                color=[COLOR.get(m, "gray") for m in sub["method"]],
            )
            ax.set_xticks(list(x))
            ax.set_xticklabels(
                [LABEL.get(m, m) for m in sub["method"]], rotation=20, ha="right", fontsize=8
            )
            ax.set_title(f"recall≥{int(target*100)}%, specificity≥80% — {col.split('_')[0]}")
            ax.grid(alpha=0.3, axis="y")
    fig.suptitle("Phase 2 headline comparison (mean ± sd over seeds)", fontsize=11)
    fig.tight_layout()
    out = FIG_DIR / "headline_comparison.png"
    fig.savefig(out, dpi=160)
    print("saved", out)


if __name__ == "__main__":
    main()
