"""成本—性能曲线：题量 vs 召回/特异度/平衡准确率。"""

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
    "dyn_stop": "dynamic stop",
    "fix_stop": "fixed order + stop",
    "fix_k": "fixed order, K items",
    "lr_k": "fixed LR, K items",
}
COLOR = {"dyn_stop": "tab:red", "fix_stop": "tab:orange", "fix_k": "tab:blue", "lr_k": "tab:green"}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(OUTPUT_DIR / "cost_performance.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for scheme, g in c.groupby("scheme"):
        if scheme not in LABEL:
            continue
        g = g[g["cost"] <= 20]
        for ax, col in zip(axes, ("recall", "specificity", "balanced_accuracy")):
            ax.scatter(g["cost"], g[col], s=8, alpha=0.35, c=COLOR[scheme], label=LABEL[scheme])
    for ax, col, title in zip(
        axes,
        ("recall", "specificity", "balanced_accuracy"),
        ("Recall", "Specificity", "Balanced accuracy"),
    ):
        ax.set_xlabel("mean items asked")
        ax.set_ylabel(col)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.axhline(0.80, ls="--", lw=0.8, c="gray")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    out = FIG_DIR / "cost_performance.png"
    fig.savefig(out, dpi=160)
    print("saved", out)


if __name__ == "__main__":
    main()
