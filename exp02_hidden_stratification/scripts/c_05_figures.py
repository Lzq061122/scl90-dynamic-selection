r"""EXP-02C 步骤 5：三张图（规范 2.12 的第 5、6 图 + 挽回效率图）。

图只由**聚合表**生成（`c_risk_curve.csv` / `c_strategy_comparison.csv` /
`c_cost_efficiency.csv`），不使用任何逐人数据。

| 文件 | 对应规范 | 内容 |
|---|---|---|
| `c_fig5_risk_curve.png` | 2.12 第 5 图 | 提前判阴后继续作答的风险变化曲线（分亚组） |
| `c_fig6_recovery_efficiency.png` | 2.12 第 6 图 | 不同复核策略的漏报挽回效率（挽回 vs 新增误报） |
| `c_fig7_cost_per_recovery.png` | 补充 | 同题量代价下的挽回前沿（每 1000 人） |

运行
----
    $env:PYTHONPATH = "exp01_intrinsic\src;exp02_hidden_stratification\src"
    python exp02_hidden_stratification\scripts\c_05_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))

import c_lib as L  # noqa: E402

from exp02 import config as C  # noqa: E402
from exp02 import viz  # noqa: E402

ARM_COLORS = {
    L.ARM_CONTINUE: "#4c78a8",
    L.ARM_RANDOM: "#b0b0b0",
    L.ARM_FIXED: "#16a085",
    L.ARM_STANDARD: "#e67e22",
    L.ARM_RISK: "#c0392b",
    L.ARM_SELECTIVE: "#8e44ad",
    L.ARM_RULE: "#2c3e50",
    L.ARM_UNIFORM_DELAY: "#7f8c8d",
    L.ARM_SEVERITY: "#d4ac0d",
}
GROUP_COLORS = {"G0": "#9aa5b1", "G3": "#16a085", "G5": "#2980b9",
                "G6": "#d4ac0d", "G7": "#2c3e50"}


def fig_risk_curve(curve: pd.DataFrame, baseline: str) -> Path:
    sub = curve[curve["baseline"] == baseline]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    for g, part in sub.groupby("group", dropna=False):
        part = part.sort_values("n_added")
        c = GROUP_COLORS.get(str(g), None)
        axes[0].plot(part["n_added"], part["p_median"], marker="", lw=1.2,
                     color=c, label=f"{g} (n={int(part['n'].iloc[0])})")
        axes[0].fill_between(part["n_added"].to_numpy(float), part["p_q25"].to_numpy(float),
                             part["p_q75"].to_numpy(float), color=c, alpha=0.12)
        axes[1].plot(part["n_added"], 100 * part["share_above_tau"], lw=1.2, color=c,
                     label=f"{g}")
    for ax in axes:
        ax.axvline(0, color="#333", ls=":", lw=0.9)
        ax.set_xlabel("提前判阴后追加的题量")
        ax.legend(fontsize=7, frameon=False)
    axes[0].axhline(L.STOP_TAU, color="#c0392b", ls="--", lw=0.8)
    axes[0].set_ylabel("基础探针阳性概率（中位，阴影=IQR）")
    axes[1].set_ylabel("判定为阳性的比例 (%)")
    axes[0].set_title(f"{baseline}：判阴后继续作答的风险恢复", fontsize=9)
    axes[1].set_title("同一批人的判定翻转比例", fontsize=9)
    fig.text(0.01, 0.01, "info_scope=answered_k（仅用已答信息，可部署口径；源表 c_risk_curve.csv）",
             fontsize=6, color="#555")
    return viz.save(fig, "c_fig5_risk_curve.png", sub="c")


def fig_recovery(comp: pd.DataFrame, baseline: str) -> Path:
    sub = comp[(comp["baseline"] == baseline) & (comp["L"].isin(L.REVIEW_BUDGETS))]
    order = [a for a in L.ARMS_ALL if a in set(sub["arm"])]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    w = 0.8 / len(L.REVIEW_BUDGETS)
    for j, budget in enumerate(L.REVIEW_BUDGETS):
        part = sub[sub["L"] == budget].set_index("arm").loc[[a for a in order]]
        xs = np.arange(len(order)) + (j - (len(L.REVIEW_BUDGETS) - 1) / 2) * w
        axes[0].bar(xs, part["recovered_per_1000"], width=w, label=f"L={budget}",
                    color=plt.cm.viridis(j / max(1, len(L.REVIEW_BUDGETS) - 1)))
        axes[1].bar(xs, part["new_fp_per_1000"], width=w, color=plt.cm.viridis(
            j / max(1, len(L.REVIEW_BUDGETS) - 1)))
    axes[0].axhline(L.PRACTICAL_RECOVERY_PER_1000, color="#c0392b", ls="--", lw=0.9)
    axes[0].text(0.02, L.PRACTICAL_RECOVERY_PER_1000 * 1.15, "预声明门槛 10/1000",
                 fontsize=7, color="#c0392b")
    axes[1].axhline(L.PRACTICAL_NEW_FP_PER_1000, color="#c0392b", ls="--", lw=0.9)
    axes[1].text(0.02, L.PRACTICAL_NEW_FP_PER_1000 * 1.4, "预声明上限 5/1000",
                 fontsize=7, color="#c0392b")
    for ax in axes:
        ax.set_xticks(np.arange(len(order)))
        ax.set_xticklabels([a.replace("_review", "").replace("_", "\n") for a in order],
                           fontsize=6.5, rotation=0)
    axes[0].set_ylabel("每 1000 名复核池成员挽回的漏报数")
    axes[1].set_ylabel("每 1000 名复核池成员新增误报数")
    axes[0].set_title(f"{baseline}：挽回效率", fontsize=9)
    axes[1].set_title("同批同预算下的误报代价", fontsize=9)
    axes[0].legend(fontsize=7, frameon=False, ncol=4)
    fig.text(0.01, 0.01, "info_scope=answered_k（仅用已答信息，可部署口径；源表 c_strategy_comparison.csv）",
             fontsize=6, color="#555")
    return viz.save(fig, "c_fig6_recovery_efficiency.png", sub="c")


def fig_cost(comp: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for baseline, style in ((L.BASELINES[0], "-"), (L.BASELINES[1], "--")):
        sub = comp[comp["baseline"] == baseline]
        for arm in L.ARMS_ALL:
            part = sub[sub["arm"] == arm].sort_values("added_items_per_1000")
            if part.empty:
                continue
            axes[0].plot(part["added_items_per_1000"], part["recovered_per_1000"],
                         marker="o", ms=2.5, lw=1.0 if style == "-" else 0.8,
                         ls=style, color=ARM_COLORS.get(arm, "#888"),
                         label=arm if baseline == L.BASELINES[0] else None)
            axes[1].plot(part["added_items_per_1000"], part["new_fp_per_1000"],
                         marker="o", ms=2.5, lw=1.0 if style == "-" else 0.8,
                         ls=style, color=ARM_COLORS.get(arm, "#888"))
    axes[0].set_xlabel("每 1000 人总追加题量")
    axes[0].set_ylabel("每 1000 人挽回漏报数")
    axes[0].set_title("挽回–题量前沿（实线=fixed_high_value，虚线=dynamic_greedy）", fontsize=9)
    axes[1].set_xlabel("每 1000 人总追加题量")
    axes[1].set_ylabel("每 1000 人新增误报数")
    axes[1].set_title("同题量下的误报代价", fontsize=9)
    axes[0].legend(fontsize=6, frameon=False, ncol=2)
    fig.text(0.01, 0.01, "info_scope=answered_k（仅用已答信息，可部署口径；源表 c_cost_efficiency.csv）",
             fontsize=6, color="#555")
    return viz.save(fig, "c_fig7_cost_per_recovery.png", sub="c")


def main() -> int:
    C.ensure_dirs()
    viz.setup_style()
    out_dir = C.sub_dir("c")
    comp = pd.read_csv(out_dir / "c_strategy_comparison.csv")
    curve = pd.read_csv(out_dir / "c_risk_curve.csv")
    paths = [
        fig_risk_curve(curve, L.PRIMARY_BASELINE),
        fig_recovery(comp, L.PRIMARY_BASELINE),
        fig_cost(comp),
    ]
    for p in paths:
        print(f"[图] {p}")
    print(f"[字体] {viz.USED_FONT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
