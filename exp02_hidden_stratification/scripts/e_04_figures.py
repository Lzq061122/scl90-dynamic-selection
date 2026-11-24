r"""EXP-02E 图（3 张，含规范 2.12 第 8 图）。

- `e_fig1_frontier_recall_items.png`  平均题量–总体召回/特异度/G3 召回/最差亚组召回（4 面板）
- `e_fig2_budget_distribution.png`    题量分布 + 中位/P90/P95 + 回退完整答卷比例
- `e_fig3_pareto_frontier.png`        总体性能–题量 Pareto 前沿（第 8 图）

所有数值来自 `outputs/e/*.csv`；角标写明 info_scope=answered_k 与"最差亚组=G3 vs G7"范围。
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
EXP02_ROOT = HERE.parents[1]
REPO_ROOT = EXP02_ROOT.parent
sys.path.insert(0, str(EXP02_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "exp01_intrinsic" / "src"))

from exp02 import config as C  # noqa: E402
from exp02 import viz  # noqa: E402

COLORS = {
    C.STATIC_GREEDY: "#16a085", C.FIXED_HIGH_VALUE: "#2980b9", "plan2": "#c0392b",
    "one_step_gain": "#e67e22", "one_step_hardrisk": "#7f6a00",
}
ARMS = (C.STATIC_GREEDY, C.FIXED_HIGH_VALUE, "plan2", "one_step_gain", "one_step_hardrisk")
NOTE = ("info_scope=answered_k｜val n=2,156（阳性 945）｜阈值与停止参数均在 calib 上确定｜"
        "最差亚组只在阳性数≥300 的主要亚组间取（val 上仅 G3=439、G7=358 达标）")


def main() -> int:
    C.ensure_dirs()
    font = viz.setup_style()
    e = C.SUB_DIRS["e"]
    fr = pd.read_csv(e / "e_frontier.csv")
    fb = fr[fr.stop_family == "fixed_budget"].copy()
    wp = pd.read_csv(e / "e_workpoints.csv")
    bd = pd.read_csv(e / "e_budget_dist.csv")
    pa = pd.read_csv(e / "e_pareto.csv")

    # ============================ 图 1：四条曲线 ============================
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2))
    panels = [
        ("recall", "总体召回", 0.90, 0.88),
        ("specificity", "实测特异度", 0.90, 0.90),
        ("g3_recall", "G3 召回", 0.90, 0.60),
        ("worst_recall", "最差主要亚组召回（G3 vs G7）", 0.90, 0.60),
    ]
    for ax, (col, title, spec_main, ymin) in zip(axes.ravel(), panels):
        for arm in ARMS:
            for spec, ls, lw, alpha in ((spec_main, "-", 1.8, 1.0), (0.95, ":", 1.0, 0.65),
                                        (0.88, "--", 1.0, 0.65)):
                part = fb[(fb.method == arm) & (np.isclose(fb.spec_target, spec))].sort_values("mean_items")
                if part.empty:
                    continue
                ax.plot(part["mean_items"], part[col], ls, marker="o", ms=2.6, lw=lw,
                        alpha=alpha, color=COLORS.get(arm, "#888"),
                        label=f"{arm}｜spec目标 {spec:.2f}" if ls == "-" else None)
        ax.set_xlabel("平均题量（固定题量族：题量=K）")
        ax.set_ylabel(title)
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.25)
        ax.set_ylim(bottom=ymin)
        if col == "specificity":
            for s in (0.90, 0.95):
                ax.axhline(s, color="#c0392b", ls="--", lw=0.8)
    axes[0, 0].legend(fontsize=6, frameon=False, ncol=1, loc="lower right")
    fig.suptitle("图 E1｜平均题量–总体召回/特异度/G3 召回/最差亚组召回（info_scope=answered_k；"
                 "源表 e_frontier.csv）", fontsize=10)
    fig.text(0.5, 0.005, "info_scope=answered_k｜" + NOTE, ha="center", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    p1 = viz.save(fig, "e_fig1_frontier_recall_items.png", sub="e")

    # ============================ 图 2：题量分布 ============================
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8))
    ax = axes[0]
    gate = bd[bd.stop_family == "confidence_gate"]
    for arm in ARMS:
        part = gate[gate.method == arm]
        if part.empty:
            continue
        ax.bar(part["item_count"] + (list(ARMS).index(arm) - 2) * 0.35, part["share"] * 100,
               width=0.34, color=COLORS.get(arm, "#888"), label=arm)
    ax.set_xlabel("实际题量（停止时的已答题数）")
    ax.set_ylabel("受测者占比（%）")
    ax.set_title("confidence_gate 族的题量分布", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    sel = wp[(wp.status == "selected")].iloc[0]
    labels = ["平均", "中位", "P90", "P95"]
    vals = [sel["mean_items"], sel["median_items"], sel["p90_items"], sel["p95_items"]]
    ax.bar(labels, vals, color="#c0392b")
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.1f}", (i, v), ha="center", va="bottom", fontsize=8)
    ax.axhline(90, color="#333", ls="--", lw=0.9)
    ax.annotate("完整答卷 90 题", (0.02, 88), fontsize=7, color="#333")
    ax.set_ylabel("题量")
    ax.set_title(f"主要工作点（{sel['method']}｜spec目标 {sel['spec_target']:.2f}｜"
                 f"回退完整答卷比例 {sel['share_full90']:.1%}）", fontsize=8.5)
    ax.grid(alpha=0.25, axis="y")
    fig.suptitle("图 E2｜题量分布与中位/P90/P95（info_scope=answered_k；"
                 "源表 e_budget_dist.csv / e_workpoints.csv）", fontsize=10)
    fig.text(0.5, 0.005, "info_scope=answered_k｜" + NOTE, ha="center", fontsize=6.5)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    p2 = viz.save(fig, "e_fig2_budget_distribution.png", sub="e")

    # ============================ 图 3：Pareto（规范 2.12 第 8 图） ============================
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for arm in ARMS:
        pts = pa[(pa.method == arm) & (np.isclose(pa.spec_target, 0.90))].sort_values("mean_items")
        if pts.empty:
            continue
        ax.plot(pts["mean_items"], pts["recall"], "-o", ms=5, lw=1.6,
                color=COLORS.get(arm, "#888"), label=f"{arm}（spec≥0.90 的非支配点）")
        for _, r in pts.iterrows():
            ax.annotate(f"{r['recall']:.3f}", (r["mean_items"], r["recall"]), fontsize=6,
                        xytext=(3, -6), textcoords="offset points", color=COLORS.get(arm, "#888"))
    for target, lab in ((0.95, "召回目标 0.95"), (0.97, "0.97"), (0.98, "0.98"), (0.99, "0.99")):
        ax.axhline(target, color="#999", ls=":", lw=0.8)
        ax.annotate(lab, (92, target), fontsize=6.5, color="#666", va="bottom", ha="right")
    ax.set_xlabel("平均题量")
    ax.set_ylabel("总体召回（特异度≥0.90）")
    ax.set_title("图 E3｜总体性能–题量 Pareto 前沿（规范 2.12 第 8 图；info_scope=answered_k）",
                 fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.grid(alpha=0.25)
    ax.set_xlim(0, 95)
    fig.text(0.5, 0.005, "info_scope=answered_k｜" + NOTE +
             "｜目标线 0.97/0.98/0.99 在该分类器上不可达（见 SUMMARY §4）",
             ha="center", fontsize=6.2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    p3 = viz.save(fig, "e_fig3_pareto_frontier.png", sub="e")

    for p in (p1, p2, p3):
        print(f"[ok] {p}")
    print(f"[info] 字体 {font}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
