"""图表与描述性可视化（C0-2 / C0-4）。

输出 PNG 到 outputs/figures/：
  fig_group_distribution.png   各分组样本量与阳性占比
  fig_components_upset.png     三项阳性条件的重叠结构（UpSet 式条形）
  fig_score_distribution.png   各分组总分 / PST / 最大因子均分分布
  fig_subgroup_recall.png      各方法 × 阳性亚组的召回率
  fig_margin_vs_fn.png         阈值裕度与漏报率的关系
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from p3c import config as C  # noqa: E402
from p3c import groups as G  # noqa: E402


def fig_group_distribution(ds) -> None:
    dist = pd.read_csv(C.OUTPUT_DIR / "group_distribution.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.bar(dist["group"], dist["n"], color="#4C78A8")
    ax.set_yscale("log")
    ax.set_ylabel("样本数（对数轴）")
    ax.set_title("互斥分组样本量（G0 为总体阴性）")
    for x, v in zip(dist["group"], dist["n"]):
        ax.text(x, max(v, 0.8), str(int(v)), ha="center", va="bottom", fontsize=8)
    ax = axes[1]
    pos = dist[dist["group"] != "G0"]
    share = pos["n"] / pos["n"].sum() * 100
    ax.bar(pos["group"], share, color="#F58518")
    ax.set_ylabel("占全部阳性比例 (%)")
    ax.set_title("阳性亚组构成")
    for x, v in zip(pos["group"], share):
        ax.text(x, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig_group_distribution.png", dpi=160)
    plt.close(fig)


def fig_components_upset(ds) -> None:
    combos = G.components_overlap(ds.c1, ds.c2, ds.c3)
    combos = combos[combos["combination"] != "none"].sort_values("n", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(range(len(combos)), combos["n"], color="#54A24B")
    ax.set_xticks(range(len(combos)))
    ax.set_xticklabels(
        [f"{g}\n{c}" for g, c in zip(combos["group"], combos["combination"])], fontsize=8
    )
    ax.set_ylabel("样本数")
    ax.set_title("三项阳性判定条件的重叠结构（G1..G7）")
    for i, v in enumerate(combos["n"]):
        ax.text(i, v, str(int(v)), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig_components_upset.png", dpi=160)
    plt.close(fig)


def fig_score_distribution(ds) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    groups = [c for c in range(1, 8) if (ds.group == c).any()]
    labels = [G.group_name(c) for c in groups]
    for ax, col, title in (
        (axes[0], "total", "总分（0–4 编码）"),
        (axes[1], "pst", "阳性题目数 PST"),
        (axes[2], "max_factor_mean", "最大因子均分"),
    ):
        data = [np.asarray(ds.__dict__[col])[ds.group == c] for c in groups]
        bp = ax.boxplot(data, tick_labels=labels, showfliers=False, patch_artist=True)
        for patch in bp["boxes"]:
            patch.set_facecolor("#B0C4DE")
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("各阳性亚组的得分分布", fontsize=11)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig_score_distribution.png", dpi=160)
    plt.close(fig)


def fig_subgroup_recall(ds) -> None:
    path = C.OUTPUT_DIR / "subgroup_metrics.csv"
    if not path.exists():
        return
    m = pd.read_csv(path)
    m = m[(m["seed"] == C.SPLIT_SEED) & (m["operating_point"] == "val_selected")]
    subs = ["G2", "G3", "G5", "G6", "G7"]
    methods = [k for k in m["method"].unique()]
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, method in enumerate(methods):
        part = m[m["method"] == method].set_index("subgroup")
        vals = [part.loc[s, "recall"] if s in part.index else np.nan for s in subs]
        ax.bar(np.arange(len(subs)) + i * width, vals, width=width, label=method)
    ax.set_xticks(np.arange(len(subs)) + 0.4 - width / 2)
    ax.set_xticklabels(subs)
    ax.set_ylabel("亚组召回率")
    ax.set_ylim(0.4, 1.02)
    ax.axhline(C.RECALL_TARGET, color="k", linestyle="--", linewidth=1, label="召回目标 0.90")
    ax.set_title(f"各方法在阳性亚组上的召回（seed={C.SPLIT_SEED}，测试集）")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig_subgroup_recall.png", dpi=160)
    plt.close(fig)


def fig_margin_vs_fn() -> None:
    path = C.OUTPUT_DIR / "threshold_margin_analysis.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    bands = df[df["analysis"] == "margin_band"]
    if bands.empty:
        return
    x = np.arange(len(bands))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, bands["fn_rate_S1"], marker="o", label="S1（单条件阳性）")
    ax.plot(x, bands["fn_rate_S2S3"], marker="s", label="S2/S3（多条件阳性）")
    for i, (a, b, n1, n2) in enumerate(
        zip(bands["fn_rate_S1"], bands["fn_rate_S2S3"], bands["n_S1"], bands["n_S2S3"])
    ):
        ax.annotate(f"n={int(n1)}", (i, a), textcoords="offset points", xytext=(0, 8), fontsize=7)
        ax.annotate(f"n={int(n2)}", (i, b), textcoords="offset points", xytext=(0, -12), fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(bands["margin_band"], fontsize=8)
    ax.set_xlabel("最小达标裕度（标准差单位）")
    ax.set_ylabel("亚组漏报率")
    ax.set_title("控制阈值距离后，单条件阳性仍更难识别（seed=20261021, eig_stop）")
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig_margin_vs_fn.png", dpi=160)
    plt.close(fig)


def main() -> None:
    C.ensure_dirs()
    from p3c.data import load_dataset

    ds = load_dataset()
    fig_group_distribution(ds)
    fig_components_upset(ds)
    fig_score_distribution(ds)
    fig_subgroup_recall(ds)
    fig_margin_vs_fn()
    print("figures written to", C.FIG_DIR)


if __name__ == "__main__":
    main()
