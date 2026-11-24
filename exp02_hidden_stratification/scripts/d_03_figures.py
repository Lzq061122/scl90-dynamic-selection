r"""EXP-02D 图（2 张）：规范 2.12 第 7 图 + 策略/候选池对照。

- `d_fig1_horizon_contrast.png`  单步 vs 多步规划收益对照（第 7 图）：左=同特异度召回随 K，
                                 右=配对差（两组视野）与 δ=0.02 带
- `d_fig2_policy_comparison.png` 全部臂同特异度召回 + 候选池影响（pool 10/25/50）

所有数值来自 `outputs/d/*.csv`；图角标写明 info_scope=answered_k。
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
    "plan3": "#8e44ad", "one_step_gain": "#e67e22", "one_step_hardrisk": "#7f6a00",
    "plan2_hardrisk": "#b03a2e", "one_step_cost": "#555555",
    C.ORIGINAL_ORDER: "#95a5a6", C.RANDOM: "#bdc3c7",
}
ARM_ORDER = [
    C.STATIC_GREEDY, C.FIXED_HIGH_VALUE, "plan2", "plan3", "one_step_gain",
    "one_step_hardrisk", "plan2_hardrisk", "one_step_cost", C.ORIGINAL_ORDER, C.RANDOM,
]


def main() -> int:
    C.ensure_dirs()
    font = viz.setup_style()
    d = C.SUB_DIRS["d"]
    main_df = pd.read_csv(d / "d_policy_comparison.csv")
    eq = pd.read_csv(d / "d_equivalence.csv")
    hz = pd.read_csv(d / "d_horizon_contrast.csv")
    pool = pd.read_csv(d / "d_candidate_pool_effect.csv")

    sub = main_df[main_df.decision_rule == "matched_spec90"]
    dz = eq[eq.decision_rule == "matched_spec90"]

    # ============================ 图 1（规范 2.12 第 7 图） ============================
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    ax = axes[0]
    for arm in ARM_ORDER:
        part = sub[sub.arm == arm].sort_values("k")
        if part.empty:
            continue
        style = "-" if arm in ("plan2", "plan3", "one_step_gain") else "--"
        lw = 2.0 if arm in ("plan2", "plan3", "one_step_gain") else 1.0
        ax.plot(part["k"], part["recall"], style, marker="o", ms=3, lw=lw,
                color=COLORS.get(arm, "#888888"),
                label=arm)
    ax.set_xlabel("固定题量 K（平均题量 = K，关闭早停）")
    ax.set_ylabel("总体召回（同特异度 0.90，阈值取自 calib）")
    ax.set_title("同起始状态/同题量/同分类器下各臂召回")
    ax.legend(fontsize=6.5, frameon=False, ncol=2)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ks = sorted(dz["k"].unique())
    pairs = [("plan2", "one_step_gain"), ("plan3", "one_step_gain")]
    off = {-1: -0.12, 1: 0.12}
    for i, (a, b) in enumerate(pairs):
        part = dz[(dz.method_a == a) & (dz.method_b == b)].sort_values("k")
        if part.empty:
            continue
        x = part["k"].to_numpy(dtype=float) + (i - 0.5) * 0.28
        y = part["point"].to_numpy(dtype=float) * 100
        lo = (part["lo"].to_numpy(dtype=float) * 100)
        hi = (part["hi"].to_numpy(dtype=float) * 100)
        ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt="o", ms=4, capsize=3,
                    label=f"{a} − {b}", lw=1.2)
    ax.axhline(0, color="#333", lw=0.8)
    ax.axhspan(-2, 2, color="#f0c419", alpha=0.18,
               label="±δ = 2 pp（预声明最小有意义收益）")
    ax.set_xticks(ks)
    ax.set_xlabel("固定题量 K")
    ax.set_ylabel("同特异度召回差（百分点，95% 聚类 CI）")
    ax.set_title("多步视野相对单步的增量（配对，同一批受试者）")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25)
    fig.suptitle("图 D1｜单步 vs 多步规划收益对照（info_scope=answered_k；val n=2,156；"
                 "源表 d_policy_comparison.csv / d_equivalence.csv）", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    p1 = viz.save(fig, "d_fig1_horizon_contrast.png", sub="d")

    # ============================ 图 2：策略总体 + 候选池 ============================
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    ax = axes[0]
    labels, vals, errs = [], [], []
    for arm in ARM_ORDER:
        part = sub[(sub.arm == arm) & (sub.k == 20)]
        if part.empty:
            continue
        r = part.iloc[0]
        labels.append(arm)
        vals.append(r["recall"] * 100)
        errs.append([(r["recall"] - r["recall_ci_low"]) * 100,
                     (r["recall_ci_high"] - r["recall"]) * 100])
    order = np.argsort(vals)[::-1]
    ax.bar([labels[i] for i in order], [vals[i] for i in order],
           yerr=np.array([errs[i] for i in order]).T, capsize=3, color="#4c78a8")
    ax.set_ylabel("K=20 时同特异度召回（%）")
    ax.set_title("K=20：固定题序 vs 动态/规划（95% 聚类 CI）")
    ax.tick_params(axis="x", labelrotation=55, labelsize=7)
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    for arm, marker in (("plan2", "o"), ("plan3", "s")):
        part = pool[pool.arm == arm].sort_values("pool")
        if part.empty:
            continue
        ax.plot(part["pool"], part["recall"], marker=marker, label=f"{arm} 召回")
        ax.plot(part["pool"], part["specificity"], marker=marker, ls=":", alpha=0.7,
                label=f"{arm} 实际特异度")
    ax.set_xlabel("候选池大小 pool（MI 之和降序筛选）")
    ax.set_ylabel("K=20 指标")
    ax.set_title("候选池大小对结果的影响（筛选依据见 d_candidate_pool_effect.csv）")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25)
    fig.suptitle("图 D2｜代表性策略对照与候选池敏感性（info_scope=answered_k；val n=2,156）",
                 fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    p2 = viz.save(fig, "d_fig2_policy_comparison.png", sub="d")

    print(f"[ok] {p1}")
    print(f"[ok] {p2}")
    print(f"[info] 字体 {font}；图仅由 outputs/d/*.csv 生成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
