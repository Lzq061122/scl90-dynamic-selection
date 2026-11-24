"""R2 基线配方敏感度：独立复核 r-metrics 的「配方自由度决定基线点估计」这一主张（r-seq）。

背景：r-metrics 枚举了 96 个配方变体，主张
  (a) K=5 的基线点估计在 0.6576~0.6836 之间；
  (b) K=5 的 48/48 个变体配对差值全为正，但 8/24 个逐次变体的 95%CI 跨 0；
  (c) K=40 的 24/24 变体 CI 都不跨 0。
本脚本用**我自己的实现**独立跑一遍这些变体（不调用它的任何代码），核对 (a)(b)(c) 的方向性结论。

变体维度（2×3×2×2 = 24/预算）：
  edge  ∈ {train_pos（公开配方）, train_all}
  bins  ∈ {5, 10, 20}
  min_n ∈ {20, 0}
  mode  ∈ {per_repeat（5 次各自算边界与规则）, single（仅第 0 次）}

运行：
    $env:PYTHONPATH="exp01_intrinsic/src"
    python exp01_revision/scripts/r2_indep_recipe_grid.py
产物：`exp01_revision/outputs/r2_indep/r2_indep_recipe_grid.csv`
"""

from __future__ import annotations

import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from exp01 import config
from exp01 import data as D

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_indep_multiclass import (  # noqa: E402
    BOOT_SEED, LOGIT_C, MAIN_SEED, MASK_SEED, N_BINS, N_REPEATS, bin_index, bin_rule,
    boot_ci, draw_masks, masked, modal_label, onehot_state, quantile_edges,
    three_state, training_block, N_ITEMS,
)

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "exp01_revision" / "outputs" / "r2_indep"
K_LIST = (5, 10, 20, 40)
BOOT_REPS = 500


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    ds = D.get_dataset(MAIN_SEED)
    tr, va = ds.idx(split="train"), ds.idx(split="val")
    X_tr, X_va = ds.X[tr], ds.X[va]
    g_tr, g_va = ds.group_name[tr], ds.group_name[va]
    y_tr = ds.y[tr]
    pos_va, tr_pos = g_va != "G0", y_tr == 1
    g_tr_pos = g_tr[tr_pos]
    fallback = modal_label(g_tr_pos)
    ph = ds.pattern_hash[va][pos_va]

    # 模型：与主脚本同一拟合（本文件自己的遮蔽流）
    classes = np.unique(g_tr)
    code = {c: i for i, c in enumerate(classes)}
    Ztr, ycode = training_block(X_tr, np.asarray([code[g] for g in g_tr]), MASK_SEED)
    clf = LogisticRegression(C=LOGIT_C, max_iter=2000, solver="lbfgs",
                             random_state=MAIN_SEED).fit(onehot_state(Ztr), ycode)
    labels = np.asarray(classes, dtype=object)[np.asarray(clf.classes_)]
    pos_cols = np.where(labels != "G0")[0]
    pos_labels = labels[pos_cols]

    # 预抽 5 次验证掩码与模型正确性（所有变体共用 → 配对可比）
    keeps, corr_model = {}, {}
    for k in K_LIST:
        keeps[k], corr_model[k] = [], []
        for r in range(N_REPEATS):
            keep = draw_masks(len(va), k, np.random.default_rng(MAIN_SEED + 1000 * r + k))
            P = clf.predict_proba(onehot_state(masked(X_va, keep)))
            pred = pos_labels[np.argmax(P[:, pos_cols], axis=1)]
            keeps[k].append(keep)
            corr_model[k].append((pred == g_va) & pos_va)
    print("模型侧就绪；开始扫描配方变体")

    rows = []
    for k in K_LIST:
        for edge_src, bins, min_n, mode in itertools.product(
                ("train_pos", "train_all"), (5, 10, 20), (20, 0), ("per_repeat", "single")):
            reps = range(N_REPEATS) if mode == "per_repeat" else (0,)
            accs = []
            for r in reps:
                keep_va, keep_tr = keeps[k][r], draw_masks(
                    len(tr), k, np.random.default_rng(MAIN_SEED + 1000 * r + k))
                s_tr = np.where(keep_tr, X_tr, 0).sum(axis=1).astype(float)
                s_va = np.where(keep_va, X_va, 0).sum(axis=1).astype(float)
                src = s_tr[tr_pos] if edge_src == "train_pos" else s_tr
                edges = quantile_edges(src, bins)
                b_tr = bin_index(s_tr[tr_pos], edges)
                b_va = bin_index(s_va, edges)
                pr = bin_rule(g_tr_pos, b_tr, b_va, bins, min_n, fallback)
                accs.append(float(np.mean(pr[pos_va] == g_va[pos_va])))
            # 逐记录配对差：模型与基线都只在这 reps 上平均
            cm = np.vstack([corr_model[k][r] for r in reps]).astype(float)
            base_pred = None
            # 基线逐记录正确性：重算一次拿逐记录（便于配对）
            base_corr = []
            for r in reps:
                keep_va, keep_tr = keeps[k][r], draw_masks(
                    len(tr), k, np.random.default_rng(MAIN_SEED + 1000 * r + k))
                s_tr = np.where(keep_tr, X_tr, 0).sum(axis=1).astype(float)
                s_va = np.where(keep_va, X_va, 0).sum(axis=1).astype(float)
                src = s_tr[tr_pos] if edge_src == "train_pos" else s_tr
                edges = quantile_edges(src, bins)
                pr = bin_rule(g_tr_pos, bin_index(s_tr[tr_pos], edges),
                              bin_index(s_va, edges), bins, min_n, fallback)
                base_corr.append(((pr == g_va) & pos_va).astype(float))
            cb = np.vstack(base_corr)
            d_i = (cm - cb).mean(axis=0)[pos_va]
            ci = boot_ci(d_i, ph, BOOT_REPS, BOOT_SEED + 7)
            rows.append({
                "order": "random", "budget": k, "edge_source": edge_src, "n_bins": bins,
                "min_bin_n": min_n, "mode": mode,
                "n_repeats_used": len(list(reps)),
                "baseline_acc": float(np.mean(accs)),
                "diff_paired": ci["point"], "diff_lo": ci["lo"], "diff_hi": ci["hi"],
                "ci_crosses_0": bool(ci["lo"] <= 0 <= ci["hi"]),
                "three_state": three_state(ci["point"], ci["lo"], ci["hi"]),
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "r2_indep_recipe_grid.csv", index=False, encoding="utf-8")

    print("\n=== 各预算：基线点估计范围 / 差值符号 / CI 跨零计数 ===")
    for k, g in df.groupby("budget"):
        per = g[g["mode"] == "per_repeat"]
        print(f"K={k:2d}: 基线范围 [{g['baseline_acc'].min():.4f}, {g['baseline_acc'].max():.4f}]；"
              f"24 个变体中差值>0 的 {int((g['diff_paired'] > 0).sum())}/24；"
              f"逐次变体 12 个中 CI 跨零 {int(per['ci_crosses_0'].sum())}/12；"
              f"全部变体 CI 跨零 {int(g['ci_crosses_0'].sum())}/24；"
              f"差值范围 [{g['diff_paired'].min():+.4f}, {g['diff_paired'].max():+.4f}]")
    print(f"\n总用时 {time.time()-t0:.1f}s → {OUT/'r2_indep_recipe_grid.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
