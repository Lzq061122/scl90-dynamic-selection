"""R2 独立复算的**差异来源诊断**（r-seq）。

主脚本 `r2_indep_multiclass.py` 与 r-metrics 的差异在 K=5 模型侧约 +0.011、基线侧约 −0.02。
本脚本回答两个问题：

A. **训练掩码 RNG 流**对 K=5 逐次准确率的影响有多大？
   —— 用 4 条独立的掩码流各拟合一次探针，看 K=5/K=10 的逐次准确率的跨流 sd。
   若跨流 sd ≈ 0.01，则"我 0.7010 vs r-metrics 0.6904"属于掩码流抽样噪声，不是口径分歧。
B. **严重度基线的分箱设置**（箱数 / 箱内最小样本 / 边界归属）能把基线从 0.6624 推到 0.6836 吗？
   —— 网格扫描 N_BINS × MIN_BIN_N × 边界 side，看哪个组合最接近 r-metrics 的 0.6836。

运行：
    $env:PYTHONPATH="exp01_intrinsic/src"
    python exp01_revision/scripts/r2_indep_sensitivity.py
产物：`exp01_revision/outputs/r2_indep/r2_indep_sensitivity.csv`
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
from r2_indep_multiclass import (  # noqa: E402  复用本目录自己的实现（非 r-metrics 代码）
    K_LIST, LOGIT_C, MAIN_SEED, MASK_DRAWS, MASK_LEVELS, MIN_BIN_N, N_BINS,
    N_ITEMS, N_REPEATS, bin_index, bin_rule, draw_masks, masked, modal_label,
    onehot_state, quantile_edges, training_block,
)

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "exp01_revision" / "outputs" / "r2_indep"
REF = {"K5_model": 0.6903703703703703, "K5_baseline": 0.6835978835978836,
       "K10_model": 0.7462433862433862, "K10_baseline": 0.7312169312169312}

STREAMS = {
    "A_default(+17)": int(config.BOOTSTRAP_SEED) + 17,
    "B(+1)": int(config.BOOTSTRAP_SEED) + 1,
    "C(+2)": int(config.BOOTSTRAP_SEED) + 2,
    "D(+3)": int(config.BOOTSTRAP_SEED) + 3,
}


def training_block_argsort(X_tr: np.ndarray, ycode: np.ndarray, seed: int,
                           draws: int = MASK_DRAWS, levels=MASK_LEVELS):
    """另一种遮蔽抽样实现：argsort 随机矩阵取前 k 题（与 choice 方案同分布、不同流）。"""
    rng = np.random.default_rng(seed)
    lv = np.asarray(levels, dtype=int)
    Zs, ys = [], []
    n = len(X_tr)
    for _ in range(draws):
        lvl = rng.choice(lv, size=n)
        order = np.argsort(rng.random((n, N_ITEMS)), axis=1)
        keep = np.zeros((n, N_ITEMS), dtype=bool)
        rows = np.arange(n)[:, None]
        keep[rows, order] = np.arange(N_ITEMS)[None, :] < lvl[:, None]
        Zs.append(masked(X_tr, keep))
        ys.append(ycode)
    return np.vstack(Zs), np.concatenate(ys)


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    ds = D.get_dataset(MAIN_SEED)
    tr, va = ds.idx(split="train"), ds.idx(split="val")
    X_tr, X_va = ds.X[tr], ds.X[va]
    g_tr, g_va = ds.group_name[tr], ds.group_name[va]
    y_tr = ds.y[tr]
    pos_va = g_va != "G0"
    classes = np.unique(g_tr)
    code = {c: i for i, c in enumerate(classes)}
    g_tr_pos, tr_pos = g_tr[y_tr == 1], y_tr == 1
    fallback = modal_label(g_tr_pos)

    rows = []
    # ---------- A. 掩码流对模型侧的影响 ----------
    for name, seed in STREAMS.items():
        Ztr, ycode = training_block(X_tr, np.asarray([code[g] for g in g_tr]), seed)
        clf = LogisticRegression(C=LOGIT_C, max_iter=2000, solver="lbfgs",
                                 random_state=MAIN_SEED).fit(onehot_state(Ztr), ycode)
        clf_classes = np.asarray(clf.classes_)
        labels = np.asarray(classes, dtype=object)[clf_classes]
        pos_cols = np.where(labels != "G0")[0]
        pos_labels = labels[pos_cols]
        for k in (5, 10):
            accs = []
            for r in range(N_REPEATS):
                keep = draw_masks(len(va), k, np.random.default_rng(MAIN_SEED + 1000 * r + k))
                P = clf.predict_proba(onehot_state(masked(X_va, keep)))
                pred = pos_labels[np.argmax(P[:, pos_cols], axis=1)]
                accs.append(float(np.mean(pred[pos_va] == g_va[pos_va])))
            rows.append({"probe": "stream_A_model", "stream": name, "mask_seed": seed,
                         "budget": k, "value": float(np.mean(accs)),
                         "sd_across_repeats": float(np.std(accs, ddof=1)),
                         "ref": REF[f"K{k}_model"], "delta_vs_ref": float(np.mean(accs)) - REF[f"K{k}_model"]})
            print(f"[stream] {name} K={k}: {np.mean(accs):.4f} (sd {np.std(accs, ddof=1):.4f})")

    # ---------- B. 基线分箱设置 ----------
    for k, side, nb, min_n in itertools.product((5, 10), ("right", "left"), (5, 8, 10, 15, 20), (20, 50, 100)):
        accs = []
        for r in range(N_REPEATS):
            keep_va = draw_masks(len(va), k, np.random.default_rng(MAIN_SEED + 1000 * r + k))
            keep_tr = draw_masks(len(tr), k, np.random.default_rng(MAIN_SEED + 1000 * r + k))
            s_tr = np.where(keep_tr, X_tr, 0).sum(axis=1).astype(float)
            s_va = np.where(keep_va, X_va, 0).sum(axis=1).astype(float)
            edges = quantile_edges(s_tr[tr_pos], nb)
            b_tr = np.searchsorted(edges, s_tr[tr_pos], side=side)
            b_va = np.searchsorted(edges, s_va, side=side)
            pr = bin_rule(g_tr_pos, b_tr, b_va, nb, min_n, fallback)
            accs.append(float(np.mean(pr[pos_va] == g_va[pos_va])))
        rows.append({"probe": "baseline_grid", "stream": f"side={side},nb={nb},min_n={min_n}",
                     "mask_seed": int(config.BOOTSTRAP_SEED) + 17, "budget": k,
                     "value": float(np.mean(accs)), "sd_across_repeats": float(np.std(accs, ddof=1)),
                     "ref": REF[f"K{k}_baseline"], "delta_vs_ref": float(np.mean(accs)) - REF[f"K{k}_baseline"]})

    # ---------- C. 遮蔽抽样方案 × 拟合设置（隔离"流/方案"与"拟合"两类差异） ----------
    scheme_rows = []
    for scheme, blk in (("choice", training_block), ("argsort", training_block_argsort)):
        for seed, mi in ((MAIN_SEED, 2000), (MAIN_SEED, 1500)):
            Ztr, ycode = blk(X_tr, np.asarray([code[g] for g in g_tr]), seed)
            clf = LogisticRegression(C=LOGIT_C, max_iter=mi, solver="lbfgs",
                                     random_state=MAIN_SEED).fit(onehot_state(Ztr), ycode)
            clf_classes = np.asarray(clf.classes_)
            labels = np.asarray(classes, dtype=object)[clf_classes]
            pos_cols = np.where(labels != "G0")[0]
            pos_labels = labels[pos_cols]
            for k in (5, 10):
                accs = []
                for r in range(N_REPEATS):
                    keep = draw_masks(len(va), k, np.random.default_rng(MAIN_SEED + 1000 * r + k))
                    P = clf.predict_proba(onehot_state(masked(X_va, keep)))
                    pred = pos_labels[np.argmax(P[:, pos_cols], axis=1)]
                    accs.append(float(np.mean(pred[pos_va] == g_va[pos_va])))
                scheme_rows.append({"scheme": scheme, "mask_seed": seed, "max_iter": mi,
                                    "budget": k, "value": float(np.mean(accs)),
                                    "sd": float(np.std(accs, ddof=1)),
                                    "ref": REF[f"K{k}_model"],
                                    "delta_vs_ref": float(np.mean(accs)) - REF[f"K{k}_model"]})
                print(f"[scheme] {scheme:7s} seed={seed} max_iter={mi} K={k}: "
                      f"{np.mean(accs):.4f} (Δ vs ref {np.mean(accs)-REF[f'K{k}_model']:+.4f})")
    for r in scheme_rows:
        rows.append({"probe": "scheme_x_fit", "stream": f"{r['scheme']},max_iter={r['max_iter']}",
                     "mask_seed": r["mask_seed"], "budget": r["budget"], "value": r["value"],
                     "sd_across_repeats": r["sd"], "ref": r["ref"],
                     "delta_vs_ref": r["delta_vs_ref"]})

    # ---------- D. 基线 vs 事后上界（检验 r2_baselines.csv 里 severity_*K_bins 到底是哪一个） ----------
    ceiling_rows = []
    for k in K_LIST:
        rule_accs, ceil_accs = [], []
        for r in range(N_REPEATS):
            keep_va = draw_masks(len(va), k, np.random.default_rng(MAIN_SEED + 1000 * r + k))
            keep_tr = draw_masks(len(tr), k, np.random.default_rng(MAIN_SEED + 1000 * r + k))
            s_tr = np.where(keep_tr, X_tr, 0).sum(axis=1).astype(float)
            s_va = np.where(keep_va, X_va, 0).sum(axis=1).astype(float)
            edges = quantile_edges(s_tr[tr_pos], N_BINS)
            b_tr = bin_index(s_tr[tr_pos], edges)
            b_va = bin_index(s_va, edges)
            pr = bin_rule(g_tr_pos, b_tr, b_va, N_BINS, MIN_BIN_N, fallback)
            rule_accs.append(float(np.mean(pr[pos_va] == g_va[pos_va])))
            # 事后上界：在 val 阳性里，每个 bin 取该 bin 的真实众数（oracle，不可部署）
            hit, tot = 0, 0
            for b in np.unique(b_va[pos_va]):
                m = (b_va == b) & pos_va
                vals, cnts = np.unique(g_va[m], return_counts=True)
                hit += int(cnts.max())
                tot += int(m.sum())
            ceil_accs.append(hit / max(tot, 1))
        ref_rule = {5: 0.6835978835978836, 10: 0.7312169312169312,
                    20: 0.7735449735449735, 40: 0.7894179894179895}[k]
        ceiling_rows.append({"budget": k, "rule_mean": float(np.mean(rule_accs)),
                             "rule_sd": float(np.std(rule_accs, ddof=1)),
                             "ceiling_mean": float(np.mean(ceil_accs)),
                             "ceiling_sd": float(np.std(ceil_accs, ddof=1)),
                             "ref_value": ref_rule,
                             "ref_minus_rule": ref_rule - float(np.mean(rule_accs)),
                             "ref_minus_ceiling": ref_rule - float(np.mean(ceil_accs))})
        print(f"[ceiling] K={k:2d}: 规则基线 {np.mean(rule_accs):.4f} | 事后上界 "
              f"{np.mean(ceil_accs):.4f} | 参考 {ref_rule:.4f}（差 规则 {ref_rule-np.mean(rule_accs):+.4f}"
              f" / 上界 {ref_rule-np.mean(ceil_accs):+.4f}）")
    pd.DataFrame(ceiling_rows).to_csv(OUT / "r2_indep_baseline_ceiling.csv", index=False,
                                      encoding="utf-8")

    # ---------- E. 验证侧掩码方案（choice vs argsort）是不是 K=5 差异的来源 ----------
    def keep_random_argsort(k: int, n: int, rng: np.random.Generator) -> np.ndarray:
        """与公开 keep_random 一致的均匀 k 子集（随机置换取前 k）。"""
        keep = np.zeros((n, N_ITEMS), dtype=bool)
        order = np.argsort(rng.random((n, N_ITEMS)), axis=1)
        rows = np.arange(n)[:, None]
        keep[rows, order] = np.arange(N_ITEMS)[None, :] < k
        return keep

    Ztr, ycode = training_block_argsort(X_tr, np.asarray([code[g] for g in g_tr]), MAIN_SEED)
    clf = LogisticRegression(C=LOGIT_C, max_iter=1500, solver="lbfgs",
                             random_state=MAIN_SEED).fit(onehot_state(Ztr), ycode)
    clf_classes = np.asarray(clf.classes_)
    labels = np.asarray(classes, dtype=object)[clf_classes]
    pos_cols = np.where(labels != "G0")[0]
    pos_labels = labels[pos_cols]
    val_scheme_rows = []
    for k in (5, 10):
        for tag, fn in (("val_choice(本文件)", draw_masks), ("val_argsort(公开约定)", keep_random_argsort)):
            accs = []
            for r in range(N_REPEATS):
                keep = fn(len(va), k, np.random.default_rng(MAIN_SEED + 1000 * r + k))
                P = clf.predict_proba(onehot_state(masked(X_va, keep)))
                pred = pos_labels[np.argmax(P[:, pos_cols], axis=1)]
                accs.append(float(np.mean(pred[pos_va] == g_va[pos_va])))
            val_scheme_rows.append({"budget": k, "val_mask_scheme": tag,
                                    "value": float(np.mean(accs)),
                                    "sd": float(np.std(accs, ddof=1)),
                                    "ref": REF[f"K{k}_model"],
                                    "delta_vs_ref": float(np.mean(accs)) - REF[f"K{k}_model"]})
            print(f"[valmask] K={k:2d} {tag:<22}: {np.mean(accs):.4f} "
                  f"(Δ vs ref {np.mean(accs)-REF[f'K{k}_model']:+.4f})")
    pd.DataFrame(val_scheme_rows).to_csv(OUT / "r2_indep_valmask_scheme.csv", index=False,
                                        encoding="utf-8")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "r2_indep_sensitivity.csv", index=False, encoding="utf-8")

    print("\n=== A. 掩码流对模型侧的影响（跨流汇总）===")
    a = df[df["probe"] == "stream_A_model"]
    for k, g in a.groupby("budget"):
        print(f"K={k}: 4 条流 mean={g['value'].mean():.4f} 跨流 sd={g['value'].std(ddof=1):.4f} "
              f"范围 [{g['value'].min():.4f},{g['value'].max():.4f}]；参考 {g['ref'].iloc[0]:.4f}")
    print("\n=== B. 基线分箱：最接近参考的 6 个组合 ===")
    b = df[df["probe"] == "baseline_grid"].copy()
    b["abs_delta"] = b["delta_vs_ref"].abs()
    for k, g in b.groupby("budget"):
        print(f"K={k}（参考 {g['ref'].iloc[0]:.4f}）：")
        for _, r in g.sort_values("abs_delta").head(6).iterrows():
            print(f"   {r['stream']:<28} acc={r['value']:.4f} Δ={r['delta_vs_ref']:+.4f}")
    print(f"\n总用时 {time.time()-t0:.1f}s → {OUT/'r2_indep_sensitivity.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
