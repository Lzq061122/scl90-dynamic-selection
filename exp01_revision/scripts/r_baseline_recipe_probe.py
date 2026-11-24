"""严重度分箱基线的**配方敏感性**（回答 captain / r-seq 的 0.6836 vs 0.6643 分歧）。

背景
----
`r2_baselines.csv` 里「只用已答 K 题总分的严重度分箱基线」在 K=5 给出 0.6717（表内值；
初版为 0.6836），r-seq 的独立实现给出约 0.6643。差值只有 ~0.007，但足以改变
「模型是否优于基线」的量级判断，因此必须把**配方自由度**摊开。

基线是一个**含自由参数的经验规则**，不是唯一定义的量。本脚本枚举主要自由度：
  1) 分箱边界取自 train 阳性 还是 train 全部行；
  2) 箱数 5 / 10 / 20；
  3) 层内最少样本门槛 min_cell = 20 / 0；
  4) 单次掩码（rep0）还是 5 次重复逐次平均；
  5) 用 totalK 还是 meanK（二者对分位分箱是单调变换，理论等价，实测应完全相同）。

对每个配方给出：基线准确率、与**同配方同掩码**模型的配对差值、聚类 bootstrap CI。

运行：
    $env:PYTHONPATH = "exp01_intrinsic\\src"; $env:PYTHONIOENCODING = "utf-8"
    python exp01_revision/scripts/r_baseline_recipe_probe.py
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

import r_metrics_lib as lib
from r_metrics_lib import config, data, pr

SEED = lib.SEED
BUDGETS = (5, 10, 20, 40)
N_REPEATS = config.N_PROBE_REPEATS
POS = lib.POS_GROUPS
N_BOOT = lib.N_BOOT_MAIN
OUT = lib.REV_ROOT / "outputs" / "r2"
T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def main() -> None:
    lib.header("R2 附：严重度分箱基线的配方敏感性", {"budgets": BUDGETS,
                                                    "repeats": N_REPEATS,
                                                    "min_cell": "20 / 0"})
    ds = data.get_dataset(config.SPLIT_SEED)
    tr, va = ds.idx(split="train"), ds.idx(split="val")
    X_tr, y_tr = ds.X[tr], ds.y[tr]
    X_va, g_va = ds.X[va], ds.group_name[va]
    n_va = len(va)
    pos_va = g_va != "G0"
    g_tr, y1 = ds.group_name[tr], (y_tr == 1)
    fallback = lib.modal_group(g_tr[y1])

    mprobe = pr.fit_multi_probe(X_tr, g_tr, SEED)
    classes = np.asarray(mprobe.classes)
    pos_cols = np.asarray([i for i, c in enumerate(classes) if c in POS])
    pos_lab = tuple(str(classes[i]) for i in pos_cols)
    log(f"探针就绪（类别 {list(classes)}）")

    def model_acc_per_repeat(k):
        """每次重复单独算阳性内部准确率（不融合）。"""
        out = []
        for r in range(N_REPEATS):
            keep = pr.keep_random(k, n_va, np.random.default_rng(SEED + 1000 * r + k))
            P = mprobe.predict_proba(pr.build_state(X_va, keep, check=False))
            pred = classes[pos_cols[np.argmax(P[:, pos_cols], axis=1)]]
            out.append(float(np.mean(pred[pos_va] == g_va[pos_va])))
        return out

    rows = []
    for k in BUDGETS:
        macc = model_acc_per_repeat(k)
        # 模型在每次重复下的逐行预测，用于配对差值
        pred_model = []
        for r in range(N_REPEATS):
            keep = pr.keep_random(k, n_va, np.random.default_rng(SEED + 1000 * r + k))
            P = mprobe.predict_proba(pr.build_state(X_va, keep, check=False))
            pred_model.append(classes[pos_cols[np.argmax(P[:, pos_cols], axis=1)]])
        for edge_src in ("train_pos", "train_all"):
            for nb in (5, 10, 20):
                for min_cell in (20, 0):
                    for use_reps in (True, False):
                        bpred, breps = [], range(N_REPEATS) if use_reps else range(1)
                        for r in breps:
                            keep_va = pr.keep_random(k, n_va,
                                                     np.random.default_rng(SEED + 1000 * r + k))
                            keep_tr = pr.keep_random(k, len(tr),
                                                     np.random.default_rng(SEED + 1000 * r + k))
                            s_tr = (X_tr * keep_tr).sum(axis=1).astype(float)
                            s_va = (X_va * keep_va).sum(axis=1).astype(float)
                            ref = s_tr[y1] if edge_src == "train_pos" else s_tr
                            e = lib.bin_edges(ref, nb)
                            bp = lib.bin_rule(g_tr[y1], lib.bin_idx(s_tr[y1], e),
                                              lib.bin_idx(s_va, e), nb, min_cell, fallback)
                            bpred.append(bp)
                        # 点估计：基线逐次平均准确率
                        bacc = float(np.mean([np.mean(bp[pos_va] == g_va[pos_va])
                                              for bp in bpred]))
                        # 配对差值（同一 cluster 索引；重复按位配对）
                        def f(idx, bpred=bpred, pm=pred_model):
                            y = g_va[idx]
                            m = y != "G0"
                            vs = []
                            for i, bp in enumerate(bpred):
                                a = float(np.mean(pm[i][idx][m] == y[m])) if m.any() else np.nan
                                b = float(np.mean(bp[idx][m] == y[m])) if m.any() else np.nan
                                vs.append(a - b)
                            return np.array([float(np.nanmean(vs))])

                        point, lo, hi, _nb = lib.cluster_boot(
                            f, ds.pattern_hash[va], n_boot=N_BOOT, seed=SEED + 907 * k)
                        rows.append({
                            "budget": k, "edge_source": edge_src, "n_bins": nb,
                            "min_cell": min_cell, "repeats": len(bpred),
                            "model_acc": float(np.mean(macc)),
                            "baseline_acc": bacc,
                            "paired_diff": float(np.ravel(point)[0]),
                            "diff_lo": float(np.ravel(lo)[0]),
                            "diff_hi": float(np.ravel(hi)[0]),
                            "ci_crosses_0": bool(np.ravel(lo)[0] <= 0 <= np.ravel(hi)[0]),
                        })
        log(f"K={k}: 模型 {np.mean(macc):.4f}（跨重复 "
            f"{min(macc):.4f}~{max(macc):.4f}）；配方数 {len(rows)}")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "r2_baseline_recipe_sensitivity.csv", index=False,
              encoding="utf-8")
    pd.set_option("display.width", 240)
    for k in BUDGETS:
        s = df[df["budget"] == k]
        print()
        print(f"=== K={k}：基线值范围 {s['baseline_acc'].min():.4f}~"
              f"{s['baseline_acc'].max():.4f}；配对差值范围 "
              f"{s['paired_diff'].min():+.4f}~{s['paired_diff'].max():+.4f}")
        pv = (s.groupby(["edge_source", "n_bins", "min_cell", "repeats"])["baseline_acc"]
              .mean().sort_values().head(6))
        print(pv.round(4).to_string())
    print()
    print(f"写出：{OUT/'r2_baseline_recipe_sensitivity.csv'}（{len(df)} 行）")


if __name__ == "__main__":
    main()
