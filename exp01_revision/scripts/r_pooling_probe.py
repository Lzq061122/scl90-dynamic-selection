"""快速核查：`e_probe.py` / `r2_multiclass.py` 的**随机题序概率融合**是否越界。

问题
----
随机题序每个 repeat 用**不同**的 K 题掩码，但多分类指标先
`P = np.mean(probs[(order,k)], axis=0)` 把 5 个不同掩码的概率**融合**，再取 argmax 算 top-1。
5 个掩码的并集在 K=5 时平均覆盖 ~22 题（4.5×K），等于用了远超 K 题的信息 —— 与 EXP-01
R7 审查发现的 high 级问题同源。

本脚本只做一件事：在同一个探针、同一批 val 行上，给出
- 口径 A（原版 / 融合）：`argmax(mean_r p_r)` 的指标；
- 口径 B（逐次）：每个 repeat 单独算指标，再对 5 个 repeat 取均值（并报 sd）；
并对 K=5/10/20/40 全部对比，同时报告 5 个掩码并集的覆盖率。

运行：`python exp01_revision/scripts/r_pooling_probe.py`
"""

# ⚠️ 本脚本只做最小复现，输出写到 outputs/r2/_probe/，不得覆盖主产物 r2_multiclass.py 的同名文件。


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
OUT = lib.REV_ROOT / "outputs" / "r2"
T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def main() -> None:
    lib.header("R2 附：随机题序的概率融合 vs 逐次评价", {"budgets": BUDGETS,
                                                       "repeats": N_REPEATS})
    ds = data.get_dataset(config.SPLIT_SEED)
    tr, va = ds.idx(split="train"), ds.idx(split="val")
    X_tr, y_tr = ds.X[tr], ds.y[tr]
    X_va, g_va = ds.X[va], ds.group_name[va]
    n_va = len(va)

    mprobe = pr.fit_multi_probe(X_tr, ds.group_name[tr], SEED)
    classes = np.asarray(mprobe.classes)
    pos_cols = [int(i) for i, c in enumerate(classes) if c in POS]
    pos_lab = tuple(str(classes[i]) for i in pos_cols)
    pc_arr = np.asarray(pos_cols)
    is_pos = g_va != "G0"
    n_pos = int(is_pos.sum())
    log(f"探针就绪：类别 {list(classes)}；val 阳性率 {n_pos/n_va:.4f}")

    def metrics(pred5, pred6):
        pc = lib.per_class_metrics(g_va[is_pos], pred5[is_pos], pos_lab)
        return {
            "legacy_top1_pos_over_all": float(np.mean(pred5 == g_va)),
            "acc_within_positive": float(np.mean(pred5[is_pos] == g_va[is_pos])),
            "acc_6class_all": float(np.mean(pred6 == g_va)),
            "macro_recall_5cls": lib.macro_over(pc, "recall"),
            "macro_f1_5cls": lib.macro_over(pc, "f1"),
        }

    rows, cov_rows = [], []
    for k in BUDGETS:
        keeps = [pr.keep_random(k, n_va, np.random.default_rng(SEED + 1000 * r + k))
                 for r in range(N_REPEATS)]
        states = [pr.build_state(X_va, kp) for kp in keeps]
        plist = [mprobe.predict_proba(Z) for Z in states]
        # 口径 A：融合 5 个掩码的概率
        P_fuse = np.mean(plist, axis=0)
        a = metrics(classes[pc_arr[np.argmax(P_fuse[:, pos_cols], axis=1)]],
                    classes[np.argmax(P_fuse, axis=1)])
        # 口径 B：逐次算指标再平均
        per = [metrics(classes[pc_arr[np.argmax(P[:, pos_cols], axis=1)]],
                       classes[np.argmax(P, axis=1)]) for P in plist]
        b_mean = {m: float(np.mean([d[m] for d in per])) for m in per[0]}
        b_sd = {m: float(np.std([d[m] for d in per])) for m in per[0]}
        union = np.mean([(np.any(keeps, axis=0)).sum()])   # 5 个掩码并集的题目数（每行相同集合吗？）
        # 实际上是每行不同掩码，故按行算并集大小
        union_rows = np.array([(np.any([keeps[r][i] for r in range(N_REPEATS)], axis=0)).sum()
                               for i in range(n_va)])
        for m in a:
            rows.append({"budget": k, "metric": m,
                         "fused_prob": a[m], "per_repeat_mean": b_mean[m],
                         "per_repeat_sd": b_sd[m],
                         "fused_minus_per_repeat": a[m] - b_mean[m],
                         "n_repeats": N_REPEATS})
        cov_rows.append({"budget": k, "K": k,
                         "mean_union_items_over_repeats": float(union_rows.mean()),
                         "min_union_items": int(union_rows.min()),
                         "max_union_items": int(union_rows.max()),
                         "union_over_K": float(union_rows.mean() / k),
                         "n_rows_union_equals_K": int((union_rows == k).sum()),
                         "n_rows": n_va, "n_repeats": N_REPEATS})

    df = pd.DataFrame(rows)
    (OUT / "_probe").mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / "_probe" / "r2_pooling_contrast.csv", index=False, encoding="utf-8")
    dfc = pd.DataFrame(cov_rows)
    dfc.to_csv(OUT / "_probe" / "r2_pooling_coverage.csv", index=False, encoding="utf-8")
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    print()
    print(dfc.round(2).to_string(index=False))
    print()
    d = df[df["metric"] == "acc_within_positive"]
    print("acc_within_positive：融合 vs 逐次 → " + "；".join(
        f"K={int(b)} {f:.3f}→{p:.3f}（{f - p:+.3f}）"
        for b, f, p in zip(d["budget"], d["fused_prob"], d["per_repeat_mean"])))
    print(f"写出：{OUT/'r2_pooling_contrast.csv'}、{OUT/'r2_pooling_coverage.csv'}")


if __name__ == "__main__":
    main()
