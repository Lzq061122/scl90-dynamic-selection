"""X1 独立复核（第一批）· R2 部分：从数据重算阳性内模式识别指标并逐格对账。

设计原则
--------
1. **不 import `r_metrics_lib` 的指标函数**（只借它把 `exp01_intrinsic/src` 加进 sys.path、
   以及 `config`/`data`/`pr` 三个数据与模型入口）。指标、混淆矩阵、per-class、并集覆盖
   全部在本文件里重新实现，写法刻意与 r2_multiclass.py 不同（用布尔掩码/计数而非
   pandas crosstab），以便"同一数字被两条独立代码复现"。
2. 模型必须同参同种子（`fit_multi_probe(X_tr, g_tr, 20261124)`）才能逐位对账 —— 这里不重训
   替代模型，因为任务要求"与 r2_* 产物对账，容差 1e-6"。
3. 输出写 `exp01_revision/outputs/x1/_detail/`（已被 .gitignore 排除，含逐行信息）与
   stdout 摘要；正式对账表由 x1_build_tables.py 汇总。

运行：
    $env:PYTHONPATH = "exp01_intrinsic\\src"
    $env:PYTHONIOENCODING = "utf-8"
    python exp01_revision/outputs/x1/_scripts/x1_r2_recompute.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
X1 = HERE.parents[1]                       # outputs/x1/
REV = HERE.parents[3]                      # exp01_revision/
REPO = REV.parent
sys.path.insert(0, str(REPO / "exp01_intrinsic" / "src"))

import exp01_probe as pr                                    # noqa: E402
from exp01 import config, data                              # noqa: E402

SEED = 20261124
BUDGETS = tuple(config.DISTRACTOR_POOL)
ORDERS = ("random", "fixed_high_value", "static_greedy")
POS = ("G2", "G3", "G5", "G6", "G7")
N_REPEATS = config.N_PROBE_REPEATS
DETAIL = X1 / "_detail"
DETAIL.mkdir(parents=True, exist_ok=True)
R2 = REV / "outputs" / "r2"
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ---------------------------------------------------------------- 独立指标实现
def my_argmax(P, classes, cols=None):
    Q = P if cols is None else P[:, cols]
    j = np.argmax(Q, axis=1)                     # 与 np.argmax 语义一致（首个最大）
    lab = classes if cols is None else classes[np.asarray(cols)]
    return lab[j]


def my_confusion(true, pred, labels):
    """整数计数混淆矩阵：行=真实，列=预测。用字典累加，与 crosstab 无关。"""
    idx = {g: i for i, g in enumerate(labels)}
    M = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for t, p in zip(true, pred):
        M[idx[t], idx[p]] += 1
    return M


def my_prf(M, labels):
    """从混淆矩阵直接算 per-class recall / precision / F1。"""
    rows = []
    for i, g in enumerate(labels):
        tp = M[i, i]
        sup = M[i, :].sum()
        npred = M[:, i].sum()
        rec = tp / sup if sup else np.nan
        prec = tp / npred if npred else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        rows.append(dict(label=g, support=int(sup), n_pred=int(npred),
                         recall=rec, precision=prec, f1=f1))
    return pd.DataFrame(rows)


def my_cell(P, g, classes, pos_cols, labels5):
    """一个概率矩阵在 val 上的全部指标（阳性内 5 类空间 + 完整 6 类空间）。"""
    labels6 = tuple(str(c) for c in classes)
    p6 = my_argmax(P, classes)
    p5 = my_argmax(P, classes, pos_cols)
    is_pos = g != "G0"
    M5 = my_confusion(g[is_pos], p5[is_pos], labels5)
    M6 = my_confusion(g, p6, labels6)
    t5 = my_prf(M5, labels5)
    acc_within = float(np.trace(M5) / M5.sum())
    out = dict(
        acc_6class_all=float(np.mean(p6 == g)),
        legacy_top1_pos_over_all=float(np.mean(p5 == g)),
        acc_within_positive=acc_within,
        macro_recall_5cls=float(t5["recall"].mean()),
        macro_f1_5cls=float(t5["f1"].mean()),
    )
    return out, t5, M5, M6, p5


def prf6_from_M6(M6, labels6, labels5):
    """从 6x6 混淆矩阵取阳性类在 6 类空间下的 recall/precision/F1。

    6 类空间语义：预测为 G0 计为该阳性类的漏报（分母仍为该类的阳性支持数）。
    """
    idx = {g: i for i, g in enumerate(labels6)}
    rows = []
    for g in labels5:
        i = idx[g]
        tp = M6[i, i]
        sup = M6[i, :].sum()
        npred = M6[:, i].sum()
        rec = tp / sup if sup else np.nan
        prec = tp / npred if npred else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        rows.append(dict(label=g, support=int(sup), n_pred=int(npred),
                         recall=rec, precision=prec, f1=f1))
    return pd.DataFrame(rows)


def keep_for(order, k, n, hv_order, gre_order, rep=0):
    if order == "full":
        return np.ones((n, pr.N_ITEMS), dtype=bool)
    if order == "fixed_high_value":
        return pr.keep_prefix(hv_order, k, n)
    if order == "static_greedy":
        return pr.keep_prefix(gre_order, k, n)
    return pr.keep_random(k, n, np.random.default_rng(SEED + 1000 * rep + k))


def main():
    out = {}
    ds = data.get_dataset(config.SPLIT_SEED)
    tr, va = ds.idx(split="train"), ds.idx(split="val")
    X_tr, y_tr, g_tr = ds.X[tr], ds.y[tr], ds.group_name[tr]
    X_va, g_va = ds.X[va], ds.group_name[va]
    n_va = len(va)
    cl_va = ds.pattern_hash[va]

    out["data"] = dict(
        n=len(ds), sha256_ok=bool(ds.sha256_ok), n_train=int(len(tr)), n_val=int(n_va),
        n_test=int((ds.split == "test").sum()),
        val_counts={g: int((g_va == g).sum()) for g in ("G0",) + POS},
        val_pos_rate=float((g_va != "G0").mean()),
        n_unique_pattern_val=int(np.unique(cl_va).size),
        n_dup_pattern_val=int(n_va - np.unique(cl_va).size),
        test_val_overlap=int(np.isin(va, ds.idx(split="test")).sum()),
    )
    log(f"dataset ok, val positives {out['data']['val_counts']}")

    # ---- 题序（train-only，同参） ----
    item_auc = np.array([pr.auc_fast(X_tr[:, j].astype(float), y_tr) for j in range(pr.N_ITEMS)])
    strength = np.where(np.isnan(item_auc), 0.5, np.maximum(item_auc, 1 - item_auc))
    hv_order = [int(j) for j in np.argsort(-strength, kind="stable")]
    if str(config.P3C_SRC) not in sys.path:
        sys.path.insert(0, str(config.P3C_SRC))
    from p3c.orders import greedy_order
    gre_items_1b, _ = greedy_order(X_tr, y_tr, k_max=max(BUDGETS), seed=config.SPLIT_SEED)
    gre_order = [int(i - 1) for i in gre_items_1b]
    out["orders"] = dict(fixed_high_value_top10=[j + 1 for j in hv_order[:10]],
                         static_greedy_top10=[j + 1 for j in gre_order[:10]])
    log("orders ok")

    # ---- 多分类探针（同参同种子） ----
    mprobe = pr.fit_multi_probe(X_tr, g_tr, SEED)
    classes = np.asarray(mprobe.classes)
    pos_cols = [int(i) for i, c in enumerate(classes) if c in POS]
    pos_arr = np.asarray(pos_cols)
    pos_lab = tuple(str(classes[i]) for i in pos_cols)
    out["classes"] = dict(all=[str(c) for c in classes], positive=list(pos_lab))
    log(f"probe fitted, classes={list(classes)}")

    cells = [(o, k) for o in ORDERS for k in BUDGETS] + [("full", 90)]
    rows, pc_rows, conf_rows, cov_rows = [], [], [], []
    for (order, k) in cells:
        reps = range(N_REPEATS) if order == "random" else range(1)
        keeps, plist = {}, []
        for r in reps:
            keep = keep_for(order, k, n_va, hv_order, gre_order, r)
            keeps[r] = keep
            plist.append(mprobe.predict_proba(pr.build_state(X_va, keep, check=True)))
        # --- 并集覆盖（独立重算） ---
        if order == "random":
            U = np.stack([keeps[r] for r in reps], axis=0).any(axis=0).sum(axis=1)
            cov_rows.append(dict(order=order, budget=k, K=k, n_repeats=len(plist),
                                 mean_union=float(U.mean()), min_union=int(U.min()),
                                 max_union=int(U.max()), union_over_K=float(U.mean() / k),
                                 n_rows_union_equals_K=int((U == k).sum()), n_rows=int(n_va)))
        # --- 主口径：逐次算再平均 ---
        cells5, t5s, M5s, t6s = [], [], [], []
        for P in plist:
            c, t5, M5, M6, p5 = my_cell(P, g_va, classes, pos_arr, pos_lab)
            cells5.append(c)
            t5s.append(t5)
            M5s.append(M5)
            t6s.append(prf6_from_M6(M6, tuple(str(x) for x in classes), pos_lab))
        per = {kk: float(np.mean([c[kk] for c in cells5])) for kk in cells5[0]}
        sd = {kk: float(np.std([c[kk] for c in cells5])) for kk in cells5[0]}
        # --- 融合口径（= 原版） ---
        Pf = np.mean(plist, axis=0)
        c_fus, t5_f, M5_f, _, _ = my_cell(Pf, g_va, classes, pos_arr, pos_lab)
        rows.append(dict(order=order, budget=k, pooling="per_repeat_mean",
                         n_repeats=len(plist), **per, **{f"{a}_sd": b for a, b in sd.items()}))
        if len(plist) > 1:
            rows.append(dict(order=order, budget=k, pooling="fused_prob_mean",
                             n_repeats=1, **c_fus))
        # --- per-class（5 类空间与 6 类空间） ---
        for j, g in enumerate(pos_lab):
            rec = float(np.mean([t5s[i]["recall"].iloc[j] for i in range(len(t5s))]))
            pre = float(np.mean([t5s[i]["precision"].iloc[j] for i in range(len(t5s))]))
            f1 = float(np.mean([t5s[i]["f1"].iloc[j] for i in range(len(t5s))]))
            npred = float(np.mean([t5s[i]["n_pred"].iloc[j] for i in range(len(t5s))]))
            rec6 = float(np.mean([t6s[i]["recall"].iloc[j] for i in range(len(t6s))]))
            f16 = float(np.mean([t6s[i]["f1"].iloc[j] for i in range(len(t6s))]))
            pc_rows.append(dict(order=order, budget=k, pooling="per_repeat_mean",
                                group=g, n_val=int((g_va == g).sum()),
                                recall_5cls=rec, precision_5cls=pre, f1_5cls=f1,
                                n_pred_5cls=npred, recall_6cls=rec6, f1_6cls=f16,
                                recall_5cls_fused=float(t5_f["recall"].iloc[j]) if len(plist) > 1 else np.nan))
        # --- 混淆矩阵（逐次均值） ---
        M5mean = np.mean(M5s, axis=0)
        for i, t_ in enumerate(pos_lab):
            for j2, p_ in enumerate(pos_lab):
                conf_rows.append(dict(order=order, budget=k, space="5x5_positives_only",
                                      true_label=t_, pred_label=p_,
                                      count_mean=float(M5mean[i, j2]),
                                      row_sum_mean=float(M5mean[i].sum()),
                                      n_val_group=int((g_va == t_).sum())))
        log(f"{order} K={k} done")
    df_m = pd.DataFrame(rows)
    df_pc = pd.DataFrame(pc_rows)
    df_cf = pd.DataFrame(conf_rows)
    df_cov = pd.DataFrame(cov_rows)
    df_m.to_csv(DETAIL / "x1_r2_metrics_recomputed.csv", index=False, encoding="utf-8")
    df_pc.to_csv(DETAIL / "x1_r2_perclass_recomputed.csv", index=False, encoding="utf-8")
    df_cf.to_csv(DETAIL / "x1_r2_confusion_recomputed.csv", index=False, encoding="utf-8")
    df_cov.to_csv(DETAIL / "x1_r2_union_recomputed.csv", index=False, encoding="utf-8")

    # ---------------- 对账 ----------------
    claimed = pd.read_csv(R2 / "r2_multiclass_metrics.csv")
    rec_rows = []
    for pooling in ("per_repeat_mean", "fused_prob_mean"):
        sub_c = claimed[claimed["pooling"] == pooling]
        sub_m = df_m[df_m["pooling"] == pooling]
        for (order, k), rc in sub_m.set_index(["order", "budget"]).iterrows():
            try:
                cc = sub_c[(sub_c["order"] == order) & (sub_c["budget"] == k)].iloc[0]
            except IndexError:
                rec_rows.append(dict(order=order, budget=k, pooling=pooling, metric="__row__",
                                     claimed=np.nan, recomputed=np.nan, diff=np.nan,
                                     verdict="MISSING_CLAIM"))
                continue
            for metric in ("acc_6class_all", "legacy_top1_pos_over_all", "acc_within_positive",
                           "macro_recall_5cls", "macro_f1_5cls"):
                a, b = float(cc[metric]), float(rc[metric])
                rec_rows.append(dict(order=order, budget=k, pooling=pooling, metric=metric,
                                     claimed=a, recomputed=b, diff=abs(a - b)))
            if pooling == "per_repeat_mean":
                for metric in ("acc_within_positive", "legacy_top1_pos_over_all"):
                    a, b = float(cc[f"{metric}_sd_across_repeats"]), float(rc[f"{metric}_sd"])
                    rec_rows.append(dict(order=order, budget=k, pooling=pooling,
                                         metric=f"{metric}_sd", claimed=a, recomputed=b,
                                         diff=abs(a - b)))
    df_rec = pd.DataFrame(rec_rows)
    df_rec.to_csv(DETAIL / "x1_r2_reconcile_detail.csv", index=False, encoding="utf-8")
    worst = df_rec.loc[df_rec["diff"].idxmax()] if df_rec["diff"].notna().any() else None

    # per-class 对账
    pc_claimed = pd.read_csv(R2 / "r2_per_class.csv")
    pc_c = pc_claimed[pc_claimed["pooling"] == "per_repeat_mean"]
    prec_rows = []
    for _, rr in df_pc.iterrows():
        m = pc_c[(pc_c["order"] == rr["order"]) & (pc_c["budget"] == rr["budget"])
                 & (pc_c["group"] == rr["group"])]
        if not len(m):
            continue
        m0 = m.iloc[0]
        for col, mine in (("recall_5cls", rr["recall_5cls"]), ("precision_5cls", rr["precision_5cls"]),
                          ("f1_5cls", rr["f1_5cls"]), ("n_pred_5cls", rr["n_pred_5cls"])):
            if col in m0 and np.isfinite(m0[col]):
                prec_rows.append(dict(order=rr["order"], budget=rr["budget"], group=rr["group"],
                                      metric=col, claimed=float(m0[col]), recomputed=float(mine),
                                      diff=abs(float(m0[col]) - float(mine))))
    df_prec = pd.DataFrame(prec_rows)
    df_prec.to_csv(DETAIL / "x1_r2_reconcile_perclass.csv", index=False, encoding="utf-8")

    # 混淆矩阵行和 vs 各类 n
    cf_claimed = pd.read_csv(R2 / "r2_confusion.csv")
    cf_c = cf_claimed[(cf_claimed["space"] == "5x5_positives_only")
                      & (cf_claimed["pooling"] == "per_repeat_mean")]
    rs_rows = []
    for _, rr in df_cf.iterrows():
        m = cf_c[(cf_c["order"] == rr["order"]) & (cf_c["budget"] == rr["budget"])
                 & (cf_c["true_label"] == rr["true_label"])]
        if not len(m):
            continue
        m0 = m.iloc[0]
        rs_rows.append(dict(order=rr["order"], budget=rr["budget"], true_label=rr["true_label"],
                            claimed_row_n=float(m0["row_n_mean"]), recomputed_row_n=float(rr["row_sum_mean"]),
                            n_val_group=float(rr["n_val_group"]),
                            diff_vs_claimed=abs(float(m0["row_n_mean"]) - float(rr["row_sum_mean"])),
                            diff_vs_group_n=abs(float(m0["row_n_mean"]) - float(rr["n_val_group"])),
                            claimed_row_frac=float(m0["row_frac"]),
                            recomputed_row_frac=float(m0["count_mean"] / rr["row_sum_mean"])))
    df_rs = pd.DataFrame(rs_rows)
    df_rs.to_csv(DETAIL / "x1_r2_confusion_rowsum.csv", index=False, encoding="utf-8")

    # 并集覆盖对账
    cov_claimed = pd.read_csv(R2 / "r2_pooling_coverage.csv")
    cov_cmp = cov_claimed.merge(df_cov, on=["order", "budget"], suffixes=("_claimed", "_mine"))
    cov_cmp["diff_union"] = (cov_cmp["mean_union_items_over_repeats"]
                             - cov_cmp["mean_union"]).abs()
    cov_cmp["diff_equals_K"] = (cov_cmp["n_rows_union_equals_K_claimed"]
                                - cov_cmp["n_rows_union_equals_K_mine"]).abs()
    cov_cmp.to_csv(DETAIL / "x1_r2_union_reconcile.csv", index=False, encoding="utf-8")

    # 结构性恒等式：legacy == pos_rate * acc_within_positive？
    pos_rate = float((g_va != "G0").mean())
    ident = df_m.copy()
    ident["legacy_identity"] = pos_rate * ident["acc_within_positive"]
    ident["identity_gap"] = (ident["legacy_top1_pos_over_all"] - ident["legacy_identity"]).abs()
    ident["legacy_over_posrate"] = ident["legacy_top1_pos_over_all"] / pos_rate
    ident["legacy_le_posrate"] = ident["legacy_top1_pos_over_all"] <= pos_rate + 1e-12
    ident["acc6_minus_posrate"] = ident["acc_6class_all"] - pos_rate
    ident.to_csv(DETAIL / "x1_r2_identity.csv", index=False, encoding="utf-8")

    # 原版复现：融合口径 vs 原 e_group_performance.top1_all
    orig = pd.read_csv(REPO / "exp01_intrinsic" / "outputs" / "e" / "e_group_performance.csv")
    orig["order_out"] = orig["order"].replace({"greedy": "static_greedy"})
    o_top1 = (orig[(orig["group"] == "__overall__") & (orig["metric"] == "top1_all")]
              .set_index(["order_out", "budget"])["value"].to_dict())
    rp = []
    for _, rr in df_m.iterrows():
        key = (rr["order"], int(rr["budget"]))
        rp.append(dict(order=rr["order"], budget=int(rr["budget"]), pooling=rr["pooling"],
                       orig_top1_all=float(o_top1.get(key, np.nan)),
                       mine_legacy=float(rr["legacy_top1_pos_over_all"])))
    df_rp = pd.DataFrame(rp)
    df_rp["abs_diff"] = (df_rp["orig_top1_all"] - df_rp["mine_legacy"]).abs()
    df_rp.to_csv(DETAIL / "x1_r2_orig_repro.csv", index=False, encoding="utf-8")

    summary = dict(
        n_cells=len(df_m),
        reconcile_max_abs_diff=float(df_rec["diff"].max()),
        reconcile_worst=(None if worst is None else
                         {k: ((float(worst[k]) if k in ("claimed", "recomputed", "diff", "budget")
                               else str(worst[k])))
                          for k in ("order", "budget", "pooling", "metric", "claimed",
                                    "recomputed", "diff")}),
        perclass_max_abs_diff=float(df_prec["diff"].max()) if len(df_prec) else None,
        confusion_rowsum_max_abs_diff_vs_claimed=float(df_rs["diff_vs_claimed"].max()),
        confusion_rowsum_max_abs_diff_vs_groupn=float(df_rs["diff_vs_group_n"].max()),
        union_max_abs_diff=float(cov_cmp["diff_union"].max()),
        union_equals_K_claimed_total=int(cov_cmp["n_rows_union_equals_K_claimed"].sum()),
        union_equals_K_mine_total=int(cov_cmp["n_rows_union_equals_K_mine"].sum()),
        identity_max_gap=float(ident["identity_gap"].max()),
        legacy_never_exceeds_posrate=bool(ident["legacy_le_posrate"].all()),
        legacy_max=float(ident["legacy_top1_pos_over_all"].max()),
        pos_rate=pos_rate,
        acc6_min_vs_posrate=float(ident["acc6_minus_posrate"].min()),
        orig_repro_max_abs_diff_fused=float(df_rp[df_rp["pooling"] == "fused_prob_mean"]["abs_diff"].max()),
        orig_repro_max_abs_diff_all=float(df_rp["abs_diff"].max()),
    )
    (DETAIL / "x1_r2_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\n== 关键表 ==")
    pd.set_option("display.width", 220)
    print(ident[["order", "budget", "pooling", "acc_within_positive", "legacy_top1_pos_over_all",
                 "legacy_over_posrate", "acc_6class_all", "acc6_minus_posrate"]].to_string(index=False))


if __name__ == "__main__":
    main()
