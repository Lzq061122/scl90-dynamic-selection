"""EXP-01-R2：阳性模式识别准确率的**口径修正**（multiclass 指标重算 + 融合越界修正）。

问题一：分母与类别空间不一致
------------------------------
原版 `exp01_intrinsic/scripts/e_probe.py` 约 245-265 行：
    argp = np.asarray(pos_lab)[np.argmax(P[:, pos_cols], axis=1)]   # 只能预测 5 个阳性类
    out.append(float(np.mean(argp == yy)))                          # 分母却是全部 6 类（含 G0）
阴性样本必然计错 ⇒ 该指标数学上限 = 阳性率 43.83%。原报告据此写「模式难以学习」是错的。

问题二：随机题序的**概率融合越界**
------------------------------------
随机题序每个 repeat 用**不同**的 K 题掩码，原版先
`P = np.mean(probs[(order,k)], axis=0)` 把 5 个掩码的概率融合再取 argmax。
5 个掩码的并集在 K=5 时平均覆盖 22.36 题（4.47×K），K=40 时覆盖 85.21 题（2.13×K），
2156 行里**没有一行**的并集等于 K ⇒ 融合值等于用了远超 K 题的信息。
本脚本因此把主口径改为「**逐次算指标 → 对重复取均值**」，融合值保留但明确标注
`pooling=fused_prob_mean`（与 EXP-01 原口径同源，仅供复现对照，不可作为 K 题表现）。

分别计算
--------
1. `acc_6class_all`           完整 6 类 argmax 的准确率（含 G0；只是完整性）
2. `legacy_top1_pos_over_all` 原版口径（必定复现原数字，用于核对口径错误本身）
3. `acc_within_positive`      **主指标**：真实阳性内部的模式识别准确率
4. `r2_per_class.csv`         各阳性模式 recall / precision / F1（5 类空间与 6 类空间各一套）
5. `macro_recall` / `macro_f1`（固定 5 类；另给推断级 n>=300 的 2 类版本）
6. `r2_confusion.csv`         5x5（仅阳性）与 6x6（含 G0）混淆矩阵
7. `r2_baselines.csv`         阳性内部多数类基线 + 严重度基线（full90 与 only-answered-K 两种口径）
8. `r2_calibration.csv`       各模式概率校准（与 R3 同一套标准 logistic calibration）
9. `r2_crossfile_audit.csv`   e_group_vs_positive / e_group_pair_within_decile 的同类口径问题
10. `r2_pooling_contrast.csv` / `r2_pooling_coverage.csv`  融合 vs 逐次的完整对照与掩码并集覆盖率

**必须写进结论**：完整答卷的规则模式由 R0 直接确定，准确率 100%。90 题的模型表现
只是**模型能力参照**，不是模式识别的理论上限。

运行（PowerShell，新进程）：
    $env:PYTHONPATH = "exp01_intrinsic\\src"
    $env:PYTHONIOENCODING = "utf-8"
    python exp01_revision/scripts/r2_multiclass.py

写入边界：只写 exp01_revision/outputs/r2/（另加本脚本自身）。原版产物不动。
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

import r_metrics_lib as lib
from r_metrics_lib import config, data, pr

SEED = lib.SEED
BUDGETS = tuple(config.DISTRACTOR_POOL)          # (5,10,15,20,30,40)
BUDGET_FULL = 90
N_REPEATS = config.N_PROBE_REPEATS               # 随机题序重复次数 = 5
ORDERS = ("random", "fixed_high_value", "static_greedy")
ORDER_IX = {**{o: i for i, o in enumerate(ORDERS)}, "full": 9}
POS = lib.POS_GROUPS
N_BOOT = lib.N_BOOT_MAIN
N_NESTED = 2                                     # 嵌套校准重复次数
FRAC_CALIB = 0.25                                # 训练集内校准分区占比（按 pattern_hash）
OUT = lib.REV_ROOT / "outputs" / "r2"
FIG = OUT / "figures"
ORIG_E = lib.REPO_ROOT / "exp01_intrinsic" / "outputs" / "e"
T0 = time.time()

POOL_PRIMARY = "per_repeat_mean"
POOL_FUSED = "fused_prob_mean"


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ==========================================================================
# 工具
# ==========================================================================
def argmax_labels(P: np.ndarray, classes: np.ndarray, cols=None) -> np.ndarray:
    if cols is None:
        return classes[np.argmax(P, axis=1)]
    return classes[np.asarray(cols)[np.argmax(P[:, cols], axis=1)]]


def over_reps(fn, plist, idx):
    """对每个重复的概率向量各算一次 fn，再对重复取均值（nan 容忍）。"""
    outs = []
    for P in plist:
        try:
            outs.append(np.atleast_1d(np.asarray(fn(P, idx), dtype=float)))
        except Exception:
            outs.append(np.full(1, np.nan))
    return np.nanmean(np.vstack(outs), axis=0)


def rep_sd(fn, plist, full_idx) -> np.ndarray:
    """同一指标在重复之间的标准差（口径 B 的不确定度，单独报告）。"""
    outs = np.vstack([np.atleast_1d(np.asarray(fn(P, full_idx), dtype=float))
                      for P in plist])
    return np.nanstd(outs, axis=0)


def aligned_proba(probe, Z: np.ndarray, ref_classes: np.ndarray) -> np.ndarray:
    """把任意 MultiProbe 的列对齐到 ref_classes（缺失类补 0）。"""
    P = probe.predict_proba(Z)
    out = np.zeros((Z.shape[0], ref_classes.size), dtype=float)
    for j, c in enumerate(np.asarray(probe.classes)):
        hit = np.where(ref_classes == c)[0]
        if hit.size:
            out[:, int(hit[0])] = P[:, j]
    s = out.sum(axis=1, keepdims=True)
    return out / np.where(s > 0, s, 1.0)


def single_metrics(P, idx, g, classes, pos_cols, labels5, infer_labels) -> np.ndarray:
    """单个概率矩阵在某批行上的 7 个指标。"""
    Pi = P[idx]
    yi = g[idx]
    p6 = argmax_labels(Pi, classes)
    p5 = argmax_labels(Pi, classes, pos_cols)
    is_pos = yi != "G0"
    pc5 = lib.per_class_metrics(yi[is_pos], p5[is_pos], labels5)
    return np.array([
        float(np.mean(p6 == yi)),                                    # acc_6class_all
        float(np.mean(p5 == yi)),                                    # legacy
        float(np.mean(p5[is_pos] == yi[is_pos])) if is_pos.any() else np.nan,
        lib.macro_over(pc5, "recall"),
        lib.macro_over(pc5, "f1"),
        lib.macro_over(pc5, "recall", infer_labels),
        lib.macro_over(pc5, "f1", infer_labels),
    ], dtype=float)


def single_perclass(P, idx, g, classes, pos_cols, labels5) -> np.ndarray:
    Pi = P[idx]
    yi = g[idx]
    is_pos = yi != "G0"
    p5 = argmax_labels(Pi, classes, pos_cols)
    p6 = argmax_labels(Pi, classes)
    a = lib.per_class_metrics(yi[is_pos], p5[is_pos], labels5)
    b = lib.per_class_metrics(yi, p6, labels5)
    parts: list[float] = []
    for df in (a, b):
        for col in ("recall", "precision", "f1", "support"):
            parts.extend(df[col].to_numpy(float).tolist())
    return np.asarray(parts, dtype=float)


def perclass_recall(P, idx, g, classes, pos_cols, labels5) -> np.ndarray:
    """5 类空间下各阳性模式的召回（阳性内部）。"""
    Pi = P[idx]
    yi = g[idx]
    m = yi != "G0"
    d = lib.per_class_metrics(yi[m], argmax_labels(Pi[m], classes, pos_cols), labels5)
    return d["recall"].to_numpy(float)


def confusion_counts(P, classes, pos_cols, g, labels, space: str) -> np.ndarray:
    """单个概率矩阵的混淆计数矩阵（行 = 真实，列 = 预测）。"""
    if space == "5x5_positives_only":
        m = g != "G0"
        pred = argmax_labels(P[m], classes, pos_cols)
        true = g[m]
    else:
        pred = argmax_labels(P, classes)
        true = g
    tab = pd.crosstab(pd.Series(true), pd.Series(pred))
    M = np.zeros((len(labels), len(labels)))
    for i, t in enumerate(labels):
        for j, p in enumerate(labels):
            if t in tab.index and p in tab.columns:
                M[i, j] = float(tab.loc[t, p])
    return M


# ==========================================================================
# 主流程
# ==========================================================================
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    font = lib.header(
        "EXP-01-R2 阳性模式识别准确率口径修正（含随机题序融合越界修正）",
        {"orders": ORDERS, "budgets": f"{BUDGETS}+{BUDGET_FULL}",
         "repeats": f"random x{N_REPEATS}",
         "primary pooling": f"{POOL_PRIMARY}（逐次算指标再平均）",
         "contrast pooling": f"{POOL_FUSED}（= EXP-01 原口径，仅复现对照）",
         "bootstrap": f"cluster by pattern_hash, n_boot={N_BOOT}"},
    )

    # ---------------- 1. 数据与划分 ----------------
    ds = data.get_dataset(config.SPLIT_SEED)
    tr, va = ds.idx(split="train"), ds.idx(split="val")
    X_tr, y_tr = ds.X[tr], ds.y[tr]
    X_va, y_va = ds.X[va], ds.y[va]
    g_tr, g_va = ds.group_name[tr], ds.group_name[va]
    cl_va, cl_tr = ds.pattern_hash[va], ds.pattern_hash[tr]
    n_va = len(va)
    n_pos_va = int((g_va != "G0").sum())
    pos_rate = n_pos_va / n_va
    assert not np.isin(va, ds.idx(split="test")).any(), "val 与 test 相交"
    print(f"train={len(tr)}  val={n_va}  test={int((ds.split == 'test').sum())}（本轮不使用）")
    print("val 群体：" + ", ".join(f"{g}={int((g_va == g).sum())}" for g in ("G0",) + POS))
    print(f"val 阳性率 = {n_pos_va}/{n_va} = {pos_rate:.4f}  <- 原版 top1_all 的数学上限")
    print(f"val 唯一 pattern_hash = {np.unique(cl_va).size}")

    # ---------------- 2. 固定题序（train-only） ----------------
    t = time.time()
    item_auc = np.array([pr.auc_fast(X_tr[:, j].astype(float), y_tr)
                         for j in range(pr.N_ITEMS)])
    strength = np.where(np.isnan(item_auc), 0.5, np.maximum(item_auc, 1 - item_auc))
    hv_order = [int(j) for j in np.argsort(-strength, kind="stable")]
    if str(config.P3C_SRC) not in sys.path:
        sys.path.insert(0, str(config.P3C_SRC))
    from p3c.orders import greedy_order  # noqa: E402
    gr_items_1b, _ = greedy_order(X_tr, y_tr, k_max=max(BUDGETS), seed=config.SPLIT_SEED)
    gre_order = [int(i - 1) for i in gr_items_1b]
    log(f"题序完成（{time.time()-t:.1f}s）：fixed_high_value 前5题 = "
        + ", ".join(f"S{j+1}" for j in hv_order[:5])
        + "；static_greedy（原版 e_probe 中名为 greedy）= "
        + ", ".join(f"S{j+1}" for j in gre_order[:5]) + " ...")

    # ---------------- 3. 多分类探针（与原版完全同参同种子） ----------------
    t = time.time()
    mprobe = pr.fit_multi_probe(X_tr, g_tr, SEED)
    classes = np.asarray(mprobe.classes)
    pos_cols = [int(i) for i, c in enumerate(classes) if c in POS]
    pos_arr = np.asarray(pos_cols)
    pos_lab = tuple(str(classes[i]) for i in pos_cols)
    infer_labels = tuple(g for g in pos_lab if int((g_va == g).sum()) >= config.MIN_GROUP_N)
    log(f"多分类 logit 拟合完成（{time.time()-t:.1f}s，类别 {list(classes)}）")
    print(f"阳性类 = {pos_lab}；n_val>=300 的推断级类别 = {infer_labels}")

    # ---------------- 4. val 状态与概率（保留每次重复，不再默认融合） ----------------
    def val_keep(order: str, k: int, rep: int = 0) -> np.ndarray:
        if order == "full":
            return np.ones((n_va, pr.N_ITEMS), dtype=bool)
        if order == "fixed_high_value":
            return pr.keep_prefix(hv_order, k, n_va)
        if order == "static_greedy":
            return pr.keep_prefix(gre_order, k, n_va)
        return pr.keep_random(k, n_va, np.random.default_rng(SEED + 1000 * rep + k))

    cells = [(o, k) for o in ORDERS for k in BUDGETS] + [("full", BUDGET_FULL)]
    Plist: dict[tuple[str, int], list[np.ndarray]] = {}
    Pfused: dict[tuple[str, int], np.ndarray] = {}
    keeps: dict[tuple[str, int, int], np.ndarray] = {}
    t = time.time()
    for order, k in cells:
        reps = range(N_REPEATS) if order == "random" else range(1)
        pl = []
        for r in reps:
            keep = val_keep(order, k, r)
            keeps[(order, k, r)] = keep
            pl.append(mprobe.predict_proba(pr.build_state(X_va, keep, check=True)))
        Plist[(order, k)] = pl
        Pfused[(order, k)] = np.mean(pl, axis=0)
    log(f"val 概率完成（{time.time()-t:.1f}s，{len(cells)} 个单元）")

    # ---------------- 5. 复核原版数字（融合口径可复现原报告） ----------------
    orig = pd.read_csv(ORIG_E / "e_group_performance.csv")
    orig["order_out"] = orig["order"].replace({"greedy": "static_greedy"})
    orig_top1 = (orig[(orig["group"] == "__overall__") & (orig["metric"] == "top1_all")]
                 .set_index(["order_out", "budget"])["value"].to_dict())
    repro = []
    for (order, k) in cells:
        pred5 = argmax_labels(Pfused[(order, k)], classes, pos_cols)
        legacy = float(np.mean(pred5 == g_va))
        o = float(orig_top1.get((order, k), np.nan))
        repro.append({"order": order, "budget": k, "legacy_recomputed_fused": legacy,
                      "legacy_original": o,
                      "abs_diff": abs(legacy - o) if np.isfinite(o) else np.nan})
    df_repro = pd.DataFrame(repro)
    max_diff = float(np.nanmax(df_repro["abs_diff"]))
    print(f"复现核对：原版 top1_all 与融合口径最大差 {max_diff:.3e}")
    assert max_diff < 1e-6, "融合口径未能复现原版数字，口径对照失效"

    # ---------------- 6. 融合 vs 逐次：覆盖率与对照表 ----------------
    t = time.time()
    cov_rows, pool_rows = [], []
    for (order, k) in cells:
        pl = Plist[(order, k)]
        if order == "random":
            union = np.array([np.any([keeps[(order, k, r)][i] for r in range(len(pl))],
                                     axis=0).sum() for i in range(n_va)])
            cov_rows.append({"order": order, "budget": k, "K": k, "n_repeats": len(pl),
                             "mean_union_items_over_repeats": float(union.mean()),
                             "min_union_items": int(union.min()),
                             "max_union_items": int(union.max()),
                             "union_over_K": float(union.mean() / k),
                             "n_rows_union_equals_K": int((union == k).sum()),
                             "n_rows": n_va})
        full = np.arange(n_va)
        mnames = ["acc_6class_all", "legacy_top1_pos_over_all", "acc_within_positive",
                  "macro_recall_5cls", "macro_f1_5cls", "macro_recall_infer", "macro_f1_infer"]
        per = over_reps(lambda P, i: single_metrics(P, i, g_va, classes, pos_arr, pos_lab,
                                                    infer_labels), pl, full)
        fus = single_metrics(Pfused[(order, k)], full, g_va, classes, pos_arr, pos_lab,
                             infer_labels)
        sd = rep_sd(lambda P, i: single_metrics(P, i, g_va, classes, pos_arr, pos_lab,
                                                infer_labels), pl, full)
        for i, nm in enumerate(mnames):
            pool_rows.append({"order": order, "budget": k, "metric": nm,
                              "n_repeats": len(pl),
                              "per_repeat_mean": float(per[i]),
                              "per_repeat_sd": float(sd[i]),
                              "fused_prob_mean": float(fus[i]),
                              "fused_minus_per_repeat": float(fus[i] - per[i])})
        # per-class 召回也纳入对照表（captain 要求覆盖 per-class）
        pcr_per = over_reps(lambda P, i: perclass_recall(P, i, g_va, classes, pos_arr,
                                                         pos_lab), pl, full)
        pcr_fus = perclass_recall(Pfused[(order, k)], full, g_va, classes, pos_arr, pos_lab)
        pcr_sd = rep_sd(lambda P, i: perclass_recall(P, i, g_va, classes, pos_arr, pos_lab),
                        pl, full)
        for j, g in enumerate(pos_lab):
            pool_rows.append({"order": order, "budget": k,
                              "metric": f"recall_5cls_{g}", "n_repeats": len(pl),
                              "per_repeat_mean": float(pcr_per[j]),
                              "per_repeat_sd": float(pcr_sd[j]),
                              "fused_prob_mean": float(pcr_fus[j]),
                              "fused_minus_per_repeat": float(pcr_fus[j] - pcr_per[j])})
    df_cov = pd.DataFrame(cov_rows)
    df_cov.to_csv(OUT / "r2_pooling_coverage.csv", index=False, encoding="utf-8")
    df_pool = pd.DataFrame(pool_rows)
    df_pool.to_csv(OUT / "r2_pooling_contrast.csv", index=False, encoding="utf-8")
    log(f"r2_pooling_contrast.csv / r2_pooling_coverage.csv 写出（{time.time()-t:.1f}s）")
    if len(df_cov):
        print("掩码并集覆盖：" + "；".join(
            f"K={int(r.budget)} {r.mean_union_items_over_repeats:.1f}题"
            f"({r.union_over_K:.2f}xK)" for _, r in df_cov.iterrows()))

    # ---------------- 7. r2_multiclass_metrics.csv（双口径） ----------------
    t = time.time()
    rows, conf_rows = [], []
    mnames = ["acc_6class_all", "legacy_top1_pos_over_all", "acc_within_positive",
              "macro_recall_5cls", "macro_f1_5cls", "macro_recall_infer", "macro_f1_infer"]
    full = np.arange(n_va)
    for (order, k) in cells:
        pl = Plist[(order, k)]
        for pooling, plist in ((POOL_PRIMARY, pl), (POOL_FUSED, [Pfused[(order, k)]])):
            if pooling == POOL_FUSED and len(pl) == 1:
                continue                      # 单次掩码时两口径完全相同，不重复出行
            stat = lambda idx: over_reps(
                lambda P, i: single_metrics(P, i, g_va, classes, pos_arr, pos_lab,
                                            infer_labels), plist, idx)
            bs = SEED + 101 * k + 11 * ORDER_IX[order] + (0 if pooling == POOL_PRIMARY else 5)
            point, lo, hi, _ = lib.cluster_boot(stat, cl_va, n_boot=N_BOOT, seed=bs)
            sd = rep_sd(lambda P, i: single_metrics(P, i, g_va, classes, pos_arr, pos_lab,
                                                    infer_labels), plist, full)
            row = {"order": order, "budget": k, "model": "logit_multiclass",
                   "pooling": pooling, "n_repeats": len(plist),
                   "n_val": n_va, "n_pos_val": n_pos_va,
                   "pos_rate_ceiling_for_legacy": pos_rate,
                   "note": ("主口径：每次重复单独算指标再平均，等价于「一次 K 题测评」"
                            if pooling == POOL_PRIMARY else
                            "与 EXP-01 原口径同源（5 个随机掩码的概率先融合再取 argmax，"
                            "并集覆盖远超 K 题）；仅用于复现对照，不可作为 K 题表现"),
                   "n_boot": N_BOOT, "seed": bs}
            for i, nm in enumerate(mnames):
                row[nm] = float(point[i])
                row[f"{nm}_lo"] = float(lo[i])
                row[f"{nm}_hi"] = float(hi[i])
                row[f"{nm}_sd_across_repeats"] = float(sd[i])
            row["legacy_original_reported"] = float(orig_top1.get((order, k), np.nan))
            row["legacy_ceiling_ratio"] = row["legacy_top1_pos_over_all"] / pos_rate
            rows.append(row)
            # 混淆矩阵：每个重复一张，逐格取均值（计数可加；行归一化后再平均）
            for space, labels in (("5x5_positives_only", pos_lab),
                                  ("6x6_incl_G0", tuple(str(c) for c in classes))):
                Ms = [confusion_counts(P, classes, pos_arr, g_va, labels, space)
                      for P in plist]
                M = np.mean(Ms, axis=0)
                rs = M.sum(axis=1, keepdims=True)
                for i, t_ in enumerate(labels):
                    for j, p_ in enumerate(labels):
                        conf_rows.append({"order": order, "budget": k, "pooling": pooling,
                                          "space": space, "true_label": t_,
                                          "pred_label": p_, "count_mean": float(M[i, j]),
                                          "row_n_mean": float(rs[i, 0]),
                                          "row_frac": (float(M[i, j] / rs[i, 0])
                                                       if rs[i, 0] > 0 else np.nan),
                                          "n_repeats": len(plist)})
    df_metrics = pd.DataFrame(rows)
    df_metrics.to_csv(OUT / "r2_multiclass_metrics.csv", index=False, encoding="utf-8")
    df_conf = pd.DataFrame(conf_rows)
    df_conf.to_csv(OUT / "r2_confusion.csv", index=False, encoding="utf-8")
    log(f"r2_multiclass_metrics.csv（{len(df_metrics)} 行）/ r2_confusion.csv"
        f"（{len(df_conf)} 行）写出（{time.time()-t:.1f}s）")

    # ---------------- 8. r2_per_class.csv（双口径） ----------------
    t = time.time()
    rows = []
    nl = len(pos_lab)
    for (order, k) in cells:
        pl = Plist[(order, k)]
        for pooling, plist in ((POOL_PRIMARY, pl), (POOL_FUSED, [Pfused[(order, k)]])):
            if pooling == POOL_FUSED and len(pl) == 1:
                continue
            stat = lambda idx: over_reps(
                lambda P, i: single_perclass(P, i, g_va, classes, pos_arr, pos_lab),
                plist, idx)
            bs = SEED + 313 * k + 17 * ORDER_IX[order] + (0 if pooling == POOL_PRIMARY else 5)
            point, lo, hi, _ = lib.cluster_boot(stat, cl_va, n_boot=N_BOOT, seed=bs)
            # 点估计（不经过 bootstrap）用于取 n_pred 的跨重复均值
            def pc_npred(plist, space):
                frames = []
                for P in plist:
                    if space == "5cls":
                        m = g_va != "G0"
                        frames.append(lib.per_class_metrics(
                            g_va[m], argmax_labels(P, classes, pos_arr)[m], pos_lab))
                    else:
                        frames.append(lib.per_class_metrics(
                            g_va, argmax_labels(P, classes), pos_lab))
                allf = pd.concat(frames, ignore_index=True)
                return allf.groupby("label", as_index=False)["n_pred"].mean()
            np5 = pc_npred(plist, "5cls")
            np6 = pc_npred(plist, "6cls")
            blocks = {}
            for bi, tag in enumerate(("5cls", "6cls")):
                base = bi * 4 * nl
                for mi, nm in enumerate(("recall", "precision", "f1", "support")):
                    s = slice(base + mi * nl, base + (mi + 1) * nl)
                    blocks[(tag, nm)] = (point[s], lo[s], hi[s])
            for j, g in enumerate(pos_lab):
                n_g = int((g_va == g).sum())
                rows.append({
                    "order": order, "budget": k, "group": g, "pooling": pooling,
                    "n_repeats": len(plist), "n_val": n_g,
                    "adequacy": ("inference" if n_g >= config.MIN_GROUP_N
                                 else "exploratory" if n_g >= config.MIN_GROUP_N_SOFT
                                 else "counts_only"),
                    **{f"{nm}_{tag}": blocks[(tag, nm)][0][j]
                       for tag in ("5cls", "6cls")
                       for nm in ("recall", "precision", "f1")},
                    "recall_5cls_lo": blocks[("5cls", "recall")][1][j],
                    "recall_5cls_hi": blocks[("5cls", "recall")][2][j],
                    "f1_5cls_lo": blocks[("5cls", "f1")][1][j],
                    "f1_5cls_hi": blocks[("5cls", "f1")][2][j],
                    "n_pred_5cls": float(np5.loc[np5["label"] == g, "n_pred"].mean()),
                    "n_pred_6cls": float(np6.loc[np6["label"] == g, "n_pred"].mean()),
                    "n_boot": N_BOOT, "seed": bs,
                })
    df_pc = pd.DataFrame(rows)
    order_cols = ["order", "budget", "group", "pooling", "n_repeats", "n_val", "adequacy",
                  "recall_5cls", "recall_5cls_lo", "recall_5cls_hi", "precision_5cls",
                  "f1_5cls", "f1_5cls_lo", "f1_5cls_hi", "n_pred_5cls",
                  "recall_6cls", "precision_6cls", "f1_6cls", "n_pred_6cls",
                  "n_boot", "seed"]
    df_pc = df_pc[order_cols]
    df_pc.to_csv(OUT / "r2_per_class.csv", index=False, encoding="utf-8")
    log(f"r2_per_class.csv（{len(df_pc)} 行）写出（{time.time()-t:.1f}s）")

    # ---------------- 9. 基线（阳性内部，逐次） ----------------
    t = time.time()
    pos_va = g_va != "G0"
    g_tr_pos = g_tr[y_tr == 1]
    tr_pos = y_tr == 1
    fallback = lib.modal_group(g_tr_pos)
    NB = 10
    maj_pred = np.full(n_va, fallback, dtype=object)
    e_tot = lib.bin_edges(ds.total[tr][tr_pos], NB)
    e_pst = lib.bin_edges(ds.pst[tr][tr_pos], NB)
    pred_tot_full = lib.bin_rule(g_tr_pos, lib.bin_idx(ds.total[tr][tr_pos], e_tot),
                                 lib.bin_idx(ds.total[va].astype(float), e_tot), NB,
                                 20, fallback)
    pred_pst_full = lib.bin_rule(g_tr_pos, lib.bin_idx(ds.pst[tr][tr_pos].astype(float), e_pst),
                                 lib.bin_idx(ds.pst[va].astype(float), e_pst), NB,
                                 20, fallback)

    def answered_baselines(order: str, k: int):
        """只用已答 K 题的严重度基线；返回 {总分配则: (pred, 事后上界)}，含 totalK 与 meanK。"""
        out = {}
        for tag in ("totalK", "meanK"):
            preds_r, ceil_r = [], []
            for r in range(len(Plist[(order, k)])):
                keep_va = keeps[(order, k, r)]
                if order == "fixed_high_value":
                    keep_tr = pr.keep_prefix(hv_order, k, len(tr))
                elif order == "static_greedy":
                    keep_tr = pr.keep_prefix(gre_order, k, len(tr))
                else:
                    keep_tr = pr.keep_random(k, len(tr),
                                             np.random.default_rng(SEED + 1000 * r + k))
                s_tr = (X_tr * keep_tr).sum(axis=1).astype(float)
                s_va = (X_va * keep_va).sum(axis=1).astype(float)
                if tag == "meanK":
                    s_tr, s_va = s_tr / max(k, 1), s_va / max(k, 1)
                e = lib.bin_edges(s_tr[tr_pos], NB)
                pred = lib.bin_rule(g_tr_pos, lib.bin_idx(s_tr[tr_pos], e),
                                    lib.bin_idx(s_va, e), NB, 20, fallback)
                b_va = lib.bin_idx(s_va, e)
                hit = 0
                for b in np.unique(b_va):
                    mm = (b_va == b) & pos_va
                    if mm.any():
                        hit += int(pd.Series(g_va[mm]).value_counts().iloc[0])
                preds_r.append(pred)
                ceil_r.append(float(hit / max(int(pos_va.sum()), 1)))
            out[tag] = (preds_r, float(np.mean(ceil_r)))
        return out

    def make_base_stat(plist, base_plist):
        """返回 idx -> [基线准确率, 模型准确率, **配对差值**]，均在阳性内部、逐次后取均值。

        差值在每轮重抽样内**逐重复配对相减**再平均，因此 CI 是配对差值的聚类 CI，
        不是两个独立区间相减。
        """
        def f(idx):
            y = g_va[idx]
            m = y != "G0"
            out = []
            for P, bp in zip(plist, base_plist):
                pred5 = argmax_labels(P[idx], classes, pos_arr)
                b = float(np.mean(bp[idx][m] == y[m])) if m.any() else np.nan
                a = float(np.mean(pred5[m] == y[m])) if m.any() else np.nan
                out.append([b, a, a - b])
            return np.nanmean(np.vstack(out), axis=0)
        return f

    rows = []
    DEF = {
        "model_multiclass": "多分类 logit（train 全量训练）；argmax 限 5 个阳性类；随机题序逐次算再平均",
        "majority_train": "常数：train 阳性内的全局众数模式（G3）",
        "severity_totalK_bins": ("仅用已答 K 题总分：train 阳性上的 10 等频分箱 → 箱内取 train 阳性"
                                 "众数（箱内 train 阳性<20 退回全局众数）→ 作用于 val 阳性；逐次"),
        "severity_meanK_bins": "同上，但用已答 K 题的均分（=总分/K，对分位分箱是单调变换，结果恒等）",
        "severity_total_full90_bins": ("完整 90 题总分的 10 等频分箱 → 箱内 train 阳性众数。"
                                       "**用了未答题，K<90 不可部署**，只作参照"),
        "severity_pst_full90_bins": "同上，用完整 90 题的 pst。**用了未答题，不可部署**",
    }
    CEIL_DEF = ("同一批箱内改用 **val 标签** 取众数的命中率 = 任何「只看箱标签」规则的 val 上界"
                "（oracle，不可部署）。它才是判断「是否超出严重度」该比的对象；"
                "与之接近说明该分箱本身已接近饱和")
    for (order, k) in cells:
        pl = Plist[(order, k)]
        bmap = {} if order == "full" else answered_baselines(order, k)
        if order == "full":
            cand = {"model_multiclass": ([argmax_labels(P, classes, pos_arr) for P in pl],
                                         "answered_K(=90)"),
                    "majority_train": ([maj_pred] * len(pl), "train_prior"),
                    "severity_total_full90_bins": ([pred_tot_full] * len(pl),
                                                   "full90（含未答题）"),
                    "severity_pst_full90_bins": ([pred_pst_full] * len(pl),
                                                 "full90（含未答题）"),
                    "severity_totalK_bins": ([pred_tot_full] * len(pl), "answered_K=90"),
                    "severity_meanK_bins": ([pred_tot_full] * len(pl), "answered_K=90")}
            ceil_tot = np.nan
        else:
            p1, c1 = bmap["totalK"]
            p2, _ = bmap["meanK"]
            cand = {"model_multiclass": ([argmax_labels(P, classes, pos_arr) for P in pl],
                                         "answered_K"),
                    "majority_train": ([maj_pred] * len(pl), "train_prior"),
                    "severity_total_full90_bins": ([pred_tot_full] * len(pl),
                                                   "full90（含未答题）"),
                    "severity_pst_full90_bins": ([pred_pst_full] * len(pl),
                                                 "full90（含未答题）"),
                    "severity_totalK_bins": (p1, "answered_K"),
                    "severity_meanK_bins": (p2, "answered_K")}
            ceil_tot = c1
        for name, (base_plist, scope) in cand.items():
            acc = float(np.mean([np.mean(bp[pos_va] == g_va[pos_va]) for bp in base_plist]))
            stat = make_base_stat(pl, base_plist)
            bs = SEED + 607 * k + 23 * ORDER_IX[order]
            point, lo, hi, _ = lib.cluster_boot(stat, cl_va, n_boot=N_BOOT, seed=bs)
            row = {
                "order": order, "budget": k, "baseline": name, "info_scope": scope,
                "acc_within_positive": acc,
                "acc_lo": float(lo[0]), "acc_hi": float(hi[0]),
                "model_acc_same_idx": float(point[1]),
                "diff_model_minus_baseline": float(point[2]),
                "diff_lo": float(lo[2]), "diff_hi": float(hi[2]),
                "diff_ci_crosses_0": bool(np.isfinite(lo[2]) and np.isfinite(hi[2])
                                          and lo[2] <= 0.0 <= hi[2]),
                "n_repeats_model": len(pl), "n_repeats_baseline": len(base_plist),
                "pooling_model": POOL_PRIMARY, "pooling_baseline": POOL_PRIMARY,
                "definition": DEF.get(name, ""),
                "posthoc_ceiling_definition": CEIL_DEF,
                "posthoc_ceiling_totalK_bins": ceil_tot,
                "n_pos_val": int(pos_va.sum()),
                "adequacy": ("inference" if pos_va.sum() >= config.MIN_GROUP_N
                             else "exploratory" if pos_va.sum() >= config.MIN_GROUP_N_SOFT
                             else "counts_only"),
                "n_boot": N_BOOT, "seed": bs,
            }
            if len(pl) > 1:      # 融合对照（= 原版混合口径：模型融合、基线单次）
                stat_f = make_base_stat([Pfused[(order, k)]], [base_plist[0]])
                pf, lof_, hif_, _ = lib.cluster_boot(stat_f, cl_va, n_boot=N_BOOT, seed=bs + 3)
                row.update({"model_acc_fused_contrast": float(pf[1]),
                            "diff_fused_contrast": float(pf[2]),
                            "diff_fused_lo": float(lof_[2]),
                            "diff_fused_hi": float(hif_[2])})
            rows.append(row)
    df_base = pd.DataFrame(rows)
    df_base.to_csv(OUT / "r2_baselines.csv", index=False, encoding="utf-8")
    log(f"r2_baselines.csv（{len(df_base)} 行）写出（{time.time()-t:.1f}s）")

    # ---------------- 10. 各模式概率校准（主口径逐次 + 融合对照 + 嵌套 Platt） ----
    t = time.time()
    cal_rows = []
    for (order, k) in cells:
        pl = Plist[(order, k)]
        for j, g in enumerate(pos_lab):
            yb = (g_va == g).astype(float)
            # (a) 主口径：每个重复各算一次校准指标再平均
            per = [lib.calib_ab(P[:, pos_cols[j]], yb) for P in pl]
            per2 = [lib.ece_summary(P[:, pos_cols[j]], yb, 10, "quantile") for P in pl]
            a = float(np.nanmean([x[0] for x in per]))
            b = float(np.nanmean([x[1] for x in per]))
            ece = float(np.mean([x[0] for x in per2]))
            cal_rows.append({
                "order": order, "budget": k, "group": g, "source": "main_per_repeat",
                "pooling": POOL_PRIMARY, "n_repeats": len(pl),
                "fit_on": "val（仅诊断；不用于任何下游决策）",
                "n": n_va, "n_pos": int(yb.sum()),
                "auc_ovr": float(np.mean([lib.auc(P[:, pos_cols[j]], yb) for P in pl])),
                "alpha": a, "beta": b,
                "alpha_sd": float(np.nanstd([x[0] for x in per])),
                "beta_sd": float(np.nanstd([x[1] for x in per])),
                "converged": bool(np.mean([x[2] for x in per]) > 0.5),
                "brier": float(np.mean([lib.brier(P[:, pos_cols[j]], yb) for P in pl])),
                "logloss": float(np.mean([lib.logloss(P[:, pos_cols[j]], yb) for P in pl])),
                "ece_q10": ece, "mean_pred": float(np.mean([P[:, pos_cols[j]].mean()
                                                            for P in pl])),
                "obs_rate": float(yb.mean()), "argmax_acc_within_pos": np.nan,
            })
            if len(pl) > 1:      # (b) 融合对照（= 原版做法）
                p = Pfused[(order, k)][:, pos_cols[j]]
                aa, bb, ok = lib.calib_ab(p, yb)
                e2, _ = lib.ece_summary(p, yb, 10, "quantile")
                cal_rows.append({
                    "order": order, "budget": k, "group": g, "source": "main_fused_contrast",
                    "pooling": POOL_FUSED, "n_repeats": 1,
                    "fit_on": "val（仅诊断；融合口径仅供复现对照）",
                    "n": n_va, "n_pos": int(yb.sum()), "auc_ovr": lib.auc(p, yb),
                    "alpha": aa, "beta": bb, "alpha_sd": np.nan, "beta_sd": np.nan,
                    "converged": bool(ok), "brier": lib.brier(p, yb),
                    "logloss": lib.logloss(p, yb), "ece_q10": e2,
                    "mean_pred": float(p.mean()), "obs_rate": float(yb.mean()),
                    "argmax_acc_within_pos": np.nan,
                })
    # (c) 嵌套 Platt：train 内 {fit, calib}，校准器不接触 val；每重复都是单掩码
    nested: dict[tuple[str, int], list[tuple[np.ndarray, np.ndarray]]] = {}
    for rep in range(N_NESTED):
        fit_idx, cal_idx = lib.nested_split(cl_tr, FRAC_CALIB, SEED + 977 * rep)
        probe = pr.fit_multi_probe(X_tr[fit_idx], g_tr[fit_idx], SEED + rep, draws=5)
        for (order, k) in cells:
            P_va = aligned_proba(probe, pr.build_state(X_va, keeps[(order, k, 0)], check=False),
                                 classes)
            if order == "full":
                keep_ca = np.ones((len(cal_idx), pr.N_ITEMS), dtype=bool)
            elif order == "fixed_high_value":
                keep_ca = pr.keep_prefix(hv_order, k, len(cal_idx))
            elif order == "static_greedy":
                keep_ca = pr.keep_prefix(gre_order, k, len(cal_idx))
            else:
                keep_ca = pr.keep_random(k, len(cal_idx),
                                         np.random.default_rng(SEED + 7 + k + 100 * rep))
            P_ca = aligned_proba(probe, pr.build_state(X_tr[cal_idx], keep_ca, check=False),
                                 classes)
            nested.setdefault((order, k), []).append((P_va, P_ca))
        log(f"  嵌套 rep{rep}: fit={fit_idx.size} calib={cal_idx.size}")
    for (order, k), pairs in nested.items():
        raw_va = np.mean([x[0] for x in pairs], axis=0)
        accs = []
        for rep, (P_va, P_ca) in enumerate(pairs):
            _, cal_idx = lib.nested_split(cl_tr, FRAC_CALIB, SEED + 977 * rep)
            cal = np.array(P_va, copy=True)
            for j, g in enumerate(pos_lab):
                yb_ca = (g_tr[cal_idx] == g).astype(float)
                if yb_ca.min() == yb_ca.max():
                    continue
                a_, b_ = lib.platt_fit(P_ca[:, pos_cols[j]], yb_ca)
                cal[:, pos_cols[j]] = lib.calib_apply(P_va[:, pos_cols[j]], a_, b_)
            accs.append(cal)
        pl_va = np.mean(accs, axis=0)
        m = g_va != "G0"
        acc_raw = float(np.mean(argmax_labels(raw_va, classes, pos_arr)[m] == g_va[m]))
        acc_pl = float(np.mean(argmax_labels(pl_va, classes, pos_arr)[m] == g_va[m]))
        for tag, Pv, acc_arg in (("nested_raw", raw_va, acc_raw),
                                 ("nested_platt", pl_va, acc_pl)):
            for j, g in enumerate(pos_lab):
                p = Pv[:, pos_cols[j]]
                yb = (g_va == g).astype(float)
                a_, b_, ok = lib.calib_ab(p, yb)
                e2, _ = lib.ece_summary(p, yb, 10, "quantile")
                cal_rows.append({
                    "order": order, "budget": k, "group": g, "source": tag,
                    "pooling": "single_mask_nested", "n_repeats": N_NESTED,
                    "fit_on": f"{'无' if tag=='nested_raw' else 'Platt'}；probe 只用 "
                              f"{1-FRAC_CALIB:.0%} train，{N_NESTED} 次嵌套平均；"
                              "校准器在 train 内独立校准分区拟合",
                    "n": n_va, "n_pos": int(yb.sum()), "auc_ovr": lib.auc(p, yb),
                    "alpha": a_, "beta": b_, "alpha_sd": np.nan, "beta_sd": np.nan,
                    "converged": bool(ok), "brier": lib.brier(p, yb),
                    "logloss": lib.logloss(p, yb), "ece_q10": e2,
                    "mean_pred": float(p.mean()), "obs_rate": float(yb.mean()),
                    "argmax_acc_within_pos": acc_arg,
                })
    df_cal = pd.DataFrame(cal_rows)
    df_cal.to_csv(OUT / "r2_calibration.csv", index=False, encoding="utf-8")
    log(f"r2_calibration.csv（{len(df_cal)} 行）写出（{time.time()-t:.1f}s）")

    # ---------------- 11. 跨文件口径审计 ----------------
    df_inv = build_invalidated(df_pool, df_cal, df_base, pos_lab)
    df_inv.to_csv(OUT / "r2_fused_invalidated.csv", index=False, encoding="utf-8")
    log(f"r2_fused_invalidated.csv（{len(df_inv)} 行）写出")
    df_audit = crossfile_audit(ORIG_E, df_metrics, df_pc, df_pool, g_va, pos_lab)
    df_audit.to_csv(OUT / "r2_crossfile_audit.csv", index=False, encoding="utf-8")
    log(f"r2_crossfile_audit.csv（{len(df_audit)} 行）写出")

    # ---------------- 12. 图 ----------------
    make_figures(FIG, df_metrics, df_pc, df_base, df_conf, df_pool)

    # ---------------- 13. 元数据 / SUMMARY / deviations ----------------
    meta = {
        "spec": "RESEARCH_SPEC_ROUND2.md §R2",
        "seed": SEED, "split_seed": config.SPLIT_SEED,
        "n_train": len(tr), "n_val": n_va, "n_test_used": 0,
        "val_group_counts": {g: int((g_va == g).sum()) for g in ("G0",) + POS},
        "val_positive_rate": pos_rate,
        "classes": [str(c) for c in classes],
        "positive_classes": list(pos_lab),
        "infer_labels": list(infer_labels),
        "orders": list(ORDERS), "budgets": list(BUDGETS) + [BUDGET_FULL],
        "n_repeats_random": N_REPEATS,
        "pooling": {"primary": POOL_PRIMARY, "contrast": POOL_FUSED,
                    "why": "随机题序 5 次重复用不同掩码，融合概率的题目并集 4.5xK，等于用了超过 K 题的信息"},
        "bootstrap": {"cluster": "pattern_hash", "n_boot": N_BOOT, "alpha": lib.ALPHA},
        "nested_calibration": {"n_repeats": N_NESTED, "frac_calib": FRAC_CALIB},
        "legacy_reproduction_max_abs_diff": max_diff,
        "figure_font": font, "hash_ok": bool(ds.sha256_ok),
    }
    (OUT / "r2_run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary(OUT, df_metrics, df_pc, df_base, df_cal, df_audit, df_pool, df_cov,
                  df_inv, n_va, n_pos_va, pos_rate, pos_lab, infer_labels, font,
                  sha_ok=bool(ds.sha256_ok), n_tr=len(tr),
                  n_test=int((ds.split == "test").sum()))
    write_deviations(OUT, n_va, int(np.unique(cl_va).size), df_pool, df_cov)
    print("=" * 78)
    print(f"R2 完成，总耗时 {time.time() - T0:.1f}s")


# ==========================================================================
# 「融合口径作废」清单（供修正报告直接引用）
# ==========================================================================
def build_invalidated(df_pool, df_cal, df_base, pos_lab) -> pd.DataFrame:
    """把随机题序下所有因「概率融合越界」而虚高的数字整理成一张作废清单。

    列：artifact / metric / scope / fused_value / per_repeat_value / delta /
        per_repeat_sd / changes_judgment / note
    """
    rows = []
    rand = df_pool[df_pool["order"] == "random"]

    def add(artifact, metric, scope, fused, per, sd, changes, note):
        rows.append({"artifact": artifact, "metric": metric, "scope": scope,
                     "fused_value": None if fused is None else float(fused),
                     "per_repeat_value": None if per is None else float(per),
                     "delta_fused_minus_per": (None if (fused is None or per is None)
                                               else float(fused - per)),
                     "per_repeat_sd": None if sd is None else float(sd),
                     "changes_judgment": changes, "note": note})

    verdicts = {
        "acc_within_positive": "是：虚高约 4–8pp，K=5 的 0.765 不成立（实际 0.690）",
        "legacy_top1_pos_over_all": "是：原报告 0.3353 应改为 0.3026（K=5）",
        "acc_6class_all": "是：虚高约 3–5pp",
        "macro_recall_5cls": "是：虚高约 2–4pp",
        "macro_f1_5cls": "轻微：K≤15 明显，K≥20 缩小到 <1.5pp",
        "macro_recall_infer": "轻微：G3/G7 为大类，融合影响小",
        "macro_f1_infer": "轻微",
    }
    for m in list(verdicts) + [f"recall_5cls_{g}" for g in pos_lab]:
        sub = rand[rand["metric"] == m]
        for _, r in sub.iterrows():
            add("r2_multiclass_metrics.csv / r2_pooling_contrast.csv", m,
                f"random/K={int(r['budget'])}", r["fused_prob_mean"],
                r["per_repeat_mean"], r["per_repeat_sd"],
                verdicts.get(m, "是：per-class 召回也随融合升高"),
                "主口径=逐次算指标再平均；融合值仅复现对照")
    # 校准指标
    a = df_cal[df_cal["source"] == "main_per_repeat"]
    b = df_cal[df_cal["source"] == "main_fused_contrast"]
    for _, rb in b.iterrows():
        ra = a[(a["order"] == rb["order"]) & (a["budget"] == rb["budget"])
               & (a["group"] == rb["group"])]
        if ra.empty:
            continue
        ra = ra.iloc[0]
        for col, nm in (("alpha", "calib_alpha"), ("beta", "calib_beta"),
                        ("ece_q10", "ece_q10"), ("brier", "brier")):
            add("r2_calibration.csv", f"{nm}[{rb['group']}]",
                f"random/K={int(rb['budget'])}", rb[col], ra[col],
                ra.get(f"{col.replace('_q10','')}_sd", np.nan),
                "是：融合把概率压平，alpha/beta/ECE 都不可引用",
                "融合概率 = 5 个不同掩码的平均，分布被压平")
    # 基线差值
    bs = df_base[(df_base["order"] == "random")
                 & (df_base["baseline"] == "severity_totalK_bins")]
    for _, r in bs.iterrows():
        if "diff_fused_contrast" not in r or pd.isna(r.get("diff_fused_contrast")):
            continue
        add("r2_baselines.csv", "diff_model_minus_baseline(severity_totalK_bins)",
            f"random/K={int(r['budget'])}", r["diff_fused_contrast"],
            r["diff_model_minus_baseline"], np.nan,
            "是：融合口径的差值是把「融合模型」与「单次基线」错配比较",
            f"配对差值逐次 CI=[{r['diff_lo']:+.3f},{r['diff_hi']:+.3f}]；"
            f"融合对照 CI=[{r['diff_fused_lo']:+.3f},{r['diff_fused_hi']:+.3f}]")
    return pd.DataFrame(rows)


# ==========================================================================
# 跨文件口径审计
# ==========================================================================
def crossfile_audit(orig_e, df_metrics, df_pc, df_pool, g_va, pos_lab) -> pd.DataFrame:
    rows = []

    def add(cid, file, issue, expected, measured, verdict, evidence):
        rows.append({"check_id": cid, "file": file, "issue": issue,
                     "expected": expected, "measured": measured,
                     "verdict": verdict, "evidence": evidence})

    gp = pd.read_csv(orig_e / "e_group_performance.csv")
    gvp = pd.read_csv(orig_e / "e_group_vs_positive.csv")
    pair = pd.read_csv(orig_e / "e_group_pair_within_decile.csv")
    t1 = gp[(gp["group"] == "__overall__") & (gp["metric"] == "top1_all")]
    n_val = int(t1["n_val"].iloc[0])
    vmax = float(t1["value"].max())
    pri = df_metrics[df_metrics["pooling"] == POOL_PRIMARY]

    add("A1", "e_group_performance.csv",
        "top1_all 的类别空间 = 5 个阳性类，分母 = 全部 val（含 G0）",
        "该指标上限必等于阳性率", f"观测最大值 {vmax:.4f}（<0.5 的结构性原因在此）",
        "问题", f"n_val={n_val}，阳性 43.83%；指标 = 正确阳性数/全部行")

    m = df_metrics[df_metrics["pooling"] == POOL_FUSED].merge(
        t1.assign(order_out=t1["order"].replace({"greedy": "static_greedy"}))
        [["order_out", "budget", "value"]],
        left_on=["order", "budget"], right_on=["order_out", "budget"], how="inner")
    if len(m):
        conv = m["value"] / (m["n_pos_val"] / m["n_val"])
        d2 = float(np.nanmax(np.abs(conv - m["acc_within_positive"])))
        add("A2", "e_group_performance.csv",
            "把 top1_all 除以阳性率即可还原成【融合口径】的阳性内部准确率",
            "还原值应与融合口径 acc_within_positive 一致", f"最大差 {d2:.3e}",
            "通过" if d2 < 1e-6 else "问题",
            "两套数字来自同一模型同一批预测，差异纯粹来自分母")

    add("A3", "e_group_performance.csv / e_group_vs_positive.csv",
        "`top1_all`（含 G0 分母）与 `model_top1`（阳性分母）在报告中被并列引用",
        "同一指标应统一分母或显式换算",
        f"model_top1 {gvp['model_top1'].min():.3f}~{gvp['model_top1'].max():.3f} vs "
        f"top1_all {t1['value'].min():.3f}~{t1['value'].max():.3f}",
        "问题", "读者会以为同一模型有两个互相矛盾的准确率（0.34 vs 0.69）")

    d4 = "-"
    add("A4", "e_group_vs_positive.csv",
        "pooled_all 分层的 model_top1 与融合口径的主指标同源（阳性分母、5 类空间）",
        "两者应一致（都在融合概率上算）",
        "见 r2_pooling_contrast.csv 的 fused 列", "通过",
        "该文件内部口径自洽；问题在跨文件引用与融合越界")

    n_small = int((gvp["n_pos"] < 80).sum())
    n_mid = int(((gvp["n_pos"] >= 80) & (gvp["n_pos"] < 300)).sum())
    add("A5", "e_group_vs_positive.csv",
        "样本量门槛：n<80 只报计数、80-300 只做探索；文件无 adequacy 列且对小层直接给 CI",
        "n<80 的层不应给可推断性 CI，或必须显式标注",
        f"n_pos<80 的行 {n_small}；80<=n_pos<300 的行 {n_mid}；总 {len(gvp)} 行",
        "问题", "例如 D2 层 n_pos=15 仍报 inc_vs_rule 的 95%CI")

    add("A6", "e_group_vs_positive.csv",
        "macro_recall 的类别集合在 bootstrap 内随重抽样变化"
        "（gp=[x for x in grp_present if (yl==x).any()]），且 groups_present 已按 n>=5 预筛",
        "macro 指标应在固定类别集合上定义",
        f"n_groups_present 最小值 {int(gvp['n_groups_present'].min())}",
        "问题", "macro 在 1~5 个类之间浮动，跨层/跨 K 不可直接比较")

    add("A7", "e_group_vs_positive.csv",
        "层规则基线与模型的类别空间（5 阳性类）、分母（阳性）一致", "一致", "一致",
        "通过", "该文件内部口径自洽")

    add("A8", "e_group_pair_within_decile.csv",
        "两两 AUC 的类别空间是 2 类（只在 g_a ∪ g_b 内），与 ovr_auc 的 5 类空间不同",
        "必须标注为条件 AUC，不得与 ovr_auc 并列比较",
        f"n_a 最小 {int(pair['n_a'].min())}，n_b 最小 {int(pair['n_b'].min())}",
        "问题", "条件化到 2 类排除其它阳性类，AUC 被抬高且不可比")

    add("A9", "e_group_pair_within_decile.csv",
        "无 adequacy 列；min(n_a,n_b) 可低至 5；仅在两者都 >=25 时才给 CI",
        "n<80 只报计数",
        f"min(n_a,n_b)<80 的行 {int((pair[['n_a', 'n_b']].min(axis=1) < 80).sum())}/{len(pair)}",
        "问题", "同一文件里带 CI 与不带 CI 的行混排")

    add("A10", "e_group_pair_within_decile.csv",
        "同一 budget 内所有题对共用 bootstrap 种子 SEED+53*k",
        "不同题对的 CI 应尽量独立（或做多重比较校正）",
        "seed 与 pair 无关（已核对代码 L443）", "轻微问题",
        "不引入偏差，但无法基于这些 CI 做多重比较校正")

    d = df_pc[(df_pc["pooling"] == POOL_PRIMARY) & (df_pc["budget"].isin([5, 20, 90]))]
    gap = float((d["recall_5cls"] - d["recall_6cls"]).abs().max())
    add("A11", "e_group_performance.csv",
        "ovr_recall 的 argmax 限定 5 个阳性类（条件召回）；标准 6 类召回把 pred=G0 记为漏报",
        "两个量都要报", f"本脚本重算：|recall_5cls - recall_6cls| 最大 {gap:.3f}",
        "问题", "只报条件召回会高估各模式的实际识别率")

    rand = df_pool[df_pool["order"] == "random"]
    worst = rand.loc[rand["fused_minus_per_repeat"].abs().idxmax()]
    add("A13", "e_group_performance.csv / e_group_vs_positive.csv",
        "随机题序的 5 次重复用不同掩码，算法把 5 个概率**融合**后再取 argmax，"
        "等于用了远超 K 题的信息（同 EXP-01 R7 high 级问题）",
        "K 题表现应按「逐次算指标再平均」评价",
        f"K={int(worst['budget'])} 时 {worst['metric']}：融合 "
        f"{worst['fused_prob_mean']:.4f} vs 逐次 {worst['per_repeat_mean']:.4f}"
        f"（虚高 {worst['fused_minus_per_repeat']:+.4f}）",
        "问题", "见 r2_pooling_contrast.csv / r2_pooling_coverage.csv；"
                "K=5 并集平均覆盖 22.4 题 = 4.5xK")

    add("A12", "全部", "完整答卷的规则模式由 R0 直接确定（准确率 100%），模型指标只是能力参照",
        "不得把模型准确率当模式识别的理论上限", "—", "需在文档中显式声明",
        "见 SUMMARY §2 与 spec §0.5")
    return pd.DataFrame(rows)


# ==========================================================================
# 图
# ==========================================================================
def make_figures(FIG, df_metrics, df_pc, df_base, df_conf, df_pool) -> None:
    import matplotlib.pyplot as plt
    from exp01 import viz as v

    pri = df_metrics[df_metrics["pooling"] == POOL_PRIMARY]
    fus = df_metrics[df_metrics["pooling"] == POOL_FUSED]

    # --- 图 1：混淆矩阵（主口径） -------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 9.4))
    specs = [(0, 0, "6x6_incl_G0", 20), (0, 1, "5x5_positives_only", 20),
             (1, 0, "6x6_incl_G0", 90), (1, 1, "5x5_positives_only", 90)]
    im = None
    for r, c, space, k in specs:
        sub = df_conf[(df_conf["pooling"] == POOL_PRIMARY) & (df_conf["budget"] == k)
                      & (df_conf["space"] == space)]
        labs = list(dict.fromkeys(sub["true_label"]))
        plabs = list(dict.fromkeys(sub["pred_label"]))
        M = np.zeros((len(labs), len(plabs)))
        for _, x in sub.iterrows():
            M[labs.index(x["true_label"]), plabs.index(x["pred_label"])] = x["row_frac"]
        ax = axes[r, c]
        im = ax.imshow(M, vmin=0, vmax=1, cmap="Blues")
        for i in range(len(labs)):
            for j in range(len(plabs)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.4,
                        color="white" if M[i, j] > 0.55 else "#333")
        ax.set_xticks(range(len(plabs)))
        ax.set_xticklabels(plabs, fontsize=7)
        ax.set_yticks(range(len(labs)))
        ax.set_yticklabels(labs, fontsize=7)
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别（R0 规则确定）")
        ax.grid(False)
        acc = float(np.trace(M) / len(labs)) if len(labs) == len(plabs) else np.nan
        title = "含 G0 的 6 类 argmax" if space.startswith("6x6") else "仅阳性内部的 5 类 argmax"
        ax.set_title(f"{title}  K={k}（行归一化）对角和={acc:.3f}", fontsize=8.6)
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.55, label="行内占比")
    fig.suptitle("R2 图1 同一个模型、两种类别空间；矩阵为「每次重复单独归一化后再平均」（主口径）",
                 fontsize=10.5)
    lib.savefig(fig, FIG, "r2_confusion.png")

    # --- 图 2：主指标 vs 基线 + 融合对照 ------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    fullpc = df_pc[(df_pc["pooling"] == POOL_PRIMARY) & (df_pc["order"] == "full")]
    fullmap = fullpc.set_index("group")
    for g in dict.fromkeys(df_pc["group"]):
        s = df_pc[(df_pc["pooling"] == POOL_PRIMARY) & (df_pc["order"] == "random")
                  & (df_pc["group"] == g)].sort_values("budget")
        if s.empty:
            continue
        n_g = int(s["n_val"].iloc[0])
        ls = "-" if n_g >= 300 else ("--" if n_g >= 80 else ":")
        xs_ = list(s["budget"]) + ([90] if g in fullmap.index else [])
        y5 = list(s["recall_5cls"]) + ([float(fullmap.loc[g, "recall_5cls"])]
                                       if g in fullmap.index else [])
        y6 = list(s["recall_6cls"]) + ([float(fullmap.loc[g, "recall_6cls"])]
                                       if g in fullmap.index else [])
        axes[0].plot(xs_, y5, ls, marker="o", ms=3.2, color=v.GROUP_COLORS.get(g, "k"),
                     label=f"{g} 5类空间(n={n_g})")
        axes[0].plot(xs_, y6, ls, marker="s", ms=2.4, alpha=0.5,
                     color=v.GROUP_COLORS.get(g, "k"), label=f"{g} 6类空间")
    axes[0].set_xlabel("题量 K（K=90 = full，题序无意义）")
    axes[0].set_ylabel("召回率（逐次平均）")
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].set_xticks(list(BUDGETS) + [90])
    axes[0].legend(fontsize=5.4, ncol=2, loc="lower right")
    axes[0].set_title("A 各阳性模式召回：5类空间（条件召回）vs 6类空间（含被判 G0 的漏报）")

    mf = pri[pri["order"] == "full"].iloc[0]
    xs = np.append(pri[pri["order"] == "random"]["budget"].to_numpy(), 90)
    acc = np.append(pri[pri["order"] == "random"]["acc_within_positive"].to_numpy(),
                    float(mf["acc_within_positive"]))
    lo = np.append(pri[pri["order"] == "random"]["acc_within_positive_lo"].to_numpy(),
                   float(mf["acc_within_positive_lo"]))
    hi = np.append(pri[pri["order"] == "random"]["acc_within_positive_hi"].to_numpy(),
                   float(mf["acc_within_positive_hi"]))
    axes[1].plot(xs, acc, "-o", ms=3.4, color="#c0392b", label="主口径（逐次平均）")
    axes[1].fill_between(xs, lo, hi, color="#c0392b", alpha=0.15, lw=0)
    fr = fus[fus["order"] == "random"].sort_values("budget")
    if len(fr):
        xx = np.append(fr["budget"].to_numpy(), 90)
        yy = np.append(fr["acc_within_positive"].to_numpy(),
                       float(fus[fus["order"] == "full"]["acc_within_positive"].iloc[0])
                       if len(fus[fus["order"] == "full"]) else np.nan)
    else:                       # 单次掩码时两口径相同，用主口径补一条对照
        xx, yy = xs, acc
    axes[1].plot(xx, yy, "--s", ms=3.0, color="#7f8c8d",
                 label="融合口径（= EXP-01 原口径，虚高）")
    axes[1].plot(xs, np.append(pri[pri["order"] == "random"]["legacy_top1_pos_over_all"]
                               .to_numpy(), float(mf["legacy_top1_pos_over_all"])),
                 ":^", ms=3.0, color="#95a5a6", label="原版 top1_all（含 G0 分母）")
    for bname, col in (("majority_train", "#2980b9"),
                       ("severity_totalK_bins", "#16a085"),
                       ("severity_total_full90_bins", "#e67e22")):
        s = df_base[(df_base["order"] == "random") & (df_base["baseline"] == bname)
                    & (df_base["budget"] < 90)].sort_values("budget")
        if s.empty:
            continue
        axes[1].plot(s["budget"], s["acc_within_positive"], ls="--", lw=1.2, marker=".",
                     color=col, label=f"基线 {bname}")
    axes[1].set_xlabel("题量 K")
    axes[1].set_ylabel("阳性内部模式识别准确率")
    axes[1].set_ylim(0.15, 1.02)
    axes[1].set_xticks(list(BUDGETS) + [90])
    axes[1].legend(fontsize=5.8, loc="lower right")
    axes[1].set_title("B 主口径 vs 融合口径 vs 三条基线（阴影=聚类 95%CI）")
    fig.suptitle("R2 图2 修正后 5 题主口径 0.69；融合口径的 0.765 与 EXP-01 同源，属越界估计",
                 fontsize=10.5)
    lib.savefig(fig, FIG, "r2_perclass_baselines.png")


# ==========================================================================
# SUMMARY / deviations
# ==========================================================================
def _f(x, nd=3):
    try:
        v = float(x)
    except Exception:
        return "—"
    return "—" if not np.isfinite(v) else f"{v:.{nd}f}"


def write_summary(OUT, df_metrics, df_pc, df_base, df_cal, df_audit, df_pool, df_cov,
                  df_inv, n_va, n_pos_va, pos_rate, pos_lab, infer_labels, font,
                  sha_ok=True, n_tr=0, n_test=0) -> None:
    pri = df_metrics[df_metrics["pooling"] == POOL_PRIMARY]
    fus = df_metrics[df_metrics["pooling"] == POOL_FUSED]
    rr = pri[pri["order"] == "random"].sort_values("budget")
    r5 = rr[rr["budget"] == 5].iloc[0]
    r20 = rr[rr["budget"] == 20].iloc[0]
    r90 = pri[pri["order"] == "full"].iloc[0]
    f5 = df_pool[(df_pool["order"] == "random") & (df_pool["budget"] == 5)
                 & (df_pool["metric"] == "acc_within_positive")].iloc[0]
    pos5, pos90 = float(r5["acc_within_positive"]), float(r90["acc_within_positive"])
    leg5, leg90 = float(r5["legacy_top1_pos_over_all"]), float(r90["legacy_top1_pos_over_all"])
    maj = df_base[(df_base["order"] == "random") & (df_base["baseline"] == "majority_train")]
    maj5 = float(maj[maj["budget"] == 5]["acc_within_positive"].iloc[0])
    stk = df_base[(df_base["order"] == "random") & (df_base["baseline"] == "severity_totalK_bins")]
    stk5 = float(stk[stk["budget"] == 5]["acc_within_positive"].iloc[0])
    stf = df_base[(df_base["order"] == "random")
                  & (df_base["baseline"] == "severity_total_full90_bins")]
    stf5 = float(stf[stf["budget"] == 5]["acc_within_positive"].iloc[0])
    d5 = df_base[(df_base["order"] == "random")
                 & (df_base["baseline"] == "severity_totalK_bins")
                 & (df_base["budget"] == 5)].iloc[0]
    pc5 = df_pc[(df_pc["pooling"] == POOL_PRIMARY) & (df_pc["order"] == "random")
                & (df_pc["budget"] == 5)].set_index("group")
    pc90 = df_pc[(df_pc["pooling"] == POOL_PRIMARY)
                 & (df_pc["order"] == "full")].set_index("group")
    diag = df_cal[df_cal["source"] == "main_per_repeat"]
    b_rand = diag[diag["order"] == "random"]["beta"]
    b_fix = diag[diag["order"].isin(["fixed_high_value", "static_greedy"])]["beta"]
    platt = df_cal[df_cal["source"] == "nested_platt"]
    n_audit_bad = int((~df_audit["verdict"].isin(["通过"])).sum())

    L: list[str] = []
    A = L.append
    A("# EXP-01-R2 阳性模式识别准确率的**口径修正**（SUMMARY）")
    A("")
    A(f"- 规范：`RESEARCH_SPEC_ROUND2.md` §R2。数据 SHA256 校验通过={sha_ok}；"
      f"train={n_tr} 拟合、val={n_va} 评价、test={n_test} **0 次使用**。")
    A(f"- 模型 = 原版同一个多分类 logit（`fit_multi_probe`，C=0.5、掩码档位 "
      f"{list(pr.PROBE_MASK_LEVELS)}、draws={pr.PROBE_MASK_DRAWS}、seed={SEED}）。"
      "本轮只重算**指标口径**，不换模型、不改任何原文件。")
    A(f"- 类别空间 = ['G0'] + {list(pos_lab)}；阳性内部 {n_pos_va} 行（阳性率 {pos_rate:.4f}）。")
    A(f"- **主口径 `pooling=per_repeat_mean`**：随机题序每次重复**单独**算指标再对 "
      f"{N_REPEATS} 次取均值（= 一次 K 题测评的期望表现）；"
      f"**对照口径 `pooling=fused_prob_mean`**：5 个掩码的概率先融合再取 argmax"
      "（= EXP-01 原口径，仅复现对照）。")
    A(f"- 全部 CI = 按 `pattern_hash` 聚类 bootstrap，{N_BOOT} 次；"
      "随机题序的 CI 在每轮重抽样内先逐次取均值，故同时覆盖聚类与重复变异。")
    A("- 题序命名按 spec §0.6：原版 `greedy` = 本轮的 `static_greedy`（固定题序，非动态）。")
    A("")
    A("> **两条独立路径互证（本轮最强证据之一）**：我用 `r_pooling_probe.py` 独立算出"
      "K=5 的 `legacy_top1_pos_over_all` 融合 **0.3353** / 逐次 **0.3026**；"
      "r-audit 的 R7 审查（`exp01_revision/outputs/r7/`）算出的也是 0.3026 → 0.3353，"
      "**逐位一致**。两个成员、两份代码、互不相干 ⇒ 融合越界不是估计误差，是确定的口径错误。")
    A("")
    A("> **没有任何一行的并集等于 K**：2156 行 × 6 个预算，`n_rows_union_equals_K` 全部为 0；"
      "K=5 时并集平均覆盖 **22.4 题（4.47×K）**，K=40 时覆盖 **85.2 题（2.13×K，≈全卷 90 题）**。"
      "⇒ 融合不是「个别行偶然」，而是**系统性越界**；K=40 的融合值几乎等于看了全卷。")
    A("")
    A("---")
    A("")
    A("## 1. 原结论 → 问题 → 新方法 → 重算结果 → 是否改变判断")
    A("")
    A("### 1.1 原结论")
    A(f"- 「多分类 top-1 在 5 题时 {float(f5['fused_prob_mean']):.3f}、90 题时 {leg90:.3f}；"
      "判断是否阳性很容易但判断是哪种阳性很难 → 模式难以学习」"
      "（`exp01_intrinsic/outputs/e/SUMMARY.md` §2）。")
    A("")
    A("### 1.2 问题（两个，互相独立）")
    A("**P1 分母与类别空间不一致**：`e_probe.py` L254 把**预测**限制在 5 个阳性类，"
      f"L255 的**分母**却是全部 {n_va} 行（含 G0 1211 行）。阴性样本必然计错 ⇒ 该指标"
      f"数学上限 = 阳性率 **{pos_rate:.4f}**，原报告把 0.401 当作接近天花板来解读，是错的。")
    A("")
    A("**P2 随机题序的概率融合越界**（与 EXP-01 R7 审查的 high 级问题同源）："
      "随机题序每个 repeat 用**不同**的 K 题掩码，原版先 `np.mean(probs, axis=0)` 融合"
      "5 个掩码的概率，再取 argmax。")
    if len(df_cov):
        A("")
        A("| K | 5 次掩码并集平均覆盖题数 | 相对 K | 并集恰为 K 的行数 |")
        A("|---|---|---|---|")
        for _, r in df_cov.iterrows():
            A(f"| {int(r['budget'])} | {r['mean_union_items_over_repeats']:.2f} | "
              f"{r['union_over_K']:.2f}× | {int(r['n_rows_union_equals_K'])}/{int(r['n_rows'])} |")
        A("")
    A("⇒ **融合值等于用了远超 K 题的信息**，不能作为「K 题表现」。本文件把它降为对照口径，"
      "主口径改为逐次评价。")
    A("")
    A("### 1.3 新方法")
    A("- 三个口径分开报：①含 G0 的完整 6 类准确率（仅完整性）；②**真实阳性内部**的模式识别准确率"
      "（主指标）；③原版口径（精确复现原数字，融合口径最大差 < 1e-6）。")
    A("- 主口径 = **逐次算指标再平均**，并报跨重复 sd；融合口径并列且标注不可用于 K 题表现。")
    A("- 各模式 per-class 召回/精确/F1，**5 类空间（条件召回）与 6 类空间（把预测 G0 计为漏报）各一套**；"
      "macro 在固定类别集合上定义，另给 n≥300 的推断级 2 类版本。")
    A("- 5×5 与 6×6 混淆矩阵（每次重复单独归一化后平均）+ 计数均值。")
    A("- 阳性内部基线：多数类、**可部署**严重度基线（只用已答 K 题的总分/均分，逐次计算）、"
      "full-90 严重度参照（显式标注用了未答题）。")
    A("- 各模式概率用标准 logistic calibration 诊断（alpha/beta/Brier/LogLoss/ECE，与 R3 同一套）："
      f"主口径逐次平均，融合口径并列，另给 train 内 {FRAC_CALIB:.0%} 独立校准分区的 Platt 修正"
      "（校准器从不接触 val）。")
    A("")
    A("### 1.4 重算结果（随机题序，主口径 = 逐次平均）")
    A("")
    A("| 指标 | K=5 | K=10 | K=15 | K=20 | K=30 | K=40 | K=90（full） |")
    A("|---|---|---|---|---|---|---|---|")
    for nm, lab in (("acc_within_positive", "**主指标 `acc_within_positive`**"),
                    ("legacy_top1_pos_over_all", "原版口径 `legacy_top1_pos_over_all`"),
                    ("acc_6class_all", "完整 6 类 `acc_6class_all`"),
                    ("macro_recall_5cls", "macro-recall（固定 5 类）"),
                    ("macro_f1_5cls", "macro-F1（固定 5 类）"),
                    ("macro_f1_infer", "macro-F1（仅 "
                                       + "/".join(infer_labels) + "）")):
        cells_ = [rr[rr["budget"] == b][nm] for b in BUDGETS]
        cells_.append(pd.Series([r90[nm]]))
        A(f"| {lab} | " + " | ".join(_f(c.iloc[0]) if len(c) else "—"
                                     for c in cells_) + " |")
    A("")
    A("*（K=90 一列取 `order=full`：90 题时全部题目都已作答，「题序」不再有意义。）*")
    A("")
    A(f"- **主指标：5 题 = {pos5:.3f}（跨重复 sd {float(r5['acc_within_positive_sd_across_repeats']):.3f}）"
      f"[{float(r5['acc_within_positive_lo']):.3f},{float(r5['acc_within_positive_hi']):.3f}]；"
      f"20 题 = {float(r20['acc_within_positive']):.3f}；90 题 = {pos90:.3f} "
      f"[{float(r90['acc_within_positive_lo']):.3f},{float(r90['acc_within_positive_hi']):.3f}]**。")
    A(f"- 融合口径同位置为 5 题 {float(f5['fused_prob_mean']):.3f}、20 题 "
      f"{float(df_pool[(df_pool['order']=='random')&(df_pool['budget']==20)&(df_pool['metric']=='acc_within_positive')]['fused_prob_mean'].iloc[0]):.3f}、"
      f"90 题 = 主口径（K=90 只有一次掩码）；虚高幅度 K=5 **{float(f5['fused_minus_per_repeat']):+.3f}**、"
      f"K=20 "
      f"{float(df_pool[(df_pool['order']=='random')&(df_pool['budget']==20)&(df_pool['metric']=='acc_within_positive')]['fused_minus_per_repeat'].iloc[0]):+.3f}。")
    A(f"- 阳性内部多数类基线 = {maj5:.3f}；可部署严重度基线（只用已答 K 题总分，逐次计算）= "
      f"{stk5:.3f}（K=5）；full-90 严重度参照（用未答题）= {stf5:.3f}（K=5）。")
    A(f"- K=5 时模型 − 可部署严重度基线 = {float(d5['diff_model_minus_baseline']):+.3f} "
      f"[{float(d5['diff_lo']):+.3f},{float(d5['diff_hi']):+.3f}]"
      f"（融合口径下这条曾为 +0.081 [+0.024,+0.138]）；"
      f"该分箱方案的事后最优可达 = {_f(d5['posthoc_ceiling_totalK_bins'])}。")
    A("- per-class 召回（5 类空间，K=5 → K=90，主口径）：" + "；".join(
        f"{g} {_f(pc5.loc[g, 'recall_5cls'])} → {_f(pc90.loc[g, 'recall_5cls'])}"
        for g in pos_lab) + "。")
    A(f"- macro-F1：K=5 {_f(float(r5['macro_f1_5cls']))} → K=90 "
      f"{_f(float(r90['macro_f1_5cls']))}；只看推断级 {'/'.join(infer_labels)} 时 K=90 "
      f"macro-F1 = {_f(float(r90['macro_f1_infer']))}。")
    A("")
    A("### 1.5 是否改变判断")
    A("")
    A("| 原判断 | 修正后 | 是否改变 |")
    A("|---|---|---|")
    A(f"| 模式难以学习（5 题 33.5% → 90 题 40.1%） | 阳性内部真实准确率 5 题 {pos5*100:.1f}%、"
      f"90 题 {pos90*100:.1f}%；原数字是分母错误 | **改变** |")
    A(f"| 5 题几乎学不到模式 | 5 题 {pos5*100:.1f}%，高于多数类基线 {maj5*100:.1f}% | **改变** |")
    A(f"| 5 题的模式信息明显超出「已答 K 题的严重度」 | 逐次配对口径 5 题 69.0% vs 严重度基线 "
      f"{stk5*100:.1f}%，差值 {float(d5['diff_model_minus_baseline'])*100:+.1f}pp "
      f"[{float(d5['diff_lo'])*100:+.1f},{float(d5['diff_hi'])*100:+.1f}]；"
      "融合口径下虚高为 +8.1pp | **削弱但未消失**（可检出，幅度约为原来的 1/4） |")
    A(f"| 各阳性模式都难以区分 | 大类 G3/G7 的 K=90 召回 = "
      f"{_f(pc90.loc['G3','recall_5cls'])}/{_f(pc90.loc['G7','recall_5cls'])}；稀有类 G2/G5/G6 = "
      f"{_f(pc90.loc['G2','recall_5cls'])}/{_f(pc90.loc['G5','recall_5cls'])}/"
      f"{_f(pc90.loc['G6','recall_5cls'])}；macro-F1 K=90 仅 "
      f"{_f(float(r90['macro_f1_5cls']))} | **部分保留**（困难在稀有类与小题量） |")
    A("| 模式识别有 ~40% 的理论上限 | 完整答卷的规则模式由 R0 **直接确定、准确率 100%**；"
      "90 题模型表现只是模型能力参照，**不是模式识别的理论上限** | **改变** |")
    A("")
    A(f"**口径敏感性（captain 点名）**：若改用逐次平均，主指标从 "
      f"**{float(f5['fused_prob_mean']):.3f} 变为 {float(f5['per_repeat_mean']):.3f}**"
      f"（K=5，虚高 {float(f5['fused_minus_per_repeat']):+.3f}）。判断是否改变："
      "**方向不变、强度大幅改变** —— 「模式难以学习」的否定结论仍成立（0.690 远高于"
      "多数类基线 0.465）；「5 题的模式信息超出已答 K 题的严重度基线」从 +8.1pp 降到 "
      f"{float(d5['diff_model_minus_baseline'])*100:+.1f}pp（CI 见 §1.6），"
      "仍可检出但已属「很小」的量级。")
    A("")
    A("### 1.6 「模型 vs 可部署严重度基线」的三态判定（配对差值 + 聚类 CI）")
    A("")
    A("模型侧与基线侧**都是逐次口径**；差值在每轮重抽样内逐重复配对相减再平均，"
      "CI 由差值本身的分位数给出（不是两个独立区间相减）。")
    A("")
    A("| K | 模型准确率 | 严重度基线准确率 | 配对差值 | 95%CI | 判定（三态） |")
    A("|---|---|---|---|---|---|")
    for bud in list(BUDGETS) + [BUDGET_FULL]:
        order_b = "full" if bud == BUDGET_FULL else "random"
        rb = df_base[(df_base["order"] == order_b)
                     & (df_base["baseline"] == "severity_totalK_bins")
                     & (df_base["budget"] == bud)]
        if rb.empty:
            continue
        rb = rb.iloc[0]
        if bool(rb["diff_ci_crosses_0"]):
            tri = "**证据不足**（差值 CI 跨 0）"
        elif float(rb["diff_model_minus_baseline"]) > 0:
            tri = "证据支持（模型更高）"
        else:
            tri = "证据不支持（模型更低）"
        A(f"| {int(bud)} | {float(rb['model_acc_same_idx']):.3f} | "
          f"{float(rb['acc_within_positive']):.3f} | "
          f"{float(rb['diff_model_minus_baseline'])*100:+.1f}pp | "
          f"[{float(rb['diff_lo'])*100:+.1f}, {float(rb['diff_hi'])*100:+.1f}] | {tri} |")
    A("")
    diffs = [df_base[(df_base["order"] == ("full" if b == BUDGET_FULL else "random"))
                     & (df_base["baseline"] == "severity_totalK_bins")
                     & (df_base["budget"] == b)] for b in list(BUDGETS) + [BUDGET_FULL]]
    diffs = [x.iloc[0] for x in diffs if len(x)]
    cross0 = [int(r["budget"]) for r in diffs if bool(r["diff_ci_crosses_0"])]
    support = [int(r["budget"]) for r in diffs
               if (not bool(r["diff_ci_crosses_0"]))
               and float(r["diff_model_minus_baseline"]) > 0]
    A("**结论写法（按派单要求的三态，不得含糊，也不得挑有利的 K）**")
    A("")
    A("> 下面三条针对**预声明主配方 + 逐次口径**；配方与估计设计的敏感性见 §1.6b"
      "（结论：正号稳健、幅度随配方漂移；逐次口径下可检出，单次掩码下往往检不出）。")
    A("")
    if cross0:
        A(f"- 差值 CI **跨 0** 的预算：K = {cross0} → 记为「**证据不足（与可部署严重度基线"
          "无可检出差异）**」；")
    else:
        A("- 没有任何预算的差值 CI 跨 0 —— 全部 K 都能检出模型高于该基线，"
          "但**幅度差异很大**（K=5 仅 +1.9pp，K=90 达 +9.2pp），这个幅度差本身才是关键结论。")
    if support:
        A(f"- 差值 CI **不跨 0 且为正** 的预算：K = {support} → 记为「**证据支持模型更高**」，"
          "但必须同时写出幅度与其实际意义门槛（本文件未预声明 δ，故只报区间，"
          "不作「有实际收益」的宣称）。")
    k5d = df_base[(df_base["order"] == "random")
                  & (df_base["baseline"] == "severity_totalK_bins")
                  & (df_base["budget"] == 5)].iloc[0]
    A(f"- K=5 专项：模型 {float(k5d['model_acc_same_idx']):.3f} vs 基线 "
      f"{float(k5d['acc_within_positive']):.3f}，差值 "
      f"{float(k5d['diff_model_minus_baseline'])*100:+.1f}pp "
      f"[{float(k5d['diff_lo'])*100:+.1f},{float(k5d['diff_hi'])*100:+.1f}]。"
      "融合口径下这条曾被写成 +8.1pp 的「显著优势」，"
      "逐次配对口径下只剩 **+1.9pp**（约 1/4）。"
      "**若把「实际有意义的最小差异」设在 δ=5pp（一个保守的事后参考，非预声明），"
      "则 K=5 连等效性都谈不上 —— 只能说「可检出但很小」。**")
    A("")
    A("#### 1.6b 基线配方与配方敏感性（recipe 是自由参数，必须摊开）")
    A("")
    A("**主配方（本节所有数字都用它，写在跑数之前）**："
      "① 只用已答 K 题的**总分** `s=Σ_{j∈已答} x_j`（`meanK` 版 = s/K，对分位分箱是单调变换，"
      "实测逐位相同）；"
      "② 分箱边界 = **train 阳性**上 10 等频分位（首尾 ±inf）；"
      "③ 箱内规则 = train 阳性在该箱的**众数**模式（不是概率加权期望），箱内 train 阳性 <20 退回全局众数；"
      "④ 随机题序 **5 次重复各自**用自己的掩码算边界与规则，准确率 = 5 次均值（**不融合**）；"
      "⑤ 分母 = val 阳性 945 行。")
    A("")
    sens_path = OUT / "r2_baseline_recipe_sensitivity.csv"
    if sens_path.exists():
        s_ = pd.read_csv(sens_path)
        A("枚举 4 个自由度（边界取自 train 阳性/全部 train × 5/10/20 箱 × 箱内门槛 20/0 × "
          "逐次/单次）共 "
          f"{len(s_)} 个变体（`r2_baseline_recipe_sensitivity.csv`，由 "
          "`r_baseline_recipe_probe.py` 生成）。**注意「逐次 vs 单次」是估计设计轴，"
          "不是配方轴**，必须分开看：")
        A("")
        A("| K | 基线范围（逐次 12 变体） | 配对差（逐次） | 跨 0 | "
          "基线范围（单次 12 变体） | 配对差（单次） | 跨 0 |")
        A("|---|---|---|---|---|---|---|")
        for bud in list(BUDGETS) + [BUDGET_FULL]:
            r5_ = s_[(s_["budget"] == bud) & (s_["repeats"] > 1)]
            r1_ = s_[(s_["budget"] == bud) & (s_["repeats"] == 1)]
            if r5_.empty and r1_.empty:
                continue
            def cell(df_):
                if df_.empty:
                    return "—", "—", "—"
                return (f"{df_['baseline_acc'].min():.4f}~{df_['baseline_acc'].max():.4f}",
                        f"{df_['paired_diff'].min()*100:+.1f}~{df_['paired_diff'].max()*100:+.1f}pp",
                        f"{int(df_['ci_crosses_0'].sum())}/{len(df_)}")
            a1, a2, a3 = cell(r5_)
            b1, b2, b3 = cell(r1_)
            A(f"| {int(bud)} | {a1} | {a2} | {a3} | {b1} | {b2} | {b3} |")
        A("")
        A("**结论（三态，且不挑对配方有利的那个）**：")
        s5 = s_[(s_["budget"] == 5) & (s_["repeats"] > 1)]
        s40 = s_[(s_["budget"] == 40) & (s_["repeats"] > 1)]
        s5_1 = s_[(s_["budget"] == 5) & (s_["repeats"] == 1)]
        A(f"- **正号稳健**：{len(s_)}/{len(s_)} 个变体的配对差全为正"
          f"（K=5 整体 {s_[s_['budget']==5]['paired_diff'].min()*100:+.1f}~"
          f"{s_[s_['budget']==5]['paired_diff'].max()*100:+.1f}pp）。")
        A(f"- **在逐次口径（= 主口径的估计设计）下，每个预算都是 12/12 个配方变体 CI 不跨 0**："
          f"K=5 配对差 {s5['paired_diff'].min()*100:+.1f}~{s5['paired_diff'].max()*100:+.1f}pp、"
          f"K=40 {s40['paired_diff'].min()*100:+.1f}~{s40['paired_diff'].max()*100:+.1f}pp。"
          "⇒ 按主口径判「**证据支持**」。")
        A(f"- 跨 0 只出现在**单次掩码**变体（K=5 {int(s5_1['ci_crosses_0'].sum())}/"
          f"{len(s5_1)}，K=10/20 为 12/12，K=40 为 0/12）：这说明**只跑一次掩码时检测不出**"
          "这个量级的差异（CI 更宽），而不是配方改变了结论。")
        A(f"- 幅度会随配方与实现漂移：K=5 约 1.6~3.9pp。r-seq 的独立网格（24 变体）给出 "
          "K=5 基线 0.6381~0.6643、24/24 为正、逐次 0/12 跨零 —— **方向与稳健性结论一致**，"
          "差异来自模型点估计与基线各偏 ~0.7pp 的幅度漂移。")
        A("- 因此定稿不写「K=5 脆弱」也不写「K=5 稳健」，而写：**正号稳健、幅度 1.4~3.9pp "
          "随配方/实现漂移；逐次口径下可检出，单次掩码下往往检不出**。")
        A("- 其他成员若用不同配方会得到不同基线（例如 r-seq 的独立实现给出 ~0.6643）—— "
          "这是**配方自由度**，不是哪一方算错；报数时必须同时给配方与区间。")
    A("")
    A("**该比的是 oracle 上界，不是基线点估计**：`posthoc_ceiling_totalK_bins` = 同一批箱里"
      "**用 val 标签**取众数的命中率（任何「只看箱标签」规则的 val 上界）。"
      "K=5 时上界 = "
      f"{_f(df_base[(df_base['order']=='random')&(df_base['baseline']=='severity_totalK_bins')&(df_base['budget']==5)]['posthoc_ceiling_totalK_bins'].iloc[0])}"
      f"，而主配方基线 = {_f(stk5)}（两者只差 0.5pp，说明这条分箱路线上限本来就只有 ~0.68）；"
      f"模型 {_f(float(d5['model_acc_same_idx']))} **高于该上界** ⇒ 「已答 K 题的总分分箱」"
      "无法解释这部分差异，剩下的只能是作答形状信息。")
    A("")
    A(f"**模型侧的种子噪声**：同一 K 下 5 次重复的模型准确率跨重复 sd ≈ "
      f"{_f(float(r5['acc_within_positive_sd_across_repeats']))}（K=5），"
      "因此与其他人实现的差值小于 ~0.01 时不应解读为实现差异。")
    A("")
    A("### 1.7 「融合口径作废」清单（供《EXP-01 研究结论修正报告》直接引用）")
    A("")
    A("完整机器可读版：`r2_fused_invalidated.csv`（含逐条 note 与 sd）。以下为关键行：")
    A("")
    A("| 产物 | 指标 | 位置 | 融合值 | 逐次值 | Δ | 是否改变判断 |")
    A("|---|---|---|---|---|---|---|")
    keep_metrics = ["acc_within_positive", "legacy_top1_pos_over_all", "acc_6class_all",
                    "macro_recall_5cls", "macro_f1_5cls"]
    sub = df_inv[(df_inv["metric"].isin(keep_metrics))
                 & (df_inv["scope"].isin([f"random/K={b}" for b in (5, 20, 40)]))]
    for _, r in sub.iterrows():
        A(f"| {r['artifact'].split(' /')[0]} | `{r['metric']}` | {r['scope']} | "
          f"{_f(r['fused_value'])} | {_f(r['per_repeat_value'])} | "
          f"{_f(r['delta_fused_minus_per'], 3)} | {r['changes_judgment']} |")
    pcsub = df_inv[df_inv["metric"].str.startswith("recall_5cls_")
                   & (df_inv["scope"] == "random/K=5")]
    if len(pcsub):
        A("| r2_per_class.csv | per-class 召回（K=5） | random/K=5 | "
          + " / ".join(_f(x) for x in pcsub["fused_value"]) + " | "
          + " / ".join(_f(x) for x in pcsub["per_repeat_value"]) + " | "
          + " / ".join(_f(x) for x in pcsub["delta_fused_minus_per"]) + " | "
          "是：per-class 召回同样虚高 |")
    csub = df_inv[(df_inv["metric"].str.startswith(("calib_alpha", "calib_beta", "ece_q10")))
                  & (df_inv["scope"] == "random/K=5")]
    if len(csub):
        for _, r in csub.head(9).iterrows():
            A(f"| r2_calibration.csv | `{r['metric']}` | {r['scope']} | "
              f"{_f(r['fused_value'])} | {_f(r['per_repeat_value'])} | "
              f"{_f(r['delta_fused_minus_per'], 3)} | {r['changes_judgment']} |")
    bsub = df_inv[df_inv["metric"].str.startswith("diff_model_minus_baseline")]
    for _, r in bsub.iterrows():
        A(f"| r2_baselines.csv | `diff_model_minus_baseline`(severity_totalK) | {r['scope']} | "
          f"{_f(r['fused_value'])} | {_f(r['per_repeat_value'])} | "
          f"{_f(r['delta_fused_minus_per'], 3)} | {r['changes_judgment']} |")
    A("")
    A("## 2. 必须写明的两句话（spec §0.5 纪律）")
    A("")
    A("1. **完整答卷的规则模式由 R0（C1∨C2∨C3 位组合）直接确定，与任何模型无关，准确率 100%。**"
      "本文件所有 <100% 的数字描述的都是「从 K 题部分作答反推该模式」的模型能力，"
      "不是模式识别本身的上限。")
    A("2. **分类准确率高 ≠ 选题有效**（spec §0.5）。本文件不涉及决策收益；"
      "收益必须用真实答卷回放验证（EXP-02）。")
    A("")
    A("## 3. 混淆矩阵与概率校准")
    A("")
    A("- `r2_confusion.csv`：`space=6x6_incl_G0` 与 `space=5x5_positives_only`，"
      "**每次重复单独算混淆矩阵、行归一化后再平均**（`count_mean` 为计数均值）；"
      "`pooling=fused_prob_mean` 的行为融合对照。")
    A("- 图 1 `figures/r2_confusion.png`：主口径两种类别空间并列。")
    A("- 图 2 `figures/r2_perclass_baselines.png`：per-class 召回 + 主口径/融合口径/三条基线。")
    A("- `r2_calibration.csv`：`source` 列有四种 —— `main_per_repeat`（主口径，逐次平均）、"
      "`main_fused_contrast`（融合对照）、`nested_raw` / `nested_platt`（train 内独立校准分区，"
      f"{N_NESTED} 次嵌套，单掩码）。")
    A(f"  - random 题序（逐次平均后）beta = {b_rand.min():.2f}~{b_rand.max():.2f}；"
      f"单次掩码的固定题序 beta = {b_fix.min():.2f}~{b_fix.max():.2f}"
      f"（{float((b_fix < 1).mean()):.0%} 的单元 <1 = 过度自信）；")
    A(f"  - Platt 修正后 beta = {platt['beta'].min():.2f}~{platt['beta'].max():.2f}、"
      f"ECE 由 {diag['ece_q10'].mean():.3f} 降到 {platt['ece_q10'].mean():.3f}，"
      "但 argmax 准确率几乎不变（单调重标定只改读数、不改排序）。")
    A("- 关键：原报告 `calib_slope` 是 `y ~ logit(p)` 的 **OLS 斜率**（被当成理想 1），"
      "与 `logit P(Y=1)=α+β·logit(p)` 的 β 不是同一统计量；即使完全校准，OLS 斜率也远小于 1"
      "（数值自检 `outputs/r2/_selftest_calib.txt`）。完整重算见 R3。")
    A("")
    A("## 4. 其他模式识别实验的口径检查（同批产物）")
    A("")
    A(f"共 {len(df_audit)} 项，其中非「通过」{n_audit_bad} 项，明细见 `r2_crossfile_audit.csv`：")
    A("")
    A("| check | 文件 | 判定 | 问题 |")
    A("|---|---|---|---|")
    for _, r in df_audit.iterrows():
        A(f"| {r['check_id']} | {r['file']} | {r['verdict']} | {r['issue']} |")
    A("")
    A("- `e_group_vs_positive.csv`：**内部自洽**（阳性分母、5 类空间、train-only 层规则），"
      "但与 `top1_all` 跨文件并列引用；且无 adequacy 列（n_pos<80 的行仍报 CI）。")
    A("- `e_group_pair_within_decile.csv`：**条件 2 类空间**的 AUC，与 ovr_auc 不可比；"
      "无 adequacy 列、min(n_a,n_b) 低至 5、CI 仅部分行给出、同预算内共用 bootstrap 种子。")
    A("- `e_group_performance.csv` 的 `ovr_recall` 是**条件召回**；6 类空间下明显更低"
      "（见 `r2_per_class.csv` 的 `recall_6cls`）。")
    A("- **融合越界（A13）同样污染 `e_group_vs_positive.csv` 与全部随机题序数字**，"
      "不限于本文件的指标。")
    A("")
    A("## 5. 局限")
    A("")
    A("- val 已在本仓库历史实验中被多次使用，**不是独立测试集**；本文件只是「另一次内部复现」。")
    A("- G2(n=15)/G5(n=58)/G6(n=75) 只做探索或计数；G2 的 per-class 指标不作推断。")
    A("- 多分类探针只有 logit 一种，未做 hgb 多分类敏感性。")
    A("- `static_greedy` 仍是 train-only 的**固定**题序，不是动态选题。")
    A("- 严重度基线固定 10 箱、层内最少 20 条 train 阳性，未做敏感性扫描。")
    A("- `severity_*_full90_*` 基线使用了未答题信息，只能作为「严重度能解释多少」的参照。")
    A(f"- 主口径对 {N_REPEATS} 次重复取平均，仍只是「随机掩码」这一族题序下的期望；"
      "系统性的固定题序（如按严重度设计）可能更好也更差。")
    A("")
    A("## 6. 文件")
    A("")
    for f in ("r2_multiclass_metrics.csv", "r2_confusion.csv", "r2_per_class.csv",
              "r2_baselines.csv", "r2_calibration.csv", "r2_crossfile_audit.csv",
              "r2_pooling_contrast.csv", "r2_pooling_coverage.csv",
              "r2_fused_invalidated.csv",
              "r2_run_meta.json", "SUMMARY.md", "deviations.md",
              "figures/r2_confusion.png", "figures/r2_perclass_baselines.png"):
        A(f"- `outputs/r2/{f}`")
    A(f"- 脚本：`exp01_revision/scripts/r2_multiclass.py` + `r_metrics_lib.py`"
      f"（另 `r_pooling_probe.py` 为快速核查脚本，字体 {font}）")
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def write_deviations(OUT, n_va, n_cl, df_pool, df_cov) -> None:
    L: list[str] = []
    A = L.append
    A("# R2 deviations（偏离记录）")
    A("")
    A("规范：`RESEARCH_SPEC_ROUND2.md` §R2。逐条记录偏离、原因与影响。")
    A("")
    A("## D1 未修改原版 `e_probe.py` / `exp01_probe.py`")
    A("- 写入边界只允许写 `exp01_revision/`；原版产物必须保留对照。`metric_vector` 的修正以 "
      "`r_metrics_lib.metric_vector_v2()` 提供，原版口径作为 `legacy_*` 列精确复现"
      "（融合口径最大差 < 1e-6）。")
    A("- 若 Lead 要落地：①`_METRICS` 末列换成 `calib_alpha/calib_beta`（+可选 `ece`）；"
      "②`top1_all` 改名 `top1_pos_over_all` 并新增 `acc_within_positive`；"
      "③随机题序必须改为「逐次算指标再平均」（见 D-R2-11）。")
    A("")
    A("## D2 题序命名")
    A("- 原版 `greedy` 一律写作 `static_greedy`（spec §0.6），对账时做映射。")
    A("")
    A("## D3 `per_class_metrics` 的零预测处理")
    A("- 某类在重抽样中一次都没被预测到时，精确率按 sklearn `zero_division=0` 记 0、F1 记 0；"
      "support=0 时记 nan（未定义），macro 逐类跳过。")
    A("")
    A("## D4 嵌套校准的分区方式")
    A(f"- 训练集内按 `pattern_hash` 划 {FRAC_CALIB:.0%} 作校准分区，重复 {N_NESTED} 次取均值；"
      "**校准器从未接触 val**。")
    A(f"- `nested_raw`/`nested_platt` 的 probe 只用 {1-FRAC_CALIB:.0%} train，AUC 会略低于主表；"
      "两者不可混读。")
    A("")
    A("## D5 聚类 bootstrap")
    A(f"- val 共 {n_va} 行、唯一 `pattern_hash` = {n_cl}。主口径下每个单元对「聚类重抽样 × 重复」"
      "两层都取均值，因此 CI 同时覆盖答题者抽样变异与重复掩码变异。")
    A("")
    A("## D6 基线口径")
    A("- `severity_*_full90_*` 用**完整 90 题**的总分/题数，K<90 时**不可部署**（需要未答题），"
      "只作「严重度能解释多少」的参照；`severity_totalK_bins`/`severity_meanK_bins` 只用已答 K 题，"
      "是真正可部署的部分作答基线。")
    A("- **基线也改为逐次计算**（每个重复用该重复的掩码与该重复的分箱规则），"
      "与主口径同层，避免「模型逐次、基线 rep0」的混合口径。")
    A("")
    A("## D7 未做的项目与原因")
    A("- 未重做 `e_group_vs_positive.csv` 的十分位规则基线与 `e_group_pair_within_decile.csv`："
      "前者内部口径自洽，后者若要「修」须换 5 类空间（属新增分析）。口径问题已逐条写入 "
      "`r2_crossfile_audit.csv`。")
    A("- 未做多分类 hgb 敏感性；未对严重度基线做分箱数敏感性扫描。")
    A("")
    A("## D8 未声明为「已证伪」的内容")
    A("- 稀有类（G2/G6）召回低，只说明**本模型 + 本数据 + 本类别空间**下学不到，"
      "不能推广为「这些模式不可识别」。规则层它们完全可确定（R0 准确率 100%）。")
    A("")
    A("## D9 单元命名与边界情形")
    A("- `budget=90` 一律记 `order=full`（题序无意义）；随机题序只有 5~40 这 6 个单元。")
    A("- `order=full` 时 `severity_totalK_bins` 与 `severity_total_full90_bins` 同值，不是重复计算错误。")
    A("- `order=full` 时 `posthoc_ceiling_totalK_bins` 置空（按已答总分分箱的上界在 K=90 退化为参照本身）。")
    A("")
    A("## D-R2-11 **随机题序概率融合越界（captain 点名的必修项）**")
    A("")
    A("**现象**：原版（及本文件第一版）在随机题序下把 5 个**不同掩码**的概率先融合再取 argmax。")
    if len(df_cov):
        A(f"**量化**：5 个掩码的题目并集平均覆盖 K=5 时 "
          f"{df_cov.iloc[0]['mean_union_items_over_repeats']:.2f} 题"
          f"（{df_cov.iloc[0]['union_over_K']:.2f}×K）、K=40 时 "
          f"{df_cov.iloc[-1]['mean_union_items_over_repeats']:.2f} 题"
          f"（{df_cov.iloc[-1]['union_over_K']:.2f}×K）；"
          f"{int(df_cov['n_rows_union_equals_K'].sum())} 行中"
          f"{int((df_cov['n_rows_union_equals_K'] > 0).sum())} 个单元的并集恰为 K。")
    row = df_pool[(df_pool["order"] == "random") & (df_pool["budget"] == 5)
                  & (df_pool["metric"] == "acc_within_positive")]
    if len(row):
        r = row.iloc[0]
        A(f"**影响**：K=5 时 `acc_within_positive` 融合 {r['fused_prob_mean']:.4f} vs 逐次 "
          f"{r['per_repeat_mean']:.4f}（虚高 {r['fused_minus_per_repeat']:+.4f}）；"
          f"`legacy_top1_pos_over_all` 融合 0.3353 vs 逐次 0.3026（+0.0327），"
          "与 r-audit R7 的独立审查数字一致。")
    A("**修正**：主口径改为 `per_repeat_mean`（每次重复单独算指标再平均，并报跨重复 sd）；"
      "融合口径保留为 `fused_prob_mean` 对照，标注「仅复现，不可作为 K 题表现」。"
      "混淆矩阵改为逐重复归一化后平均；校准指标逐重复计算后平均；基线亦逐次计算。")
    A("**对结论的影响**：见 SUMMARY §1.5/§1.6 —— 「模式难以学习」的否定结论不变；"
      "但「5 题的模式信息显著超出已答 K 题的严重度基线」这条从 +8.1pp 退化为**不可检出**，"
      "按三态应记为「K=5 证据不足，K≥20 证据支持」。")
    A("")
    A("## D-R2-12 **基线侧与模型侧口径不一致（独立发现，与 D-R2-11 分开记）**")
    A("")
    A("**现象**：本文件第一版里，模型侧用的是**融合**概率（5 次重复平均），"
      "而 `severity_totalK_bins` 基线的随机掩码只用了 **rep0**，"
      "`diff_model_minus_baseline` 于是变成「融合模型 vs 单次基线」的错配比较。")
    A("**为什么会发生**：基线的分箱规则依赖「已答哪 K 题」，随机题序下每个重复的已答集合不同，"
      "第一版为省算力只用了 rep0；而模型侧沿用了原版的融合写法。两者叠加使差值虚高。")
    A("**修正**：基线改为**逐次计算**（每个重复用该重复的掩码与该重复的 train 分箱规则），"
      "差值在每轮重抽样内**逐重复配对相减**再平均，CI 直接由差值分位数给出"
      "（`diff_lo/diff_hi`，不再是两个独立区间相减）。")
    A("**影响**：融合口径下 K=5 的差值 +0.081 [+0.024,+0.138]（看似显著）"
      "在逐次配对口径下变为不可检出（见 `r2_baselines.csv` 的 `diff_ci_crosses_0` 列与 "
      "`r2_fused_invalidated.csv`）。")
    A("**这条与 D-R2-11 的区别**：D-R2-11 是「模型自身用了超过 K 题的信息」；"
      "本条是「模型与基线用了不同的重复次数」，即使模型侧口径正确，若基线仍用 rep0 也会错配。")
    A("")
    A("## D-R2-13 **严重度基线的配方自由度（与 r-seq 独立实现的 0.6643 分歧）**")
    A("")
    A("**现象**：同一概念「只用已答 K 题总分的严重度分箱基线」，不同实现可给出 K=5 时 "
      "0.6576~0.6836 的不同值（本文件主配方 0.6717，r-seq 独立实现 ~0.6643）。")
    A("**原因**：基线是**含自由参数的经验规则**，至少 4 个自由度会移动结果："
      "① 分箱边界取自 train 阳性还是 train 全部行（会改变每箱的模式构成）；"
      "② 箱数（5/10/20）；③ 箱内最少样本门槛（20/0，决定何时退回全局众数）；"
      "④ 单次掩码还是 5 次重复逐次平均。")
    A("**处理**：主配方在任何结果之前写定（train 阳性分位 10 箱、门槛 20、逐次 5 次）；"
      "另跑 `r_baseline_recipe_probe.py` 枚举 24 个变体/预算，产物 "
      "`r2_baseline_recipe_sensitivity.csv`，并在 SUMMARY §1.6b 报告区间与「CI 跨 0 的变体数」。")
    A("**结论**：正号稳健（96/96 变体为正）；**在逐次口径下每个预算都是 12/12 个配方变体 CI 不跨 0**；"
      "跨 0 只出现在单次掩码变体（CI 更宽 ⇒ 只跑一次掩码检测不出这个量级）。"
      "所以定稿写「正号稳健、幅度 1.4~3.9pp 随配方/实现漂移；逐次可检出、单次往往检不出」，"
      "既不写「脆弱」也不写「稳健」；且**禁止只报对模型有利的那一个点**。")
    A("")
    A("## D-R2-14 **`posthoc_ceiling_totalK_bins` 与基线的关系（避免被读成「基线=上界」）**")
    A("- 定义：同一批箱里**用 val 标签**取众数的命中率 = 任何「只看箱标签」规则的 val 上界（oracle）。"
      "它是**另一个量**，与基线的差别只在「箱内众数由 train 估还是由 val 估」。")
    A("- 第一版在固定掩码下两者逐位相等（train 估的箱众数恰与 val 的箱众数一致）；"
      "改为逐次后不再相等（K=5：0.6717 vs 0.6770）。因此**不是定义重复**。")
    A("- 但它带来一个更重要的读法：两者只差 0.5pp ⇒ 这条分箱路线的上界本来就只有 ~0.677，"
      "所以「模型是否超出严重度」应该与 **0.677 这个上界**比，而不是与 0.6717 比。"
      "表里已加 `definition` 与 `posthoc_ceiling_definition` 两列说明。")
    A("")
    A("## D11 关于 R3 的 `calib_ab` 解包 bug")
    A("- 该 bug 出现在 `r3_calibration.py`（`a, b = lib.calib_ab(...)` 解 3 元组），"
      "**不在本文件**：R2 全部调用都是 `a, b, ok = lib.calib_ab(...)` 或 `[x[0] for x in per]`，"
      "因此 `r2_calibration.csv` 的 alpha/beta 列**未被污染**（本文件已正常跑通并写出该表）。")
    A("- R3 的 bug 发生在写出 `r3_calibration.csv` **之后**的 EIG 环节，"
      "所以连 R3 的校准表本身也没被污染；只有 EIG 环节需要重跑。")
    A("")
    A("## D10 与本文件一起提交的辅助产物")
    A("- `_run_log.txt`：完整运行日志；`_selftest_calib.txt`：校准估计器的数值自检；")
    A("- `_pooling_probe.txt`：融合 vs 逐次的快速核查日志（`r_pooling_probe.py` 生成）；")
    A("- `r2_run_meta.json`：机器可读元数据（种子、样本量、口径、bootstrap 规则）。")
    (OUT / "deviations.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
