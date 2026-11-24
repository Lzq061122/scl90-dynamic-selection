"""R7 附带检查：融合缺陷的**影响面**（rs2 / R2 修正结果是否被污染）。

背景
----
`e_probe.py` 把 5 次随机掩码的多分类概率先 `np.mean(..., axis=0)` 再算指标（R7-1a/1b），
而 `exp01_revision/scripts/r2_multiclass.py:226` 有同一行逻辑：

    Pbar[(order, k)] = np.mean(plist, axis=0)

若成立，则 EXP-01-R2 的"修正后核心数字"（阳性内部模式识别准确率、per-class 召回、
混淆矩阵、模式概率校准、与严重度基线的差值）同样建立在"用了超过 K 题的信息"之上。
本脚本用**同种子同口径**复算两件事：

1. 复现 `r2_multiclass_metrics.csv` 的融合值（证明我的重算与产物同源）；
2. 给出「逐次测评取均值」与「概率先融合」两套结果的全部差值。

不做任何修改：只读 `r2_multiclass.py` 的口径（题序、探针、掩码种子）并重跑该片段。

运行：
    cd exp01_revision/scripts
    $env:PYTHONIOENCODING="utf-8"
    python r7_fusion_surface.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import r_metrics_lib as lib                     # noqa: E402  (r-metrics 的口径库，只读复用)
from r_metrics_lib import config, data, pr      # noqa: E402

import r5_common as R                           # noqa: E402  (只为了落盘工具)

OUT = R.OUT_R7
SEED = lib.SEED                                 # 20261124（与 e_probe / r2 一致）
BUDGETS = tuple(config.DISTRACTOR_POOL)
BUDGET_FULL = 90
N_REPEATS = config.N_PROBE_REPEATS
POS = lib.POS_GROUPS
ORDERS = ("random", "fixed_high_value", "static_greedy")
R2_METRICS = OUT.parent / "r2" / "r2_multiclass_metrics.csv"
R2_PERCLASS = OUT.parent / "r2" / "r2_per_class.csv"


def log(m: str) -> None:
    print(m, flush=True)


def label_from(P, classes, cols=None):
    if cols is None:
        return classes[np.argmax(P, axis=1)]
    cols = np.asarray(cols)
    return classes[cols[np.argmax(P[:, cols], axis=1)]]


def metric_vector(P, g_va, classes, pos_cols, pos_lab):
    """与 r2.make_main_stat / make_perclass_stat 完全同口径的指标（不含 bootstrap）。"""
    pred6 = label_from(P, classes)
    pred5 = label_from(P, classes, pos_cols)
    is_pos = g_va != "G0"
    pc5 = lib.per_class_metrics(g_va[is_pos], pred5[is_pos], pos_lab)
    out = {
        "acc_6class_all": float(np.mean(pred6 == g_va)),
        "legacy_top1_pos_over_all": float(np.mean(pred5 == g_va)),
        "acc_within_positive": float(np.mean(pred5[is_pos] == g_va[is_pos])),
        "macro_recall_5cls": float(lib.macro_over(pc5, "recall")),
        "macro_f1_5cls": float(lib.macro_over(pc5, "f1")),
    }
    for j, g in enumerate(pos_lab):
        m = g_va == g
        out[f"recall_5cls_{g}"] = float(np.mean(pred5[m] == g)) if m.any() else np.nan
        out[f"precision_5cls_{g}"] = float(pc5["precision"].to_numpy(float)[j])
        out[f"f1_5cls_{g}"] = float(pc5["f1"].to_numpy(float)[j])
    return out, pred5, pred6


def main() -> int:
    R.ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log("=" * 78)
    log("R7 附带：融合缺陷影响面（EXP-01-R2 是否同样受影响）")
    log("=" * 78)

    ds = data.get_dataset(config.SPLIT_SEED)
    tr, va = ds.idx(split="train"), ds.idx(split="val")
    X_tr, y_tr = ds.X[tr], ds.y[tr]
    X_va = ds.X[va]
    g_tr, g_va = ds.group_name[tr], ds.group_name[va]
    n_va = len(va)
    log(f"train={len(tr)} val={n_va} 阳性={int((g_va != 'G0').sum())}")

    # --- 题序（与 r2_multiclass.py:177-191 逐行同口径） ---
    item_auc = np.array([pr.auc_fast(X_tr[:, j].astype(float), y_tr)
                         for j in range(pr.N_ITEMS)])
    strength = np.where(np.isnan(item_auc), 0.5, np.maximum(item_auc, 1 - item_auc))
    hv_order = [int(j) for j in np.argsort(-strength, kind="stable")]
    if str(config.P3C_SRC) not in sys.path:
        sys.path.insert(0, str(config.P3C_SRC))
    from p3c.orders import greedy_order  # noqa: E402
    gr_items, _ = greedy_order(X_tr, y_tr, k_max=max(BUDGETS), seed=config.SPLIT_SEED)
    gre_order = [int(i - 1) for i in gr_items]

    # --- 多分类探针（r2_multiclass.py:195） ---
    mprobe = pr.fit_multi_probe(X_tr, g_tr, SEED)
    classes = np.asarray(mprobe.classes)
    pos_cols = [int(i) for i, c in enumerate(classes) if c in POS]
    pos_lab = tuple(str(classes[i]) for i in pos_cols)
    log(f"探针类别 {list(classes)}；阳性类 {pos_lab}")

    def val_keep(order, k, rep=0):
        if order == "full":
            return np.ones((n_va, pr.N_ITEMS), dtype=bool)
        if order == "fixed_high_value":
            return pr.keep_prefix(hv_order, k, n_va)
        if order == "static_greedy":
            return pr.keep_prefix(gre_order, k, n_va)
        return pr.keep_random(k, n_va, np.random.default_rng(SEED + 1000 * rep + k))

    cells = [(o, k) for o in ORDERS for k in BUDGETS] + [("full", BUDGET_FULL)]
    rows, union_rows = [], []
    for order, k in cells:
        reps = range(N_REPEATS) if order == "random" else range(1)
        keeps = [val_keep(order, k, r) for r in reps]
        P_list = [mprobe.predict_proba(pr.build_state(X_va, kp, check=False)) for kp in keeps]
        fused = np.mean(P_list, axis=0)                       # r2 的实际写法
        mv_fused, pred5_f, pred6_f = metric_vector(fused, g_va, classes, pos_cols, pos_lab)
        mvs = [metric_vector(P, g_va, classes, pos_cols, pos_lab)[0] for P in P_list]
        names = list(mv_fused)
        for nm in names:
            vals = np.array([m[nm] for m in mvs], dtype=float)
            rows.append({
                "order": order, "budget": k, "metric": nm,
                "n_repeats": len(P_list),
                "fused": mv_fused[nm],
                "per_repeat_mean": float(np.nanmean(vals)),
                "per_repeat_min": float(np.nanmin(vals)),
                "per_repeat_max": float(np.nanmax(vals)),
                "single_mask_rep0": float(vals[0]),
                "delta_fused_minus_per_repeat": mv_fused[nm] - float(np.nanmean(vals)),
            })
        if order == "random":
            U = np.any(np.stack(keeps), axis=0).sum(axis=1)
            union_rows.append({"order": order, "budget": k, "n_repeats": len(keeps),
                               "union_mean": float(U.mean()), "union_median": float(np.median(U)),
                               "union_min": int(U.min()), "union_max": int(U.max()),
                               "ratio_vs_k": float(U.mean() / k),
                               "frac_rows_union_gt_k": float((U > k).mean())})
    df = pd.DataFrame(rows)
    R.write_csv(df, OUT / "r7_fusion_r2_surface.csv")
    dfu = pd.DataFrame(union_rows)
    R.write_csv(dfu, OUT / "r7_fusion_r2_union.csv")

    # --- 与 r2 产物对账（证明同源） ---
    ver = {"checked": 0, "max_abs_diff": None, "detail": []}
    if R2_METRICS.exists():
        src = pd.read_csv(R2_METRICS, encoding="utf-8")
        mx = 0.0
        for _, r in src.iterrows():
            hit = df[(df["order"] == r["order"]) & (df["budget"] == r["budget"])
                     & (df["metric"] == "acc_within_positive")]
            if hit.empty:
                continue
            d = abs(float(hit["fused"].iloc[0]) - float(r["acc_within_positive"]))
            mx = max(mx, d)
            ver["checked"] += 1
        ver["max_abs_diff"] = float(mx)
        ver["metric"] = "acc_within_positive（融合口径）"
    ver["passed"] = bool(ver["max_abs_diff"] is not None and ver["max_abs_diff"] < 1e-9)
    log(f"对账：与 r2_multiclass_metrics.csv 的 acc_within_positive 最大差 "
        f"{ver['max_abs_diff']:.2e}（{ver['checked']} 个单元）→ passed={ver['passed']}")

    # --- 汇总：只挑汇报里会被引用的核心指标 ---
    key = ["acc_within_positive", "acc_6class_all", "macro_recall_5cls", "macro_f1_5cls"]
    sub = df[df["metric"].isin(key) & (df["order"] == "random")].pivot_table(
        index="budget", columns="metric",
        values=["fused", "per_repeat_mean", "delta_fused_minus_per_repeat"])
    log("\nrandom 题序：融合 vs 逐次均值（r2 三项核心指标）")
    log(sub.round(4).to_string())

    summary = {
        "note": "只读复算 r2_multiclass.py 的口径；不修改 r-metrics 的任何文件",
        "seed": int(SEED), "n_repeats": int(N_REPEATS),
        "reconcile": ver,
        "fusion_pattern_sites": [
            {"file": "exp01_intrinsic/scripts/e_probe.py", "line": 254,
             "code": "P = np.mean([p[idx] for p in plist], axis=0)",
             "affects": "e_group_performance.csv（ovr AUC / top1_all / recall / macro_recall）",
             "kind": "缺陷（掩码融合）"},
            {"file": "exp01_intrinsic/scripts/e_probe.py", "line": 332,
             "code": "P = np.mean(probs[(order, k)], axis=0)",
             "affects": "e_group_vs_positive.csv（模型 top-1 / 宏观召回 / 增量）",
             "kind": "缺陷（掩码融合）"},
            {"file": "exp01_intrinsic/scripts/e_probe.py", "line": 339,
             "code": "s_va = np.mean(preds[(order, k, 'logit')], axis=0)",
             "affects": "e_group_vs_positive.csv 的 p_pos 控制分数（分层与基线同受影响）",
             "kind": "缺陷（掩码融合）"},
            {"file": "exp01_intrinsic/scripts/e_probe.py", "line": 424,
             "code": "P = np.mean(probs[(order, k)], axis=0)",
             "affects": "e_group_pair_within_decile.csv（层内两两可分性 AUC）",
             "kind": "缺陷（掩码融合）"},
            {"file": "exp01_intrinsic/scripts/e_probe.py", "line": 428,
             "code": "s_va = np.mean(preds[(order, k, 'logit')], axis=0)",
             "affects": "同上（分层分数）", "kind": "缺陷（掩码融合）"},
            {"file": "exp01_revision/scripts/r2_multiclass.py", "line": 226,
             "code": "Pbar[(order, k)] = np.mean(plist, axis=0)",
             "affects": "r2_multiclass_metrics / r2_confusion / r2_per_class / "
                        "r2_baselines（model_multiclass）/ r2_calibration（in-val 诊断）",
             "kind": "缺陷（掩码融合）"},
            {"file": "exp01_revision/scripts/r2_multiclass.py", "line": 467,
             "code": "raw_va = np.mean([t_[0] for t_ in triples], axis=0)",
             "affects": "r2_calibration.csv 的 nested_raw / nested_platt",
             "kind": "非缺陷（同一掩码、不同 train 子集的重拟合集成；不引入超过 K 题的信息），"
                     "但报告中应标注为「2 次嵌套重拟合的集成」"},
        ],
        "unaffected": [
            {"file": "exp01_intrinsic/scripts/e_probe.py:215-218",
             "why": "e_overall_performance：逐次算指标再平均（已用 1e-16 复现）"},
            {"file": "exp01_intrinsic/scripts/d_l2_synergy.py / d_l3 / d_l4",
             "why": "只有交叉拟合的折间平均（同一批掩码），无跨掩码融合"},
            {"file": "exp01_revision/scripts/r3_calibration.py:321",
             "why": "np.mean 遍历候选题的 log 似然，不涉及掩码"},
        ],
        "union": union_rows,
    }
    R.write_json(summary, OUT / "r7_fusion_r2_surface.json")
    log("\n影响面清单已写入 r7_fusion_r2_surface.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
