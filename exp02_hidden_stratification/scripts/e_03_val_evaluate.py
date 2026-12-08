r"""EXP-02E 第 3 步：把 `_workpoints_frozen.json` 的配置**原样**搬到 val 上评价。

只读 calib 得到的配置；`val` 只报告，不重选、不改约束。
产出（`outputs/e/`）
-------------------
- `e_workpoints.csv`      40 个主要工作点（含不可行标记）+ val 实测
- `e_frontier.csv`        平均题量–总体召回/特异度/G3 召回/最差亚组召回曲线（按 (arm, spec 目标)）
- `e_budget_dist.csv`     题量分布（分箱 + 中位/P90/P95 + 回退完整答卷比例）
- `e_group_budget.csv`    各阳性群体平均题量（显式 N / positives / gate_recall）
- `e_pareto.csv`          (平均题量, 召回) 的 Pareto 前沿，按 spec 约束分表
- `e_compare.csv`         同召回同特异度→题量；同题量同特异度→召回；同性能→困难亚组漏报
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
EXP02_ROOT = HERE.parents[1]
REPO_ROOT = EXP02_ROOT.parent
sys.path.insert(0, str(EXP02_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "exp01_intrinsic" / "src"))

from exp02 import config as C  # noqa: E402
from exp02 import d_harness as H  # noqa: E402
from exp02 import data as D  # noqa: E402
from exp02 import env as E  # noqa: E402
from exp02 import evaluate as V  # noqa: E402

FROZEN = json.loads((C.SUB_DIRS["e"] / "_workpoints_frozen.json").read_text(encoding="utf-8"))
ARMS = tuple(sorted({v["method"] for v in FROZEN["workpoints"].values()}))
K_GRID = (5, 10, 15, 20, 30, 40, 60, 90)
SPEC_LOCUS = (0.88, 0.90, 0.92, 0.95)
K_MAX = 90
GROUPS = ("G2", "G3", "G5", "G6", "G7")


def apply_config(p_trace, cfg, y):
    """按冻结配置在 val 概率轨迹上施加停止规则，返回停止下标与判定。"""
    if cfg["stop_family"] == "fixed_budget":
        stop = np.full(p_trace.shape[0], int(cfg["fixed_k"]), dtype=np.int64)
    else:
        stop = H.stop_index(p_trace, cfg["tau_judge"], cfg["delta"], cfg["k_min"], cfg["k_max"])
    return stop


def eval_stop(trace, ds, stop, tau, strata) -> dict:
    p = trace["p"]
    ids = np.asarray(trace["ids"], dtype=np.int64)
    p_stop = p[np.arange(stop.size), stop]
    y = ds.y[ids]
    pred = (p_stop >= tau).astype(int)
    m = V.binary_metrics(y, pred=pred, score=p_stop)
    hard = D.hard_positive_mask(ds, "primary")[ids]
    near = D.hard_positive_mask(ds, "near_boundary", strata)[ids]
    tab = H.group_table(y, pred, ds.group_name[ids], hard_pos=hard, near_bound=near)
    worst = H.worst_primary(tab)
    return {
        "n": int(ids.size), "positives": int(y.sum()),
        "recall": float(m["recall"]), "specificity": float(m["specificity"]),
        "auc": float(m["auc"]), "pr_auc": float(m["pr_auc"]), "ppv": float(m["ppv"]),
        "n_fn": int(m["fn"]), "n_fp": int(m["fp"]),
        "mean_items": float(stop.mean()), "median_items": float(np.median(stop)),
        "p90_items": float(np.percentile(stop, 90)), "p95_items": float(np.percentile(stop, 95)),
        "share_full90": float(np.mean(stop >= K_MAX)),
        "g3_recall": float(tab.loc[tab.group == "G3", "recall"].iloc[0])
        if (tab.group == "G3").any() else float("nan"),
        "g7_recall": float(tab.loc[tab.group == "G7", "recall"].iloc[0])
        if (tab.group == "G7").any() else float("nan"),
        "worst_recall": float(worst["worst_recall"]),
        "worst_group": worst["worst_group"],
        "n_groups_used": int(worst["n_groups_used"]),
        "excluded_from_worst": "|".join(worst["excluded_groups"]),
        "hard_recall": float(tab.attrs.get("hard_positive", {}).get("recall", np.nan)),
        "hard_missing": int(tab.attrs.get("hard_positive", {}).get("missing", -1)),
        "near_recall": float(tab.attrs.get("near_boundary", {}).get("recall", np.nan)),
        "near_missing": int(tab.attrs.get("near_boundary", {}).get("missing", -1)),
        "_pred": pred, "_y": y, "_stop": stop, "_p": p_stop, "_table": tab, "_ids": ids,
    }


def main() -> int:
    C.ensure_dirs()
    ds = D.get_dataset()
    strata = D.build_strata(ds)
    models = H.build_models(ds)
    e_cal = E.SequentialEnv(ds, "train")
    ids_cal = e_cal.sample_ids(view="calib")
    e_val = E.SequentialEnv(ds, "val")
    ids_val = e_val.sample_ids()
    clusters = ds.pattern_hash[ids_val]
    y_cal, y_val = ds.y[ids_cal], ds.y[ids_val]
    print(f"[info] calib n={ids_cal.size} / val n={ids_val.size}；"
          f"frozen={FROZEN['frozen_at']} hash={FROZEN['calib_config_table_sha256'][:12]}")

    traces_val, traces_cal = {}, {}
    for arm in ARMS:
        pol = H.arm_policies(models["ap"], models["ap_hard"], tau=0.5, ds=ds, include=[arm])[arm]
        traces_cal[arm] = H.run_or_load(e_cal, ids_cal, pol, K_MAX, ap=models["ap"],
                                        ap_hard=models["ap_hard"], split="calib")
        traces_val[arm] = H.run_or_load(e_val, ids_val, pol, K_MAX, ap=models["ap"],
                                        ap_hard=models["ap_hard"], split="val")
    print("[info] val 轨迹就绪")

    # ---------------------------------------------------------------- 1. 主要工作点
    rows = []
    for key, wp in FROZEN["workpoints"].items():
        arm, cfg = wp["method"], wp["config"]
        base = {
            "method": arm, "arm_label_zh": H.ARM_LABELS_ZH.get(arm, arm),
            "recall_target": wp["recall_target"], "spec_target": wp["spec_target"],
            "stop_family": "" if cfg is None else cfg["stop_family"],
            "tau_judge": np.nan if cfg is None else cfg["tau_judge"],
            "delta": np.nan if cfg is None or cfg["delta"] is None else cfg["delta"],
            "k_min": np.nan if cfg is None else cfg["k_min"],
            "k_max": np.nan if cfg is None else cfg["k_max"],
            "fixed_k": np.nan if cfg is None else cfg["fixed_k"],
            "threshold_from_calib": np.nan if cfg is None else cfg["tau_judge"],
            "threshold_selected_in_sample": False,
            "recall_calib": np.nan if wp["calib"] is None else wp["calib"]["recall"],
            "spec_calib": np.nan if wp["calib"] is None else wp["calib"]["specificity"],
            "mean_items_calib": np.nan if wp["calib"] is None else wp["calib"]["mean_items"],
            "calib_best_recall_at_constraint": wp["calib_best_recall_at_constraint"],
            "status": wp["status"],
            "info_scope": "answered_k", "split": "val",
        }
        if cfg is None:
            base.update({
                "feasible": False, "degenerate": bool(wp["status"] == "degenerate_only"),
                "infeasible_reason": wp["status"],
                "verdict": "不可行（calib 上不可达）" if wp["status"] == "infeasible_on_calib"
                           else "不可行（只有全判阴才达标，退化点）",
                "recall_eval": np.nan, "spec_eval": np.nan, "mean_items": np.nan,
                "median_items": np.nan, "p90_items": np.nan, "p95_items": np.nan,
                "share_full90": np.nan, "n": int(ids_val.size),
                "positives": int(y_val.sum()),
            })
            rows.append(base)
            continue
        stop = apply_config(traces_val[arm]["p"], cfg, y_val)
        res = eval_stop(traces_val[arm], ds, stop, cfg["tau_judge"], strata)
        boot = V.cluster_bootstrap_metric(clusters, res["_y"], res["_pred"], metric="recall")
        meets = (res["recall"] >= wp["recall_target"] - 1e-12
                 and res["specificity"] >= wp["spec_target"] - 1e-12)
        base.update({
            "feasible": bool(meets), "infeasible_reason": "",
            "degenerate": bool(res["n_fn"] == res["positives"]),
            "verdict": "达标（val 复现约束）" if meets else "未达标（val 上失败，不重选）",
            "recall_eval": res["recall"], "spec_eval": res["specificity"],
            "mean_items": res["mean_items"], "median_items": res["median_items"],
            "p90_items": res["p90_items"], "p95_items": res["p95_items"],
            "share_full90": res["share_full90"], "n": res["n"], "positives": res["positives"],
            "recall_ci_low": boot["lo"], "recall_ci_high": boot["hi"],
            "g3_recall": res["g3_recall"], "worst_recall": res["worst_recall"],
            "worst_group": res["worst_group"], "n_groups_used": res["n_groups_used"],
            "hard_recall": res["hard_recall"], "hard_missing": res["hard_missing"],
            "near_recall": res["near_recall"], "near_missing": res["near_missing"],
            "near_positives": int(D.hard_positive_mask(ds, "near_boundary", strata)[ids_val].sum()),
        })
        rows.append(base)
    df_wp = pd.DataFrame(rows)
    H.write_checked(df_wp, C.SUB_DIRS["e"] / "e_workpoints.csv", "workpoint", method_col="method")
    n_feas = int((df_wp["verdict"].astype(str).str.startswith("达标")).sum())
    print(f"[ok] e_workpoints.csv {df_wp.shape}；val 达标 {n_feas}/{len(df_wp)}")

    # ---------------------------------------------------------------- 2. 前沿曲线
    frontier = []
    for arm in ARMS:
        tr_v, tr_c = traces_val[arm], traces_cal[arm]
        for spec in SPEC_LOCUS:
            for K in K_GRID:
                thr = V.threshold_for_specificity(y_cal, tr_c["p"][:, K], spec)
                stop = np.full(ids_val.size, K, dtype=np.int64)
                res = eval_stop(tr_v, ds, stop, thr["threshold"], strata)
                frontier.append({
                    "method": arm, "arm_label_zh": H.ARM_LABELS_ZH.get(arm, arm),
                    "stop_family": "fixed_budget", "spec_target": spec, "k": K,
                    "threshold_from_calib": thr["threshold"],
                    "threshold_selected_in_sample": False,
                    "degenerate": bool(thr["degenerate"]),
                    "mean_items": res["mean_items"], "median_items": res["median_items"],
                    "p90_items": res["p90_items"], "p95_items": res["p95_items"],
                    "recall": res["recall"], "specificity": res["specificity"],
                    "auc": res["auc"], "pr_auc": res["pr_auc"],
                    "g3_recall": res["g3_recall"], "worst_recall": res["worst_recall"],
                    "worst_group": res["worst_group"], "n_groups_used": res["n_groups_used"],
                    "hard_recall": res["hard_recall"], "hard_missing": res["hard_missing"],
                    "near_recall": res["near_recall"],
                    "share_full90": res["share_full90"], "n": res["n"],
                    "positives": res["positives"], "n_fn": res["n_fn"], "n_fp": res["n_fp"],
                    "info_scope": "answered_k", "split": "val",
                })
        # confidence_gate 曲线点：用已冻结的 curve_cells（recall 目标 0.90–0.99）
        for key, cc in FROZEN["curve_cells"].items():
            if cc["method"] != arm or cc["config"] is None:
                continue
            cfg = cc["config"]
            stop = apply_config(tr_v["p"], cfg, y_val)
            res = eval_stop(tr_v, ds, stop, cfg["tau_judge"], strata)
            frontier.append({
                "method": arm, "arm_label_zh": H.ARM_LABELS_ZH.get(arm, arm),
                "stop_family": cfg["stop_family"], "spec_target": cc["spec_target"],
                "k": np.nan, "recall_target": cc["recall_target"],
                "tau_judge": cfg["tau_judge"], "delta": cfg["delta"],
                "k_min": cfg["k_min"], "k_max": cfg["k_max"],
                "threshold_from_calib": cfg["tau_judge"],
                "threshold_selected_in_sample": False, "degenerate": False,
                "mean_items": res["mean_items"], "median_items": res["median_items"],
                "p90_items": res["p90_items"], "p95_items": res["p95_items"],
                "recall": res["recall"], "specificity": res["specificity"],
                "auc": res["auc"], "pr_auc": res["pr_auc"],
                "g3_recall": res["g3_recall"], "worst_recall": res["worst_recall"],
                "worst_group": res["worst_group"], "n_groups_used": res["n_groups_used"],
                "hard_recall": res["hard_recall"], "hard_missing": res["hard_missing"],
                "near_recall": res["near_recall"],
                "share_full90": res["share_full90"], "n": res["n"],
                "positives": res["positives"], "n_fn": res["n_fn"], "n_fp": res["n_fp"],
                "info_scope": "answered_k", "split": "val",
            })
    df_fr = pd.DataFrame(frontier).drop_duplicates(
        subset=["method", "stop_family", "spec_target", "mean_items"], keep="first")
    H.write_checked(df_fr, C.SUB_DIRS["e"] / "e_frontier.csv", "metric", method_col="method",
                    k_col="mean_items")
    print(f"[ok] e_frontier.csv {df_fr.shape}")

    # ---------------------------------------------------------------- 3. 题量分布
    rows = []
    for arm in ARMS:
        tr_v = traces_val[arm]
        for spec in (0.90, 0.95):
            for K in (20, 40, 90):
                thr = V.threshold_for_specificity(y_cal, traces_cal[arm]["p"][:, K], spec)
                stop = np.full(ids_val.size, K, dtype=np.int64)
                rows.append({"method": arm, "spec_target": spec, "stop_family": "fixed_budget",
                             "k": K, "tau_judge": thr["threshold"],
                             "item_count": K, "share": 1.0, "is_median": False,
                             "quantile_tag": "fixed", "info_scope": "answered_k", "split": "val"})
        for key, wp in FROZEN["workpoints"].items():
            if wp["method"] != arm or wp["config"] is None:
                continue
            cfg = wp["config"]
            stop = apply_config(tr_v["p"], cfg, y_val)
            counts = np.bincount(stop, minlength=K_MAX + 1)
            med = float(np.median(stop))
            p90 = float(np.percentile(stop, 90))
            p95 = float(np.percentile(stop, 95))
            for k in range(int(stop.min()), K_MAX + 1):
                if counts[k] == 0:
                    continue
                rows.append({
                    "method": arm, "spec_target": wp["spec_target"],
                    "recall_target": wp["recall_target"], "stop_family": cfg["stop_family"],
                    "k": k, "tau_judge": cfg["tau_judge"], "item_count": k,
                    "share": float(counts[k]) / stop.size,
                    "is_median": bool(abs(k - med) <= 1),
                    "quantile_tag": ("p90" if abs(k - p90) <= 1 else
                                     ("p95" if abs(k - p95) <= 1 else "")),
                    "info_scope": "answered_k", "split": "val",
                })
    df_bd = pd.DataFrame(rows)
    H.write_csv(df_bd, C.SUB_DIRS["e"] / "e_budget_dist.csv")
    print(f"[ok] e_budget_dist.csv {df_bd.shape}")

    # ---------------------------------------------------------------- 4. 各阳性群体题量
    rows = []
    for arm in ARMS:
        tr_v = traces_val[arm]
        cfgs = [(f"wp|{k}", wp) for k, wp in FROZEN["workpoints"].items() if wp["method"] == arm]
        cfgs = [(k, wp) for k, wp in cfgs if wp["config"] is not None]
        for spec in (0.90, 0.95):
            for K in (20, 40, 90):
                thr = V.threshold_for_specificity(y_cal, traces_cal[arm]["p"][:, K], spec)
                stop = np.full(ids_val.size, K, dtype=np.int64)
                cfgs.append((f"locus|spec{int(spec * 100)}|K{K}",
                             {"method": arm, "spec_target": spec,
                              "recall_target": np.nan,
                              "config": {"stop_family": "fixed_budget", "tau_judge": thr["threshold"],
                                         "delta": None, "k_min": -1, "k_max": K, "fixed_k": K}}))
        for key, wp in cfgs:
            cfg = wp["config"]
            stop = apply_config(tr_v["p"], cfg, y_val)
            grp = ds.group_name[ids_val]
            for g in GROUPS:
                m = (grp == g) & (ds.y[ids_val] == 1)
                if m.sum() == 0:
                    continue
                pred = (tr_v["p"][np.arange(ids_val.size), stop] >= cfg["tau_judge"]).astype(int)
                rows.append({
                    "method": arm, "cell": key, "group": g,
                    "spec_target": wp["spec_target"], "recall_target": wp.get("recall_target", np.nan),
                    "N": int(m.sum()), "positives": int(m.sum()),
                    "recall": float(pred[m].mean()),
                    "gate_recall": V.n_gate(int(m.sum())),
                    "mean_items": float(stop[m].mean()),
                    "median_items": float(np.median(stop[m])),
                    "info_scope": "answered_k", "split": "val",
                })
            hard = D.hard_positive_mask(ds, "primary")[ids_val]
            for g, mask in (("hard_positive", hard),
                            ("near_boundary",
                             D.hard_positive_mask(ds, "near_boundary", strata)[ids_val])):
                m = mask & (ds.y[ids_val] == 1)
                if m.sum() == 0:
                    continue
                rows.append({
                    "method": arm, "cell": key, "group": g,
                    "spec_target": wp["spec_target"], "recall_target": wp.get("recall_target", np.nan),
                    "N": int(m.sum()), "positives": int(m.sum()),
                    "recall": float(pred[m].mean()),
                    "gate_recall": V.n_gate(int(m.sum())),
                    "mean_items": float(stop[m].mean()),
                    "median_items": float(np.median(stop[m])),
                    "info_scope": "answered_k", "split": "val",
                })
    df_gb = pd.DataFrame(rows)
    H.write_checked(df_gb, C.SUB_DIRS["e"] / "e_group_budget.csv", "subgroup")
    print(f"[ok] e_group_budget.csv {df_gb.shape}")

    # ---------------------------------------------------------------- 5. Pareto
    rows = []
    for arm in ARMS:
        for spec in SPEC_LOCUS:
            sub = df_fr[(df_fr["method"] == arm) & (df_fr["spec_target"] == spec)]
            sub = sub[sub["specificity"] >= spec - 1e-12]
            pts = sub.sort_values("mean_items")
            best = -np.inf
            for _, r in pts.iterrows():
                if r["recall"] > best + 1e-12:
                    rows.append({
                        "method": arm, "spec_target": spec,
                        "stop_family": r["stop_family"], "mean_items": float(r["mean_items"]),
                        "recall": float(r["recall"]), "specificity": float(r["specificity"]),
                        "g3_recall": float(r["g3_recall"]),
                        "worst_recall": float(r["worst_recall"]),
                        "hard_recall": float(r["hard_recall"]),
                        "share_full90": float(r["share_full90"]),
                        "pareto_optimal": True, "info_scope": "answered_k", "split": "val",
                    })
                    best = r["recall"]
    df_pareto = pd.DataFrame(rows)
    H.write_checked(df_pareto, C.SUB_DIRS["e"] / "e_pareto.csv", "metric",
                    method_col="method", k_col="mean_items")
    print(f"[ok] e_pareto.csv {df_pareto.shape}")

    # ---------------------------------------------------------------- 6. 三类比较
    rows = []
    # (a) 同召回同特异度 → 题量
    for spec in SPEC_LOCUS:
        for rl in np.arange(0.88, 0.99, 0.01):
            cell = df_fr[(df_fr["spec_target"] == spec) & (df_fr["specificity"] >= spec - 1e-12)
                         & (df_fr["recall"] >= rl - 1e-12)]
            if cell.empty:
                continue
            for arm in ARMS:
                sub = cell[cell["method"] == arm]
                if sub.empty:
                    continue
                r = sub.sort_values("mean_items").iloc[0]
                rows.append({
                    "kind": "same_recall_same_spec__items", "method": arm,
                    "spec_target": spec, "recall_level": float(rl),
                    "mean_items": float(r["mean_items"]), "recall": float(r["recall"]),
                    "specificity": float(r["specificity"]),
                    "note": "该臂在 spec 约束下首次达到该召回水平的最小平均题量",
                    "info_scope": "answered_k", "split": "val",
                })
    # (b) 同题量同特异度 → 总体与亚组召回
    for spec in SPEC_LOCUS:
        for K in (10, 20, 40):
            for arm in ARMS:
                sub = df_fr[(df_fr["method"] == arm) & (df_fr["spec_target"] == spec)
                            & (df_fr["stop_family"] == "fixed_budget") & (df_fr["k"] == K)]
                if sub.empty:
                    continue
                r = sub.iloc[0]
                rows.append({
                    "kind": "same_items_same_spec__recall", "method": arm,
                    "spec_target": spec, "mean_items": K,
                    "recall": float(r["recall"]), "specificity": float(r["specificity"]),
                    "g3_recall": float(r["g3_recall"]), "worst_recall": float(r["worst_recall"]),
                    "hard_recall": float(r["hard_recall"]),
                    "info_scope": "answered_k", "split": "val",
                })
    # (c) 同总体性能 → 困难亚组漏报风险
    for spec in SPEC_LOCUS:
        for rl in np.arange(0.90, 0.99, 0.01):
            for arm in ARMS:
                sub = df_fr[(df_fr["method"] == arm) & (df_fr["spec_target"] == spec)
                            & (df_fr["specificity"] >= spec - 1e-12)
                            & (np.abs(df_fr["recall"] - rl) <= 0.01)]
                if sub.empty:
                    continue
                r = sub.sort_values("mean_items").iloc[0]
                rows.append({
                    "kind": "same_perf__hard_miss_risk", "method": arm,
                    "spec_target": spec, "recall_level": float(rl),
                    "mean_items": float(r["mean_items"]), "recall": float(r["recall"]),
                    "specificity": float(r["specificity"]),
                    "hard_missing": int(r["hard_missing"]),
                    "hard_missing_per_1000_pos": 1000 * r["hard_missing"] / max(1, r["positives"]),
                    "g3_recall": float(r["g3_recall"]),
                    "info_scope": "answered_k", "split": "val",
                })
    df_cmp = pd.DataFrame(rows)
    H.write_csv(df_cmp, C.SUB_DIRS["e"] / "e_compare.csv")

    meta = {
        "frozen_at": FROZEN["frozen_at"], "frozen_hash": hashlib.sha256(
            (C.SUB_DIRS["e"] / "_workpoints_frozen.json").read_bytes()).hexdigest(),
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "calib_n": int(ids_cal.size), "val_n": int(ids_val.size),
        "workpoints_n": len(df_wp), "workpoints_feasible_val": n_feas,
        "arms": list(ARMS),
        "evaluate_py_sha256": hashlib.sha256(
            (C.PACKAGE_ROOT / "src" / "exp02" / "evaluate.py").read_bytes()).hexdigest(),
        "worst_group_note": "val 上仅 G3(439)/G7(358) 阳性数≥300；最差亚组=G3 与 G7 的比较，不外推",
        "info_scope": "answered_k（无 full90 后验点）",
    }
    (C.SUB_DIRS["e"] / "_eval_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] e_compare.csv {df_cmp.shape}; _eval_meta.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
