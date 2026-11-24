r"""EXP-02D 报告：同起始状态、同追加题量、同终端分类器下的**规划视野**对照。

产出（`outputs/d/`）
--------------------
- `d_policy_comparison.csv`      各臂 x K in {5,10,15,20,30,40} x 3 种决策规则（val）
- `d_horizon_contrast.csv`       冻结前缀 b0 in {10,20} x 追加 L in {5,10,20} x 视野 h
- `d_candidate_pool_effect.csv`  候选池 10/25/50 对 plan2/plan3 的影响（K=20）
- `d_equivalence.csv`            配对差 + 聚类 CI + McNemar + delta 三态（规范 0.4 第 8 条）
- `d_group_recall.csv`           逐亚组召回（显式 positives / gate_recall）

决策规则（三条同表，用 `decision_rule` 区分）
--------------------------------------------
- `cost_tau`        所有臂用同一个 Bayes 阈值 tau=lam_fp/(lam_fn+lam_fp)=1/6（lam=5:1），
                    与规划目标 g(p)=min(lam_fn*p, lam_fp*(1-p)) 完全一致
- `matched_spec90`  每臂每 K 在 **calib** 上取满足 specificity>=0.90 的最小阈值
- `matched_spec95`  同上，>=0.95

全部阈值来自 `calib`，val 只报告；`threshold_selected_in_sample` 恒为 False。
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
from exp02 import policies as P  # noqa: E402

LAM_FN, LAM_FP = 5.0, 1.0
TAU_COST = LAM_FP / (LAM_FN + LAM_FP)
RULES = ("cost_tau", "matched_spec90", "matched_spec95")
PREFIXES = (10, 20)
APPEND_L = (5, 10, 20)
PREFIX_ARMS = (C.FIXED_HIGH_VALUE, "one_step_gain", "plan2", "plan3")
PAIR_LIST = [
    ("plan2", "one_step_gain"),          # 视野 2 vs 1（同目标）
    ("plan3", "one_step_gain"),          # 视野 3 vs 1（同目标）
    ("plan3", "plan2"),                  # 视野 3 vs 2（同目标）
    ("one_step_gain", C.FIXED_HIGH_VALUE),   # 动态单步 vs 固定题序
    ("one_step_gain", C.STATIC_GREEDY),      # 动态单步 vs 最优固定序
    ("plan2", C.STATIC_GREEDY),
    ("one_step_gain", C.ORIGINAL_ORDER),
    ("plan2_hardrisk", "one_step_hardrisk"),  # 困难风险：视野 2 vs 1
    ("one_step_cost", "one_step_gain"),       # 代价目标 vs 风险目标（单步）
]
POOLS = (10, 25, 50)


def build_envs(ds):
    e_cal = E.SequentialEnv(ds, "train")
    e_val = E.SequentialEnv(ds, "val")
    return {"calib": (e_cal, e_cal.sample_ids(view="calib")),
            "val": (e_val, e_val.sample_ids())}


def row_cost(res, lam_fn: float, lam_fp: float) -> float:
    y, pred = res["_y"], res["_pred"]
    fn = float(((y == 1) & (pred == 0)).sum())
    fp = float(((y == 0) & (pred == 1)).sum())
    return (lam_fn * fn + lam_fp * fp) / y.size


def main() -> int:
    C.ensure_dirs()
    ds = D.get_dataset()
    strata = D.build_strata(ds)
    models = H.build_models(ds)
    envs = build_envs(ds)
    arms = H.arm_policies(models["ap"], models["ap_hard"], tau=TAU_COST, ds=ds,
                          lam_fn=LAM_FN, lam_fp=LAM_FP)
    ids_cal, ids_val = envs["calib"][1], envs["val"][1]
    clusters_val = ds.pattern_hash[ids_val]
    print(f"[info] tau_cost={TAU_COST:.4f}  calib n={ids_cal.size}  val n={ids_val.size}  "
          f"clusters={pd.unique(clusters_val).size}")

    def trace(split, pol, k_max, prefix=()):
        env, ids = envs[split]
        return H.run_or_load(env, ids, pol, k_max, ap=models["ap"],
                             ap_hard=models["ap_hard"], split=split, prefix=prefix)

    # ------------------------------------------------------------------ 1. 阈值（只用 calib）
    thr: dict[tuple, dict] = {}
    for name, pol in arms.items():
        tr_c = trace("calib", pol, max(C.BUDGETS_K))
        y_c = ds.y[tr_c["ids"]]
        for k in C.BUDGETS_K:
            for t in (0.90, 0.95):
                thr[(name, k, t)] = V.threshold_for_specificity(y_c, tr_c["p"][:, k], t)
    deg = [key for key, v in thr.items() if v["degenerate"]]
    print(f"[info] calib 阈值选定；degenerate 阈值点 {len(deg)} 个")

    # ------------------------------------------------------------------ 2. 主对照
    rows, subgroups, cache = [], [], {}
    for name, pol in arms.items():
        tr_v = trace("val", pol, max(C.BUDGETS_K))
        for k in C.BUDGETS_K:
            for rule in RULES:
                if rule == "cost_tau":
                    t, src, spec_key = TAU_COST, "cost_matrix_1_6", None
                else:
                    spec_key = 0.90 if rule == "matched_spec90" else 0.95
                    t = thr[(name, k, spec_key)]["threshold"]
                    src = f"calib_spec{int(spec_key * 100)}"
                res = H.eval_at(tr_v, ds, k, t, strata=strata)
                cache[(name, k, rule)] = res
                boot = V.cluster_bootstrap_metric(clusters_val, res["_y"], res["_pred"],
                                                  metric="recall")
                rows.append({
                    "arm": name, "arm_label_zh": H.ARM_LABELS_ZH.get(name, name),
                    "k": int(k), "decision_rule": rule, "threshold": float(t),
                    "threshold_source": src, "threshold_selected_in_sample": False,
                    "degenerate": bool(spec_key is not None
                                       and thr[(name, k, spec_key)]["degenerate"]),
                    "split": "val", "info_scope": "answered_k",
                    "n": res["n"], "positives": int(res["_y"].sum()),
                    "mean_items": float(k),
                    "recall": res["recall"], "recall_ci_low": boot["lo"],
                    "recall_ci_high": boot["hi"],
                    "specificity": res["specificity"], "ppv": res["ppv"],
                    "auc": res["auc"], "pr_auc": res["pr_auc"],
                    "n_fn": res["n_fn"], "n_fp": res["n_fp"],
                    "g3_recall": res["g3_recall"], "g3_missing": res["g3_missing"],
                    "g7_recall": res["g7_recall"],
                    "worst_recall": res["worst_recall"], "worst_group": res["worst_group"],
                    "n_groups_used": res["n_groups_used"],
                    "excluded_from_worst": res["excluded_from_worst"],
                    "hard_recall": res["hard_recall"], "hard_missing": res["hard_missing"],
                    "near_recall": res["near_recall"], "near_missing": res["near_missing"],
                    "cost_per_1000_lambda5": 1000 * row_cost(res, 5.0, 1.0),
                    "cost_per_1000_lambda1": 1000 * row_cost(res, 1.0, 1.0),
                    "cost_per_1000_lambda10": 1000 * row_cost(res, 10.0, 1.0),
                    "mean_p": res["mean_p"],
                })
                if rule == "matched_spec90":
                    for _, r in res["_table"].iterrows():
                        subgroups.append({
                            "arm": name, "k": int(k), "decision_rule": rule,
                            "threshold": float(t), "group": r["group"], "N": int(r["N"]),
                            "positives": int(r["positives"]), "n_fn": int(r["n_fn"]),
                            "n_fp": int(r["n_fp"]), "recall": float(r["recall"]),
                            "specificity": float(r["specificity"]),
                            "gate_recall": r["gate_recall"],
                            "gate_records": r["gate_records"],
                            "share_of_all_fn": float(r["n_fn"]) / max(1, res["n_fn"]),
                            "tests_reliable": bool(r["positives"] >= C.MIN_N_INFER),
                            "info_scope": "answered_k", "split": "val",
                        })
    df_main = pd.DataFrame(rows)
    H.write_checked(df_main, C.SUB_DIRS["d"] / "d_policy_comparison.csv", "metric",
                    method_col="arm", k_col="k")
    df_sub = pd.DataFrame(subgroups)
    H.write_checked(df_sub, C.SUB_DIRS["d"] / "d_group_recall.csv", "subgroup")
    print(f"[ok] d_policy_comparison.csv {df_main.shape} / d_group_recall.csv {df_sub.shape}")

    # ------------------------------------------------------------------ 3. 视野对照（冻结前缀）
    fhv = P.FixedHighValuePolicy.build(ds)
    rows = []
    hz_cache = {}
    for b0 in PREFIXES:
        prefix = fhv.order()[:b0].tolist()
        for name in PREFIX_ARMS:
            for split in ("calib", "val"):
                tr = trace(split, arms[name], max(APPEND_L), prefix=prefix)
                if split == "calib":
                    y_c = ds.y[tr["ids"]]
                    for L in APPEND_L:
                        for t in (0.90, 0.95):
                            thr[("h", name, b0, L, t)] = V.threshold_for_specificity(
                                y_c, tr["p"][:, L], t)
                    continue
                for L in APPEND_L:
                    for rule in RULES:
                        if rule == "cost_tau":
                            t, src = TAU_COST, "cost_matrix_1_6"
                        else:
                            spec = 0.90 if rule == "matched_spec90" else 0.95
                            t = thr[("h", name, b0, L, spec)]["threshold"]
                            src = f"calib_spec{int(spec * 100)}"
                        res = H.eval_at(tr, ds, L, t, strata=strata)
                        hz_cache[(name, b0, L, rule)] = res
                        rows.append({
                            "prefix_items": int(b0), "append_L": int(L),
                            "total_items": int(b0 + L), "k": int(L), "arm": name,
                            "arm_label_zh": H.ARM_LABELS_ZH.get(name, name),
                            "decision_rule": rule, "threshold": float(t),
                            "threshold_source": src,
                            "threshold_selected_in_sample": False,
                            "split": "val", "info_scope": "answered_k",
                            "n": res["n"], "positives": int(res["_y"].sum()),
                            "mean_items": float(b0 + L),
                            "recall": res["recall"], "specificity": res["specificity"],
                            "auc": res["auc"], "pr_auc": res["pr_auc"],
                            "n_fn": res["n_fn"], "n_fp": res["n_fp"],
                            "g3_recall": res["g3_recall"], "g3_missing": res["g3_missing"],
                            "worst_recall": res["worst_recall"],
                            "worst_group": res["worst_group"],
                            "hard_recall": res["hard_recall"],
                            "hard_missing": res["hard_missing"],
                            "near_recall": res["near_recall"],
                            "cost_per_1000_lambda5": 1000 * row_cost(res, 5.0, 1.0),
                        })
    df_hz = pd.DataFrame(rows)
    H.write_checked(df_hz, C.SUB_DIRS["d"] / "d_horizon_contrast.csv", "metric",
                    method_col="arm", k_col="total_items")
    print(f"[ok] d_horizon_contrast.csv {df_hz.shape}")

    # --- 视野对照的配对检验（同起始状态、同追加题量）---
    for b0 in PREFIXES:
        for L in APPEND_L:
            for a, b in (("plan2", "one_step_gain"), ("plan3", "one_step_gain"),
                         ("plan3", "plan2"), ("plan2", C.FIXED_HIGH_VALUE),
                         ("one_step_gain", C.FIXED_HIGH_VALUE)):
                for rule in ("matched_spec90", "cost_tau"):
                    ra = hz_cache.get((a, b0, L, rule))
                    rb = hz_cache.get((b, b0, L, rule))
                    if ra is None or rb is None:
                        continue
                    H.assert_aligned(clusters_val, ra["_y"], ra["_pred"], rb["_pred"])
                    pc = H.paired_compare(clusters_val, ra["_y"], ra["_pred"], rb["_pred"])
                    pc_auc = H.paired_compare_auc(clusters_val, ra["_y"], ra["_p"], rb["_p"])
                    rows.append({
                        "decision_rule": f"{rule}@prefix", "prefix_items": int(b0),
                        "append_L": int(L), "total_items": int(b0 + L), "k": int(L),
                        "method_a": a, "method_b": b, "metric": "recall",
                        "point": pc["diff"], "lo": pc["ci_low"], "hi": pc["ci_high"],
                        "p_value_recommended": pc["p_value_recommended"],
                        "p_boot_descriptive": pc["p_boot_descriptive"],
                        "mcnemar_b": pc["mcnemar_b"], "mcnemar_c": pc["mcnemar_c"],
                        "n_boot": pc.get("n_boot", 0), "n_clusters": pc["n_clusters"],
                        "recall_a": ra["recall"], "recall_b": rb["recall"],
                        "spec_a": ra["specificity"], "spec_b": rb["specificity"],
                        "auc_point": pc_auc["point"], "auc_lo": pc_auc["lo"],
                        "auc_hi": pc_auc["hi"],
                        "verdict_auc_at_delta": V.delta_equivalence(
                            pc_auc["point"], pc_auc["lo"], pc_auc["hi"], C.DELTA_MIN_RECALL),
                        "delta_recall": C.DELTA_MIN_RECALL,
                        "verdict_at_delta": V.delta_equivalence(
                            pc["diff"], pc["ci_low"], pc["ci_high"], C.DELTA_MIN_RECALL),
                        "info_scope": "answered_k", "split": "val",
                    })
    df_hz_pair = pd.DataFrame(rows)
    H.write_checked(df_hz_pair, C.SUB_DIRS["d"] / "d_horizon_paired.csv", "paired",
                    method_col="method_a", k_col="total_items")
    print(f"[ok] d_horizon_paired.csv {df_hz_pair.shape}")    # ------------------------------------------------------------------ 4. 候选池影响
    rows = []
    t0 = time.time()
    for name in ("plan2", "plan3"):
        for pool in POOLS:
            if name == "plan3" and pool == 50:
                continue                    # 3 步 x 50 池太慢，见 deviations D4
            pol = H.arm_policies(models["ap"], models["ap_hard"], tau=TAU_COST, ds=ds,
                                 include=[name], lam_fn=LAM_FN, lam_fp=LAM_FP)[name]
            pol.pool = pool
            tr_c = trace("calib", pol, 20)
            t90 = V.threshold_for_specificity(ds.y[tr_c["ids"]], tr_c["p"][:, 20], 0.90)
            tr_v = trace("val", pol, 20)
            res = H.eval_at(tr_v, ds, 20, t90["threshold"], strata=strata)
            rows.append({
                "arm": name, "pool": int(pool), "k": 20,
                "eligible_candidates_at_k20": int(min(pool, 70)),
                "screening_basis": "与已答集合 MI 之和降序（同 probe.candidate_pool）；"
                                   "深层按本层值排序取前 branch_cand 个",
                "recall": res["recall"], "specificity": res["specificity"],
                "g3_recall": res["g3_recall"], "hard_recall": res["hard_recall"],
                "worst_recall": res["worst_recall"], "auc": res["auc"],
                "n_fn": res["n_fn"], "n_fp": res["n_fp"],
                "threshold": float(t90["threshold"]),
                "decision_rule": "matched_spec90", "threshold_source": "calib_spec90",
                "threshold_selected_in_sample": False,
                "info_scope": "answered_k", "split": "val", "n": res["n"],
                "positives": int(res["_y"].sum()),
                "seconds": round(time.time() - t0, 1),
            })
            print(f"  [pool] {name} pool={pool} recall={res['recall']:.4f} "
                  f"spec={res['specificity']:.4f}")
    df_pool = pd.DataFrame(rows)
    H.write_checked(df_pool, C.SUB_DIRS["d"] / "d_candidate_pool_effect.csv", "metric",
                    method_col="arm", k_col="k")
    print(f"[ok] d_candidate_pool_effect.csv {df_pool.shape}")

    # ------------------------------------------------------------------ 5. 等效性论证
    hard = D.hard_positive_mask(ds, "primary")[ids_val]
    near = D.hard_positive_mask(ds, "near_boundary", strata)[ids_val]
    rows = []
    for rule in RULES:
        for k in C.BUDGETS_K:
            for a, b in PAIR_LIST:
                ra, rb = cache.get((a, k, rule)), cache.get((b, k, rule))
                if ra is None or rb is None:
                    continue
                H.assert_aligned(clusters_val, ra["_y"], ra["_pred"], rb["_pred"])
                pc = H.paired_compare(clusters_val, ra["_y"], ra["_pred"], rb["_pred"])
                pc_auc = H.paired_compare_auc(clusters_val, ra["_y"], ra["_p"], rb["_p"])
                verdict = V.delta_equivalence(pc["diff"], pc["ci_low"], pc["ci_high"],
                                              C.DELTA_MIN_RECALL)
                verdict_auc = V.delta_equivalence(pc_auc["point"], pc_auc["lo"], pc_auc["hi"],
                                                  C.DELTA_MIN_RECALL)
                sub = {}
                for tag, mask in (("hard", hard), ("near", near)):
                    m = mask & (ra["_y"] == 1)
                    if m.sum() >= C.MIN_N_INFER:
                        sub[tag] = H.paired_compare(clusters_val[m], ra["_y"][m],
                                                    ra["_pred"][m], rb["_pred"][m])
                rows.append({
                    "decision_rule": rule, "k": int(k),
                    "method_a": a, "method_b": b, "metric": "recall",
                    "point": pc["diff"], "lo": pc["ci_low"], "hi": pc["ci_high"],
                    "p_value_recommended": pc["p_value_recommended"],
                    "p_boot_descriptive": pc["p_boot_descriptive"],
                    "mcnemar_b": pc["mcnemar_b"], "mcnemar_c": pc["mcnemar_c"],
                    "n_boot": pc.get("n_boot", 0), "n_clusters": pc["n_clusters"],
                    "recall_a": ra["recall"], "recall_b": rb["recall"],
                    "spec_a": ra["specificity"], "spec_b": rb["specificity"],
                    "auc_point": pc_auc["point"], "auc_lo": pc_auc["lo"], "auc_hi": pc_auc["hi"],
                    "verdict_auc_at_delta": verdict_auc,
                    "spec_gap_a": ra["specificity"] - 0.90, "spec_gap_b": rb["specificity"] - 0.90,
                    "delta_recall": C.DELTA_MIN_RECALL, "verdict_at_delta": verdict,
                    "diff_fn_per_1000": 1000 * (rb["n_fn"] - ra["n_fn"]) / ra["n"],
                    "diff_fp_per_1000": 1000 * (rb["n_fp"] - ra["n_fp"]) / ra["n"],
                    "hard_recall_a": ra["hard_recall"], "hard_recall_b": rb["hard_recall"],
                    "hard_point": sub["hard"]["diff"] if "hard" in sub else np.nan,
                    "hard_lo": sub["hard"]["ci_low"] if "hard" in sub else np.nan,
                    "hard_hi": sub["hard"]["ci_high"] if "hard" in sub else np.nan,
                    "hard_p_value_recommended": (sub["hard"]["p_value_recommended"]
                                                 if "hard" in sub else np.nan),
                    "hard_n": int((hard & (ra["_y"] == 1)).sum()),
                    "near_point": sub["near"]["diff"] if "near" in sub else np.nan,
                    "near_lo": sub["near"]["ci_low"] if "near" in sub else np.nan,
                    "near_hi": sub["near"]["ci_high"] if "near" in sub else np.nan,
                    "near_n": int((near & (ra["_y"] == 1)).sum()),
                    "worst_group_a": ra["worst_group"], "worst_group_b": rb["worst_group"],
                    "info_scope": "answered_k", "split": "val",
                })
    df_eq = pd.DataFrame(rows)
    df_eq = pd.concat([df_eq, pd.DataFrame([{
        "decision_rule": "EXP01_R4_reference(2-item setting; NOT this environment)",
        "k": 2, "method_a": "dynamic_1step_r4", "method_b": "fixed_S46_r4",
        "metric": "delta_AUC_r4", "point": -0.0012, "verdict_at_delta": "not_applicable",
        "note": "EXP-01-R4 四个数字（-0.0012…-0.0042；候选池内事后选择上界 +0.0032）的设定是 "
                "2 题预算 + 固定 S46 + 窄候选池 + 单步 + 目标总体 AUC；不得推广为"
                "本量表上'序贯选题无空间'。",
    }])], ignore_index=True)
    H.write_checked(df_eq, C.SUB_DIRS["d"] / "d_equivalence.csv", "paired",
                    method_col="method_a")
    print(f"[ok] d_equivalence.csv {df_eq.shape}")

    meta = {
        "tau_cost": TAU_COST, "lam_fn": LAM_FN, "lam_fp": LAM_FP,
        "calib_n": int(ids_cal.size), "val_n": int(ids_val.size),
        "n_clusters_val": int(pd.unique(clusters_val).size),
        "arms": list(arms), "rules": list(RULES),
        "historical_rl": P.historical_rl_status()["status"],
        "evaluate_py_sha256": hashlib.sha256(
            (C.PACKAGE_ROOT / "src" / "exp02" / "evaluate.py").read_bytes()).hexdigest(),
        "d_planning_algo": "beam-value-ranked-v3（阈值无关 Bayes 代价目标）",
        "degenerate_threshold_points": len(deg),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    (C.SUB_DIRS["d"] / "_report_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[ok] _report_meta.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
