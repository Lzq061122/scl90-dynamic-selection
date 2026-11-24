"""按 EXPERIMENT_SPEC.md 的预注册规则生成 research_decision.json。

本脚本只做“读结果 → 套规则”，不重新训练、不改阈值。任何一项缺证据即记为
`NOT_RUN` / `INSUFFICIENT`，不得用假设填补。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(REPO / "src"))

from p3c import config as C  # noqa: E402
from p3c.data import frozen_split, load_dataset, split_indices  # noqa: E402
from p3c.metrics import cluster_bootstrap  # noqa: E402
from p3c.pipeline import METHODS, build_context, evaluate_on_test, get_trajectories, rule_from_row, select_operating_point  # noqa: E402


def _read(name: str) -> pd.DataFrame | None:
    path = C.OUTPUT_DIR / name
    if not path.exists():
        return None
    return pd.read_csv(path)


def _sub(df: pd.DataFrame, **kw) -> pd.DataFrame:
    out = df
    for k, v in kw.items():
        out = out[out[k] == v]
    return out


def _recall(df: pd.DataFrame, method: str, seed: int, subgroup: str, op: str = "val_selected") -> float:
    row = df[
        (df["method"] == method)
        & (df["seed"] == seed)
        & (df["subgroup"] == subgroup)
        & (df["operating_point"] == op)
    ]
    return float(row["recall"].iloc[0]) if len(row) else float("nan")


def h1_evidence(metrics: pd.DataFrame) -> dict:
    seeds = list(C.SEEDS)
    methods = ["eig_stop", "fixed_greedy_stop"]
    per_seed = {}
    n_both = 0
    for seed in seeds:
        ok = True
        rec = {}
        for m in methods:
            s1 = _recall(metrics, m, seed, "S1")
            s3 = _recall(metrics, m, seed, "S3")
            s2 = _recall(metrics, m, seed, "S2")
            rec[m] = {"S1": s1, "S2": s2, "S3": s3, "diff_S1_S3": s3 - s1}
            if not (s1 < s3):  # recall 更低 => FN 更高
                ok = False
        per_seed[str(seed)] = rec
        n_both += int(ok)
    primary = per_seed[str(C.PRIMARY_SEED)]
    rd_primary = primary["eig_stop"]["diff_S1_S3"]
    rd_primary_s2 = primary["eig_stop"]["S2"] - primary["eig_stop"]["S1"]
    return {
        "per_seed_recall": per_seed,
        "n_seeds_with_direction": n_both,
        "n_seeds": len(seeds),
        "criterion_direction": n_both >= 3,
        "primary_RD_S1_S3": -rd_primary if False else (1 - primary["eig_stop"]["S1"]) - (1 - primary["eig_stop"]["S3"]),
        "primary_RD_S1_S2": (1 - primary["eig_stop"]["S1"]) - (1 - primary["eig_stop"]["S2"]),
    }


def cluster_rd_primary() -> dict:
    """主种子、eig_stop、S1 vs S3 的聚类 bootstrap 风险差。"""
    ds = load_dataset()
    split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), C.PRIMARY_SEED)
    idx = split_indices(split)
    ctx = build_context(ds, C.PRIMARY_SEED)
    traj_va = get_trajectories(ctx, ds, "val", "eig_dynamic")
    op = select_operating_point(traj_va["PS"], ds.y[idx["val"]], "S3")
    traj_te = get_trajectories(ctx, ds, "test", "eig_dynamic")
    out = evaluate_on_test(traj_te["PS"], rule_from_row(op))
    y = ds.y[idx["test"]]
    g = ds.group[idx["test"]]
    clusters = ds.frame["pattern_hash"].to_numpy()[idx["test"]]
    res = cluster_bootstrap(
        y, out["pred"], g, clusters, np.isin(g, [1, 2, 3]), g == 7,
        reps=C.BOOTSTRAP_REPS, seed=C.BOOTSTRAP_SEED,
    )
    res["operating_point"] = {k: op[k] for k in ("max_items", "min_items", "hi", "lo", "thr")}
    return res


def main() -> None:
    ds = load_dataset()
    metrics = _read("subgroup_metrics.csv")
    margins = _read("threshold_margin_analysis.csv")
    regression = _read("c1_regression.csv")
    abl = _read("selection_ablation.csv")
    cf = _read("early_stop_counterfactual.csv")
    mit = _read("simple_mitigation_results.csv")
    overall = _read("overall_metrics.csv")

    decision: dict = {
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "protocol": "EXPERIMENT_SPEC.md v1.0 (pre-registered)",
        "primary_seed": C.PRIMARY_SEED,
        "seeds": list(C.SEEDS),
        "recall_target": C.RECALL_TARGET,
        "spec_floor": C.SPEC_FLOOR,
        "data_scope": "internal exploratory / internal validation (single historical dataset)",
    }

    # ---------------- H1 ----------------
    h1 = h1_evidence(metrics)
    boot = cluster_rd_primary()
    h1["cluster_bootstrap_rd_ci"] = [boot["rd_ci_low"], boot["rd_ci_high"]]
    h1["cluster_bootstrap_rr_ci"] = [boot["rr_ci_low"], boot["rr_ci_high"]]
    h1["n_clusters"] = boot["n_clusters"]
    h1["pass"] = bool(
        h1["criterion_direction"]
        and h1["primary_RD_S1_S3"] >= 0.05
        and boot["rd_ci_low"] > 0
        and h1["primary_RD_S1_S2"] >= 0.03
    )
    decision["H1"] = h1

    # ---------------- H2 ----------------
    h2: dict = {"components": {}, "pass": False, "status": "NOT_RUN"}
    if margins is not None:
        bands = margins[margins["analysis"] == "margin_band"]
        sig_bands = bands[(bands["risk_difference"] > 0) & (bands["p_value"] < 0.05)]
        h2["components"]["a_margin_bands_significant"] = int(len(sig_bands))
        h2["components"]["a_pass"] = bool(len(sig_bands) >= 2)
        matched = margins[margins["analysis"] == "matched_pairs"]
        if len(matched):
            row = matched.iloc[0]
            h2["components"]["b_matched_rd"] = float(row["risk_difference"])
            h2["components"]["b_matched_p"] = float(row["p_mcnemar"])
            h2["components"]["b_n_pairs"] = int(row["n_pairs"])
            h2["components"]["b_pass"] = bool(
                row["risk_difference"] >= 0.03 and row["p_mcnemar"] < 0.05
            )
    if regression is not None:
        row = regression[regression["term"] == "S1"]
        if len(row):
            h2["components"]["c_s1_coef"] = float(row["coef"].iloc[0])
            h2["components"]["c_ci"] = [float(row["boot_ci_low"].iloc[0]), float(row["boot_ci_high"].iloc[0])]
            h2["components"]["c_pass"] = bool(
                row["coef"].iloc[0] > 0 and row["boot_ci_low"].iloc[0] > 0
            )
    passed = [v for k, v in h2["components"].items() if k.endswith("_pass")]
    h2["n_components_pass"] = int(sum(bool(x) for x in passed))
    h2["pass"] = h2["n_components_pass"] >= 2
    h2["status"] = "OK" if passed else "NOT_RUN"
    decision["H2"] = h2

    # ---------------- H3 ----------------
    h3: dict = {"a": {}, "b": {}, "pass": False}
    if abl is not None:
        ranges = {}
        for seed in C.SEEDS:
            for budget in (10, 20):
                part = abl[(abl["seed"] == seed) & (abl["budget"] == budget) & (abl["subgroup"] == "S1")]
                ranges[f"{seed}_{budget}"] = float(part["recall"].max() - part["recall"].min()) if len(part) else float("nan")
        n_ok = sum(1 for k, v in ranges.items() if v >= 0.10)
        h3["a"] = {
            "s1_recall_range_by_seed_budget": ranges,
            "n_cells_ge_10pp": n_ok,
            "n_cells": len(ranges),
            "pass": bool(n_ok >= len(ranges) * 0.75),
        }
    if cf is not None and metrics is not None:
        share = []
        gains = []
        for seed in C.SEEDS:
            rows = _sub(metrics, method="eig_stop", seed=seed, subgroup="S1", operating_point="val_selected")
            if len(rows):
                fn = float(rows["FN"].iloc[0])
                fn_early = float(rows["FN_early_stop"].iloc[0])
                share.append(fn_early / fn if fn else float("nan"))
            dis = cf[(cf["seed"] == seed) & (cf["case"] == "disable_negative_stop") & (cf["subgroup"] == "S1")]
            base = _sub(metrics, method="eig_stop", seed=seed, subgroup="S1", operating_point="val_selected")
            if len(dis) and len(base):
                gains.append(float(dis["recall"].iloc[0]) - float(base["recall"].iloc[0]))
        h3["b"] = {
            "fn_early_stop_share_S1": share,
            "median_share": float(np.nanmedian(share)) if share else float("nan"),
            "recall_gain_when_disabling": gains,
            "n_seeds_gain_ge_5pp": int(sum(1 for g in gains if g >= 0.05)),
            "n_seeds": len(gains),
            "pass": bool(
                share and np.nanmedian(share) >= 0.5 and sum(1 for g in gains if g >= 0.05) >= 3
            ),
        }
    h3["pass"] = bool(h3["a"].get("pass") or h3["b"].get("pass"))
    decision["H3"] = h3

    # ---------------- H4 ----------------
    h4: dict = {"components": {}, "pass": False}
    oracle = _read("oracle_continuation_diagnostic.csv")
    if oracle is not None:
        eig_rows = oracle[oracle["policy"] == "eig_continue"]
        if len(eig_rows):
            h4["components"]["eig_flipped_within_10_rate_by_seed"] = dict(
                zip(eig_rows["seed"].astype(int).astype(str), eig_rows["flipped_within_10_rate"].astype(float))
            )
            h4["components"]["eig_flipped_within_10_rate_median"] = float(
                eig_rows["flipped_within_10_rate"].median()
            )
            h4["components"]["c1_pass"] = bool(
                eig_rows["flipped_within_10_rate"].median() >= 0.30
            )
        orc = oracle[oracle["policy"] == "oracle_factor_first"]
        if len(orc):
            h4["supplementary_oracle"] = {
                "flipped_within_10_rate_by_seed": dict(
                    zip(orc["seed"].astype(int).astype(str), orc["flipped_within_10_rate"].astype(float))
                ),
                "flipped_within_10_rate_median": float(orc["flipped_within_10_rate"].median()),
                "flipped_rate_median": float(orc["flipped_rate"].median()),
                "extra_items_median_median": float(orc["extra_items_median"].median()),
                "role": "诊断上界（读取完整答卷确定最大因子），不参与预注册判定",
            }
    if mit is not None and metrics is not None:
        base_cost = {}
        for seed in C.SEEDS:
            row = _sub(overall, method="fixed_greedy_stop", seed=seed, operating_point="val_selected")
            if len(row):
                base_cost[seed] = float(row["mean_items"].iloc[0])
        solved = False
        detail = {}
        for variant in mit["variant"].unique():
            ok_all = True
            for seed in C.SEEDS:
                s1 = _sub(mit, variant=variant, seed=seed, subgroup="S1")
                g = _sub(overall, seed=seed)
                if not len(s1):
                    ok_all = False
                    break
                rec = float(s1["recall"].iloc[0])
                if rec < 0.90:
                    ok_all = False
                if seed in base_cost and float(s1["mean_items"].iloc[0]) > 1.2 * base_cost[seed]:
                    ok_all = False
            detail[variant] = bool(ok_all)
            solved = solved or ok_all
        h4["components"]["mitigations"] = detail
        h4["components"]["c2_pass"] = bool(not solved)
    passed = [v for k, v in h4["components"].items() if k.endswith("_pass")]
    h4["n_components_pass"] = int(sum(bool(x) for x in passed))
    h4["pass"] = all(bool(h4["components"].get(k)) for k in ("c1_pass", "c2_pass") if k in h4["components"]) and len(passed) == 2
    decision["H4"] = h4

    # ---------------- 裁决 ----------------
    h1p, h2p, h3p, h4p = (decision[k]["pass"] for k in ("H1", "H2", "H3", "H4"))
    rd = decision["H1"]["primary_RD_S1_S3"]
    if h1p and h2p and (h3p or h4p) and rd >= 0.10:
        verdict = "GO"
    elif h1p and (h2p or h3p or h4p) and rd >= 0.05:
        verdict = "CONDITIONAL_GO"
    else:
        verdict = "NO_GO"
    decision["verdict"] = verdict
    decision["verdict_rule"] = (
        "GO: H1∧H2∧(H3∨H4) 且 RD≥10pp；CONDITIONAL_GO: H1 成立且 RD≥5pp 且其余至少一项成立；"
        "NO_GO: 其余情况"
    )
    decision["verdict_inputs"] = {"H1": h1p, "H2": h2p, "H3": h3p, "H4": h4p, "RD_S1_S3": rd}

    # 下一步建议（按预注册规则机械生成）
    if verdict == "GO":
        decision["next_step"] = "建议立项：风险感知的序贯选题 + 停止联合决策（以规则分解为状态特征）"
    elif verdict == "CONDITIONAL_GO":
        decision["next_step"] = "仅开展针对证据缺口的小规模补充实验，不直接进入完整算法开发"
    else:
        decision["next_step"] = "不以 C 作为核心创新点；保留负面结果并转向其他方向"

    out = C.OUTPUT_DIR / "research_decision.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(decision, fh, ensure_ascii=False, indent=2, default=float)
    print(json.dumps(decision, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
