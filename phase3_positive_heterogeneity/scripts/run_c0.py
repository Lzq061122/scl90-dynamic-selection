"""C0：阳性作答模式与隐性分层分析。

产出（全部写入 outputs/）：
  group_distribution.csv        各分组样本量与占比（交付物）
  group_reachability.csv        规则层可达性 + 见证答卷自校验
  group_by_split.csv            各分组在 train/val/test 的分布
  duplicate_impact.csv          重复答卷模式对各分组的影响
  components_overlap.csv        三项条件的重叠结构（UpSet 式计数）
  group_descriptives.csv        各分组总分/PST/最大因子均分的分布
  historical_fn_audit.csv       历史 82/72 漏报的复核（交付物）
  subgroup_metrics.csv          各方法 × 种子 × 亚组性能（交付物）
  subgroup_risk_comparison.csv  漏报风险差/风险比/区间（交付物）
  overall_metrics.csv           总体召回/特异/联合达标
  operating_points.csv          每个方法在每个种子上的验证集选参结果
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(REPO / "phase2_cost_sensitive" / "src"))
sys.path.insert(0, str(REPO / "src"))

from p3c import config as C  # noqa: E402
from p3c import groups as G  # noqa: E402
from p3c.data import load_dataset, split_indices  # noqa: E402
from p3c.engine import StopRule, apply_stop  # noqa: E402
from p3c.metrics import (  # noqa: E402
    binary_metrics,
    cluster_bootstrap,
    item_stats,
    risk_comparison,
    subgroup_metrics,
    wilson_ci,
)
from p3c.pipeline import (  # noqa: E402
    HISTORICAL_RULE,
    METHODS,
    build_context,
    evaluate_on_test,
    get_trajectories,
    rule_from_row,
    select_operating_point,
)

DESCRIPTIVE_COLS = ("total", "pst", "max_factor_mean")
_CTX_CACHE: dict = {}


def get_context(ds, seed):
    if seed not in _CTX_CACHE:
        _CTX_CACHE[seed] = build_context(ds, seed)
    return _CTX_CACHE[seed]


def q(x, p):
    return float(np.quantile(x, p)) if len(x) else float("nan")


def build_group_tables(ds) -> None:
    dist = G.group_distribution(ds.group, ds.y)
    dist["n_pct_of_all"] = dist["n"] / len(ds) * 100
    dist.to_csv(C.OUTPUT_DIR / "group_distribution.csv", index=False, encoding="utf-8-sig")

    reach = G.reachability_analysis()
    reach = reach.merge(G.reachability_notes(), on="group", how="left")
    observed = dist.set_index("group")["n"].to_dict()
    reach["n_observed"] = reach["group"].map(observed)
    reach["observed"] = reach["n_observed"] > 0
    reach.to_csv(C.OUTPUT_DIR / "group_reachability.csv", index=False, encoding="utf-8-sig")

    G.group_by_split(ds.frame, frozen_primary_split(ds)).to_csv(
        C.OUTPUT_DIR / "group_by_split.csv", index=False, encoding="utf-8-sig"
    )
    G.duplicate_impact(ds.frame).to_csv(
        C.OUTPUT_DIR / "duplicate_impact.csv", index=False, encoding="utf-8-sig"
    )
    G.components_overlap(ds.c1, ds.c2, ds.c3).to_csv(
        C.OUTPUT_DIR / "components_overlap.csv", index=False, encoding="utf-8-sig"
    )
    G.pairwise_component_counts(ds.c1, ds.c2, ds.c3).to_csv(
        C.OUTPUT_DIR / "components_pairwise.csv", index=False, encoding="utf-8-sig"
    )

    rows = []
    for code in G.COMBOS:
        m = ds.group == code
        if not m.any():
            rows.append({"group": G.group_name(code), "n": 0})
            continue
        row = {"group": G.group_name(code), "n": int(m.sum())}
        for col in DESCRIPTIVE_COLS:
            v = np.asarray(ds.__dict__[col])[m]
            row.update(
                {
                    f"{col}_mean": float(v.mean()),
                    f"{col}_sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
                    f"{col}_p10": q(v, 0.10),
                    f"{col}_p25": q(v, 0.25),
                    f"{col}_median": q(v, 0.50),
                    f"{col}_p75": q(v, 0.75),
                    f"{col}_p90": q(v, 0.90),
                }
            )
        rows.append(row)
    pd.DataFrame(rows).to_csv(
        C.OUTPUT_DIR / "group_descriptives.csv", index=False, encoding="utf-8-sig"
    )


_PRIMARY_SPLIT: np.ndarray | None = None


def frozen_primary_split(ds) -> np.ndarray:
    global _PRIMARY_SPLIT
    if _PRIMARY_SPLIT is None:
        from p3c.data import frozen_split

        _PRIMARY_SPLIT = frozen_split(
            ds.y, ds.frame["pattern_hash"].to_numpy(), C.SPLIT_SEED
        )
    return _PRIMARY_SPLIT


# --------------------------------------------------------------------------
# C0-3 历史漏报复核
# --------------------------------------------------------------------------
def historical_audit(ds) -> pd.DataFrame:
    rows: list[dict] = []

    def add(check, value, expected, status, evidence):
        rows.append(
            {
                "check": check,
                "value": value,
                "expected": expected,
                "status": status,
                "evidence": evidence,
            }
        )

    hist = pd.read_csv(C.HIST_ERROR_FILE)
    summ = json.loads(C.HIST_ERROR_SUMMARY.read_text(encoding="utf-8"))
    split = frozen_primary_split(ds)
    te = split_indices(split)["test"]
    pos_of = {r: i for i, r in enumerate(ds.frame["record_id"].to_numpy())}

    add("历史产物存在", True, True, "PASS" if C.HIST_ERROR_FILE.exists() else "FAIL",
        str(C.HIST_ERROR_FILE.name))
    my_ids = set(ds.frame["record_id"].to_numpy()[te].tolist())
    add(
        "测试集记录与历史逐条一致",
        len(my_ids & set(hist.record_id)),
        len(hist),
        "PASS" if my_ids == set(hist.record_id) else "FAIL",
        f"复现划分种子 {C.SPLIT_SEED}，record_id 交集 {len(my_ids & set(hist.record_id))}",
    )
    add("历史行数", len(hist), 2155, "PASS" if len(hist) == 2155 else "FAIL", "errors_phase2.csv")

    rows_arr = np.array([pos_of[r] for r in hist.record_id])
    y = ds.y[rows_arr]
    pred = hist.y_pred.to_numpy().astype(int)
    cost = hist.cost.to_numpy().astype(int)
    fn = (y == 1) & (pred == 0)
    fp = (y == 0) & (pred == 1)
    add("FN 数", int(fn.sum()), 82, "PASS" if int(fn.sum()) == 82 else "FAIL",
        "由归档 record_id 重新对齐后重算")
    add("FP 数", int(fp.sum()), 220, "PASS" if int(fp.sum()) == 220 else "FAIL",
        f"error_summary.json fp={summ['fp']}")
    rec = float(pred[y == 1].mean())
    add("测试集召回", round(rec, 6), 0.913228, "PASS" if abs(rec - 0.913228) < 1e-5 else "FAIL",
        "945 例阳性")
    add("FN 平均题量", round(float(cost[fn].mean()), 4), 10.0122,
        "PASS" if abs(cost[fn].mean() - 10.0122) < 1e-3 else "FAIL", "errors_phase2.csv cost")

    # 条件数分布：从原始答卷重算，不用历史派生列
    c1 = ds.total[rows_arr] >= C.C1_TOTAL_THRESHOLD
    c2 = ds.pst[rows_arr] > C.C2_PST_THRESHOLD
    c3 = ds.max_factor_mean[rows_arr] >= C.C3_FACTOR_THRESHOLD
    k = c1.astype(int) + c2.astype(int) + c3.astype(int)
    n_single = int((k[fn] == 1).sum())
    add("FN 中“仅满足一项条件”", n_single, 72, "PASS" if n_single == 72 else "FAIL",
        "C1/C2/C3 由原始 90 题重算")
    add("FN 平均总分", round(float(ds.total[rows_arr][fn].mean()), 3), 46.3,
        "PASS" if abs(ds.total[rows_arr][fn].mean() - 46.3) < 0.05 else "FAIL", "报告 §8.2")
    add("FN 平均最大因子均分", round(float(ds.max_factor_mean[rows_arr][fn].mean()), 4), 1.2176,
        "PASS" if abs(ds.max_factor_mean[rows_arr][fn].mean() - 1.2176) < 5e-3 else "FAIL",
        "报告 §8.2 记为 1.218")

    # 用归档轨迹反推停止规则
    PS = np.load(C.HIST_TRAJ_CACHE)["PS_te"]
    p_stop = PS[np.arange(len(cost)), cost]
    add("归档概率与轨迹自洽（最大绝对差）", float(np.abs(p_stop - hist.proba.to_numpy()).max()),
        0.0, "PASS" if np.abs(p_stop - hist.proba.to_numpy()).max() < 1e-9 else "FAIL",
        "probabilities 可由 traj_cache 精确重建")
    rule = StopRule(**HISTORICAL_RULE)
    out = apply_stop(PS, rule, k_total=20)
    cost_ok = bool(np.array_equal(out["cost"].astype(int), cost))
    pred_ok = bool(np.array_equal(out["pred"].astype(int), pred))
    add("停止规则可完全恢复成本", cost_ok, True, "PASS" if cost_ok else "FAIL",
        f"恢复参数 {HISTORICAL_RULE}")
    add("停止规则可完全恢复预测", pred_ok, True, "PASS" if pred_ok else "FAIL",
        f"恢复参数 {HISTORICAL_RULE}")
    reason = out["reason"][fn]
    add("FN 中提前判阴占比", round(float((reason == 3).mean()), 4), 0.7805,
        "PASS" if abs((reason == 3).mean() - 64 / 82) < 1e-6 else "FAIL", "报告 §8.2 记 78.0%")

    # 冻结模型 + 新引擎的独立重放
    try:
        import joblib

        frozen = joblib.load(REPO / "phase2_cost_sensitive" / "outputs" / "phase2_model.joblib")

        class _Adapter:
            def __init__(self, inner):
                self.inner = inner

            def predict_masked(self, Z):
                return self.inner.predict_masked(np.asarray(Z, dtype=float))

        from p3c.engine import generate_trajectories
        from p3c.orders import AssociationTables, EigSelector

        tables = AssociationTables(ds.X[split_indices(split)["train"]])
        sel = EigSelector(tables, pool=C.CANDIDATE_POOL)
        traj = generate_trajectories(
            _Adapter(frozen["model"]), ds.X[te], "eig_dynamic", 20, selector=sel
        )
        rep = apply_stop(traj["PS"], rule, k_total=20)
        add(
            "冻结模型重放：FN",
            int(((y == 1) & (rep["pred"] == 0)).sum()),
            82,
            "PASS" if int(((y == 1) & (rep["pred"] == 0)).sum()) == 82 else "FAIL",
            "冻结 joblib 模型 + 本轮引擎（EIG 与 p2 实现逐位一致）",
        )
    except Exception as exc:  # pragma: no cover - 记录而非中断
        add("冻结模型重放：FN", "ERROR", 82, "BLOCKED", f"{type(exc).__name__}: {exc}")

    df = pd.DataFrame(rows)
    df.to_csv(C.OUTPUT_DIR / "historical_fn_audit.csv", index=False, encoding="utf-8-sig")
    return df


# --------------------------------------------------------------------------
# C0-4 亚组性能
# --------------------------------------------------------------------------
def run_methods(ds, seeds=None, methods=None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seeds = tuple(seeds or C.SEEDS)
    method_items = {k: v for k, v in METHODS.items() if methods is None or k in methods}
    metric_rows: list[pd.DataFrame] = []
    overall_rows: list[dict] = []
    op_rows: list[dict] = []

    for seed in seeds:
        t0 = time.time()
        ctx = get_context(ds, seed)
        y_va = ds.y[ctx.idx["val"]]
        y_te = ds.y[ctx.idx["test"]]
        g_te = ds.group[ctx.idx["test"]]
        print(f"[seed {seed}] context ready ({time.time() - t0:.0f}s)", flush=True)

        for method, spec in method_items.items():
            strategy = spec["strategy"]
            stop_mode = spec["stop"]
            traj_va = get_trajectories(ctx, ds, "val", strategy)
            traj_te = get_trajectories(ctx, ds, "test", strategy, use_cache=True)
            op = select_operating_point(traj_va["PS"], y_va, stop_mode)
            rule = rule_from_row(op)
            out = evaluate_on_test(traj_te["PS"], rule)
            m_overall = binary_metrics(y_te, out["pred"])
            st = item_stats(out["cost"])
            overall_rows.append(
                {
                    "seed": seed,
                    "method": method,
                    "family": spec["family"],
                    "strategy": strategy,
                    "stop_mode": stop_mode,
                    "operating_point": "val_selected",
                    "budget": int(op["max_items"]),
                    "min_items": int(op["min_items"]),
                    "hi": float(op["hi"]),
                    "lo": float(op["lo"]),
                    "thr": float(op["thr"]),
                    "selection_reason": op["selection_reason"],
                    "n_feasible": op["n_feasible"],
                    "n_candidates": op["n_candidates"],
                    **{k: v for k, v in m_overall.items()},
                    "mean_items": st["mean_items"],
                    "median_items": st["median_items"],
                    "p90_items": st["p90_items"],
                    "joint_recall_spec": bool(
                        m_overall["recall"] >= C.RECALL_TARGET
                        and m_overall["specificity"] >= C.SPEC_FLOOR
                    ),
                }
            )
            op_rows.append({"seed": seed, "method": method, "operating_point": "val_selected", **op})

            tab = subgroup_metrics(y_te, out["pred"], out["cost"], out["reason"], g_te)
            tab.insert(0, "seed", seed)
            tab.insert(1, "method", method)
            tab.insert(2, "family", spec["family"])
            tab.insert(3, "operating_point", "val_selected")
            tab.insert(4, "budget", int(op["max_items"]))
            metric_rows.append(tab)

            # 历史操作点回放（仅 EIG+早停，用于与 82/72 直接对照）
            if method == "eig_stop" and seed == C.SPLIT_SEED:
                hist_rule = StopRule(**HISTORICAL_RULE)
                out_h = evaluate_on_test(traj_te["PS"], hist_rule)
                mh = binary_metrics(y_te, out_h["pred"])
                sth = item_stats(out_h["cost"])
                overall_rows.append(
                    {
                        "seed": seed,
                        "method": method,
                        "family": spec["family"],
                        "strategy": strategy,
                        "stop_mode": stop_mode,
                        "operating_point": "historical_fixed",
                        "budget": 20,
                        "min_items": 0,
                        "hi": 0.60,
                        "lo": 0.05,
                        "thr": 0.35,
                        "selection_reason": "recovered_from_archive",
                        "n_feasible": float("nan"),
                        "n_candidates": float("nan"),
                        **{k: v for k, v in mh.items()},
                        "mean_items": sth["mean_items"],
                        "median_items": sth["median_items"],
                        "p90_items": sth["p90_items"],
                        "joint_recall_spec": bool(
                            mh["recall"] >= C.RECALL_TARGET and mh["specificity"] >= C.SPEC_FLOOR
                        ),
                    }
                )
                tabh = subgroup_metrics(y_te, out_h["pred"], out_h["cost"], out_h["reason"], g_te)
                tabh.insert(0, "seed", seed)
                tabh.insert(1, "method", method)
                tabh.insert(2, "family", spec["family"])
                tabh.insert(3, "operating_point", "historical_fixed")
                tabh.insert(4, "budget", 20)
                metric_rows.append(tabh)
                op_rows.append(
                    {
                        "seed": seed,
                        "method": method,
                        "operating_point": "historical_fixed",
                        **HISTORICAL_RULE,
                        "selection_reason": "recovered_from_archive",
                    }
                )
            print(
                f"  {method:20s} budget={int(op['max_items']):2d} "
                f"cost={st['mean_items']:5.2f} recall={m_overall['recall']:.3f} "
                f"spec={m_overall['specificity']:.3f} [{op['selection_reason']}]",
                flush=True,
            )

    metrics_df = pd.concat(metric_rows, ignore_index=True)
    overall_df = pd.DataFrame(overall_rows)
    op_df = pd.DataFrame(op_rows)
    metrics_df.to_csv(C.OUTPUT_DIR / "subgroup_metrics.csv", index=False, encoding="utf-8-sig")
    overall_df.to_csv(C.OUTPUT_DIR / "overall_metrics.csv", index=False, encoding="utf-8-sig")
    op_df.to_csv(C.OUTPUT_DIR / "operating_points.csv", index=False, encoding="utf-8-sig")
    return metrics_df, overall_df, op_df


# --------------------------------------------------------------------------
# C0-5 风险比较
# --------------------------------------------------------------------------
def build_risk_tables(ds, metrics_df: pd.DataFrame) -> pd.DataFrame:
    pos_groups = {"G2": 2, "G3": 3, "G5": 5, "G6": 6, "G7": 7}
    pair_defs = [
        ("S1 vs S2", [1, 2, 3], [4, 5, 6]),
        ("S1 vs S3", [1, 2, 3], [7]),
        ("S2 vs S3", [4, 5, 6], [7]),
        ("G3 vs G5", [3], [5]),
        ("G3 vs G6", [3], [6]),
        ("G3 vs G7", [3], [7]),
        ("G2 vs G3", [2], [3]),
    ]
    rows = []
    for seed in C.SEEDS:
        ctx_group = None
        from p3c.data import frozen_split

        split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), seed)
        g_te = ds.group[split_indices(split)["test"]]
        ctx_group = g_te
        # 需要每个方法的逐样本预测：从缓存轨迹与操作点重算
        overall = pd.read_csv(C.OUTPUT_DIR / "overall_metrics.csv")
        for _, op in overall[overall["seed"] == seed].iterrows():
            method = op["method"]
            # 重新构造预测
            pred = _replay_predictions(ds, seed, method, op)
            y = ds.y[split_indices(split)["test"]]
            for label, a, b in pair_defs:
                ma = np.isin(ctx_group, a)
                mb = np.isin(ctx_group, b)
                sub = risk_comparison(y, pred, ctx_group, [(label, ma, mb)])
                sub["seed"] = seed
                sub["method"] = method
                sub["operating_point"] = op["operating_point"]
                rows.append(sub)
    df = pd.concat(rows, ignore_index=True)
    df = df[
        [
            "seed",
            "method",
            "operating_point",
            "comparison",
            "n_A",
            "fn_A",
            "fn_rate_A",
            "n_B",
            "fn_B",
            "fn_rate_B",
            "risk_difference",
            "rd_ci_low",
            "rd_ci_high",
            "risk_ratio",
            "rr_ci_low",
            "rr_ci_high",
            "test",
            "p_value",
            "p_holm",
            "reliable",
        ]
    ]
    df.to_csv(C.OUTPUT_DIR / "subgroup_risk_comparison.csv", index=False, encoding="utf-8-sig")
    return df


_PRED_CACHE: dict = {}


def _replay_predictions(ds, seed, method, op_row) -> np.ndarray:
    """按 (seed, method, 操作点) 重新得到测试集逐样本预测（带内存缓存）。"""
    key = (seed, method, str(op_row.get("operating_point")))
    if key in _PRED_CACHE:
        return _PRED_CACHE[key]
    ctx = get_context(ds, seed)
    strategy = METHODS[method]["strategy"]
    traj = get_trajectories(ctx, ds, "test", strategy)
    rule = rule_from_row(
        {
            "mode": METHODS[method]["stop"],
            "max_items": op_row["budget"],
            "min_items": op_row["min_items"],
            "hi": op_row["hi"],
            "lo": op_row["lo"],
            "thr": op_row["thr"],
        }
    )
    out = evaluate_on_test(traj["PS"], rule)
    _PRED_CACHE[key] = out["pred"]
    return out["pred"]


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(str(s) for s in C.SEEDS))
    ap.add_argument("--methods", default="")
    ap.add_argument("--skip-risk", action="store_true")
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(",") if s)
    methods = [m for m in args.methods.split(",") if m] or None

    C.ensure_dirs()
    ds = load_dataset()
    print(f"loaded n={len(ds)} positives={int(ds.y.sum())}", flush=True)
    part = G.verify_partition(ds.group, ds.y)
    assert part["all_assigned"] and part["positive_union_matches_y"], part

    build_group_tables(ds)
    print("group tables done", flush=True)
    hist = historical_audit(ds)
    print(hist[["check", "value", "expected", "status"]].to_string(index=False), flush=True)

    metrics_df, overall_df, op_df = run_methods(ds, seeds=seeds, methods=methods)
    if not args.skip_risk:
        risk = build_risk_tables(ds, metrics_df)
        print(f"risk comparisons: {len(risk)} rows", flush=True)
        print(risk[risk["seed"] == C.SPLIT_SEED][
            ["method", "operating_point", "comparison", "fn_rate_A", "fn_rate_B", "risk_ratio", "p_value", "p_holm"]
        ].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
