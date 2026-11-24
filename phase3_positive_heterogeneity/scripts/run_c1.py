"""C1：漏报机制研究。

产出（写入 outputs/）：
  threshold_margin_analysis.csv     阈值距离与识别难度（交付物，分段 + 匹配 + 回归）
  model_capability.csv              同预算下更换预测模型的效果
  selection_ablation.csv            固定预算下的选题机制对照（交付物）
  selection_information_diagnostics.csv  选题路径的信息获取诊断
  early_stop_counterfactual.csv     提前停止后继续提问的分析（交付物）
  simple_mitigation_results.csv     常规风险优化对照（交付物）
  c1_matching_diagnostics.csv       匹配分析的可比性诊断
  c1_regression.csv                 漏报的聚类稳健回归结果
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(REPO / "phase2_cost_sensitive" / "src"))
sys.path.insert(0, str(REPO / "src"))
warnings.filterwarnings("ignore")

from p3c import config as C  # noqa: E402
from p3c.data import frozen_split, load_dataset, split_indices  # noqa: E402
from p3c.engine import StopRule, apply_stop, continue_from_state  # noqa: E402
from p3c.metrics import (  # noqa: E402
    binary_metrics,
    cluster_bootstrap,
    item_stats,
    subgroup_metrics,
    two_prop_test,
    wilson_ci,
)
from p3c.models import fit_model  # noqa: E402
from p3c.orders import EigSelector, fixed_plan  # noqa: E402
from p3c.pipeline import (  # noqa: E402
    KMAX,
    METHODS,
    build_context,
    evaluate_on_test,
    get_trajectories,
    rule_from_row,
    select_operating_point,
    select_threshold_only,
)

_CTX: dict = {}


def ctx_of(ds, seed):
    if seed not in _CTX:
        _CTX[seed] = build_context(ds, seed)
    return _CTX[seed]


# --------------------------------------------------------------------------
# C1-1 阈值距离
# --------------------------------------------------------------------------
def margin_frame(ds) -> pd.DataFrame:
    sd_total = float(np.std(ds.total, ddof=1))
    sd_pst = float(np.std(ds.pst, ddof=1))
    sd_mfac = float(np.std(ds.max_factor_mean, ddof=1))
    m1 = (ds.total - C.C1_TOTAL_THRESHOLD) / sd_total
    m2 = (ds.pst - C.C2_PST_THRESHOLD) / sd_pst
    m3 = (ds.max_factor_mean - C.C3_FACTOR_THRESHOLD) / sd_mfac
    sat = np.column_stack([m1 >= 0, m2 >= 0, m3 >= 0])
    margins = np.column_stack([m1, m2, m3])
    min_sat = np.where(sat.any(axis=1), np.where(sat, margins, np.inf).min(axis=1), np.nan)
    max_sat = np.where(sat.any(axis=1), np.where(sat, margins, -np.inf).max(axis=1), np.nan)
    return pd.DataFrame(
        {
            "margin_c1": m1,
            "margin_c2": m2,
            "margin_c3": m3,
            "min_satisfied_margin": min_sat,
            "max_satisfied_margin": max_sat,
            "n_satisfied": sat.sum(axis=1),
        }
    )


def c1_threshold_analysis(ds, margin: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), C.SPLIT_SEED)
    te = split_indices(split)["test"]
    ctx = ctx_of(ds, C.SPLIT_SEED)
    method = "eig_stop"
    traj = get_trajectories(ctx, ds, "val", METHODS[method]["strategy"])
    op = select_operating_point(traj["PS"], ds.y[ctx.idx["val"]], "S3")
    rule = rule_from_row(op)
    traj_te = get_trajectories(ctx, ds, "test", METHODS[method]["strategy"])
    out = evaluate_on_test(traj_te["PS"], rule)

    y = ds.y[te]
    g = ds.group[te]
    pred = out["pred"]
    m = margin.iloc[te].reset_index(drop=True)
    pos = y == 1
    fn = pos & (pred == 0)
    s1 = np.isin(g, [1, 2, 3])
    ms = m["min_satisfied_margin"].to_numpy()

    bands = [(0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, np.inf)]
    rows = []
    for lo, hi in bands:
        sel = pos & (ms >= lo) & (ms < hi)
        n = int(sel.sum())
        if n == 0:
            rows.append({"margin_band": f"[{lo},{hi})", "n": 0})
            continue
        n_s1 = int((sel & s1).sum())
        n_s23 = int((sel & ~s1).sum())
        fn_s1 = int((sel & s1 & fn).sum())
        fn_s23 = int((sel & ~s1 & fn).sum())
        rows.append(
            {
                "margin_band": f"[{lo},{hi})",
                "n": n,
                "n_S1": n_s1,
                "fn_S1": fn_s1,
                "fn_rate_S1": fn_s1 / n_s1 if n_s1 else float("nan"),
                "n_S2S3": n_s23,
                "fn_S2S3": fn_s23,
                "fn_rate_S2S3": fn_s23 / n_s23 if n_s23 else float("nan"),
                "risk_difference": (fn_s1 / n_s1 if n_s1 else np.nan)
                - (fn_s23 / n_s23 if n_s23 else np.nan),
                "risk_ratio": (fn_s1 / n_s1) / (fn_s23 / n_s23)
                if (n_s1 and n_s23 and fn_s23)
                else float("nan"),
                "p_value": two_prop_test(fn_s1, n_s1, fn_s23, n_s23)["p_value"],
            }
        )
    stratum_df = pd.DataFrame(rows)

    # 匹配：S1 阳性 1:1 最近邻匹配到 S2/S3 阳性（按 min_satisfied_margin，caliper 0.2 SD）
    caliper = 0.2
    idx_s1 = np.where(pos & s1)[0]
    idx_ref = np.where(pos & ~s1)[0]
    used = set()
    pairs = []
    for i in idx_s1:
        if not idx_ref.size:
            break
        d = np.abs(ms[idx_ref] - ms[i])
        d = np.where([j in used for j in idx_ref], np.inf, d)
        j = int(np.argmin(d))
        if d[j] <= caliper:
            used.add(idx_ref[j])
            pairs.append((i, idx_ref[j]))
    if pairs:
        a = np.array([p[0] for p in pairs])
        b = np.array([p[1] for p in pairs])
        fn_a, fn_b = int(fn[a].sum()), int(fn[b].sum())
        n_pairs = len(pairs)
        only_a = int((fn[a] & ~fn[b]).sum())
        only_b = int((~fn[a] & fn[b]).sum())
        # 配对风险差：McNemar 精确检验
        from scipy import stats

        p_mcnemar = (
            float(stats.binomtest(only_a, only_a + only_b, 0.5).pvalue)
            if (only_a + only_b) > 0
            else float("nan")
        )
        match_row = {
            "n_pairs": n_pairs,
            "fn_matched_S1": fn_a,
            "fn_matched_S2S3": fn_b,
            "fn_rate_S1": fn_a / n_pairs,
            "fn_rate_S2S3": fn_b / n_pairs,
            "risk_difference": (fn_a - fn_b) / n_pairs,
            "rd_ci_low": _pair_rd_ci(fn_a, fn_b, n_pairs)[0],
            "rd_ci_high": _pair_rd_ci(fn_a, fn_b, n_pairs)[1],
            "discordant_S1_only": only_a,
            "discordant_S2S3_only": only_b,
            "p_mcnemar": p_mcnemar,
            "caliper": caliper,
            "n_S1_positive": int(len(idx_s1)),
            "matched_share_of_S1": n_pairs / max(1, len(idx_s1)),
        }
    else:
        match_row = {"n_pairs": 0, "matched_share_of_S1": 0.0}

    diag = pd.DataFrame(
        [
            {
                "n_positive": int(pos.sum()),
                "n_S1": int((pos & s1).sum()),
                "n_S2S3": int((pos & ~s1).sum()),
                "median_margin_S1": float(np.nanmedian(ms[pos & s1])),
                "median_margin_S2S3": float(np.nanmedian(ms[pos & ~s1])),
                "share_S1_margin_below_0.25": float(np.mean(ms[pos & s1] < 0.25)),
                "share_S2S3_margin_below_0.25": float(np.mean(ms[pos & ~s1] < 0.25)),
                "spearman_margin_vs_fn": float(
                    pd.Series(ms[pos]).corr(pd.Series(fn[pos].astype(float)), method="spearman")
                ),
                "overlap_region_note": (
                    "S1 与 S2/S3 的 min_satisfied_margin 分布大量重叠；"
                    "亚组身份由三条阈值决定，控制裕度后仍保留的差异才可解释为“非阈值距离”"
                ),
            }
        ]
    )
    return stratum_df, pd.DataFrame([match_row]), diag


def _pair_rd_ci(a: int, b: int, n: int) -> tuple[float, float]:
    """配对风险差的 Wald 区间（考虑配对相关）。"""
    if n == 0:
        return (float("nan"), float("nan"))
    from scipy import stats

    d = (a - b) / n
    # 方差：Var(p1-p2) = (p12 + p21 - (p1-p2)^2)/n，用 2x2 表近似
    se = np.sqrt(max((a + b) / n - d * d, 1e-12) / n)
    z = 1.959963984540054
    return (d - z * se, d + z * se)


def c1_regression(ds, margin: pd.DataFrame, reps: int = 500) -> pd.DataFrame:
    """漏报的线性概率模型 + 聚类 bootstrap（按答卷模式）。"""
    from sklearn.linear_model import LogisticRegression

    split = frozen_split(ds.y, ds.frame["pattern_hash"].to_numpy(), C.SPLIT_SEED)
    te = split_indices(split)["test"]
    ctx = ctx_of(ds, C.SPLIT_SEED)
    traj_va = get_trajectories(ctx, ds, "val", "eig_dynamic")
    op = select_operating_point(traj_va["PS"], ds.y[ctx.idx["val"]], "S3")
    out = evaluate_on_test(get_trajectories(ctx, ds, "test", "eig_dynamic")["PS"], rule_from_row(op))
    y = ds.y[te]
    g = ds.group[te]
    m = margin.iloc[te].reset_index(drop=True)
    pos = y == 1
    fn = (pos & (out["pred"] == 0)).astype(int)

    X = pd.DataFrame(
        {
            "S1": np.isin(g, [1, 2, 3]).astype(float),
            "min_satisfied_margin": m["min_satisfied_margin"].to_numpy(),
            "total_z": (ds.total[te] - ds.total.mean()) / ds.total.std(ddof=1),
            "pst_z": (ds.pst[te] - ds.pst.mean()) / ds.pst.std(ddof=1),
            "log_items": np.log1p(out["cost"].astype(float)),
            "early_negative": (out["reason"] == 3).astype(float),
        }
    ).loc[pos]
    yy = fn[pos]
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(X.to_numpy(), yy)
    base = dict(zip(X.columns, clf.coef_[0]))

    clusters = ds.frame["pattern_hash"].to_numpy()[te][pos]
    uniq, inv = np.unique(clusters, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    members = [order[bounds[i] : bounds[i + 1]] for i in range(len(uniq))]
    rng = np.random.default_rng(C.BOOTSTRAP_SEED)
    Xa = X.to_numpy()
    boot = []
    for _ in range(reps):
        pick = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[p] for p in pick])
        yb = yy[idx]
        if yb.min() == yb.max():
            continue
        clf_b = LogisticRegression(C=1.0, max_iter=1000).fit(Xa[idx], yb)
        boot.append(clf_b.coef_[0])
    boot = np.asarray(boot)
    rows = []
    for i, name in enumerate(X.columns):
        lo, hi = (
            np.quantile(boot[:, i], [0.025, 0.975]) if len(boot) else (np.nan, np.nan)
        )
        rows.append(
            {
                "term": name,
                "coef": base[name],
                "boot_ci_low": float(lo),
                "boot_ci_high": float(hi),
                "n_boot": int(len(boot)),
                "n_clusters": int(len(uniq)),
                "n_positive": int(pos.sum()),
                "n_fn": int(fn[pos].sum()),
            }
        )
    df = pd.DataFrame(rows)
    df.attrs["note"] = (
        "亚组身份由三条阈值确定性决定，与三个裕度变量存在结构性共线；"
        "系数不解释为独立因果效应，只用于判断控制裕度/题量/早停后 S1 是否仍有残余差异。"
    )
    return df


# --------------------------------------------------------------------------
# C1-2 模型能力
# --------------------------------------------------------------------------
def c1_model_capability(ds, seeds) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        ctx = ctx_of(ds, seed)
        y_va = ds.y[ctx.idx["val"]]
        y_te = ds.y[ctx.idx["test"]]
        g_te = ds.group[ctx.idx["test"]]
        X_tr = ds.X[ctx.idx["train"]]
        for model_name in C.MODEL_NAMES:
            if model_name == "hgb":
                model = ctx.model
            else:
                model = fit_model(model_name, X_tr, ds.y[ctx.idx["train"]], seed)
            from p3c.engine import generate_trajectories

            plan_va = fixed_plan(ctx.orders["greedy_order"], len(ctx.idx["val"]), KMAX)
            plan_te = fixed_plan(ctx.orders["greedy_order"], len(ctx.idx["test"]), KMAX)
            ps_va = generate_trajectories(
                model, ds.X[ctx.idx["val"]], "fixed", KMAX, plan=plan_va
            )["PS"]
            ps_te = generate_trajectories(
                model, ds.X[ctx.idx["test"]], "fixed", KMAX, plan=plan_te
            )["PS"]
            for budget in (10, 20):
                op = select_threshold_only(ps_va, y_va, budget)
                rule = StopRule(mode="S0", max_items=budget, thr=float(op["thr"]))
                out = apply_stop(ps_te, rule, k_total=KMAX)
                m = binary_metrics(y_te, out["pred"])
                tab = subgroup_metrics(y_te, out["pred"], out["cost"], out["reason"], g_te)
                for _, r in tab.iterrows():
                    if r["subgroup"] in ("G2", "G3", "G5", "G6", "G7", "S1", "S2", "S3"):
                        rows.append(
                            {
                                "seed": seed,
                                "model": model_name,
                                "budget": budget,
                                "thr": float(op["thr"]),
                                "subgroup": r["subgroup"],
                                "positives": r["positives"],
                                "recall": r["recall"],
                                "FN": r["FN"],
                                "overall_recall": m["recall"],
                                "overall_specificity": m["specificity"],
                            }
                        )
            print(f"  [model {model_name} seed {seed}] done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.OUTPUT_DIR / "model_capability.csv", index=False, encoding="utf-8-sig")
    return df


# --------------------------------------------------------------------------
# C1-3 选题消融
# --------------------------------------------------------------------------
def c1_selection_ablation(ds, seeds) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    diag_rows = []
    for seed in seeds:
        ctx = ctx_of(ds, seed)
        y_va = ds.y[ctx.idx["val"]]
        y_te = ds.y[ctx.idx["test"]]
        g_te = ds.group[ctx.idx["test"]]
        for strategy in C.STRATEGIES:
            traj_va = get_trajectories(ctx, ds, "val", strategy)
            traj_te = get_trajectories(ctx, ds, "test", strategy)
            for budget in C.BUDGETS:
                op = select_threshold_only(traj_va["PS"], y_va, budget)
                rule = StopRule(mode="S0", max_items=budget, thr=float(op["thr"]))
                out = apply_stop(traj_te["PS"], rule, k_total=KMAX)
                m = binary_metrics(y_te, out["pred"])
                tab = subgroup_metrics(y_te, out["pred"], out["cost"], out["reason"], g_te)
                for _, r in tab.iterrows():
                    if r["subgroup"] in ("G2", "G3", "G5", "G6", "G7", "S1", "S2", "S3"):
                        rows.append(
                            {
                                "seed": seed,
                                "strategy": strategy,
                                "budget": budget,
                                "thr": float(op["thr"]),
                                "subgroup": r["subgroup"],
                                "positives": r["positives"],
                                "recall": r["recall"],
                                "FN": r["FN"],
                                "overall_recall": m["recall"],
                                "overall_specificity": m["specificity"],
                                "balanced_accuracy": m["balanced_accuracy"],
                            }
                        )
                # 信息诊断：C3-only 阳性的“决定性因子”覆盖率
                items = traj_te["items"][:, :budget]
                c3only = np.where(g_te == 3)[0]
                if c3only.size:
                    fac_idx = _decisive_factor(ds, ctx.idx["test"])
                    asked_in_fac = 0
                    for i in c3only:
                        f = fac_idx[i]
                        asked_in_fac += int(
                            np.isin(items[i], np.asarray(C.FACTOR_ITEMS[C.MAIN_FACTORS[f]]) - 1).sum()
                        )
                    diag_rows.append(
                        {
                            "seed": seed,
                            "strategy": strategy,
                            "budget": budget,
                            "n_c3_only": int(c3only.size),
                            "mean_decisive_factor_items_asked": asked_in_fac / c3only.size,
                            "mean_decisive_factor_size": float(
                                np.mean([C.FACTOR_SIZE[C.MAIN_FACTORS[f]] for f in fac_idx[c3only]])
                            ),
                            "row_filled_share": float(
                                np.mean(
                                    [
                                        np.isin(
                                            items[i],
                                            np.asarray(
                                                C.FACTOR_ITEMS[C.MAIN_FACTORS[fac_idx[i]]]
                                            )
                                            - 1,
                                        ).sum()
                                        / C.FACTOR_SIZE[C.MAIN_FACTORS[fac_idx[i]]]
                                        for i in c3only
                                    ]
                                )
                            ),
                        }
                    )
            print(f"  [ablation {strategy} seed {seed}] done", flush=True)
    abl = pd.DataFrame(rows)
    abl.to_csv(C.OUTPUT_DIR / "selection_ablation.csv", index=False, encoding="utf-8-sig")
    diag = pd.DataFrame(diag_rows)
    diag.to_csv(
        C.OUTPUT_DIR / "selection_information_diagnostics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return abl, diag


def _decisive_factor(ds, rows) -> np.ndarray:
    """C3 的决定性因子（对 C3-only 阳性而言，就是唯一达标的那个因子）。"""
    fm = np.column_stack(
        [ds.X[rows][:, np.asarray(C.FACTOR_ITEMS[n]) - 1].mean(axis=1) for n in C.MAIN_FACTORS]
    )
    return fm.argmax(axis=1)


# --------------------------------------------------------------------------
# C1-4 早停反事实
# --------------------------------------------------------------------------
def c1_counterfactual(ds, seeds) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        ctx = ctx_of(ds, seed)
        y_va = ds.y[ctx.idx["val"]]
        y_te = ds.y[ctx.idx["test"]]
        g_te = ds.group[ctx.idx["test"]]
        traj_va = get_trajectories(ctx, ds, "val", "eig_dynamic")
        traj_te = get_trajectories(ctx, ds, "test", "eig_dynamic")
        op = select_operating_point(traj_va["PS"], y_va, "S3")
        rule = rule_from_row(op)
        out = evaluate_on_test(traj_te["PS"], rule)
        pos = y_te == 1
        fn_early = pos & (out["pred"] == 0) & (out["reason"] == 3)
        fn_budget = pos & (out["pred"] == 0) & (out["reason"] == 1)

        # 反事实：从停止状态继续提问（关闭提前判阴），最多到 KMAX
        cf = continue_from_state(
            ctx.model,
            ds.X[ctx.idx["test"]],
            np.where(fn_early)[0],
            traj_te["items"],
            out["cost"].astype(int),
            EigSelector(ctx.tables, pool=C.CANDIDATE_POOL),
            KMAX - rule.max_items,
            hi=rule.hi,
            thr=rule.thr,
        )
        n = int(fn_early.sum())
        if n:
            extra = cf["extra_items"]
            rows.append(
                {
                    "seed": seed,
                    "case": "original_eig_stop",
                    "budget": rule.max_items,
                    "min_items": rule.min_items,
                    "hi": rule.hi,
                    "lo": rule.lo,
                    "thr": rule.thr,
                    "n_fn": int(pos.sum() - out["pred"][pos].sum()),
                    "n_fn_early_negative": n,
                    "n_fn_budget": int(fn_budget.sum()),
                    "corrected_by_continuation": int(cf["flipped"].sum()),
                    "corrected_rate": float(cf["flipped"].mean()),
                    "extra_items_median": float(np.nanmedian(extra)) if np.any(~np.isnan(extra)) else float("nan"),
                    "extra_items_mean": float(np.nanmean(extra)) if np.any(~np.isnan(extra)) else float("nan"),
                    "extra_items_p90": float(np.nanpercentile(extra[~np.isnan(extra)], 90))
                    if np.any(~np.isnan(extra))
                    else float("nan"),
                    "note": "继续提问仅用于判断错误是否可纠正，不代表可部署收益",
                }
            )
        # 三种可部署变体：禁用提前判阴 / 延迟判阴 / 不早停
        from p3c.pipeline import MIN_ITEMS_GRID

        variants = {
            "disable_negative_stop": StopRule(
                mode="S1", max_items=rule.max_items, hi=rule.hi, thr=rule.thr
            ),
            "no_early_stop": StopRule(mode="S0", max_items=rule.max_items, thr=rule.thr),
        }
        best_delay = None
        for mi in MIN_ITEMS_GRID:
            cand = StopRule(
                mode="S3",
                max_items=rule.max_items,
                hi=rule.hi,
                lo=rule.lo,
                thr=rule.thr,
                min_items=mi,
            )
            o_va = apply_stop(traj_va["PS"], cand, k_total=rule.max_items)
            m_va = binary_metrics(y_va, o_va["pred"])
            if m_va["recall"] >= C.RECALL_TARGET and m_va["specificity"] >= C.SPEC_FLOOR:
                if best_delay is None or o_va["cost"].mean() < best_delay[1]:
                    best_delay = (cand, float(o_va["cost"].mean()), mi)
        if best_delay is not None:
            variants[f"delayed_negative_min_items_{best_delay[2]}"] = best_delay[0]

        for name, vrule in variants.items():
            o = apply_stop(traj_te["PS"], vrule, k_total=rule.max_items)
            m = binary_metrics(y_te, o["pred"])
            st = item_stats(o["cost"])
            tab = subgroup_metrics(y_te, o["pred"], o["cost"], o["reason"], g_te)
            for _, r in tab.iterrows():
                if r["subgroup"] in ("G3", "S1", "S2", "S3"):
                    rows.append(
                        {
                            "seed": seed,
                            "case": name,
                            "budget": vrule.max_items,
                            "min_items": vrule.min_items,
                            "hi": vrule.hi,
                            "lo": vrule.lo,
                            "thr": vrule.thr,
                            "subgroup": r["subgroup"],
                            "positives": r["positives"],
                            "recall": r["recall"],
                            "FN": r["FN"],
                            "FN_early_stop": r["FN_early_stop"],
                            "mean_items": st["mean_items"],
                            "overall_recall": m["recall"],
                            "overall_specificity": m["specificity"],
                            "joint": bool(
                                m["recall"] >= C.RECALL_TARGET
                                and m["specificity"] >= C.SPEC_FLOOR
                            ),
                        }
                    )
        print(f"  [counterfactual seed {seed}] done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.OUTPUT_DIR / "early_stop_counterfactual.csv", index=False, encoding="utf-8-sig")
    return df


# --------------------------------------------------------------------------
# C1-5 简单缓解
# --------------------------------------------------------------------------
def c1_mitigations(ds, seeds) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        ctx = ctx_of(ds, seed)
        tr = ctx.idx["train"]
        y_tr = ds.y[tr]
        X_tr = ds.X[tr]
        group_tr = ds.group[tr]
        y_va = ds.y[ctx.idx["val"]]
        y_te = ds.y[ctx.idx["test"]]
        g_te = ds.group[ctx.idx["test"]]

        w_bal = np.where(y_tr == 1, len(y_tr) / (2 * max(1, y_tr.sum())), len(y_tr) / (2 * max(1, (y_tr == 0).sum())))
        w_pos2 = np.where(y_tr == 1, 2.0, 1.0)
        w_sub = np.where(np.isin(group_tr, [1, 2, 3]) & (y_tr == 1), 3.0, 1.0)
        w_sub7 = np.where((group_tr == 3) & (y_tr == 1), 3.0, 1.0)

        variants = {
            "A_class_balanced": fit_model("hgb", X_tr, y_tr, seed, sample_weight=w_bal),
            "A_positive_x2": fit_model("hgb", X_tr, y_tr, seed, sample_weight=w_pos2),
            "B_S1_positive_x3": fit_model("hgb", X_tr, y_tr, seed, sample_weight=w_sub),
            "B_G3_positive_x3": fit_model("hgb", X_tr, y_tr, seed, sample_weight=w_sub7),
        }
        order = ctx.orders["greedy_order"]
        plan_va = fixed_plan(order, len(y_va), KMAX)
        plan_te = fixed_plan(order, len(y_te), KMAX)
        from p3c.engine import generate_trajectories

        for name, model in variants.items():
            ps_va = generate_trajectories(model, ds.X[ctx.idx["val"]], "fixed", KMAX, plan=plan_va)["PS"]
            ps_te = generate_trajectories(model, ds.X[ctx.idx["test"]], "fixed", KMAX, plan=plan_te)["PS"]
            op = select_operating_point(ps_va, y_va, "S3")
            rule = rule_from_row(op)
            out = apply_stop(ps_te, rule, k_total=KMAX)
            m = binary_metrics(y_te, out["pred"])
            st = item_stats(out["cost"])
            tab = subgroup_metrics(y_te, out["pred"], out["cost"], out["reason"], g_te)
            for _, r in tab.iterrows():
                if r["subgroup"] in ("G2", "G3", "S1", "S2", "S3"):
                    rows.append(
                        {
                            "seed": seed,
                            "variant": name,
                            "class": name[0],
                            "budget": rule.max_items,
                            "min_items": rule.min_items,
                            "hi": rule.hi,
                            "lo": rule.lo,
                            "thr": rule.thr,
                            "subgroup": r["subgroup"],
                            "positives": r["positives"],
                            "recall": r["recall"],
                            "FN": r["FN"],
                            "mean_items": st["mean_items"],
                            "overall_recall": m["recall"],
                            "overall_specificity": m["specificity"],
                            "joint": bool(
                                m["recall"] >= C.RECALL_TARGET
                                and m["specificity"] >= C.SPEC_FLOOR
                            ),
                        }
                    )
            print(f"  [mitigation {name} seed {seed}] cost={st['mean_items']:.2f} "
                  f"recall={m['recall']:.3f} spec={m['specificity']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.OUTPUT_DIR / "simple_mitigation_results.csv", index=False, encoding="utf-8-sig")
    return df


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(str(s) for s in C.SEEDS))
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    seeds = tuple(int(s) for s in args.seeds.split(",") if s)
    only = set(x for x in args.only.split(",") if x)

    C.ensure_dirs()
    ds = load_dataset()
    margin = margin_frame(ds)
    margin.to_csv(C.OUTPUT_DIR / "sample_margins.csv", index=False, encoding="utf-8-sig")

    if not only or "threshold" in only:
        t0 = time.time()
        strata, match, diag = c1_threshold_analysis(ds, margin)
        combo = pd.concat(
            [
                strata.assign(analysis="margin_band"),
                match.assign(analysis="matched_pairs"),
            ],
            ignore_index=True,
        )
        combo.to_csv(
            C.OUTPUT_DIR / "threshold_margin_analysis.csv", index=False, encoding="utf-8-sig"
        )
        diag.to_csv(
            C.OUTPUT_DIR / "c1_matching_diagnostics.csv", index=False, encoding="utf-8-sig"
        )
        reg = c1_regression(ds, margin)
        reg.to_csv(C.OUTPUT_DIR / "c1_regression.csv", index=False, encoding="utf-8-sig")
        print(f"[C1-1] done ({time.time() - t0:.0f}s)", flush=True)
        print(strata.to_string(index=False), flush=True)
        print(match.to_string(index=False), flush=True)
        print(reg.to_string(index=False), flush=True)

    if not only or "model" in only:
        df = c1_model_capability(ds, seeds)
        print(f"[C1-2] rows={len(df)}", flush=True)

    if not only or "ablation" in only:
        df, diag = c1_selection_ablation(ds, seeds)
        print(f"[C1-3] rows={len(df)}", flush=True)

    if not only or "counterfactual" in only:
        df = c1_counterfactual(ds, seeds)
        print(f"[C1-4] rows={len(df)}", flush=True)

    if not only or "mitigation" in only:
        df = c1_mitigations(ds, seeds)
        print(f"[C1-5] rows={len(df)}", flush=True)


if __name__ == "__main__":
    main()
