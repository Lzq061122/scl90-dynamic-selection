"""亚组指标、区间估计、效应量与多重比较。

约定
----
- 亚组指标只在**阳性样本**上计算 Recall / FNR；题量指标在该亚组全部样本上计算。
- “提前判阴”比例 = 该亚组内停止原因为 EARLY_NEGATIVE 的比例。
- `FN Early Stop` = 该亚组被漏报、且停止原因为提前判阴的样本数。
- 置信区间：比例用 Wilson；风险差用 Newcombe hybrid score；风险比用 Katz 对数法。
- 由于同一份答卷模式可能在数据集中出现多次，`cluster_bootstrap_*` 以
  `pattern_hash` 为聚类单位重采样，避免把重复记录当作独立证据。
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

Z_95 = 1.959963984540054


# --------------------------------------------------------------------------
# 基本区间与检验
# --------------------------------------------------------------------------
def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _log_rr_ci(a: int, n1: int, b: int, n2: int, z: float = Z_95):
    """Katz 对数法。a/n1 与 b/n2 是两组事件率。"""
    if min(n1, n2) <= 0 or a <= 0 or b <= 0:
        return (float("nan"), float("nan"))
    r1, r2 = a / n1, b / n2
    se = math.sqrt(1 / a - 1 / n1 + 1 / b - 1 / n2)
    log_rr = math.log(r1 / r2)
    return (math.exp(log_rr - z * se), math.exp(log_rr + z * se))


def _rd_ci_newcombe(a: int, n1: int, b: int, n2: int, z: float = Z_95):
    """Newcombe (1998) hybrid score 区间：风险差的推荐做法。"""
    if min(n1, n2) <= 0:
        return (float("nan"), float("nan"))
    p1, p2 = a / n1, b / n2
    l1, u1 = wilson_ci(a, n1, z)
    l2, u2 = wilson_ci(b, n2, z)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return (max(-1.0, lo), min(1.0, hi))


def two_prop_test(a: int, n1: int, b: int, n2: int) -> dict:
    """两比例检验：小样本用 Fisher 精确检验，否则用卡方（附 Fisher 结果）。"""
    if min(n1, n2) <= 0:
        return {"test": "none", "p_value": float("nan")}
    table = [[a, n1 - a], [b, n2 - b]]
    try:
        _, p_fisher = stats.fisher_exact(table)
    except Exception:
        p_fisher = float("nan")
    if min(n1, n2) >= 30 and min(a, n1 - a, b, n2 - b) >= 5:
        chi2, p_chi, _, _ = stats.chi2_contingency(table, correction=False)
        return {"test": "chi2", "statistic": float(chi2), "p_value": float(p_chi),
                "p_value_fisher": float(p_fisher)}
    return {"test": "fisher", "statistic": float("nan"), "p_value": float(p_fisher),
            "p_value_fisher": float(p_fisher)}


def holm_adjust(p_values) -> np.ndarray:
    """Holm–Bonferroni 校正；NaN 保持 NaN 且不占比较名额。"""
    p = np.asarray(p_values, dtype=float)
    out = np.full_like(p, np.nan)
    mask = ~np.isnan(p)
    idx = np.where(mask)[0]
    if idx.size == 0:
        return out
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * p[i]
        running = max(running, val)
        out[i] = min(1.0, running)
    return out


# --------------------------------------------------------------------------
# 基础指标
# --------------------------------------------------------------------------
def binary_metrics(y, pred, proba=None) -> dict:
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    pos, neg = tp + fn, tn + fp
    sens = tp / pos if pos else float("nan")
    spec = tn / neg if neg else float("nan")
    out = {
        "n": int(len(y)),
        "positives": pos,
        "negatives": neg,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "recall": sens,
        "specificity": spec,
        "balanced_accuracy": (sens + spec) / 2 if pos and neg else float("nan"),
        "accuracy": (tp + tn) / len(y) if len(y) else float("nan"),
        "recall_ci_low": wilson_ci(tp, pos)[0],
        "recall_ci_high": wilson_ci(tp, pos)[1],
        "specificity_ci_low": wilson_ci(tn, neg)[0],
        "specificity_ci_high": wilson_ci(tn, neg)[1],
    }
    if proba is not None and pos and neg:
        from sklearn.metrics import roc_auc_score

        out["auroc"] = float(roc_auc_score(y, proba))
        out["brier"] = float(np.mean((np.asarray(proba) - y) ** 2))
    return out


def item_stats(cost) -> dict:
    cost = np.asarray(cost, dtype=float)
    if cost.size == 0:
        return {"mean_items": float("nan"), "median_items": float("nan"), "p90_items": float("nan")}
    return {
        "mean_items": float(cost.mean()),
        "median_items": float(np.median(cost)),
        "p90_items": float(np.percentile(cost, 90)),
    }


def subgroup_metrics(
    y,
    pred,
    cost,
    reason,
    group,
    *,
    min_n_for_test: int = 30,
) -> pd.DataFrame:
    """按分组（G0..G7 与 S1..S3）输出 C0-4 要求的指标表。"""
    from .config import AGG_GROUPS, GROUP_LABELS, GROUP_NAMES

    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    cost = np.asarray(cost).astype(float)
    reason = np.asarray(reason).astype(int)
    group = np.asarray(group).astype(int)
    agg = np.where(group == 0, "", "")
    agg = np.empty(group.shape, dtype=object)
    agg[:] = ""
    for name, members in AGG_GROUPS.items():
        agg[np.isin(group, members)] = name

    rows = []
    subsets = [(GROUP_NAMES[c], group == c, GROUP_LABELS[GROUP_NAMES[c]]) for c in range(8)]
    for name in ("S1", "S2", "S3"):
        codes = [int(m[1:]) for m in AGG_GROUPS[name]]
        subsets.append((name, np.isin(group, codes), f"{name} 聚合组"))

    for name, mask, label in subsets:
        n = int(mask.sum())
        ysub = y[mask]
        psub = pred[mask]
        csub = cost[mask]
        rsub = reason[mask]
        pos = int(ysub.sum())
        tp = int(((ysub == 1) & (psub == 1)).sum())
        fn = int(((ysub == 1) & (psub == 0)).sum())
        fp = int(((ysub == 0) & (psub == 1)).sum())
        rec = tp / pos if pos else float("nan")
        lo, hi = wilson_ci(tp, pos)
        st = item_stats(csub)
        early_neg = int((rsub == 3).sum())
        fn_early = int(((ysub == 1) & (psub == 0) & (rsub == 3)).sum())
        rows.append(
            {
                "subgroup": name,
                "label": label,
                "N": n,
                "positives": pos,
                "TP": tp,
                "FN": fn,
                "FP": fp,
                "recall": rec,
                "recall_ci_low": lo,
                "recall_ci_high": hi,
                "FNR": 1 - rec if pos else float("nan"),
                "mean_items": st["mean_items"],
                "median_items": st["median_items"],
                "p90_items": st["p90_items"],
                "early_negative_rate": early_neg / n if n else float("nan"),
                "FN_early_stop": fn_early,
                "tests_reliable": bool(pos >= min_n_for_test),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 风险比较
# --------------------------------------------------------------------------
def risk_comparison(
    y,
    pred,
    group,
    pairs: list[tuple[str, np.ndarray, np.ndarray]],
    min_n: int = 30,
) -> pd.DataFrame:
    """成组漏报风险比较：FN 率差、风险比、区间与检验。

    pairs 的元素：(比较标签, 组 A 掩码, 组 B 掩码)，A 为“困难组”、B 为参照组。
    """
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    rows = []
    for label, ma, mb in pairs:
        ya, pa = y[ma], pred[ma]
        yb, pb = y[mb], pred[mb]
        na, nb = int(len(ya)), int(len(yb))
        fa = int(((ya == 1) & (pa == 0)).sum())
        fb = int(((yb == 1) & (pb == 0)).sum())
        ra = fa / na if na else float("nan")
        rb = fb / nb if nb else float("nan")
        rd = ra - rb
        rr = (ra / rb) if (rb and not math.isnan(rb) and rb > 0) else float("nan")
        rd_lo, rd_hi = _rd_ci_newcombe(fa, na, fb, nb)
        rr_lo, rr_hi = _log_rr_ci(fa, na, fb, nb)
        test = two_prop_test(fa, na, fb, nb)
        rows.append(
            {
                "comparison": label,
                "n_A": na,
                "fn_A": fa,
                "fn_rate_A": ra,
                "n_B": nb,
                "fn_B": fb,
                "fn_rate_B": rb,
                "risk_difference": rd,
                "rd_ci_low": rd_lo,
                "rd_ci_high": rd_hi,
                "risk_ratio": rr,
                "rr_ci_low": rr_lo,
                "rr_ci_high": rr_hi,
                "test": test["test"],
                "p_value": test["p_value"],
                "p_value_fisher": test.get("p_value_fisher", float("nan")),
                "reliable": bool(min(na, nb) >= min_n),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["p_holm"] = holm_adjust(df["p_value"].to_numpy())
    return df


def cluster_bootstrap(
    y,
    pred,
    group,
    clusters,
    group_a: np.ndarray,
    group_b: np.ndarray,
    reps: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """以答卷模式为聚类单位的分层 bootstrap（组 A / 组 B 的 FN 率差与风险比）。"""
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    clusters = np.asarray(clusters)
    uniq, inv = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(seed)

    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    members = [order[bounds[i] : bounds[i + 1]] for i in range(len(uniq))]

    in_a = np.asarray(group_a).astype(bool)
    in_b = np.asarray(group_b).astype(bool)
    diffs, ratios = [], []
    for _ in range(reps):
        pick = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[p] for p in pick])
        ya, pa = y[idx], pred[idx]
        ma, mb = in_a[idx], in_b[idx]
        na, nb = int(ma.sum()), int(mb.sum())
        if na == 0 or nb == 0:
            continue
        fa = int(((ya == 1) & (pa == 0) & ma).sum())
        fb = int(((ya == 1) & (pa == 0) & mb).sum())
        ra, rb = fa / na, fb / nb
        diffs.append(ra - rb)
        ratios.append(ra / rb if rb > 0 else np.nan)

    def _ci(v):
        v = np.asarray([x for x in v if not math.isnan(x)])
        if v.size == 0:
            return (float("nan"), float("nan"))
        return (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2)))

    return {
        "n_clusters": int(len(uniq)),
        "rd_ci_low": _ci(diffs)[0],
        "rd_ci_high": _ci(diffs)[1],
        "rr_ci_low": _ci(ratios)[0],
        "rr_ci_high": _ci(ratios)[1],
        "reps_used": len(diffs),
    }


# --------------------------------------------------------------------------
# 汇总一致性
# --------------------------------------------------------------------------
def aggregate_seed_metrics(per_seed: pd.DataFrame, keys=("method", "subgroup")) -> pd.DataFrame:
    """跨种子汇总：均值/标准差/极差，并保留每种子明细用于一致性检查。"""
    num = [
        "recall",
        "FNR",
        "mean_items",
        "median_items",
        "p90_items",
        "early_negative_rate",
    ]
    g = per_seed.groupby(list(keys), dropna=False)
    out = g[num].agg(["mean", "std", "min", "max", "count"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.reset_index()


def check_seed_consistency(per_seed: pd.DataFrame, keys=("method", "subgroup"), cols=("recall",)) -> pd.DataFrame:
    """检查“逐种子结果”与“汇总结果”是否自洽（均值应等于明细均值）。"""
    rows = []
    for kvals, part in per_seed.groupby(list(keys), dropna=False):
        for col in cols:
            vals = part[col].to_numpy(dtype=float)
            rows.append(
                {
                    "key": "|".join(map(str, kvals if isinstance(kvals, tuple) else (kvals,))),
                    "metric": col,
                    "n_seeds": int(len(vals)),
                    "mean_detail": float(np.nanmean(vals)),
                    "std_detail": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "has_nan": bool(np.isnan(vals).any()),
                }
            )
    return pd.DataFrame(rows)
