"""统计工具：聚类 bootstrap、AUC/效应量、排序一致性、多重比较。

统一约定
--------
- 所有置信区间默认 95%，用**记录级聚类 bootstrap**（按 pattern_hash 聚类），
  因为重复答卷模式会给点估计带来虚高的精度。
- 效应量优先报告 Cliff's delta（有序分数、非参数、可解释为胜率差）；
  AUC 与 delta 的关系为 delta = 2*AUC - 1，两者只报其一并注明换算。
- 多重比较用 Benjamini–Hochberg FDR。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


# --------------------------------------------------------------------------
# 聚类 bootstrap
# --------------------------------------------------------------------------
def cluster_bootstrap_indices(
    clusters: np.ndarray, rng: np.random.Generator, n_boot: int
):
    """按聚类重抽样，返回每轮的记录索引。cluster id 需为可比对的数组。"""
    uniq, inv = np.unique(clusters, return_inverse=True)
    members = [np.where(inv == k)[0] for k in range(len(uniq))]
    n = len(uniq)
    for _ in range(n_boot):
        pick = rng.integers(0, n, size=n)
        yield np.concatenate([members[k] for k in pick])


def cluster_bootstrap_ci(
    clusters: np.ndarray,
    stat_fn,
    n_boot: int = 1000,
    seed: int = 20261124,
    alpha: float = 0.05,
    point: float | None = None,
) -> dict:
    """stat_fn(idx) -> float；返回点估计与百分位 CI。"""
    rng = np.random.default_rng(seed)
    vals = []
    for idx in cluster_bootstrap_indices(clusters, rng, n_boot):
        try:
            v = stat_fn(idx)
        except Exception:
            v = np.nan
        vals.append(v)
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if point is None:
        point = float(stat_fn(np.arange(len(clusters))))
    if vals.size < 20:
        return {"point": point, "lo": np.nan, "hi": np.nan, "n_boot": int(vals.size)}
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "n_boot": int(vals.size)}


# --------------------------------------------------------------------------
# 单变量效应
# --------------------------------------------------------------------------
def cliffs_delta(pos: np.ndarray, neg: np.ndarray) -> float:
    """Cliff's delta = P(pos>neg) - P(pos<neg)，用秩和快速算法。"""
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    u = stats.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(2.0 * u / (pos.size * neg.size) - 1.0)


def auc_score(score: np.ndarray, label: np.ndarray) -> float:
    """AUC，label=1 为正类。并列值按秩平均处理（与 sklearn 一致）。"""
    score = np.asarray(score, dtype=float)
    label = np.asarray(label).astype(bool)
    n1, n0 = int(label.sum()), int((~label).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = stats.rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def mutual_info_discrete(x: np.ndarray, y: np.ndarray) -> float:
    """离散互信息（nats），加极小平滑避免 log(0)。"""
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    n = x.size
    px = np.bincount(x.astype(np.int64))
    py = np.bincount(y.astype(np.int64))
    joint = np.zeros((px.size, py.size))
    np.add.at(joint, (x.astype(np.int64), y.astype(np.int64)), 1)
    pxy = joint / n
    px = px / n
    py = py / n
    nz = pxy > 0
    return float(np.sum(pxy[nz] * np.log(pxy[nz] / np.outer(px, py)[nz])))


def conditional_mi(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """I(X;Y|Z)，全部离散。"""
    x = np.asarray(x).ravel().astype(np.int64)
    y = np.asarray(y).ravel().astype(np.int64)
    z = np.asarray(z).ravel().astype(np.int64)
    n = x.size
    total = 0.0
    for zval in np.unique(z):
        m = z == zval
        w = m.sum() / n
        if m.sum() < 5:
            continue
        total += w * mutual_info_discrete(x[m], y[m])
    return float(total)


def conditional_entropy(y: np.ndarray, z: np.ndarray) -> float:
    y = np.asarray(y).ravel().astype(np.int64)
    z = np.asarray(z).ravel().astype(np.int64)
    n = y.size
    h = 0.0
    for zval in np.unique(z):
        m = z == zval
        p = np.bincount(y[m]) / m.sum()
        p = p[p > 0]
        h += (m.sum() / n) * float(-(p * np.log(p)).sum())
    return float(h)


# --------------------------------------------------------------------------
# 排序一致性
# --------------------------------------------------------------------------
def rank_agreement(a: np.ndarray, b: np.ndarray, k: int = 10) -> dict:
    """两组题目排序的一致性：Spearman、Kendall tau、top-k 重叠。"""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    spearman = float(stats.spearmanr(a, b).statistic)
    kendall = float(stats.kendalltau(a, b).statistic)
    top_a = set(np.argsort(-a)[:k].tolist())
    top_b = set(np.argsort(-b)[:k].tolist())
    return {
        "spearman": spearman,
        "kendall": kendall,
        f"top{k}_overlap": len(top_a & top_b),
        f"top{k}_jaccard": len(top_a & top_b) / max(1, len(top_a | top_b)),
    }


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini–Hochberg FDR，NaN 不参与校正（保留 NaN 输出）。

    早期版本对含 NaN 的输入返回全 NaN；现在只对有限 p 值排序校正，
    因此同一族里出现 NaN（如某题在子样本里无正类）不会污染其它题的 q 值。
    """
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    n = int(ok.sum())
    if n == 0:
        return out
    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx])]
    ranked = p[order]
    q = ranked * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out[order] = np.clip(q, 0, 1)
    return out


def wilson_ci(k: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "lo": float(np.percentile(means, 2.5)),
        "hi": float(np.percentile(means, 97.5)),
    }


@dataclass(frozen=True)
class EffectResult:
    auc: float
    delta: float
    p_value: float


def item_effect(score: np.ndarray, label: np.ndarray) -> EffectResult:
    score = np.asarray(score, dtype=float)
    label = np.asarray(label).astype(bool)
    if label.all() or (~label).all():
        return EffectResult(float("nan"), float("nan"), 1.0)
    auc = auc_score(score, label)
    delta = cliffs_delta(score[label], score[~label])
    p = float(stats.mannwhitneyu(score[label], score[~label]).pvalue)
    return EffectResult(auc, delta, p)
