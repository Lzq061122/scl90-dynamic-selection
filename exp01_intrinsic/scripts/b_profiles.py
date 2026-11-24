"""EXP-01B：不同阳性模式（G0..G7）的作答特征与严重度控制。

核心问题
--------
1. 不同阳性群体的作答**结构（形状）**是否真的不同，还是只是整体严重程度不同？
2. 用严重度（total / pst）分层/匹配控制后，差异还剩多少？

实现要点
--------
* 只用 `exp01.data.get_dataset()` 载入数据；不解析原始 CSV；不改 `src/exp01/`。
* 离散 0–4 分量的逐题效应（Cliff's delta）用"值频数直方图"快速算，
  聚类 bootstrap（按 `pattern_hash`）也用加权直方图 -> 同一轮里同时得到
  delta 与均值的 CI，成本 ~3 ms/轮。
* 连续量（按 total 归一化后的 profile、回归残差）用 rankdata 求 U 统计量，
  再套 `stats.cluster_bootstrap_indices` 做聚类 bootstrap。
* 逐题扫描给 BH-FDR q（组内 90 题为一个 family，另给 5 组×90=450 的整体 q）。
* 关键结论在 4 个划分种子（20261021–24）的 train 子集上重复，报告稳定性。

输出（全部写入 outputs/b/ 与 outputs/figures/b/）
------------------------------------------------
b_item_profile.csv, b_group_summary.csv, b_severity_matched.csv,
b_structure_vs_severity.csv, b_item_shape_adjusted.csv, b_factor_profile.csv,
b_rule_floors.csv, b_seed_stability.csv, run_meta.json

运行：
    $env:PYTHONPATH="src"; $env:PYTHONIOENCODING="utf-8"; python scripts/b_profiles.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from exp01 import config, data, stats, viz  # noqa: E402

OUT = config.SUB_DIRS["b"]
FIG = config.SUB_FIG_DIRS["b"]

GROUP_ORDER = ("G0", "G2", "G3", "G5", "G6", "G7")   # 观测 n>=80 的群体 + 参照 G0
REF = "G0"
POSITIVE_GROUPS = ("G2", "G3", "G5", "G6", "G7")

N_BOOT_ORD = 1000      # 离散量的聚类 bootstrap 次数（快）
N_BOOT_STRAT = 400     # 分层合并统计的 bootstrap 次数
N_BOOT_CONT = 300      # 连续量（形状/均值）的 bootstrap 次数（慢）
N_BOOT_AGG = 400       # 组汇总指标

STRAT_MIN_N = 10       # 层内每侧最少样本（预声明）
TOTAL_BIN_W = 10       # total 分层带宽
PST_BIN_W = 5          # pst 分层带宽

VALUES = np.arange(5, dtype=float)
STRUCT_FEAT_C = 1.0    # 形状模型 L2 正则（预注册固定，不调）
N_FOLDS = 5

VALUE_THRESH = 0.10    # |delta| 达到该值才视为"有实质差异"
ALPHA = config.ALPHA


# ==========================================================================
# 基础工具
# ==========================================================================
def hist_counts(Xv: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """(m,90) 取值 0..4 的整数矩阵 -> (90,5) 频数（可加权）。"""
    out = np.empty((90, 5), dtype=np.float64)
    for j in range(90):
        col = Xv[:, j]
        out[j] = np.bincount(col, weights=w, minlength=5)[:5]
    return out


def counts_stats(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(90,5) 频数 -> 逐题均值与非零率。"""
    n = c.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = (c * VALUES).sum(axis=1) / n
        nz = c[:, 1:].sum(axis=1) / n
    return mean, nz


def delta_from_counts(cp: np.ndarray, cn: np.ndarray) -> np.ndarray:
    """逐题 Cliff's delta，由两组的 0..4 频数直接算出（ties 取平均秩）。"""
    c = cp + cn
    start = np.zeros_like(c)
    np.cumsum(c[:, :-1], axis=1, out=start[:, 1:])
    rank = start + (c + 1.0) / 2.0
    n1 = cp.sum(axis=1)
    n2 = cn.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = (cp * rank).sum(axis=1) - n1 * (n1 + 1.0) / 2.0
        d = 2.0 * u / (n1 * n2) - 1.0
    bad = (n1 <= 0) | (n2 <= 0)
    if bad.any():
        d = np.where(bad, np.nan, d)
    return d


def point_delta(Xg: np.ndarray, Xr: np.ndarray) -> np.ndarray:
    return delta_from_counts(hist_counts(Xg), hist_counts(Xr))


def cluster_weights(clusters: np.ndarray, n_boot: int, seed: int):
    """产出每轮的记录级权重（按聚类重抽样的 multiplicity）。"""
    _, inv = np.unique(clusters, return_inverse=True)
    nc = int(inv.max()) + 1
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(0, nc, size=nc)
        yield np.bincount(pick, minlength=nc).astype(np.float64)[inv]


def pct_ci(vals: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 20:
        return float("nan"), float("nan")
    lo, hi = np.percentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def cont_delta(Vp: np.ndarray, Vn: np.ndarray) -> np.ndarray:
    """连续量的逐列 Cliff's delta（ties 用平均秩，与 stats.cliffs_delta 一致）。"""
    V = np.vstack([Vp, Vn])
    n1, n2 = Vp.shape[0], Vn.shape[0]
    r = sps.rankdata(V, axis=0)
    u = r[:n1].sum(axis=0) - n1 * (n1 + 1.0) / 2.0
    return 2.0 * u / (n1 * n2) - 1.0


def cont_delta_boot(Vp, Vn, clusters, n_boot: int, seed: int) -> np.ndarray:
    """连续量 delta 的聚类 bootstrap；返回 (n_boot, 90)。"""
    V = np.vstack([Vp, Vn])
    n1 = Vp.shape[0]
    lab = np.zeros(V.shape[0], dtype=bool)
    lab[:n1] = True
    out = np.full((n_boot, V.shape[1]), np.nan)
    rng = np.random.default_rng(seed)
    for b, idx in enumerate(stats.cluster_bootstrap_indices(clusters, rng, n_boot)):
        ll = lab[idx]
        npos, nneg = int(ll.sum()), int((~ll).sum())
        if npos < 5 or nneg < 5:
            continue
        r = sps.rankdata(V[idx], axis=0)
        u = r[ll].sum(axis=0) - npos * (npos + 1.0) / 2.0
        out[b] = 2.0 * u / (npos * nneg) - 1.0
    return out


# --------------------------------------------------------------------------
# 分层
# --------------------------------------------------------------------------
def make_edges(values: np.ndarray, width: int, cap_hi: int | None = None) -> np.ndarray:
    vmax = float(np.nanmax(values))
    edges = list(np.arange(0, int(np.ceil(vmax / width)) * width + width, width, dtype=float))
    if cap_hi is not None:
        edges = [e for e in edges if e <= cap_hi] + [float(np.inf)]
    return np.asarray(edges, dtype=float)


def assign_strata(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """返回层编码（0..k-1）与层标签列表。"""
    codes = np.digitize(values, edges[1:-1], right=False)
    return codes


def strata_labels(edges: np.ndarray) -> list[str]:
    out = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        hi_s = "∞" if not np.isfinite(hi) else f"{hi:g}"
        out.append(f"[{lo:g},{hi_s})")
    return out


def stratified_delta(X: np.ndarray, lab: np.ndarray, strata: np.ndarray,
                     min_n: int = STRAT_MIN_N):
    """层内 delta 的 MH 式加权合并；返回 (pooled delta(90,), 明细 list)。"""
    k = int(strata.max()) + 1
    num = np.zeros(90)
    den = 0.0
    detail = []
    for s in range(k):
        m = strata == s
        mg = m & lab
        mr = m & ~lab
        n_g, n_r = int(mg.sum()), int(mr.sum())
        rec = {"stratum": s, "n_group": n_g, "n_ref": n_r, "eligible": False,
               "delta": None, "weight": 0.0}
        if n_g >= min_n and n_r >= min_n:
            d = point_delta(X[mg], X[mr])
            w = n_g * n_r / (n_g + n_r)
            rec.update(eligible=True, delta=d, weight=w)
            num += w * d
            den += w
        detail.append(rec)
    pooled = num / den if den > 0 else np.full(90, np.nan)
    return pooled, detail, den


# --------------------------------------------------------------------------
# 形状模型（交叉拟合，聚类安全）
# --------------------------------------------------------------------------
def group_folds(clusters: np.ndarray, k: int, seed: int) -> np.ndarray:
    uniq, inv = np.unique(clusters, return_inverse=True)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq.size)
    fold_of = np.empty(uniq.size, dtype=int)
    fold_of[perm] = np.arange(uniq.size) % k
    return fold_of[inv]


def crossfit_shape_score(P: np.ndarray, y: np.ndarray, clusters: np.ndarray,
                         k: int = N_FOLDS, seed: int = 0) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression

    yb = np.asarray(y).astype(bool)
    folds = group_folds(clusters, k, seed)
    score = np.full(yb.size, np.nan)
    for f in range(k):
        te = folds == f
        tr = ~te
        if tr.sum() < 50 or yb[tr].sum() < 10 or (~yb[tr]).sum() < 10 or te.sum() == 0:
            continue
        mu = P[tr].mean(axis=0)
        sd = P[tr].std(axis=0) + 1e-9
        m = LogisticRegression(C=STRUCT_FEAT_C, max_iter=5000)
        m.fit((P[tr] - mu) / sd, yb[tr])
        score[te] = m.decision_function((P[te] - mu) / sd)
    return score


def stratified_auc(score: np.ndarray, y: np.ndarray, strata: np.ndarray,
                   min_n: int = STRAT_MIN_N) -> tuple[float, float]:
    num = 0.0
    den = 0.0
    for s in np.unique(strata):
        m = strata == s
        if m.sum() < 2 * min_n:
            continue
        n1 = int(y[m].sum())
        n0 = int(m.sum() - n1)
        if n1 < min_n or n0 < min_n:
            continue
        a = stats.auc_score(score[m], y[m])
        num += n1 * n0 * a
        den += n1 * n0
    return (num / den if den > 0 else float("nan")), den


def boot_auc_bundle(score: np.ndarray, y: np.ndarray, clusters: np.ndarray,
                    strata: np.ndarray | None, n_boot: int, seed: int) -> dict:
    """固定打分函数下的 AUC 抽样不确定性（聚类 bootstrap；不含重训练方差）。

    返回 AUC、层内合并 AUC、以及保留率 (auc_strat-0.5)/(auc-0.5) 的 95% 百分位区间。
    """
    rng = np.random.default_rng(seed)
    yb = np.asarray(y).astype(bool)
    a_all, a_str, ret = [], [], []
    for idx in stats.cluster_bootstrap_indices(clusters, rng, n_boot):
        yy = yb[idx]
        if yy.sum() < 5 or (~yy).sum() < 5:
            continue
        sc = score[idx]
        a = stats.auc_score(sc, yy)
        a_all.append(a)
        if strata is not None:
            s = stratified_auc(sc, yy, strata[idx])[0]
            a_str.append(s)
            if np.isfinite(a) and abs(a - 0.5) > 1e-9 and np.isfinite(s):
                ret.append((s - 0.5) / (a - 0.5))
    out = {"auc_lo": np.nan, "auc_hi": np.nan, "strat_lo": np.nan,
           "strat_hi": np.nan, "ret_lo": np.nan, "ret_hi": np.nan}
    out["auc_lo"], out["auc_hi"] = pct_ci(np.asarray(a_all))
    out["strat_lo"], out["strat_hi"] = pct_ci(np.asarray(a_str))
    out["ret_lo"], out["ret_hi"] = pct_ci(np.asarray(ret))
    return out


# --------------------------------------------------------------------------
# 形状指标
# --------------------------------------------------------------------------
def centered_cos(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 0 else float("nan")


def l1_tv(a: np.ndarray, b: np.ndarray) -> float:
    return float(0.5 * np.abs(a - b).sum())


def nanmedian_abs(x) -> float:
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.median(np.abs(a))) if a.size else float("nan")


def sign_agree(a, b) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() == 0:
        return float("nan")
    return float(np.mean(np.sign(a[m]) == np.sign(b[m])))


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = x.size
    s = x.sum()
    if s <= 0:
        return float("nan")
    idx = np.arange(1, n + 1)
    return float((2 * (idx * x).sum()) / (n * s) - (n + 1) / n)


def hhi_norm(x: np.ndarray) -> float:
    s = np.asarray(x, dtype=float)
    tot = s.sum()
    if tot <= 0:
        return float("nan")
    share = s / tot
    k = share.size
    return float((np.sum(share ** 2) - 1.0 / k) / (1.0 - 1.0 / k))


def shar_entropy_norm(x: np.ndarray) -> float:
    s = np.asarray(x, dtype=float)
    tot = s.sum()
    if tot <= 0:
        return float("nan")
    p = (s / tot)[s > 0]
    return float(-(p * np.log(p)).sum() / np.log(s.size))


# ==========================================================================
# 数据准备
# ==========================================================================
def item_meta() -> pd.DataFrame:
    fac = data.item_factor_map()
    rows = []
    pos = 0
    for f in config.MAIN_FACTORS:
        for it in sorted(data.FACTOR_ITEMS[f]):
            pos += 1
            rows.append({"item": it, "factor": f, "display_order": pos})
    others = sorted(set(range(1, 91)) - set(fac))
    for it in others:
        pos += 1
        rows.append({"item": it, "factor": "other", "display_order": pos})
    df = pd.DataFrame(rows)
    assert len(df) == 90
    return df


def group_index(ds, split: str | None = None) -> dict[str, np.ndarray]:
    out = {}
    for g in GROUP_ORDER:
        m = ds.group_name == g
        if split is not None:
            m = m & (ds.split == split)
        out[g] = np.where(m)[0]
    return out


def tier_of(n: int) -> str:
    if n >= config.MIN_GROUP_N:
        return "正式"
    if n >= config.MIN_GROUP_N_SOFT:
        return "探索"
    return "仅计数"


# ==========================================================================
# PART 1：逐题作答画像
# ==========================================================================
def part1_item_profile(ds, idx, meta) -> pd.DataFrame:
    ref_idx = idx[REF]
    Xr = ds.X[ref_idx]
    base_m, base_nz = counts_stats(hist_counts(Xr))
    base_hi = (Xr >= 3).mean(axis=0)
    base_sd = Xr.std(axis=0, ddof=1)

    rows = []
    for g in GROUP_ORDER:
        gi = idx[g]
        Xg = ds.X[gi]
        n = gi.size
        cg = hist_counts(Xg)
        mean_g, nz_g = counts_stats(cg)
        hi_g = (Xg >= 3).mean(axis=0)
        sd_g = Xg.std(axis=0, ddof=1)

        if g == REF:
            delta = np.zeros(90)
            delta_lo = np.full(90, np.nan)
            delta_hi = np.full(90, np.nan)
            mean_lo = mean_hi = nz_lo = nz_hi = np.full(90, np.nan)
            pv = np.full(90, np.nan)
            nb = N_BOOT_AGG
            boot_mean = []
            boot_nz = []
            for w in cluster_weights(ds.pattern_hash[gi], N_BOOT_AGG, config.BOOTSTRAP_SEED):
                c = hist_counts(Xg, w)
                mm, nn = counts_stats(c)
                boot_mean.append(mm)
                boot_nz.append(nn)
            bm = np.asarray(boot_mean)
            bn = np.asarray(boot_nz)
            mean_lo = np.percentile(bm, 2.5, axis=0)
            mean_hi = np.percentile(bm, 97.5, axis=0)
            nz_lo = np.percentile(bn, 2.5, axis=0)
            nz_hi = np.percentile(bn, 97.5, axis=0)
        else:
            pooled = np.concatenate([gi, ref_idx])
            Xp = ds.X[pooled]
            lab = np.zeros(pooled.size, dtype=bool)
            lab[: gi.size] = True
            cl = ds.pattern_hash[pooled]

            delta = delta_from_counts(cg, hist_counts(Xr))
            pv = np.array([
                float(sps.mannwhitneyu(Xg[:, j], Xr[:, j]).pvalue) for j in range(90)
            ])

            b_delta, b_mean, b_nz = [], [], []
            for w in cluster_weights(cl, N_BOOT_ORD, config.BOOTSTRAP_SEED):
                wg, wr = w[lab], w[~lab]
                cg_b = hist_counts(Xp[lab], wg)
                cr_b = hist_counts(Xp[~lab], wr)
                b_delta.append(delta_from_counts(cg_b, cr_b))
                mm, nn = counts_stats(cg_b)
                b_mean.append(mm)
                b_nz.append(nn)
            bd = np.asarray(b_delta)
            delta_lo = np.nanpercentile(bd, 2.5, axis=0)
            delta_hi = np.nanpercentile(bd, 97.5, axis=0)
            bm = np.asarray(b_mean)
            bn = np.asarray(b_nz)
            mean_lo = np.nanpercentile(bm, 2.5, axis=0)
            mean_hi = np.nanpercentile(bm, 97.5, axis=0)
            nz_lo = np.nanpercentile(bn, 2.5, axis=0)
            nz_hi = np.nanpercentile(bn, 97.5, axis=0)
            nb = N_BOOT_ORD

        d = pd.DataFrame({
            "group": g,
            "group_label": config.GROUP_LABELS_ZH[g],
            "n_group": n,
            "tier": tier_of(n),
            "reference": REF,
            "n_reference": ref_idx.size,
            "item": meta["item"].to_numpy(),
            "factor": meta["factor"].to_numpy(),
            "display_order": meta["display_order"].to_numpy(),
            "mean": mean_g,
            "mean_ci_lo": mean_lo,
            "mean_ci_hi": mean_hi,
            "sd": sd_g,
            "nonzero_rate": nz_g,
            "nonzero_ci_lo": nz_lo,
            "nonzero_ci_hi": nz_hi,
            "high_rate_ge3": hi_g,
            "ref_mean": np.take(base_m, meta["item"].to_numpy() - 1),
            "ref_sd": np.take(base_sd, meta["item"].to_numpy() - 1),
            "ref_nonzero_rate": np.take(base_nz, meta["item"].to_numpy() - 1),
            "ref_high_rate_ge3": np.take(base_hi, meta["item"].to_numpy() - 1),
            "cliffs_delta": np.take(delta, meta["item"].to_numpy() - 1),
            "delta_ci_lo": np.take(delta_lo, meta["item"].to_numpy() - 1),
            "delta_ci_hi": np.take(delta_hi, meta["item"].to_numpy() - 1),
            "p_value": np.take(pv, meta["item"].to_numpy() - 1),
            "n_boot": nb,
        })
        rows.append(d)

    out = pd.concat(rows, ignore_index=True)
    # 逐题扫描的 BH-FDR：组内 90 题为 family；另给 5 组×90 的整体 q
    out["q_within_group"] = np.nan
    for g in GROUP_ORDER:
        if g == REF:
            continue
        m = out["group"] == g
        out.loc[m, "q_within_group"] = stats.bh_fdr(out.loc[m, "p_value"].to_numpy())
    q_all = np.full(len(out), np.nan)
    mpos = out["group"] != REF
    q_all[mpos] = stats.bh_fdr(out.loc[mpos, "p_value"].to_numpy())
    out["q_all"] = q_all
    out["significant"] = np.where(
        out["q_within_group"] < ALPHA, True, np.where(out["group"] == REF, np.nan, False)
    )
    return out


# ==========================================================================
# PART 2：群体汇总（集中度 / 稀疏度 / 严重度 / 熵）
# ==========================================================================
def part2_group_summary(ds, idx, item_df) -> pd.DataFrame:
    rows = []
    for g in GROUP_ORDER:
        gi = idx[g]
        Xg = ds.X[gi]
        n = gi.size
        total = ds.total[gi]
        pst = ds.pst[gi]
        cg = hist_counts(Xg)
        mean_g, nz_g = counts_stats(cg)

        def agg_from_counts(c, n_rec):
            m, nz = counts_stats(c)
            top10 = np.sort(m)[-10:].sum() / m.sum() if m.sum() > 0 else np.nan
            return {
                "gini": gini(m),
                "hhi": hhi_norm(m),
                "entropy": shar_entropy_norm(m),
                "top10_share": float(top10),
                "mean_item_mean": float(m.mean()),
                "nonzero_rate": float(nz.mean()),
            }

        point = agg_from_counts(cg, n)
        boot = []
        for w in cluster_weights(ds.pattern_hash[gi], N_BOOT_AGG, config.BOOTSTRAP_SEED):
            c = hist_counts(Xg, w)
            boot.append(agg_from_counts(c, n))
        def ci(key):
            v = np.array([b[key] for b in boot], dtype=float)
            return pct_ci(v)
        gini_lo, gini_hi = ci("gini")
        hhi_lo, hhi_hi = ci("hhi")
        ent_lo, ent_hi = ci("entropy")
        t10_lo, t10_hi = ci("top10_share")

        ans = np.bincount(Xg.ravel(), minlength=5)[:5] / Xg.size
        ans_p = ans[ans > 0]
        ans_ent = float(-(ans_p * np.log(ans_p)).sum() / np.log(5))

        rows.append({
            "group": g,
            "group_label": config.GROUP_LABELS_ZH[g],
            "n": n,
            "tier": tier_of(n),
            "positive": g != REF,
            "total_mean": float(total.mean()),
            "total_sd": float(total.std(ddof=1)),
            "total_p25": float(np.percentile(total, 25)),
            "total_median": float(np.median(total)),
            "total_p75": float(np.percentile(total, 75)),
            "total_min": int(total.min()),
            "total_max": int(total.max()),
            "pst_mean": float(pst.mean()),
            "pst_sd": float(pst.std(ddof=1)),
            "pst_min": int(pst.min()),
            "pst_max": int(pst.max()),
            "max_factor_mean_mean": float(ds.max_factor_mean[gi].mean()),
            "item_mean_avg": float(mean_g.mean()),
            "nonzero_rate_overall": point["nonzero_rate"],
            "high_rate_ge3_overall": float((Xg >= 3).mean()),
            "zero_score_share": float((Xg == 0).mean()),
            "gini_items": point["gini"],
            "gini_ci_lo": gini_lo,
            "gini_ci_hi": gini_hi,
            "hhi_items_norm": point["hhi"],
            "hhi_ci_lo": hhi_lo,
            "hhi_ci_hi": hhi_hi,
            "profile_entropy_norm": point["entropy"],
            "entropy_ci_lo": ent_lo,
            "entropy_ci_hi": ent_hi,
            "top10_item_share": point["top10_share"],
            "top10_ci_lo": t10_lo,
            "top10_ci_hi": t10_hi,
            "answer_entropy_norm": ans_ent,
            "all_zero_record_share": float((ds.total[gi] == 0).mean()),
            "mean_pattern_multiplicity": float(ds.pattern_size[gi].mean()),
            "n_unique_patterns": int(np.unique(ds.pattern_hash[gi]).size),
            "n_boot": N_BOOT_AGG,
        })
    return pd.DataFrame(rows)


def part2b_factor_profile(ds, idx) -> pd.DataFrame:
    rows = []
    for g in GROUP_ORDER:
        gi = idx[g]
        fm = ds.factor_means[gi]
        total = np.maximum(ds.total[gi], 1).astype(float)
        for j, f in enumerate(config.MAIN_FACTORS):
            items = np.asarray(data.FACTOR_ITEMS[f]) - 1
            mass = ds.X[gi][:, items].sum(axis=1) / total
            rows.append({
                "group": g,
                "n": int(gi.size),
                "factor": f,
                "factor_size": int(items.size),
                "factor_mean": float(fm[:, j].mean()),
                "factor_sd": float(fm[:, j].std(ddof=1)),
                "share_ge1": float((fm[:, j] >= 1.0).mean()),
                "mass_share": float(mass.mean()),
                "share_is_argmax": float((np.argmax(fm, axis=1) == j).mean()),
            })
    return pd.DataFrame(rows)


def part2c_rule_floors(ds, idx) -> pd.DataFrame:
    """把"规则直接定义的下限"与观测极值对照，区分规则必然与经验发现。"""
    rows = []
    for g in GROUP_ORDER:
        gi = idx[g]
        Xg = ds.X[gi]
        total = ds.total[gi]
        pst = ds.pst[gi]
        c1, c2, c3 = (g in ("G5", "G7")), (g in ("G2", "G6", "G7")), (g in ("G3", "G5", "G6", "G7"))
        floor_total = 70 if c1 else 0
        floor_pst = 44 if c2 else 0
        ceil_total = 69 if not c1 else 360
        ceil_pst = 43 if not c2 else 90
        argmax = np.argmax(ds.factor_means[gi], axis=1)
        at_c3_floor = []
        for k, r in enumerate(gi):
            if not c3:
                continue
            f = config.MAIN_FACTORS[argmax[k]]
            at_c3_floor.append(ds.factor_means[r, argmax[k]] >= 1.0)
        rows.append({
            "group": g,
            "n": int(gi.size),
            "rule_c1": c1, "rule_c2": c2, "rule_c3": c3,
            "implied_min_total": floor_total,
            "implied_max_total": ceil_total,
            "implied_min_pst": floor_pst,
            "implied_max_pst": ceil_pst,
            "implied_min_nonzero_rate": floor_pst / 90.0,
            "implied_min_total_if_pst_floor": floor_pst,
            "obs_total_min": int(total.min()),
            "obs_total_max": int(total.max()),
            "obs_pst_min": int(pst.min()),
            "obs_pst_max": int(pst.max()),
            "obs_nonzero_rate_min": float((Xg > 0).mean(axis=1).min()),
            "obs_nonzero_rate_mean": float((Xg > 0).mean(axis=1).mean()),
            "share_at_c3_floor": float(np.mean(at_c3_floor)) if at_c3_floor else float("nan"),
            "rule_satisfied_share": 1.0,
        })
    return pd.DataFrame(rows)


# ==========================================================================
# PART 3：逐题"形状 / 控制后"效应
# ==========================================================================
def stratified_point(Xp, lab, strat, min_n=STRAT_MIN_N):
    pooled, detail, den = stratified_delta(Xp, lab, strat, min_n)
    elig = [r for r in detail if r["eligible"]]
    support = 0.0
    if lab.sum() > 0:
        idx_g = np.where(lab)[0]
        sel = np.isin(strat[idx_g], [r["stratum"] for r in elig])
        support = float(sel.mean())
    return pooled, detail, den, support


def part3_item_shape_adjusted(ds, idx, meta) -> pd.DataFrame:
    rows = []
    ref_idx = idx[REF]
    for g in POSITIVE_GROUPS:
        gi = idx[g]
        pooled = np.concatenate([gi, ref_idx])
        Xi = ds.X[pooled]                      # int，用于直方图 delta
        Xp = Xi.astype(np.float64)             # float，用于归一化 profile 与残差
        lab = np.zeros(pooled.size, dtype=bool)
        lab[: gi.size] = True
        tot = ds.total[pooled].astype(np.float64)
        pst = ds.pst[pooled].astype(np.float64)
        cl = ds.pattern_hash[pooled]

        keep = tot > 0
        P = Xp[keep] / tot[keep][:, None]
        lab_k = lab[keep]
        cl_k = cl[keep]

        delta_shape = cont_delta(P[lab_k], P[~lab_k])

        # 回归残差化（逐题对 total / pst 做一元最小二乘，在合并样本上拟合）
        resid_delta = {}
        for name, v in (("total", tot), ("pst", pst)):
            vc = v - v.mean()
            sxx = float(vc @ vc)
            beta = (vc[:, None] * (Xp - Xp.mean(0))).sum(0) / sxx
            R = (Xp - Xp.mean(0)) - vc[:, None] * beta[None, :]
            resid_delta[name] = cont_delta(R[lab], R[~lab])

        edges_t = make_edges(ds.total, TOTAL_BIN_W)
        edges_p = make_edges(ds.pst, PST_BIN_W)
        st_t = assign_strata(ds.total[pooled], edges_t)
        st_p = assign_strata(ds.pst[pooled], edges_p)
        d_t, det_t, den_t, sup_t = stratified_point(Xi, lab, st_t)
        d_p, det_p, den_p, sup_p = stratified_point(Xi, lab, st_p)

        # 形状中位 |delta| 的聚类 bootstrap CI
        boot_shape = []
        n_boot_cont = N_BOOT_CONT
        for arr in cont_delta_boot(P[lab_k], P[~lab_k], cl_k, n_boot_cont, config.BOOTSTRAP_SEED):
            boot_shape.append(nanmedian_abs(arr))
        bs = np.asarray(boot_shape, dtype=float)
        shape_lo, shape_hi = pct_ci(bs)

        d_overall = point_delta(ds.X[gi], ds.X[ref_idx])
        base = pd.DataFrame({
            "group": g,
            "n_group": int(gi.size),
            "n_reference": int(ref_idx.size),
            "item": meta["item"].to_numpy(),
            "factor": meta["factor"].to_numpy(),
            "delta_overall": np.take(d_overall, meta["item"].to_numpy() - 1),
            "delta_shape_normalized": np.take(delta_shape, meta["item"].to_numpy() - 1),
            "delta_total_residual": np.take(resid_delta["total"], meta["item"].to_numpy() - 1),
            "delta_pst_residual": np.take(resid_delta["pst"], meta["item"].to_numpy() - 1),
            "delta_total_stratified": np.take(d_t, meta["item"].to_numpy() - 1),
            "delta_pst_stratified": np.take(d_p, meta["item"].to_numpy() - 1),
        })
        base["median_abs_delta_shape"] = nanmedian_abs(delta_shape)
        base["median_abs_delta_shape_ci_lo"] = shape_lo
        base["median_abs_delta_shape_ci_hi"] = shape_hi
        base["support_total_strat"] = sup_t
        base["support_pst_strat"] = sup_p
        base["n_eligible_total_strata"] = len([r for r in det_t if r["eligible"]])
        base["n_eligible_pst_strata"] = len([r for r in det_p if r["eligible"]])
        base["n_boot_shape"] = n_boot_cont
        notes = []
        if sup_t <= 0:
            notes.append("total维度与G0无共同支撑(C1规则定义)")
        if sup_p <= 0:
            notes.append("pst维度与G0无共同支撑(C2规则定义)")
        base["strat_note"] = "; ".join(notes) if notes else "两维度均可分层"
        rows.append(base)
    return pd.concat(rows, ignore_index=True)


# ==========================================================================
# PART 4：严重度分层匹配
# ==========================================================================
def strat_metrics(X, tot, lab, strat, k: int):
    """给定合并样本与层编码，返回逐层指标与层内合并指标（k = 层总数）。"""
    out = {"cos": [], "l1": [], "eu": [], "mean_abs": [], "n_g": [], "n_r": [],
           "eligible": [], "delta": None, "weight": 0.0}
    num = np.zeros(90)
    den = 0.0
    for s in range(k):
        m = strat == s
        mg = m & lab
        mr = m & ~lab
        n_g, n_r = int(mg.sum()), int(mr.sum())
        out["n_g"].append(n_g)
        out["n_r"].append(n_r)
        ok = n_g >= STRAT_MIN_N and n_r >= STRAT_MIN_N
        out["eligible"].append(ok)
        if not ok:
            out["cos"].append(np.nan)
            out["l1"].append(np.nan)
            out["eu"].append(np.nan)
            out["mean_abs"].append(np.nan)
            continue
        # 形状：按 total 归一化后的平均 profile
        keep_g = mg & (tot > 0)
        keep_r = mr & (tot > 0)
        pg = (X[keep_g] / tot[keep_g][:, None]).mean(axis=0)
        pr = (X[keep_r] / tot[keep_r][:, None]).mean(axis=0)
        out["cos"].append(centered_cos(pg, pr))
        out["l1"].append(l1_tv(pg, pr))
        out["eu"].append(float(np.linalg.norm(pg - pr)))
        d = point_delta(X[mg], X[mr])
        w = n_g * n_r / (n_g + n_r)
        num += w * d
        den += w
        out["mean_abs"].append(float(np.nanmean(np.abs(d))))
    if den > 0:
        out["delta"] = num / den
    out["den"] = den
    return out


def comparison_metrics(Xg, Xr, tot_g, tot_r):
    """不分层（ALL）的同一组指标。"""
    keep_g = tot_g > 0
    keep_r = tot_r > 0
    pg = (Xg[keep_g] / tot_g[keep_g][:, None]).mean(axis=0)
    pr = (Xr[keep_r] / tot_r[keep_r][:, None]).mean(axis=0)
    d = point_delta(Xg, Xr)
    return {
        "cos": centered_cos(pg, pr),
        "l1": l1_tv(pg, pr),
        "eu": float(np.linalg.norm(pg - pr)),
        "mean_abs": float(np.nanmean(np.abs(d))),
        "median_abs": float(np.nanmedian(np.abs(d))),
        "delta": d,
    }


def part4_severity_matched(ds, idx) -> pd.DataFrame:
    edges_t = make_edges(ds.total, TOTAL_BIN_W)
    edges_p = make_edges(ds.pst, PST_BIN_W)
    labels_t = strata_labels(edges_t)
    labels_p = strata_labels(edges_p)

    comparisons = []
    for g in POSITIVE_GROUPS:
        comparisons.append((g, REF))
    pairs = [("G3", "G2"), ("G6", "G2"), ("G6", "G3"), ("G5", "G3"),
             ("G7", "G3"), ("G7", "G5"), ("G7", "G2"), ("G7", "G6"),
             ("G5", "G2"), ("G5", "G6")]
    comparisons.extend(pairs)

    rows = []
    for g, ref in comparisons:
        gi, ri = idx[g], idx[ref]
        pooled = np.concatenate([gi, ri])
        Xp = ds.X[pooled]
        lab = np.zeros(pooled.size, dtype=bool)
        lab[: gi.size] = True
        tot = ds.total[pooled].astype(float)
        pst = ds.pst[pooled].astype(float)
        Xg, Xr = Xp[lab], Xp[~lab]
        tg, tr = tot[lab], tot[~lab]

        all_m = comparison_metrics(Xg, Xr, tg, tr)
        is_primary = ref == REF

        for var, edges, labels in (("total", edges_t, labels_t), ("pst", edges_p, labels_p)):
            strat = assign_strata(ds.total[pooled] if var == "total" else ds.pst[pooled], edges)
            st = strat_metrics(Xp, tot, lab, strat, len(labels))

            # ALL 行
            rows.append({
                "group": g, "reference": ref, "strat_var": var, "stratum": "ALL",
                "n_group": int(gi.size), "n_ref": int(ri.size), "eligible": True,
                "cos_centered": all_m["cos"], "l1_tv": all_m["l1"], "euclid": all_m["eu"],
                "mean_abs_delta": all_m["mean_abs"], "median_abs_delta": all_m["median_abs"],
                "weight": np.nan,
                "n_eligible_strata": int(sum(st["eligible"])),
                "support_share_group": np.nan,
                "retention_mean_abs": np.nan, "retention_median_abs": np.nan,
                "pooled_median_abs_delta_ci_lo": np.nan, "pooled_median_abs_delta_ci_hi": np.nan,
                "n_boot": 0,
            })

            # 逐层
            for si, s_label in enumerate(labels):
                ok = st["eligible"][si]
                rows.append({
                    "group": g, "reference": ref, "strat_var": var, "stratum": s_label,
                    "n_group": st["n_g"][si], "n_ref": st["n_r"][si], "eligible": bool(ok),
                    "cos_centered": st["cos"][si], "l1_tv": st["l1"][si],
                    "euclid": st["eu"][si], "mean_abs_delta": st["mean_abs"][si],
                    "median_abs_delta": np.nan, "weight": np.nan,
                    "n_eligible_strata": np.nan, "support_share_group": np.nan,
                    "retention_mean_abs": np.nan, "retention_median_abs": np.nan,
                    "pooled_median_abs_delta_ci_lo": np.nan, "pooled_median_abs_delta_ci_hi": np.nan,
                    "n_boot": 0,
                })

            # POOLED
            if st["delta"] is not None:
                pmed = nanmedian_abs(st["delta"])
                pmean = float(np.nanmean(np.abs(st["delta"])))
                cos_pooled = float(np.nanmean([c for c, e in zip(st["cos"], st["eligible"]) if e]))
                l1_pooled = float(np.nanmean([c for c, e in zip(st["l1"], st["eligible"]) if e]))
                eu_pooled = float(np.nanmean([c for c, e in zip(st["eu"], st["eligible"]) if e]))
            else:
                pmed = pmean = cos_pooled = l1_pooled = eu_pooled = np.nan

            elig_ids = [i for i, e in enumerate(st["eligible"]) if e]
            if st["delta"] is not None:
                support = float(np.isin(strat[lab], elig_ids).mean()) if elig_ids else 0.0
            else:
                support = 0.0

            ci_lo = ci_hi = np.nan
            n_boot_used = 0
            if st["delta"] is not None and is_primary:
                cl = ds.pattern_hash[pooled]
                elig = [i for i, e in enumerate(st["eligible"]) if e]
                meds = []
                for w in cluster_weights(cl, N_BOOT_STRAT, config.BOOTSTRAP_SEED + 1):
                    num = np.zeros(90)
                    den = 0.0
                    for s in elig:
                        m = strat == s
                        mg, mr = m & lab, m & ~lab
                        wg, wr = w[mg], w[mr]
                        if wg.sum() <= 0 or wr.sum() <= 0:
                            continue
                        cg = hist_counts(Xp[mg], wg)
                        cr = hist_counts(Xp[mr], wr)
                        ng, nr = float(wg.sum()), float(wr.sum())
                        d = delta_from_counts(cg, cr)
                        ww = ng * nr / (ng + nr)
                        num += ww * d
                        den += ww
                    if den > 0:
                        meds.append(nanmedian_abs(num / den))
                ci_lo, ci_hi = pct_ci(np.asarray(meds, dtype=float))
                n_boot_used = N_BOOT_STRAT

            rows.append({
                "group": g, "reference": ref, "strat_var": var, "stratum": "POOLED",
                "n_group": int(gi.size), "n_ref": int(ri.size),
                "eligible": bool(st["delta"] is not None),
                "cos_centered": cos_pooled, "l1_tv": l1_pooled, "euclid": eu_pooled,
                "mean_abs_delta": pmean, "median_abs_delta": pmed, "weight": st["den"],
                "n_eligible_strata": int(sum(st["eligible"])), "support_share_group": support,
                "retention_mean_abs": (pmean / all_m["mean_abs"]) if all_m["mean_abs"] > 0 else np.nan,
                "retention_median_abs": (pmed / all_m["median_abs"]) if all_m["median_abs"] > 0 else np.nan,
                "pooled_median_abs_delta_ci_lo": ci_lo, "pooled_median_abs_delta_ci_hi": ci_hi,
                "n_boot": n_boot_used,
            })
    return pd.DataFrame(rows)


# ==========================================================================
# PART 4b：total × pst 二维联合匹配（检验"单变量控制不足"）
# ==========================================================================
def joint_codes(tot, pst, edges_t, edges_p) -> tuple[np.ndarray, int]:
    kt = len(edges_t) - 1
    ct = assign_strata(tot, edges_t)
    cp = assign_strata(pst, edges_p)
    return ct * (len(edges_p) - 1) + cp, kt * (len(edges_p) - 1)


def part4b_joint(ds, idx) -> pd.DataFrame:
    edges_t = make_edges(ds.total, TOTAL_BIN_W)
    edges_p = make_edges(ds.pst, PST_BIN_W)
    comparisons = [(g, REF) for g in POSITIVE_GROUPS]
    comparisons += [("G3", "G2"), ("G6", "G2"), ("G6", "G3"), ("G5", "G3"),
                    ("G7", "G3"), ("G7", "G5"), ("G7", "G2"), ("G7", "G6"),
                    ("G5", "G2"), ("G5", "G6")]
    rows = []
    for g, ref in comparisons:
        gi, ri = idx[g], idx[ref]
        pooled = np.concatenate([gi, ri])
        X = ds.X[pooled]
        lab = np.zeros(pooled.size, dtype=bool)
        lab[: gi.size] = True
        tot = ds.total[pooled].astype(float)
        pst = ds.pst[pooled].astype(float)
        code, k = joint_codes(tot, pst, edges_t, edges_p)

        st = strat_metrics(X, tot, lab, code, k)
        allm = comparison_metrics(X[lab], X[~lab], tot[lab], tot[~lab])
        elig = [i for i, e in enumerate(st["eligible"]) if e]
        support_g = float(np.isin(code[lab], elig).mean()) if elig else 0.0
        support_r = float(np.isin(code[~lab], elig).mean()) if elig else 0.0
        pmed = nanmedian_abs(st["delta"]) if st["delta"] is not None else float("nan")
        cos_v = [c for c, e in zip(st["cos"], st["eligible"]) if e]
        rows.append({
            "group": g, "reference": ref,
            "n_group": int(gi.size), "n_ref": int(ri.size),
            "joint_bins": int(k),
            "n_eligible_strata": len(elig),
            "n_group_in_eligible": int(np.isin(code[lab], elig).sum()) if elig else 0,
            "n_ref_in_eligible": int(np.isin(code[~lab], elig).sum()) if elig else 0,
            "support_share_group": support_g,
            "support_share_ref": support_r,
            "median_abs_delta_all": allm["median_abs"],
            "median_abs_delta_joint": pmed,
            "retention_median_abs": (pmed / allm["median_abs"]) if allm["median_abs"] > 0 else np.nan,
            "cos_centered_all": allm["cos"],
            "cos_centered_joint_mean": float(np.mean(cos_v)) if cos_v else np.nan,
            "l1_tv_all": allm["l1"],
        })
    return pd.DataFrame(rows)


# ==========================================================================
# PART 5：形状差异 vs 程度差异
# ==========================================================================
def part5_structure_vs_severity(ds, idx, item_adj: pd.DataFrame) -> pd.DataFrame:
    edges_t = make_edges(ds.total, TOTAL_BIN_W)
    edges_p = make_edges(ds.pst, PST_BIN_W)
    rows = []
    ref_idx = idx[REF]
    for g in POSITIVE_GROUPS:
        gi = idx[g]
        pooled = np.concatenate([gi, ref_idx])
        lab = np.zeros(pooled.size, dtype=bool)
        lab[: gi.size] = True
        cl = ds.pattern_hash[pooled]
        tot = ds.total[pooled].astype(float)
        pst = ds.pst[pooled].astype(float)

        keep = tot > 0
        P = ds.X[pooled][keep].astype(np.float64) / tot[keep][:, None]
        y = lab[keep].astype(np.int8)
        clk = cl[keep]
        t_k, p_k = tot[keep], pst[keep]

        score = crossfit_shape_score(P, y, clk, N_FOLDS, seed=config.BOOTSTRAP_SEED)
        ok = np.isfinite(score)
        auc_shape = stats.auc_score(score[ok], y[ok])

        st_t = assign_strata(t_k, edges_t)
        st_p = assign_strata(p_k, edges_p)
        auc_shape_t, den_t = stratified_auc(score[ok], y[ok], st_t[ok])
        auc_shape_p, den_p = stratified_auc(score[ok], y[ok], st_p[ok])

        # 二维联合分层（total × pst）：单变量控制不足的检验
        code_j, k_j = joint_codes(tot, pst, edges_t, edges_p)
        jst = strat_metrics(ds.X[pooled], tot, lab, code_j, k_j)
        elig_j = [i for i, e in enumerate(jst["eligible"]) if e]
        support_j = float(np.isin(code_j[lab], elig_j).mean()) if elig_j else 0.0
        d_j = jst["delta"] if jst["delta"] is not None else np.full(90, np.nan)

        auc_total = stats.auc_score(t_k, y)
        auc_pst = stats.auc_score(p_k, y)
        auc_total_strat, _ = stratified_auc(t_k, y, st_t)
        auc_pst_strat, _ = stratified_auc(p_k, y, st_p)

        # 固定打分函数下的抽样不确定性（聚类 bootstrap，不含重训练方差）
        bt = boot_auc_bundle(score[ok], y[ok], clk[ok], st_t[ok], N_BOOT_STRAT,
                             config.BOOTSTRAP_SEED + 2)
        bp = boot_auc_bundle(score[ok], y[ok], clk[ok], st_p[ok], N_BOOT_STRAT,
                             config.BOOTSTRAP_SEED + 3)

        sub = item_adj[item_adj["group"] == g]
        med = {
            "overall": nanmedian_abs(sub["delta_overall"]),
            "shape": nanmedian_abs(sub["delta_shape_normalized"]),
            "total_resid": nanmedian_abs(sub["delta_total_residual"]),
            "pst_resid": nanmedian_abs(sub["delta_pst_residual"]),
            "total_strat": nanmedian_abs(sub["delta_total_stratified"]),
            "pst_strat": nanmedian_abs(sub["delta_pst_stratified"]),
        }
        rho_shape = float(sps.spearmanr(sub["delta_overall"], sub["delta_shape_normalized"],
                                        nan_policy="omit").statistic)
        rho_pst_strat = float(sps.spearmanr(sub["delta_overall"], sub["delta_pst_stratified"],
                                            nan_policy="omit").statistic)
        rho_total_strat = float(sps.spearmanr(sub["delta_overall"], sub["delta_total_stratified"],
                                              nan_policy="omit").statistic)
        sign_pst = sign_agree(sub["delta_overall"], sub["delta_pst_stratified"])
        sign_total = sign_agree(sub["delta_overall"], sub["delta_total_stratified"])
        support_total = float(sub["support_total_strat"].iloc[0])
        support_pst = float(sub["support_pst_strat"].iloc[0])
        med["joint_strat"] = nanmedian_abs(d_j)
        support_note = []
        if support_total <= 0:
            support_note.append("total维度与G0无共同支撑（C1规则定义）")
        if support_pst <= 0:
            support_note.append("pst维度与G0无共同支撑（C2规则定义）")
        if support_j <= 0:
            support_note.append("total×pst二维联合无共同支撑")

        def retention(a, b):
            base = a - 0.5
            return float((b - 0.5) / base) if abs(base) > 1e-9 else float("nan")

        rows.append({
            "group": g,
            "n_group": int(gi.size),
            "n_reference": int(ref_idx.size),
            "auc_total_level": auc_total,
            "delta_total_level": 2 * auc_total - 1,
            "auc_pst_level": auc_pst,
            "delta_pst_level": 2 * auc_pst - 1,
            "auc_total_level_stratified": auc_total_strat,
            "auc_pst_level_stratified": auc_pst_strat,
            "auc_shape_model": auc_shape,
            "auc_shape_model_ci_lo": bt["auc_lo"],
            "auc_shape_model_ci_hi": bt["auc_hi"],
            "delta_shape_model": 2 * auc_shape - 1,
            "auc_shape_model_strat_total": auc_shape_t,
            "auc_shape_model_strat_total_ci_lo": bt["strat_lo"],
            "auc_shape_model_strat_total_ci_hi": bt["strat_hi"],
            "auc_shape_model_strat_pst": auc_shape_p,
            "auc_shape_model_strat_pst_ci_lo": bp["strat_lo"],
            "auc_shape_model_strat_pst_ci_hi": bp["strat_hi"],
            "delta_shape_model_strat_total": 2 * auc_shape_t - 1,
            "delta_shape_model_strat_pst": 2 * auc_shape_p - 1,
            "auc_shape_retention_total": retention(auc_shape, auc_shape_t),
            "auc_shape_retention_total_ci_lo": bt["ret_lo"],
            "auc_shape_retention_total_ci_hi": bt["ret_hi"],
            "auc_shape_retention_pst": retention(auc_shape, auc_shape_p),
            "auc_shape_retention_pst_ci_lo": bp["ret_lo"],
            "auc_shape_retention_pst_ci_hi": bp["ret_hi"],
            "n_boot_auc": N_BOOT_STRAT,
            "median_abs_delta_overall": med["overall"],
            "median_abs_delta_shape": med["shape"],
            "median_abs_delta_total_residual": med["total_resid"],
            "median_abs_delta_pst_residual": med["pst_resid"],
            "median_abs_delta_total_stratified": med["total_strat"],
            "median_abs_delta_pst_stratified": med["pst_strat"],
            "median_abs_delta_joint_stratified": med["joint_strat"],
            "retention_item_joint_strat": med["joint_strat"] / med["overall"] if med["overall"] > 0 else np.nan,
            "support_joint_strat": support_j,
            "n_eligible_joint_strata": len(elig_j),
            "retention_item_total_residual": med["total_resid"] / med["overall"] if med["overall"] > 0 else np.nan,
            "retention_item_pst_residual": med["pst_resid"] / med["overall"] if med["overall"] > 0 else np.nan,
            "retention_item_total_strat": med["total_strat"] / med["overall"] if med["overall"] > 0 else np.nan,
            "retention_item_pst_strat": med["pst_strat"] / med["overall"] if med["overall"] > 0 else np.nan,
            "spearman_overall_vs_shape": rho_shape,
            "spearman_overall_vs_total_strat": rho_total_strat,
            "spearman_overall_vs_pst_strat": rho_pst_strat,
            "sign_agree_total_strat": sign_total,
            "sign_agree_pst_strat": sign_pst,
            "support_total_strat": support_total,
            "support_pst_strat": support_pst,
            "n_eligible_total_strata": int(sub["n_eligible_total_strata"].iloc[0]),
            "n_eligible_pst_strata": int(sub["n_eligible_pst_strata"].iloc[0]),
            "severity_control_identifiable": bool(support_total > 0 or support_pst > 0),
            "support_note": "; ".join(support_note) if support_note else "两个维度均有共同支撑",
            "share_all_zero_group": float((ds.total[gi] == 0).mean()),
            "n_boot_shape": int(sub["n_boot_shape"].iloc[0]),
        })
    return pd.DataFrame(rows)


# ==========================================================================
# PART 6：4 个划分种子的稳定性
# ==========================================================================
def part6_seed_stability(ds, meta) -> pd.DataFrame:
    edges_t = make_edges(ds.total, TOTAL_BIN_W)
    edges_p = make_edges(ds.pst, PST_BIN_W)
    rows = []
    for seed in config.SEEDS:
        if seed == config.SPLIT_SEED:
            ds_s = ds
        else:
            ds_s = data.get_dataset(seed)
        for scope in ("train", "full"):
            idx = group_index(ds_s, None if scope == "full" else "train")
            ref_idx = idx[REF]
            for g in POSITIVE_GROUPS:
                gi = idx[g]
                if gi.size < 20:
                    continue
                pooled = np.concatenate([gi, ref_idx])
                Xp = ds_s.X[pooled]
                lab = np.zeros(pooled.size, dtype=bool)
                lab[: gi.size] = True
                tot = ds_s.total[pooled].astype(float)
                pst = ds_s.pst[pooled].astype(float)
                Xg, Xr = Xp[lab], Xp[~lab]
                tg, tr = tot[lab], tot[~lab]

                allm = comparison_metrics(Xg, Xr, tg, tr)
                st_t = assign_strata(ds_s.total[pooled], edges_t)
                st_p = assign_strata(ds_s.pst[pooled], edges_p)
                d_t, det_t, _, sup_t = stratified_point(Xp, lab, st_t)
                d_p, det_p, _, sup_p = stratified_point(Xp, lab, st_p)

                P = Xp.astype(np.float64) / np.maximum(tot, 1)[:, None]
                keep = tot > 0
                score = crossfit_shape_score(P[keep], lab[keep].astype(np.int8),
                                             ds_s.pattern_hash[pooled][keep], N_FOLDS,
                                             seed=config.BOOTSTRAP_SEED)
                ok = np.isfinite(score)
                auc_shape = stats.auc_score(score[ok], lab[keep][ok].astype(np.int8))
                stp = assign_strata(pst[keep], edges_p)
                auc_sp, _ = stratified_auc(score[ok], lab[keep][ok].astype(np.int8), stp[ok])

                rows.append({
                    "seed": seed, "scope": scope, "group": g,
                    "n_group": int(gi.size),
                    "n_reference": int(ref_idx.size),
                    "median_abs_delta_overall": nanmedian_abs(allm["delta"]),
                    "median_abs_delta_total_strat": nanmedian_abs(d_t),
                    "median_abs_delta_pst_strat": nanmedian_abs(d_p),
                    "cos_centered": allm["cos"],
                    "l1_tv": allm["l1"],
                    "auc_shape_model": auc_shape,
                    "auc_shape_model_strat_pst": auc_sp,
                    "auc_shape_retention_pst": (auc_sp - 0.5) / (auc_shape - 0.5) if abs(auc_shape - 0.5) > 1e-9 else np.nan,
                    "support_total_strat": sup_t,
                    "support_pst_strat": sup_p,
                    "n_eligible_total_strata": len([r for r in det_t if r["eligible"]]),
                    "n_eligible_pst_strata": len([r for r in det_p if r["eligible"]]),
                })
    return pd.DataFrame(rows)


# ==========================================================================
# 图
# ==========================================================================
def fig_heatmaps(item_df: pd.DataFrame, meta: pd.DataFrame):
    viz.setup_style()
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    order = meta.sort_values("display_order")
    items = order["item"].to_numpy()
    groups = [g for g in GROUP_ORDER]

    def mat(col):
        pivot = item_df.pivot(index="group", columns="item", values=col)
        return pivot.loc[groups, items].to_numpy(dtype=float)

    # 因子分隔线
    bounds = []
    cum = 0
    for f in list(config.MAIN_FACTORS) + ["other"]:
        k = int((order["factor"] == f).sum())
        cum += k
        bounds.append((f, cum))
    sep = [b[1] - 0.5 for b in bounds[:-1]]

    # ---- 图 1：均值 + delta ----
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 6.0), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1]})
    m = mat("mean")
    im0 = axes[0].imshow(m, aspect="auto", cmap="YlOrRd", vmin=0, vmax=3)
    axes[0].set_yticks(range(len(groups)))
    axes[0].set_yticklabels([f"{g} (n={int(item_df[item_df['group'] == g]['n_group'].iloc[0])})"
                            for g in groups])
    axes[0].set_title("EXP-01B 群体×题目平均分（题目按因子分组，0–4 分制）", fontsize=10)
    cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.02, pad=0.01)
    cb0.set_label("平均分")

    d = mat("cliffs_delta")
    q = mat("q_within_group")
    dm = np.where((q < ALPHA) | np.isnan(q), d, np.nan)
    dm[0, :] = 0.0
    im1 = axes[1].imshow(dm, aspect="auto", cmap="RdBu_r",
                         norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1))
    axes[1].set_yticks(range(len(groups)))
    axes[1].set_yticklabels(groups)
    axes[1].set_title("与 G0 的逐题 Cliff's delta（仅显示 BH-FDR q<0.05；G0 行为 0）", fontsize=10)
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.02, pad=0.01)
    cb1.set_label("Cliff's delta")

    for ax in axes:
        for s in sep:
            ax.axvline(s, color="0.25", lw=0.8)
        ax.set_xticks(range(0, 90, 5))
        ax.set_xticklabels([str(i + 1) for i in range(0, 90, 5)], fontsize=7)
        ax.grid(False)
    for f, end in bounds:
        axes[0].text(end - 0.5 - 0.5 * (order["factor"] == f).sum(), -0.9, f,
                     ha="center", va="bottom", fontsize=6.5, rotation=0)
    axes[1].set_xlabel("题目编号（按 9 个因子 + 其他分组顺序）")
    fig.tight_layout()
    viz.save(fig, "b_group_item_heatmap.png", sub="b")

    # ---- 图 2：非零率 / 高分率 ----
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 6.0), sharex=True)
    for ax, col, title, cmap in (
        (axes[0], "nonzero_rate", "非零率（分数≥1 的题目占比）", "viridis"),
        (axes[1], "high_rate_ge3", "高分率（分数≥3 的题目占比）", "magma"),
    ):
        mm = mat(col)
        im = ax.imshow(mm, aspect="auto", cmap=cmap, vmin=0, vmax=max(0.35, np.nanmax(mm)))
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels([f"{g} (n={int(item_df[item_df['group'] == g]['n_group'].iloc[0])})"
                            for g in groups])
        ax.set_title(f"EXP-01B {title}", fontsize=10)
        cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
        cb.set_label("占比")
        for s in sep:
            ax.axvline(s, color="w", lw=0.8)
        ax.set_xticks(range(0, 90, 5))
        ax.set_xticklabels([str(i + 1) for i in range(0, 90, 5)], fontsize=7)
        ax.grid(False)
    axes[1].set_xlabel("题目编号（按因子分组顺序）")
    fig.tight_layout()
    viz.save(fig, "b_nonzero_rate_heatmap.png", sub="b")


def fig_severity(sv: pd.DataFrame, sm: pd.DataFrame, adj: pd.DataFrame):
    viz.setup_style()
    import matplotlib.pyplot as plt

    groups = list(POSITIVE_GROUPS)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))

    # A：三种口径下的 median |delta|
    ax = axes[0, 0]
    w = 0.26
    xs = np.arange(len(groups))
    series = (
        ("median_abs_delta_overall", "原始（未控制）", "#34495e"),
        ("median_abs_delta_pst_stratified", "pst 分层", "#2980b9"),
        ("median_abs_delta_total_stratified", "total 分层", "#16a085"),
    )
    for k, (col, lab, c) in enumerate(series):
        vals = sv[col].to_numpy(dtype=float)
        ax.bar(xs + (k - 1) * w, np.nan_to_num(vals, nan=0.0), width=w, label=lab, color=c)
        for xi, v in zip(xs, vals):
            if not np.isfinite(v):
                ax.text(xi + (k - 1) * w, 0.006, "×", ha="center", va="bottom",
                        fontsize=11, color="#c0392b")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{g}\nn={int(sv[sv['group'] == g]['n_group'].iloc[0])}" for g in groups])
    ax.set_ylabel("median |Cliff's delta|（90 题）")
    ax.set_title("A 控制严重度后逐题效应量的缩小（×=该维度无共同支撑）", fontsize=10)
    ax.legend(fontsize=7)

    # B：逐题 delta 原始 vs pst 分层
    ax = axes[0, 1]
    colors = viz.GROUP_COLORS
    for g in groups:
        s = adj[adj["group"] == g]
        ax.scatter(s["delta_overall"], s["delta_pst_stratified"], s=14, alpha=0.75,
                   label=g, color=colors[g])
    ax.plot([-1, 1], [-1, 1], color="0.5", lw=1, ls="--")
    ax.axhline(0, color="0.8", lw=0.7)
    ax.axvline(0, color="0.8", lw=0.7)
    ax.set_xlabel("原始逐题 delta")
    ax.set_ylabel("pst 层内合并 delta")
    ax.set_title("B 逐题：控制前 vs 控制后（虚线为等值线）", fontsize=10)
    ax.legend(fontsize=6, ncol=1, loc="upper left")

    # C：分层可用性（共同支撑）
    ax = axes[1, 0]
    ax.bar(xs - 0.24, sv["support_pst_strat"].to_numpy(), width=0.24,
           label="按 pst 分层", color="#2980b9")
    ax.bar(xs, sv["support_total_strat"].to_numpy(), width=0.24,
           label="按 total 分层", color="#16a085")
    ax.bar(xs + 0.24, sv["support_joint_strat"].to_numpy(), width=0.24,
           label="按 total×pst 联合分层", color="#c0392b")
    ax.set_xticks(xs)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("落在可比较层内的群体样本比例")
    ax.set_title("C 共同支撑：分层后还剩多少样本可比", fontsize=10)
    ax.legend(fontsize=7)

    # D：形状模型 AUC 控制前后
    ax = axes[1, 1]
    ax.bar(xs - 0.26, sv["auc_shape_model"].to_numpy(), width=0.26,
           label="形状模型 AUC（未分层）", color="#8e44ad")
    ax.bar(xs, sv["auc_shape_model_strat_pst"].to_numpy(), width=0.26,
           label="按 pst 分层后", color="#e67e22")
    ax.bar(xs + 0.26, sv["auc_shape_model_strat_total"].to_numpy(), width=0.26,
           label="按 total 分层后", color="#c0392b")
    ax.axhline(0.5, color="0.4", lw=0.9, ls=":")
    ax.set_xticks(xs)
    ax.set_xticklabels(groups)
    ax.set_ylabel("AUC（群体 vs G0）")
    ax.set_ylim(0.5, 1.02)
    ax.set_title("D 结构信号是否只是严重度代理", fontsize=10)
    ax.legend(fontsize=7)

    fig.suptitle("EXP-01B 严重度控制：结构差异 vs 程度差异", fontsize=11)
    fig.tight_layout()
    viz.save(fig, "b_severity_matched.png", sub="b")


# ==========================================================================
# main
# ==========================================================================
def main() -> None:
    t_start = time.time()
    config.ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    import matplotlib
    import scipy
    import sklearn

    print("=" * 78)
    print("EXP-01B 不同阳性模式的作答特征与严重度控制")
    print(f"python={sys.version.split()[0]} numpy={np.__version__} pandas={pd.__version__}")
    print(f"scipy={scipy.__version__} sklearn={sklearn.__version__} "
          f"matplotlib={matplotlib.__version__}")
    print(f"主种子={config.SPLIT_SEED} seeds={config.SEEDS} boot={N_BOOT_ORD}/{N_BOOT_STRAT}/"
          f"{N_BOOT_CONT} boot_seed={config.BOOTSTRAP_SEED}")
    print(f"分层: total 带宽={TOTAL_BIN_W} pst 带宽={PST_BIN_W} 层内最小 n={STRAT_MIN_N}")
    print("=" * 78)

    ds = data.get_dataset()
    meta = item_meta()
    idx = group_index(ds)
    for g in GROUP_ORDER:
        print(f"  {g}: n={idx[g].size:5d}  tier={tier_of(idx[g].size)}  "
              f"total_mean={ds.total[idx[g]].mean():7.2f}  pst_mean={ds.pst[idx[g]].mean():6.2f}")

    # --- 自检：直方图 delta 与共享实现一致 ---
    chk = delta_from_counts(hist_counts(ds.X[idx["G7"]]), hist_counts(ds.X[idx["G0"]]))
    ref_chk = np.array([stats.cliffs_delta(ds.X[idx["G7"]][:, j], ds.X[idx["G0"]][:, j])
                        for j in range(90)])
    chk_err = float(np.nanmax(np.abs(chk - ref_chk)))
    print(f"[check] 直方图 delta 与 stats.cliffs_delta 最大差 = {chk_err:.2e}")
    assert chk_err < 1e-9

    print("\n[1/6] 逐题作答画像 ...")
    item_df = part1_item_profile(ds, idx, meta)
    item_df.to_csv(OUT / "b_item_profile.csv", index=False, encoding="utf-8")
    print(f"      -> b_item_profile.csv  rows={len(item_df)}  "
          f"显著(q<0.05)={int((item_df['q_within_group'] < ALPHA).sum())}")

    print("[2/6] 群体汇总 / 因子画像 / 规则下限 ...")
    summ = part2_group_summary(ds, idx, item_df)
    summ.to_csv(OUT / "b_group_summary.csv", index=False, encoding="utf-8")
    fac = part2b_factor_profile(ds, idx)
    fac.to_csv(OUT / "b_factor_profile.csv", index=False, encoding="utf-8")
    floors = part2c_rule_floors(ds, idx)
    floors.to_csv(OUT / "b_rule_floors.csv", index=False, encoding="utf-8")
    print(f"      -> b_group_summary.csv rows={len(summ)}, b_factor_profile.csv rows={len(fac)}")

    print("[3/6] 逐题形状 / 残差 / 分层调整 ...")
    adj = part3_item_shape_adjusted(ds, idx, meta)
    adj.to_csv(OUT / "b_item_shape_adjusted.csv", index=False, encoding="utf-8")
    print(f"      -> b_item_shape_adjusted.csv rows={len(adj)}")

    print("[4/6] 严重度分层匹配（15 组比较 × 2 个分层变量）...")
    sm = part4_severity_matched(ds, idx)
    sm.to_csv(OUT / "b_severity_matched.csv", index=False, encoding="utf-8")
    print(f"      -> b_severity_matched.csv rows={len(sm)}")
    joint = part4b_joint(ds, idx)
    joint.to_csv(OUT / "b_joint_support.csv", index=False, encoding="utf-8")
    print(f"      -> b_joint_support.csv rows={len(joint)}")

    print("[5/6] 形状差异 vs 程度差异（交叉拟合形状模型）...")
    sv = part5_structure_vs_severity(ds, idx, adj)
    sv.to_csv(OUT / "b_structure_vs_severity.csv", index=False, encoding="utf-8")
    print(f"      -> b_structure_vs_severity.csv rows={len(sv)}")

    print("[6/6] 4 个划分种子的稳定性 ...")
    seed_df = part6_seed_stability(ds, meta)
    seed_df.to_csv(OUT / "b_seed_stability.csv", index=False, encoding="utf-8")
    print(f"      -> b_seed_stability.csv rows={len(seed_df)}")

    print("[fig] 绘图 ...")
    fig_heatmaps(item_df, meta)
    fig_severity(sv, sm, adj)

    meta_json = {
        "experiment": "EXP-01B",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "primary_seed": config.SPLIT_SEED,
        "seeds": list(config.SEEDS),
        "n_boot": {"ordinal": N_BOOT_ORD, "strat": N_BOOT_STRAT,
                   "cont": N_BOOT_CONT, "agg": N_BOOT_AGG},
        "bootstrap_seed": config.BOOTSTRAP_SEED,
        "strat": {"total_width": TOTAL_BIN_W, "pst_width": PST_BIN_W,
                  "min_n_per_side": STRAT_MIN_N},
        "shape_model": {"C": STRUCT_FEAT_C, "folds": N_FOLDS, "features": "x/total, z-score"},
        "group_counts": {g: int(idx[g].size) for g in GROUP_ORDER},
        "delta_check_max_abs_diff": chk_err,
        "runtime_sec": round(time.time() - t_start, 1),
    }
    (OUT / "run_meta.json").write_text(
        json.dumps(meta_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完成，用时 {meta_json['runtime_sec']}s")


if __name__ == "__main__":
    main()
