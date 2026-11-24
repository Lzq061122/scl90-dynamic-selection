"""EXP-02 统计评估层独立校验（合成数据已知真值）。

目的
----
`exp02_hidden_stratification/src/exp02/evaluate.py` 是 02A–02E 全部结论的地基。
本脚本用**真值已知的合成数据**逐项验证它的统计行为，并对每一类检查配一个
**故意造错的负控（mutant）**，证明这些检查确实有能力失败。

设计原则
--------
1. **真值解析可得**：DGP 取 `score = delta*y + sqrt(v)*d_k + s*e_i`，
   `d_k ~ N(0,1)` 为 cluster 共享效应、`e_i ~ N(0,1)` 为记录噪声、`y` 与 `d` 独立。
   则
   - 总体 AUC = Φ( delta / sqrt(2*(v + s^2)) )
   - 真召回(thr) = 1 - Φ( (thr - delta) / sqrt(v + s^2) )
   - 真特异度(thr) = Φ( thr / sqrt(v + s^2) )
2. **覆盖率检查用 200 个独立数据集**（每数据集重新抽 cluster 与记录），
   统计 95% CI 覆盖解析真值的比例；期望 ≈0.95。
3. **负控至少覆盖**：记录级 i.i.d. bootstrap（错误做法）、
   `min_n=0` 的最差亚组、忽略特异度约束的阈值选择、漏累计最小值的 BH、
   非配对（两套独立重抽样）的配对差。
4. 全部随机数用固定 seed；同一进程重跑结果逐位一致。

运行（PowerShell，干净进程即可）
-------------------------------
    cd scl90-dynamic-selection
    $env:PYTHONPATH="exp02_hidden_stratification/src;exp01_intrinsic/src"
    $env:PYTHONIOENCODING="utf-8"
    python exp02_hidden_stratification/scripts/x_stat_synthetic_validation.py

产物（只写结果，不写代码）
--------------------------
- `exp02_hidden_stratification/outputs/x_stat/validation_checks.csv`
- `exp02_hidden_stratification/outputs/x_stat/validation_summary.json`
- 控制台逐项表（供 VALIDATION.md 抄录与人工复核）
"""

from __future__ import annotations

import csv
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sstats
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from exp01.stats import auc_score, cluster_bootstrap_ci, cluster_bootstrap_indices
from exp02 import config as C
from exp02 import evaluate as E

# --------------------------------------------------------------------------
# 0. 参数（全部固定，便于重跑）
# --------------------------------------------------------------------------
REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "exp02_hidden_stratification" / "outputs" / "x_stat"
EVAL_PATH = REPO / "exp02_hidden_stratification" / "src" / "exp02" / "evaluate.py"


def _sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()

SEED_BASE = 20261124
N_DATASETS = 200          # 覆盖率检查的独立数据集个数
REPS_COVER = 400          # 每个数据集的 bootstrap 次数（recall）
REPS_COVER_AUC = 300      # 每个数据集的 bootstrap 次数（auc）
N_CLUSTERS = 80           # 主 DGP 每数据集 cluster 数
M_PER_CLUSTER = (8, 16)   # 主 DGP 每 cluster 记录数

DELTA = 1.0               # y=1 的分数位移
V_CLUSTER = 0.5           # cluster 共享效应方差
S_NOISE = 1.0             # 记录噪声标准差
TRUE_AUC = float(sstats.norm.cdf(DELTA / math.sqrt(2 * (V_CLUSTER + S_NOISE ** 2))))
P_POS = 0.40

# 高 ICC 的对照 DGP（用于证明聚类抽样必要；参数由 _tune 实验选定）
HI_V, HI_S, HI_K, HI_M = 4.0, 0.7, 30, (8, 12)

CHECKS: list[dict] = []


# --------------------------------------------------------------------------
# 1. DGP 与真值
# --------------------------------------------------------------------------
def make_clustered(seed: int, n_clusters: int = N_CLUSTERS,
                   m_range: tuple[int, int] = M_PER_CLUSTER,
                   delta: float = DELTA, v: float = V_CLUSTER,
                   s: float = S_NOISE, p_pos: float = P_POS) -> dict:
    rng = np.random.default_rng(seed)
    m = rng.integers(m_range[0], m_range[1] + 1, size=n_clusters)
    cluster_effect = rng.normal(0.0, 1.0, size=n_clusters)
    clusters = np.repeat(np.arange(n_clusters), m)
    y = (rng.random(clusters.size) < p_pos).astype(int)
    score = delta * y + math.sqrt(v) * cluster_effect[clusters] + s * rng.normal(size=y.size)
    return {"y": y, "score": score, "clusters": clusters, "n": int(y.size)}


def true_recall(thr: float, delta: float = DELTA, v: float = V_CLUSTER,
                s: float = S_NOISE) -> float:
    return float(1.0 - sstats.norm.cdf((thr - delta) / math.sqrt(v + s ** 2)))


def true_auc(v: float = V_CLUSTER, s: float = S_NOISE, delta: float = DELTA) -> float:
    return float(sstats.norm.cdf(delta / math.sqrt(2 * (v + s ** 2))))


# --------------------------------------------------------------------------
# 2. 故意造错的实现（负控）
# --------------------------------------------------------------------------
def mutant_worst_group_recall_no_gate(df, groups, *, min_n=0, **kw):
    sub = df[df["group"].isin(tuple(groups))]
    if sub.empty:
        return {"worst_recall": float("nan"), "worst_group": None, "n_groups_used": 0}
    i = sub["recall"].astype(float).idxmin()
    return {"worst_recall": float(sub.loc[i, "recall"]),
            "worst_group": str(sub.loc[i, "group"]), "n_groups_used": int(len(sub))}


def mutant_threshold_max_recall(y, score, spec_target):
    """先取召回最大（=预测全阳），再看特异性。"""
    y = np.asarray(y).astype(int).ravel()
    s = np.asarray(score, dtype=float).ravel()
    cands = np.unique(s)
    best_thr, best_rec = None, -1.0
    for t in cands:
        rec = float((s[y == 1] >= t).mean()) if (y == 1).any() else float("nan")
        if rec > best_rec:
            best_thr, best_rec = float(t), rec
    neg = s[y == 0]
    spec = float((neg < best_thr).mean()) if neg.size else float("nan")
    return {"threshold": best_thr, "specificity": spec, "recall": best_rec, "feasible": True}


def mutant_bh_no_cummin(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    n = int(ok.sum())
    if n == 0:
        return out
    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx])]
    out[order] = np.clip(p[order] * n / (np.arange(n) + 1), 0, 1)
    return out


def mutant_gate_threshold_80(n: int) -> str:
    """把 300 门槛写成 80 的错误实现。"""
    return "infer" if n >= 80 else "count_only"


def iid_bootstrap_ci(y, pred, reps: int, seed: int, alpha: float = 0.05) -> dict:
    """错误做法（负控）：按**记录** i.i.d. 重抽样，忽略 cluster 结构。"""
    y = np.asarray(y).astype(int).ravel()
    pred = np.asarray(pred).astype(int).ravel()
    rng = np.random.default_rng(seed)
    n = y.size
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        yy, pp = y[idx], pred[idx]
        if (yy == 1).any():
            vals.append(float(pp[yy == 1].mean()))
    vals = np.asarray(vals)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": float(pred[y == 1].mean()), "lo": float(lo), "hi": float(hi)}


def unpaired_bootstrap_paired(clusters, y, pa, pb, reps, seed, alpha=0.05) -> dict:
    """错误做法（负控）：配对差用**两套独立重抽样**（配对名存实亡）。"""
    y = np.asarray(y).astype(int).ravel()
    pa = np.asarray(pa).astype(int).ravel()
    pb = np.asarray(pb).astype(int).ravel()
    rng = np.random.default_rng(seed)
    rng_b = np.random.default_rng(seed + 999)
    idxs_a = list(cluster_bootstrap_indices(np.asarray(clusters), rng, reps))
    idxs_b = list(cluster_bootstrap_indices(np.asarray(clusters), rng_b, reps))
    vals = []
    for ia, ib in zip(idxs_a, idxs_b):
        ya, aa = y[ia], pa[ia]
        yb, bb = y[ib], pb[ib]
        if (ya == 1).any() and (yb == 1).any():
            vals.append(float(aa[ya == 1].mean() - bb[yb == 1].mean()))
    vals = np.asarray(vals)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"lo": float(lo), "hi": float(hi), "n_boot": int(vals.size)}


# --------------------------------------------------------------------------
# 3. 独立参考实现（不调用被测函数）
# --------------------------------------------------------------------------
def ref_bh_bruteforce(pvals: np.ndarray) -> np.ndarray:
    """按 BH 定义逐层搜索的独立实现：q_i = min{ t : 假设 i 在水平 t 被拒绝 }。

    水平 t 下的拒绝集 = {p_(j) <= j*t/n} 的最大 j 及之前全部假设。
    候选断点 t 取 {p_(j)*n/j}（升序扫描，取第一个使 i 被拒绝的 t）。
    """
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    n = int(ok.sum())
    if n == 0:
        return out
    idx = np.where(ok)[0]
    ps = p[idx]
    order = np.argsort(ps, kind="stable")
    ps_sorted = ps[order]
    breaks = np.sort(np.clip(ps_sorted * n / np.arange(1, n + 1), 0.0, 1.0))
    q = np.full(n, 1.0)
    ranks = np.arange(1, n + 1)
    # 断点本身是 p_j*n/j 的浮点结果，判 "p_j <= j*t/n" 时必须带容差，
    # 否则边界情形会被浮点误差判成"不拒绝"（BH 的定义是 <=，边界应算拒绝）。
    tol = 1e-12
    for i in range(n):
        for t in breaks:
            thresh = ranks * t * (1.0 + tol) / n + 1e-15
            kmax = int(np.max(np.where(ps_sorted <= thresh)[0], initial=-1))
            if kmax >= i:          # 该水平下假设 i 被 BH 拒绝
                q[i] = t
                break
        else:
            q[i] = 1.0
    out[idx[order]] = np.minimum(q, 1.0)
    return out


def ref_pr_auc(y, score) -> float:
    """逐步法 AP（与 sklearn average_precision_score 同一口径，**按阈值分组处理并列**）。"""
    y = np.asarray(y).astype(int).ravel()
    s = np.asarray(score, dtype=float).ravel()
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    ap, prev_r = 0.0, 0.0
    for t in np.unique(s)[::-1]:
        sel = s >= t
        tp = int(y[sel].sum())
        p = tp / int(sel.sum())
        r = tp / n_pos
        ap += p * (r - prev_r)
        prev_r = r
    return float(ap)


def _gate_compat(d) -> str | None:
    """兼容字段 `gate` 在被测版本里存在与否都可容忍；存在时必须等于 gate_recall。"""
    d = dict(d)
    if "gate" not in d:
        return None
    return d.get("gate")


# --------------------------------------------------------------------------
# 4. 记录
# --------------------------------------------------------------------------
def add(check_id: str, item: str, expectation: str, measured, verdict: str,
        severity: str, evidence: str) -> None:
    CHECKS.append({"check_id": check_id, "item": item, "expectation": expectation,
                   "measured": str(measured), "verdict": verdict,
                   "severity": severity, "evidence": evidence})
    mark = "OK " if verdict == "PASS" else "!! "
    print(f"[{mark}] {check_id:8s} {item}")
    print(f"         期望: {expectation}")
    print(f"         实测: {measured}")


# --------------------------------------------------------------------------
# 5. 检查项
# --------------------------------------------------------------------------
def check_coverage() -> None:
    print("\n=== C1 聚类 bootstrap CI 覆盖率（200 个独立数据集，真值解析已知）===")
    thr = 0.0
    t_recall = true_recall(thr)
    cov_recall = cov_auc = cov_iid = 0
    widths_cluster, widths_auc, widths_iid = [], [], []
    t0 = time.time()
    for d in range(N_DATASETS):
        data = make_clustered(SEED_BASE + d)
        y, s, cl = data["y"], data["score"], data["clusters"]
        pred = (s >= thr).astype(int)

        m = E.cluster_bootstrap_metric(cl, y, pred, metric="recall",
                                      reps=REPS_COVER, seed=SEED_BASE + 1000 + d)
        if np.isfinite([m["lo"], m["hi"]]).all():
            widths_cluster.append(m["hi"] - m["lo"])
            cov_recall += int(m["lo"] <= t_recall <= m["hi"])

        a = cluster_bootstrap_ci(cl, lambda idx: auc_score(s[idx], y[idx]),
                                 n_boot=REPS_COVER_AUC, seed=SEED_BASE + 2000 + d)
        if np.isfinite([a["lo"], a["hi"]]).all():
            widths_auc.append(a["hi"] - a["lo"])
            cov_auc += int(a["lo"] <= TRUE_AUC <= a["hi"])

        iid = iid_bootstrap_ci(y, pred, REPS_COVER, SEED_BASE + 3000 + d)
        widths_iid.append(iid["hi"] - iid["lo"])
        cov_iid += int(iid["lo"] <= t_recall <= iid["hi"])
    dt = time.time() - t0

    cr, ca, ci = cov_recall / N_DATASETS, cov_auc / N_DATASETS, cov_iid / N_DATASETS
    wr, wi = float(np.mean(widths_cluster)), float(np.mean(widths_iid))
    se = math.sqrt(0.95 * 0.05 / N_DATASETS)   # ≈0.0154

    add("C1a", f"聚类 bootstrap 95% CI 对真召回（thr=0，解析真值 {t_recall:.4f}）的覆盖率",
        f"≈0.95（{N_DATASETS} 个独立数据集的二项约 92%–98%）",
        f"覆盖 {cov_recall}/{N_DATASETS} = {cr:.3f}；平均 CI 宽度 {wr:.4f}",
        "PASS" if abs(cr - 0.95) <= 2.5 * se + 0.01 else "FAIL",
        "none" if abs(cr - 0.95) <= 2.5 * se + 0.01 else "high",
        f"evaluate.cluster_bootstrap_metric(metric='recall'), reps={REPS_COVER}, "
        f"n_clusters={N_CLUSTERS}, 解析真值 {t_recall:.4f}"
        "（墙钟用时只写进 validation_summary.json，不写进 CSV——否则 CSV 不可逐位复现）")

    add("C1b", f"聚类 bootstrap 95% CI 对真 AUC（解析值 {TRUE_AUC:.4f}）的覆盖率",
        "≈0.95",
        f"覆盖 {cov_auc}/{N_DATASETS} = {ca:.3f}；平均 CI 宽度 {np.mean(widths_auc):.4f}",
        "PASS" if abs(ca - 0.95) <= 3.0 * se + 0.01 else "FAIL",
        "none" if abs(ca - 0.95) <= 3.0 * se + 0.01 else "high",
        f"exp01.stats.cluster_bootstrap_ci + auc_score（与 evaluate 共用同一聚类索引实现），"
        f"reps={REPS_COVER_AUC}")

    add("C1c-iid", "记录级 i.i.d. 抽样在**低 ICC** 数据上的表现（不是缺陷，是对照下限）",
        "覆盖率略低、宽度略窄；ICC≈0.33 时两种抽样差别本来就有限",
        f"覆盖 {cov_iid}/{N_DATASETS} = {ci:.3f}；平均宽度 {wi:.4f}"
        f"（聚类/记录 = {wr/wi:.2f}×）；ICC≈{V_CLUSTER/(V_CLUSTER+S_NOISE**2):.2f}",
        "NOTE", "none",
        "主 DGP（80 cluster × 8–16 记录）；同一 thr、同一 reps=400")

    # 高 ICC 对照：真正能暴露"记录级抽样把 CI 做窄"的 DGP
    t_hi = true_recall(thr, v=HI_V, s=HI_S)
    cov_c_hi = cov_i_hi = 0
    w_c_hi, w_i_hi = [], []
    for d in range(N_DATASETS):
        data = make_clustered(SEED_BASE + 5000 + d, n_clusters=HI_K, m_range=HI_M,
                              v=HI_V, s=HI_S)
        y, s, cl = data["y"], data["score"], data["clusters"]
        pred = (s >= thr).astype(int)
        m = E.cluster_bootstrap_metric(cl, y, pred, metric="recall",
                                      reps=REPS_COVER, seed=SEED_BASE + 6000 + d)
        if np.isfinite([m["lo"], m["hi"]]).all():
            w_c_hi.append(m["hi"] - m["lo"])
            cov_c_hi += int(m["lo"] <= t_hi <= m["hi"])
        iid = iid_bootstrap_ci(y, pred, REPS_COVER, SEED_BASE + 7000 + d)
        w_i_hi.append(iid["hi"] - iid["lo"])
        cov_i_hi += int(iid["lo"] <= t_hi <= iid["hi"])
    cc, ii = cov_c_hi / N_DATASETS, cov_i_hi / N_DATASETS
    wc, wiw = float(np.mean(w_c_hi)), float(np.mean(w_i_hi))
    ratio = wc / wiw if wiw else float("inf")
    ok = (ii < 0.85) and (ratio > 1.7) and (cc - ii > 0.15)
    add("C1c", "负控：高 ICC 数据（30 cluster × 8–12 记录）下记录级 i.i.d. 抽样",
        "记录级覆盖率 <0.85、CI 明显更窄（宽度比 >1.7×），聚类级覆盖率高出 ≥15pp"
        "——证明聚类抽样是必要的、且实现真的按 cluster 抽",
        f"记录级覆盖 {cov_i_hi}/{N_DATASETS} = {ii:.3f}，宽度 {wiw:.4f}；"
        f"聚类级覆盖 {cov_c_hi}/{N_DATASETS} = {cc:.3f}，宽度 {wc:.4f}（比 {ratio:.2f}×）；"
        f"差 {cc-ii:+.3f}；真召回 {t_hi:.4f}",
        "PASS" if ok else "FAIL", "none" if ok else "medium",
        f"同一 DGP，v={HI_V}（ICC≈{HI_V/(HI_V+HI_S**2):.2f}）、每簇 8–12 条；reps={REPS_COVER}")


def check_paired() -> None:
    print("\n=== C2 配对检验（同一批受测者，真差值解析已知）===")
    data = make_clustered(SEED_BASE + 777, n_clusters=200, m_range=(12, 18))
    y, s, cl = data["y"], data["score"], data["clusters"]
    sigma = math.sqrt(V_CLUSTER + S_NOISE ** 2)
    # 取真召回 0.60 / 0.58 的两个阈值 → 真差 +0.02
    thr_a = DELTA + sigma * sstats.norm.ppf(1 - 0.60)
    thr_b = DELTA + sigma * sstats.norm.ppf(1 - 0.58)
    r_a, r_b = true_recall(thr_a), true_recall(thr_b)
    true_diff = r_a - r_b
    pa = (s >= thr_a).astype(int)
    pb = (s >= thr_b).astype(int)

    res = E.cluster_bootstrap_paired(cl, y, pa, pb, metric="recall", reps=600, seed=SEED_BASE + 501)
    n_pos = int(y.sum())
    se = math.sqrt(r_a * (1 - r_a) / n_pos + r_b * (1 - r_b) / n_pos)
    ok_point = abs(res["point"] - true_diff) <= 3 * se + 1e-12
    ok_ci = res["lo"] <= true_diff <= res["hi"]
    add("C2a", f"配对差（A−B）点估计与 CI 对准解析真差 {true_diff:+.4f}",
        f"点估计偏差 ≤3SE（SE≈{se:.4f}）且 95% CI 覆盖真差",
        f"点估计 {res['point']:+.4f}（真 {true_diff:+.4f}，偏差 {res['point']-true_diff:+.4f}）；"
        f"CI [{res['lo']:+.4f}, {res['hi']:+.4f}]；n_boot={res['n_boot']}",
        "PASS" if (ok_point and ok_ci) else "FAIL",
        "none" if (ok_point and ok_ci) else "high",
        f"同一批受测者、同一批重抽样索引（evaluate.cluster_bootstrap_paired, reps=600, n_pos={n_pos}）")

    neg = E.cluster_bootstrap_paired(cl, y, pb, pa, metric="recall", reps=600, seed=SEED_BASE + 501)
    ok_neg = (neg["point"] < 0) and abs(neg["point"] + true_diff) <= 3 * se + 1e-12
    add("C2b", "负控：A/B 交换后必须报出等值负差",
        "点估计 ≈ −真差且方向为负",
        f"点估计 {neg['point']:+.4f}（期望 ≈{-true_diff:+.4f}）；"
        f"与原结果逐位对称={abs(neg['point'] + res['point']) < 1e-12}",
        "PASS" if ok_neg else "FAIL", "none" if ok_neg else "high",
        "同一函数、同一 seed，只交换 pred_a/pred_b → 检验符号对称性")

    # ---- 配对索引是否真的"对两个策略同时生效"----
    rng = np.random.default_rng(SEED_BASE + 501)
    vals = []
    for idx in cluster_bootstrap_indices(np.asarray(cl), rng, 600):
        yy, aa, bb = y[idx], pa[idx], pb[idx]
        m = yy == 1
        if m.any():
            vals.append(float(aa[m].mean() - bb[m].mean()))
    vals = np.asarray(vals)
    lo_ref, hi_ref = np.percentile(vals, [2.5, 97.5])
    same_lo = abs(lo_ref - res["lo"]) < 1e-12 and abs(hi_ref - res["hi"]) < 1e-12
    add("C2e", "配对 bootstrap 的索引必须**同一组**重抽样同时作用于 A 与 B",
        "用 cluster_bootstrap_indices 以同一 seed 独立重算，lo/hi 逐位一致",
        f"官方 [{res['lo']:+.6f}, {res['hi']:+.6f}]；独立重算 [{lo_ref:+.6f}, {hi_ref:+.6f}]；"
        f"一致={same_lo}",
        "PASS" if same_lo else "FAIL", "none" if same_lo else "high",
        "独立实现：不调用 evaluate，只用 exp01.stats.cluster_bootstrap_indices（同 seed）")

    unp = unpaired_bootstrap_paired(cl, y, pa, pb, 600, SEED_BASE + 501)
    wider = (unp["hi"] - unp["lo"]) > (res["hi"] - res["lo"]) * 1.15
    differ = abs(unp["lo"] - res["lo"]) > 1e-6
    add("C2f", "负控：非配对实现（A/B 各抽一套）会让 CI 变宽且数值不同",
        "非配对版 CI 宽度 > 配对版 1.15×，且端点不同（说明 C2e 能识别「名存实亡的配对」）",
        f"非配对 [{unp['lo']:+.4f}, {unp['hi']:+.4f}] 宽 {unp['hi']-unp['lo']:.4f}；"
        f"配对 [{res['lo']:+.4f}, {res['hi']:+.4f}] 宽 {res['hi']-res['lo']:.4f}",
        "PASS" if (wider and differ) else "FAIL", "none" if (wider and differ) else "medium",
        "本地 mutant：两套独立 rng 各自重抽样 cluster（配对名存实亡）")

    # 回归（旧版 r-seq C9e）：p 值字段口径
    has_desc = "p_boot_descriptive" in res
    has_p2 = "p_two_sided" in res
    rec_ok = abs(res.get("p_mcnemar", float("nan")) - res.get("p_value_recommended", float("inf"))) < 1e-15
    mc_direct = E.mcnemar_exact(y, pa, pb)["p_value"]
    ok_p = has_desc and (not has_p2) and rec_ok and abs(res["p_mcnemar"] - mc_direct) < 1e-15
    add("C2g", "配对 bootstrap 的 p 值口径（旧版 r-seq C9e 的回归检查）",
        "`p_two_sided` 已删除；`p_boot_descriptive` 明确标为描述性；"
        "`p_value_recommended == p_mcnemar == mcnemar_exact(...)['p_value']`",
        f"p_two_sided 存在={has_p2}；p_boot_descriptive={res.get('p_boot_descriptive')}；"
        f"p_mcnemar={res.get('p_mcnemar')}（直接 McNemar={mc_direct}）；"
        f"p_value_recommended={res.get('p_value_recommended')}",
        "PASS" if ok_p else "FAIL", "none" if ok_p else "medium",
        "evaluate.cluster_bootstrap_paired 的返回字段契约；旧版把 2*min(P(vals<=0),P(vals>=0)) "
        "直接叫 p_two_sided，分布不跨零时恒为 0，会被误读成极显著")

    # McNemar
    rng = np.random.default_rng(SEED_BASE + 502)
    correct_a = pa == y
    correct_b = correct_a.copy()
    flip = np.where((y == 1) & correct_a)[0]
    correct_b[rng.choice(flip, size=int(0.25 * flip.size), replace=False)] = False
    pb_worse = np.where(correct_b, y, 1 - y)
    mc1 = E.mcnemar_exact(y, pa, pb_worse)
    mc2 = E.mcnemar_exact(y, pb_worse, pa)
    ok_mc = mc1["p_value"] < 1e-6 and mc1["b"] > mc1["c"] and abs(mc1["p_value"] - mc2["p_value"]) < 1e-15
    add("C2c", "McNemar 精确检验：A 明显优于 B 时 p 极小，且交换后 p 不变",
        "p<1e-6；b>c；p(b,c)=p(c,b)",
        f"b={mc1['b']}, c={mc1['c']}, p={mc1['p_value']:.3e}；交换后 p={mc2['p_value']:.3e}",
        "PASS" if ok_mc else "FAIL", "none" if ok_mc else "high",
        "evaluate.mcnemar_exact（scipy binomtest 双侧）")

    mc3 = E.mcnemar_exact(y, pa, pa)
    add("C2d", "负控：两个完全相同的预测器 → p=1",
        "p=1.0 且 n_discordant=0",
        f"p={mc3['p_value']}, discordant={mc3['n_discordant']}",
        "PASS" if (mc3["p_value"] == 1.0 and mc3["n_discordant"] == 0) else "FAIL",
        "none" if mc3["p_value"] == 1.0 else "medium",
        "evaluate.mcnemar_exact 的零 discordant 分支")


def _build_groups(plan: dict) -> tuple:
    ys, ps, gs = [], [], []
    for g, (npos, rec) in plan.items():
        n_tp = int(round(npos * rec))
        yy = np.array([1] * npos + [0] * npos)
        pp = np.array([1] * n_tp + [0] * (npos - n_tp) + [0] * npos)
        ys.append(yy); ps.append(pp); gs.append(np.array([g] * yy.size))
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(gs)


def check_worst_group() -> None:
    print("\n=== C3 最差亚组召回：只在 n>=门槛 的亚组里取 min ===")
    y, pred, group = _build_groups({"G3": (500, 0.60), "G5": (400, 0.55), "G6": (20, 0.10)})
    df = E.group_metrics(y, pred, group)
    w = E.worst_group_recall(df, groups=C.PRIMARY_GROUPS)
    ok = (w["worst_group"] == "G5") and (w["n_groups_used"] == 2) and abs(w["worst_recall"] - 0.55) < 1e-9
    add("C3a", "3 个主要亚组（阳性 500/400/20，召回 0.60/0.55/0.10）下的最差亚组",
        "worst=G5（0.55），n_groups_used=2（阳性 20 的 G6 被门槛排除）",
        f"worst={w['worst_group']} recall={w['worst_recall']:.4f} "
        f"n_groups_used={w['n_groups_used']} min_n={w.get('min_n')}",
        "PASS" if ok else "FAIL", "none" if ok else "high",
        "evaluate.group_metrics → worst_group_recall（默认 min_n=MIN_N_INFER=300，按 positives 计）")

    bad = mutant_worst_group_recall_no_gate(df, C.PRIMARY_GROUPS)
    ok_bad = (bad["worst_group"] == "G6") and (bad["n_groups_used"] == 3)
    add("C3b", "负控：去掉样本量门槛的错误实现（min_n=0）",
        "会把阳性 20 的 G6 选成最差组（说明 C3a 的通过不是构造太温和）",
        f"worst={bad['worst_group']} recall={bad['worst_recall']:.4f} "
        f"n_groups_used={bad['n_groups_used']}",
        "PASS" if ok_bad else "FAIL", "none" if ok_bad else "medium",
        "本地 mutant（故意不设门槛）")

    # G2 型小组（n=15）：既不在 PRIMARY_GROUPS，也必须被 min_n 挡掉
    y2, p2, g2 = _build_groups({"G2": (15, 0.10), "G3": (500, 0.60), "G5": (400, 0.55)})
    df2 = E.group_metrics(y2, p2, g2)
    w2 = E.worst_group_recall(df2, groups=("G2", "G3", "G5"))
    ok2 = (w2["worst_group"] == "G5") and (w2["n_groups_used"] == 2)
    add("C3d", "G2 型小组（阳性 n=15、召回 0.10）不得被算进最差亚组",
        "即使显式把 G2 放进 groups 参数，也必须被 min_n=300 排除 → worst=G5",
        f"worst={w2['worst_group']} recall={w2['worst_recall']:.4f} "
        f"n_groups_used={w2['n_groups_used']}",
        "PASS" if ok2 else "FAIL", "none" if ok2 else "high",
        "worst_group_recall(df, groups=('G2','G3','G5'))：门槛先于取 min 生效")

    df_nopos = df.drop(columns=["positives"])
    raised = helpful = False
    try:
        E.worst_group_recall(df_nopos, groups=C.PRIMARY_GROUPS)
    except KeyError as exc:
        raised = True
        msg = str(exc)
        helpful = ("min_n=None" in msg) and ("positives" in msg)
    except Exception as exc:                      # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
    else:
        msg = "未抛异常（门槛被静默跳过）"
    add("C3c", "回归（旧版 r-seq C3c）：缺 `positives` 列时门槛必须报错，不得静默失效",
        "抛 KeyError，且异常文本提示可显式传 min_n=None",
        msg[:220],
        "PASS" if (raised and helpful) else "FAIL", "none" if raised else "medium",
        "旧版 evaluate.py L183 是 `... if 'positives' in sub.columns else sub`，缺列时整段门槛消失；"
        "现版改为 KeyError + 提示 min_n=None")

    skip = E.worst_group_recall(df_nopos, groups=C.PRIMARY_GROUPS, min_n=None)
    ok_skip = (skip.get("gate_applied") is False) and (skip.get("worst_group") == "G6")
    add("C3e", "显式 min_n=None 时才允许跳过门槛，且返回 gate_applied=False 登记",
        "gate_applied=False；worst 落在阳性 20 的组（说明门确实没施加），报告里必须写明",
        f"worst={skip.get('worst_group')} n_groups_used={skip.get('n_groups_used')} "
        f"gate_applied={skip.get('gate_applied')} min_n={skip.get('min_n')} note={skip.get('note','')[:60]}",
        "PASS" if ok_skip else "FAIL", "none" if ok_skip else "medium",
        "evaluate.worst_group_recall(min_n=None) 的显式跳过分支")

    plan2 = {"G3": (300, 0.60), "G5": (84, 0.50), "G6": (20, 0.10)}
    y3, p3, g3 = _build_groups(plan2)
    df3 = E.group_metrics(y3, p3, g3)
    gate = dict(zip(df3["group"], df3["gate_recall"]))
    gate_r = dict(zip(df3["group"], df3["gate_records"]))
    rel = {k: bool(v) for k, v in zip(df3["group"], df3["tests_reliable"])}
    ok_g = gate.get("G3") == "infer" and gate.get("G5") == "explore" and gate.get("G6") == "count_only"
    ok_rel = rel.get("G5") is True and rel.get("G6") is False
    add("C7b", "group_metrics 门槛：阳性数 300/84/20 → infer/explore/count_only",
        "n=84 不得标 inference；tests_reliable 在 84→True、20→False（门槛 80）",
        f"gate_recall={gate}；gate_records={gate_r}；tests_reliable={rel}",
        "PASS" if (ok_g and ok_rel) else "FAIL", "none" if (ok_g and ok_rel) else "high",
        "evaluate.group_metrics 的 gate_recall 以 positives 计（与 worst_group_recall 的 min_n 同口径）")


def check_specificity() -> None:
    print("\n=== C4 固定特异度约束：在 spec>=target 的点里取召回最大 ===")
    rng = np.random.default_rng(SEED_BASE + 701)
    neg = rng.normal(0.0, 1.0, 900)
    pos = rng.normal(1.0, 1.0, 100)
    y = np.concatenate([np.ones(pos.size, int), np.zeros(neg.size, int)])
    s = np.concatenate([pos, neg])
    target = 0.90

    res = E.threshold_for_specificity(y, s, target)
    spec_at = float((neg < res["threshold"]).mean())
    rec_at = float((pos >= res["threshold"]).mean())
    cands = np.unique(s)
    spec_c = np.searchsorted(np.sort(neg), cands, side="left") / neg.size
    smaller_ok = bool(np.any((cands < res["threshold"]) & (spec_c >= target - 1e-12)))
    ok = spec_at >= target - 1e-12 and not smaller_ok
    add("C4a", "阈值选择满足特异性下限，且是满足约束的最小阈值（=该约束下召回最大）",
        f"spec(thr)≥{target}，且不存在更小的可行阈值",
        f"thr={res['threshold']:.4f}, spec={spec_at:.4f}, recall={rec_at:.4f}, "
        f"feasible={res['feasible']}；存在更小可行阈值={smaller_ok}",
        "PASS" if ok else "FAIL", "none" if ok else "high",
        "evaluate.threshold_for_specificity（校准集 900 阴性 / 100 阳性）")

    bad = mutant_threshold_max_recall(y, s, target)
    ok_bad = bad["specificity"] < target
    add("C4b", "负控：忽略特异度约束、直接取召回最大的实现",
        f"会得到 spec<{target}（证明 C4a 能区分两种做法）",
        f"mutant thr={bad['threshold']:.4f}, spec={bad['specificity']:.4f}, recall={bad['recall']:.4f}",
        "PASS" if ok_bad else "FAIL", "none" if ok_bad else "medium",
        "本地 mutant（先挑最优阈值再看特异性）")

    fpr, tpr, thrs = roc_curve(y, s)
    youden = thrs[int(np.argmax(tpr - fpr))]
    spec_y = float((neg < youden).mean())
    add("C4c", "负控：ROC/Youden 最优阈值在本题上违反特异度约束",
        f"Youden 点 spec<{target}（因此「先挑最优阈值再看特异性」会踩线）",
        f"youden thr={youden:.4f}, spec={spec_y:.4f}；本实现 thr={res['threshold']:.4f}",
        "PASS" if spec_y < target else "FAIL", "none" if spec_y < target else "low",
        "sklearn roc_curve + argmax(TPR−FPR)")

    # metrics_at_specificity：阈值来自 calib，指标在 eval 上报
    rng2 = np.random.default_rng(SEED_BASE + 702)
    y_ev = np.concatenate([np.ones(120, int), np.zeros(880, int)])
    s_ev = np.concatenate([rng2.normal(1.0, 1.0, 120), rng2.normal(0.0, 1.0, 880)])
    thr_cal = res["threshold"]
    hard = E.metrics_at_specificity(y_ev, s_ev, target, threshold=thr_cal)
    man_rec = float((s_ev[y_ev == 1] >= thr_cal).mean())
    man_spec = float((s_ev[y_ev == 0] < thr_cal).mean())
    ok_m = (abs(hard["threshold"] - thr_cal) < 1e-12
            and abs(hard["recall"] - man_rec) < 1e-12
            and abs(hard["specificity"] - man_spec) < 1e-12)
    add("C4e", "metrics_at_specificity：显式传入 calib 阈值时，指标按该阈值在 eval 上重算",
        "threshold/recall/specificity 与手工按阈值重算逐位一致（阈值只在 calib 定、指标只在 eval 报）",
        f"显式 thr={hard['threshold']:.6f}；recall={hard['recall']:.4f}（手算 {man_rec:.4f}）；"
        f"spec={hard['specificity']:.4f}（手算 {man_spec:.4f}）",
        "PASS" if ok_m else "FAIL", "none" if ok_m else "medium",
        "evaluate.metrics_at_specificity(threshold=...)：这是 02D 同特异度对照的正确用法")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        m_auto = E.metrics_at_specificity(y_ev, s_ev, target)
    warned = any("in-sample" in str(w.message) or "自选" in str(w.message) for w in caught)
    auto_diff = abs(m_auto["threshold"] - thr_cal) > 1e-9
    flag_in_sample = bool(m_auto.get("threshold_selected_in_sample")) and auto_diff and warned
    add("C4f", "回归（旧版 r-seq C4f）：threshold=None 的 in-sample 自选阈值必须告警并标记",
        "发出 UserWarning 且返回 threshold_selected_in_sample=True；显式传阈值时为 False",
        f"告警={warned}；threshold_selected_in_sample={m_auto.get('threshold_selected_in_sample')}；"
        f"自选 thr={m_auto['threshold']:.4f} vs calib thr={thr_cal:.4f}；"
        f"显式传阈值时标记={hard.get('threshold_selected_in_sample')}",
        "PASS" if (flag_in_sample and hard.get("threshold_selected_in_sample") is False) else "FAIL",
        "none" if flag_in_sample else "medium",
        "旧版静默在 eval 上自选阈值（等价于事后挑阈值）；现版加 UserWarning + 显式标记")

    y2 = np.array([1, 1, 0, 0, 0])
    s2 = np.array([1.0, 2.0, 5.0, 5.0, 5.0])
    r2 = E.threshold_for_specificity(y2, s2, 0.90)
    actual_spec = float((s2[y2 == 0] < r2["threshold"]).mean())
    ok_d = (r2["feasible"] is True) and (r2.get("degenerate") is True) \
        and actual_spec >= 0.90 - 1e-12 and r2["recall"] == 0.0
    add("C4d", "回归（旧版 r-seq C4d）：唯一可行点是「全判阴」时，feasible 必须与真实特异度一致",
        "feasible=True + degenerate=True + recall=0 + spec=1（不得再返回 feasible=False 把唯一可行点丢掉）",
        f"thr={r2['threshold']:.6f}, spec={r2['specificity']:.4f}（实际 {actual_spec:.4f}）, "
        f"feasible={r2['feasible']}, degenerate={r2.get('degenerate')}, recall={r2['recall']:.4f}",
        "PASS" if ok_d else "FAIL", "none" if ok_d else "low",
        "旧版 L235-239 返回 nextafter(max)+feasible=False（该点其实可行）；现版补了 "
        "nextafter(max) 候选点并区分 degenerate")


def check_bh() -> None:
    print("\n=== C5 BH-FDR：与独立实现（定义式逐层搜索）对比 200 组 ===")
    rng = np.random.default_rng(SEED_BASE + 801)
    max_abs = 0.0
    worst = None
    mism = 0
    for k in range(200):
        n = int(rng.integers(5, 61))
        mode = k % 3
        if mode == 0:
            p = rng.random(n)
        elif mode == 1:
            p = rng.beta(0.5, 3.0, n)
        else:
            p = np.round(rng.random(n), 1)      # 大量并列
        got = E.bh_fdr(p)
        ref = ref_bh_bruteforce(p)
        d = float(np.nanmax(np.abs(got - ref)))
        if d > max_abs:
            max_abs, worst = d, (k, n, mode)
        if d > 1e-10:
            mism += 1
    add("C5a", "BH-FDR 与独立定义式实现逐位对比（200 组，含并列与大 p 集）",
        "最大绝对差 ≤1e-10，不匹配组数 0",
        f"max|Δ|={max_abs:.3e}（最差组 k={worst}），不匹配组数={mism}",
        "PASS" if (mism == 0 and max_abs <= 1e-10) else "FAIL",
        "none" if mism == 0 else "high",
        "evaluate.bh_fdr（= exp01.stats.bh_fdr）vs ref_bh_bruteforce"
        "（按 BH 定义逐层搜索，不复用被测公式）")

    p = rng.random(30)
    p[[3, 12, 25]] = np.nan
    got = E.bh_fdr(p)
    ref = ref_bh_bruteforce(p)
    nan_ok = bool(np.isnan(got[[3, 12, 25]]).all())
    finite_ok = float(np.nanmax(np.abs(got - ref))) <= 1e-10
    add("C5b", "BH-FDR 的 NaN 行为：不占名额、不污染其它行、位置保留 NaN",
        "NaN 位置仍为 NaN；有限项与「剔 NaN 后重算」的独立实现一致",
        f"NaN 保留={nan_ok}；有限项 max|Δ|={np.nanmax(np.abs(got-ref)):.3e}",
        "PASS" if (nan_ok and finite_ok) else "FAIL",
        "none" if (nan_ok and finite_ok) else "medium",
        "含 3 个 NaN 的 30 个 p 值")

    bad_diffs = []
    for _ in range(50):
        n = int(rng.integers(5, 41))
        p = rng.random(n)
        bad_diffs.append(float(np.nanmax(np.abs(mutant_bh_no_cummin(p) - ref_bh_bruteforce(p)))))
    n_bad = int(sum(1 for d in bad_diffs if d > 1e-10))
    add("C5c", "负控：漏掉 BH 单调化（累计最小）的错误实现",
        "应被 C5a 的判据抓到（不匹配组数>0）",
        f"50 组中 {n_bad} 组 max|Δ|>1e-10（最大 {max(bad_diffs):.3e}）",
        "PASS" if n_bad > 0 else "FAIL", "none" if n_bad > 0 else "medium",
        "本地 mutant（q = p*n/rank，不做反向累计最小）")


def check_auprc() -> None:
    print("\n=== C6 AUPRC / AUC：与 sklearn 及独立实现对比 ===")
    rng = np.random.default_rng(SEED_BASE + 901)
    max_ap = max_auc = 0.0
    for _ in range(200):
        n = int(rng.integers(50, 400))
        y = (rng.random(n) < 0.3).astype(int)
        if y.sum() == 0 or (1 - y).sum() == 0:
            continue
        s = np.round(rng.normal(y * 0.8, 1.0), int(rng.integers(0, 4)))
        m = E.binary_metrics(y, score=s)
        max_ap = max(max_ap, abs(m["pr_auc"] - average_precision_score(y, s)),
                     abs(m["pr_auc"] - ref_pr_auc(y, s)))
        max_auc = max(max_auc, abs(m["auc"] - roc_auc_score(y, s)), abs(m["auc"] - auc_score(s, y)))
    add("C6a", "binary_metrics 的 pr_auc 与 sklearn AP / 独立逐步法 AP",
        "200 组（高并列）max|Δ|≤1e-10",
        f"max|Δ|={max_ap:.3e}",
        "PASS" if max_ap <= 1e-10 else "FAIL", "none" if max_ap <= 1e-10 else "high",
        "口径说明：`pr_auc` 实为 average precision（sklearn 口径），不是梯形 AUPRC；"
        "报告里若写 AUPRC 需注明这一点")

    add("C6b", "binary_metrics 的 auc 与 sklearn roc_auc_score / 秩公式实现",
        "max|Δ|≤1e-10",
        f"max|Δ|={max_auc:.3e}",
        "PASS" if max_auc <= 1e-10 else "FAIL", "none" if max_auc <= 1e-10 else "high",
        "evaluate.binary_metrics(score=...)[auc] vs sklearn vs exp01.stats.auc_score")

    m = E.binary_metrics(np.zeros(50, int), score=np.random.default_rng(1).random(50))
    ok = math.isnan(m["auc"]) and math.isnan(m["pr_auc"])
    add("C6c", "单类数据（无正类）时 AUC/PR-AUC 必须是 NaN",
        "NaN（不得回落到 0.5 或 0）",
        f"auc={m['auc']}, pr_auc={m['pr_auc']}",
        "PASS" if ok else "FAIL", "none" if ok else "medium",
        "evaluate.binary_metrics 的 unique(y).size==2 分支")


def check_gate() -> None:
    print("\n=== C7 样本量门槛 300/80 ===")
    got = {n: E.n_gate(n) for n in (0, 20, 79, 80, 84, 299, 300, 1000)}
    ok = (got[79] == "count_only" and got[80] == "explore" and got[299] == "explore"
          and got[300] == "infer" and got[84] == "explore")
    add("C7a", "n_gate 边界：79/80/84/299/300",
        "79→count_only；80/84/299→explore；300→infer",
        str(got),
        "PASS" if ok else "FAIL", "none" if ok else "high",
        f"exp02.config MIN_N_INFER={C.MIN_N_INFER}, MIN_N_EXPLORE={C.MIN_N_EXPLORE}")

    bad = {n: mutant_gate_threshold_80(n) for n in (84, 300)}
    ok_bad = bad[84] == "infer"
    add("C7c", "负控：把 300 门槛写成 80 的错误实现会把 n=84 误标 inference",
        "mutant 在 n=84 处返回 infer（说明 C7a/C7b 的判据有效）",
        str(bad),
        "PASS" if ok_bad else "FAIL", "none" if ok_bad else "medium",
        "本地 mutant（阈值 80 替代 300）")

    df = pd.DataFrame({"group": ["G3", "G5", "G6"], "positives": [500, 400, 120],
                       "recall": [0.60, 0.55, 0.10]})
    w = E.worst_group_recall(df, groups=C.PRIMARY_GROUPS)
    ok2 = (w["worst_group"] == "G5") and (w["n_groups_used"] == 2) and (w.get("min_n") == 300)
    add("C7d", "worst_group_recall 的默认 min_n 是 300（不是 80）",
        "阳性 120 的 G6 必须被排除；min_n 回显 300",
        f"worst={w['worst_group']} n_groups_used={w['n_groups_used']} min_n={w.get('min_n')}",
        "PASS" if ok2 else "FAIL", "none" if ok2 else "high",
        "worst_group_recall 默认参数 min_n=C.MIN_N_INFER")


def check_seed() -> None:
    print("\n=== C8 seed 依赖 ===")
    data = make_clustered(SEED_BASE + 111)
    y, s, cl = data["y"], data["score"], data["clusters"]
    pred = (s >= 0.0).astype(int)
    r1 = E.cluster_bootstrap_metric(cl, y, pred, reps=500, seed=12345)
    r2 = E.cluster_bootstrap_metric(cl, y, pred, reps=500, seed=12345)
    same = all(r1[k] == r2[k] for k in ("point", "lo", "hi", "n_boot"))
    add("C8a", "同一 seed 重复调用 → point/lo/hi 逐位一致",
        "全部字段 ==（bitwise）",
        f"lo={r1['lo']!r} vs {r2['lo']!r}；hi={r1['hi']!r} vs {r2['hi']!r}；相同={same}",
        "PASS" if same else "FAIL", "none" if same else "high",
        "evaluate.cluster_bootstrap_metric(reps=500, seed=12345) 连续两次")

    widths = []
    for sd in (1, 2, 3, 4, 5, 6):
        r = E.cluster_bootstrap_metric(cl, y, pred, reps=500, seed=sd)
        widths.append(r["hi"] - r["lo"])
    ratio = max(widths) / min(widths)
    ok = ratio <= 1.5
    add("C8b", "换 seed 后 CI 宽度的变异",
        "max/min 宽度比 ≤1.5（不得差一个量级）",
        "宽度=" + ", ".join(f"{w:.4f}" for w in widths) + f"；max/min={ratio:.3f}",
        "PASS" if ok else "FAIL", "none" if ok else "medium",
        "6 个 seed、reps=500；蒙特卡洛噪声主导（量级 ~1/sqrt(2*reps)）")

    pa = (s >= 0.0).astype(int)
    pb = (s >= 0.5).astype(int)
    q1 = E.cluster_bootstrap_paired(cl, y, pa, pb, reps=400, seed=777)
    q2 = E.cluster_bootstrap_paired(cl, y, pa, pb, reps=400, seed=777)
    keys = ("point", "lo", "hi", "n_boot", "p_boot_descriptive", "p_mcnemar")
    same2 = all(q1.get(k) == q2.get(k) for k in keys) and set(q1) == set(q2)
    add("C8c", "配对 bootstrap 同 seed 逐位一致",
        "全部字段 ==（bitwise）",
        f"相同={same2}：lo {q1['lo']!r}/{q2['lo']!r}",
        "PASS" if same2 else "FAIL", "none" if same2 else "high",
        "evaluate.cluster_bootstrap_paired(reps=400, seed=777) 连续两次")


def check_misc() -> None:
    print("\n=== C9 决策逻辑、零分母与门槛口径 ===")
    cases = [("superior", (0.05, 0.03, 0.07, 0.02)),
             ("inferior", (-0.05, -0.07, -0.03, 0.02)),
             ("equivalent", (0.0, -0.01, 0.01, 0.02)),
             ("inconclusive", (0.01, -0.05, 0.07, 0.02))]
    got = {name: E.delta_equivalence(d, lo, hi, dl) for name, (d, lo, hi, dl) in cases}
    ok = all(got[name] == name for name, _ in cases)
    add("C9a", "delta_equivalence 四态判定（superior/inferior/equivalent/inconclusive）",
        "四态各自命中；CI 跨越 ±δ 时必须 inconclusive（不得宣称无收益）",
        str(got), "PASS" if ok else "FAIL", "none" if ok else "high",
        f"exp02 预声明 δ=DELTA_MIN_RECALL={C.DELTA_MIN_RECALL}")

    nan_ok = E.delta_equivalence(float("nan"), 0.1, 0.2, 0.02) == "inconclusive"
    add("C9b", "delta_equivalence 遇 NaN 必须 inconclusive",
        "inconclusive（不得当作 equivalent）",
        E.delta_equivalence(float("nan"), 0.1, 0.2, 0.02),
        "PASS" if nan_ok else "FAIL", "none" if nan_ok else "medium",
        "evaluate.py L455 的 isfinite 分支")

    # 用 C2 的真实配对结果喂进去：真差 +0.02、δ=0.02 → CI 跨 δ 时必须是 inconclusive
    data = make_clustered(SEED_BASE + 777, n_clusters=200, m_range=(12, 18))
    y, s, cl = data["y"], data["score"], data["clusters"]
    sigma = math.sqrt(V_CLUSTER + S_NOISE ** 2)
    thr_a = DELTA + sigma * sstats.norm.ppf(0.40)
    thr_b = DELTA + sigma * sstats.norm.ppf(0.42)
    pa = (s >= thr_a).astype(int)
    pb = (s >= thr_b).astype(int)
    pr = E.cluster_bootstrap_paired(cl, y, pa, pb, metric="recall", reps=600, seed=SEED_BASE + 501)
    verdict = E.delta_equivalence(pr["point"], pr["lo"], pr["hi"], C.DELTA_MIN_RECALL)
    # 真差恰好等于 δ → 不允许判 "equivalent"；CI 下界 +0.011 < δ=0.02 → 也不该判 superior
    ok3 = verdict == "inconclusive"
    add("C9f", "以真实配对结果（真差 = δ = +0.02）验证 delta_equivalence 不得误判等效",
        "必须 inconclusive（真差等于 δ、CI 下界 δ 以下，既不能称等效也不能称优于）",
        f"point={pr['point']:+.4f}, CI [{pr['lo']:+.4f}, {pr['hi']:+.4f}], δ={C.DELTA_MIN_RECALL} → {verdict}",
        "PASS" if ok3 else "FAIL", "none" if ok3 else "high",
        "这是 02D「无收益论证」的判定器：真差=δ 时若被判 equivalent 就是结论性错误")

    r0 = E.safe_ratio(5.0, 0.0)
    r1 = E.safe_ratio(5.0, 2.0)
    ok2 = math.isnan(r0) and r1 == 2.5
    add("C9c", "safe_ratio 零分母返回 NaN（不造单位成本指标）",
        "NaN；正常分母返回精确比值",
        f"safe_ratio(5,0)={r0}, safe_ratio(5,2)={r1}",
        "PASS" if ok2 else "FAIL", "none" if ok2 else "medium",
        "evaluate.safe_ratio")

    y4 = np.array([1] * 10 + [0] * 490)
    bm = E.binary_metrics(y4, pred=(y4 == 1).astype(int))
    gm = E.group_metrics(y4, (y4 == 1).astype(int), np.array(["G5"] * 500)).iloc[0]
    bm_gate = _gate_compat(bm)
    gm_gate = _gate_compat(gm)
    ok_d = (bm["gate_records"] == "infer" and bm["gate_recall"] == "count_only"
            and (bm_gate is None or bm_gate == bm["gate_recall"])
            and gm["gate_records"] == "infer" and gm["gate_recall"] == "count_only"
            and (gm_gate is None or gm_gate == gm["gate_recall"]))
    add("C9d", "回归（旧版 r-seq C9d）：门槛口径必须双标注 gate_records / gate_recall",
        "N=500、阳性=10 时：gate_records=infer、gate_recall=count_only；"
        "若仍有兼容字段 gate，它必须等于 gate_recall；binary_metrics 与 group_metrics 一致",
        f"binary_metrics: gate_records={bm['gate_records']}, gate_recall={bm['gate_recall']}, "
        f"gate={bm_gate}；group_metrics: gate_records={gm['gate_records']}, "
        f"gate_recall={gm['gate_recall']}, gate={gm_gate}, tests_reliable={gm['tests_reliable']}",
        "PASS" if ok_d else "FAIL", "none" if ok_d else "low",
        "旧版只给一个 `gate`（binary 用记录数、group 用阳性数），同一批数据出现两种门槛标签；"
        "现版两个口径都出，兼容字段 `gate` 若保留则等于召回口径")

    data2 = make_clustered(SEED_BASE + 121)
    y5, s5, cl5 = data2["y"], data2["score"], data2["clusters"]
    a = (s5 >= -2.0).astype(int)
    b = (s5 >= 2.0).astype(int)
    q = E.cluster_bootstrap_paired(cl5, y5, a, b, reps=300, seed=99)
    ok_p = ("p_two_sided" not in q) and ("p_boot_descriptive" in q) and ("p_mcnemar" in q) \
        and (q["p_value_recommended"] == q["p_mcnemar"])
    add("C9e", "回归（旧版 r-seq C9e）：描述性「跨零比例×2」不得再冒充 p 值",
        "`p_two_sided` 已移除；`p_boot_descriptive`（可为 0）与 `p_mcnemar` 分列；推荐值=McNemar",
        f"p_boot_descriptive={q.get('p_boot_descriptive')}；p_mcnemar={q.get('p_mcnemar'):.3e}；"
        f"p_value_recommended={q.get('p_value_recommended'):.3e}；"
        f"CI=[{q['lo']:+.4f}, {q['hi']:+.4f}]",
        "PASS" if ok_p else "FAIL", "none" if ok_p else "low",
        "旧版 p=2*min(P(vals<=0),P(vals>=0))，分布不跨零时恰为 0，容易被当成极显著")


def check_scope_guard() -> None:
    """evaluate.py 对「分数里含未答信息」的作用域标记与静默容忍。"""
    print("\n=== C10 作用域（info_scope）、长度校验与 NaN ===")
    rng = np.random.default_rng(SEED_BASE + 1301)
    n = 200
    y = (rng.random(n) < 0.4).astype(int)
    score_k = rng.normal(y * 0.5, 1.0)                 # 仅已答 K 题（合法）
    score_full = rng.normal(y * 1.6, 1.0)              # 完整 90 题式分数（后验上限，更强）
    m1 = E.binary_metrics(y, score=score_k)
    m2 = E.binary_metrics(y, score=score_full, info_scope=E.INFO_SCOPE_FULL90)
    ok_scope = (m1["usable_for_deployment"] is True and m1["info_scope_warning"] == ""
                and m2["usable_for_deployment"] is False and bool(m2["info_scope_warning"]))
    add("C10a", "回归（旧版 r-seq C10a）：info_scope 必须区分「仅已答 K 题」与「完整 90 题」",
        "answered_k → usable_for_deployment=True 且无告警；full90 → False 且带告警文案",
        f"仅已答 K 题 AUC={m1['auc']:.4f}（usable={m1['usable_for_deployment']}）；"
        f"完整 90 题式 AUC={m2['auc']:.4f}（usable={m2['usable_for_deployment']}，"
        f"warning={m2['info_scope_warning'][:40]}…）",
        "PASS" if ok_scope else "FAIL", "none" if ok_scope else "medium",
        "旧版没有任何作用域标记：只把分数换个来源，AUC 从 0.63 变到 0.86 而返回结构完全相同。"
        "现版每个指标函数带 info_scope，且 full90 显式标为不可部署")

    # 汇总表混 scope 必须报错；单 scope 无列时告警
    df_mixed = pd.DataFrame({"method": ["a", "b"], "recall": [0.5, 0.6],
                             "info_scope": ["answered_k", "full90"]})
    df_none = pd.DataFrame({"method": ["a"], "recall": [0.5]})
    mix_raises = False
    try:
        E.require_scope_column(df_mixed)
    except ValueError:
        mix_raises = True
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        E.require_scope_column(df_none)
    warn_none = any("info_scope" in str(w.message) for w in caught)
    parts = E.split_by_scope(df_mixed)
    ok_tab = mix_raises and warn_none and set(parts) == {"answered_k", "full90"}
    add("C10a2", "汇总表层面：混 scope 必须报错、缺列必须告警、split_by_scope 能拆开",
        "混 scope → ValueError；缺列 → UserWarning；split_by_scope 返回两个分表",
        f"混 scope 报错={mix_raises}；缺列告警={warn_none}；拆分键={sorted(parts)}",
        "PASS" if ok_tab else "FAIL", "none" if ok_tab else "medium",
        "evaluate.require_scope_column / split_by_scope（对照 exp01_revision/outputs/r2/r2_baselines.csv "
        "用 info_scope 列把合法口径与后验上限分开的做法）")

    # 长度不匹配：clusters 比 y 短（旧版静默混用）
    data = make_clustered(SEED_BASE + 1302)
    y2, s2, cl2 = data["y"], data["score"], data["clusters"]
    pred2 = (s2 >= 0.0).astype(int)
    short = cl2[: len(cl2) // 2]
    raised = False
    msg = ""
    try:
        E.cluster_bootstrap_metric(short, y2, pred2, reps=60, seed=5)
        msg = "未抛异常（仍在静默混用两种样本量）"
    except ValueError as exc:
        raised = True
        msg = f"ValueError: {exc}"
    except Exception as exc:                      # noqa: BLE001
        msg = f"{type(exc).__name__}: {exc}"
    add("C10b", "回归（旧版 r-seq C10b）：clusters / y / pred 长度不等必须报错",
        "抛 ValueError（不许「点估计用全部记录、CI 只用部分记录」）",
        msg[:200],
        "PASS" if raised else "FAIL", "none" if raised else "medium",
        "旧版用 len(clusters) 建 cluster 索引、用 y.size 算点估计，错位数组会静默得到混合结果；"
        "现版所有入口统一走 check_lengths")

    s3 = np.array([0.9, 0.8, np.nan, 0.2, 0.1])
    y3 = np.array([1, 1, 0, 0, 1])
    raised3 = False
    try:
        E.binary_metrics(y3, score=s3)
        msg3 = "未抛异常（NaN 被静默传给 sklearn 或算出数值）"
    except ValueError as exc:
        raised3 = True
        msg3 = f"ValueError: {exc}"
    except Exception as exc:                      # noqa: BLE001
        msg3 = f"{type(exc).__name__}: {exc}"
    add("C10c", "score 含 NaN 时必须明确报错（掩码式探针最容易产生 NaN 分数）",
        "抛 ValueError 并提示先在调用方剔除、记录剔除条数",
        msg3[:200],
        "PASS" if raised3 else "FAIL", "none" if raised3 else "low",
        "旧版直接把 NaN 交给 sklearn（报错信息晦涩）；现版主动校验并给出可执行提示")


def check_version_pin() -> None:
    print("\n=== C0 被测版本锁定 ===")
    digest = _sha256(EVAL_PATH)
    mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(EVAL_PATH.stat().st_mtime))
    add("C0", "被测 evaluate.py 版本固定（防「测的版本 ≠ 跑的版本」）",
        "记录 SHA256 与 mtime；若与 summary 里记录的不一致，说明有并发改动，需重跑",
        f"sha256={digest[:16]}… mtime={mtime} size={EVAL_PATH.stat().st_size}B",
        "PASS", "none",
        "evaluate.py 在校验期间被 env 并发修改过（2026-11-24 19:19），本表所有结论只对上述 sha256 成立；"
        "改动后必须重跑本脚本")


def check_assertion_power() -> None:
    """新增契约（C3c/C9d/C10a/C10b）的断言本身是否有分辨力。

    做法：把**判据**抽成谓词，分别喂给"真实实现的结果"和"故意造错的替身"，
    要求谓词对前者为 True、对后者为 False。这样即使真实实现全过，也能证明检验不是恒真。
    """
    print("\n=== C12 判据分辨力（每项都要能失败）===")

    # C12a：worst_group_recall 缺 positives 列 → 必须抛错
    def pred_requires_raise(fn, exc_types=(ValueError, KeyError)) -> bool:
        try:
            fn()
            return False
        except exc_types:
            return True

    df = pd.DataFrame({"group": ["G3", "G6"], "positives": [500, 20], "recall": [0.6, 0.1]})
    real_ok = pred_requires_raise(lambda: E.worst_group_recall(df.drop(columns=["positives"]),
                                                              groups=C.PRIMARY_GROUPS))
    mutant_ok = pred_requires_raise(lambda: mutant_worst_group_recall_no_gate(
        df.drop(columns=["positives"]), C.PRIMARY_GROUPS))
    add("C12a", "判据分辨力：C3c 的「缺列必须抛 KeyError」谓词",
        "真实实现 True、旧式静默版本 False",
        f"真实={real_ok}，静默替身={mutant_ok}",
        "PASS" if (real_ok and not mutant_ok) else "FAIL",
        "none" if (real_ok and not mutant_ok) else "medium",
        "谓词 = try: fn() except KeyError: True else False")

    # C12b：长度不一致 → 必须抛错
    data = make_clustered(SEED_BASE + 1201)
    y, s, cl = data["y"], data["score"], data["clusters"]
    pred = (s >= 0.0).astype(int)
    short = cl[: len(cl) // 2]
    real_ok = pred_requires_raise(lambda: E.cluster_bootstrap_metric(short, y, pred, reps=40, seed=3))
    mutant_ok = pred_requires_raise(lambda: _legacy_cluster_bootstrap_metric(short, y, pred, 40, 3))
    add("C12b", "判据分辨力：C10b 的「长度不等必须报错」谓词",
        "真实实现 True、旧式混用版本 False",
        f"真实={real_ok}，旧式替身={mutant_ok}",
        "PASS" if (real_ok and not mutant_ok) else "FAIL",
        "none" if (real_ok and not mutant_ok) else "medium",
        "旧式替身 _legacy_cluster_bootstrap_metric 复刻旧版（point 用全部记录、索引用短 clusters）")

    # C12c：门槛双口径
    y4 = np.array([1] * 10 + [0] * 490)
    bm = E.binary_metrics(y4, pred=(y4 == 1).astype(int))

    def pred_dual_gate(d: dict) -> bool:
        g = _gate_compat(d)
        return ("gate_records" in d and "gate_recall" in d
                and d["gate_records"] != d["gate_recall"]
                and (g is None or g == d["gate_recall"]))

    real_ok = pred_dual_gate(bm)
    mutant_ok = pred_dual_gate({"gate": "infer"})
    add("C12c", "判据分辨力：C9d 的「双口径门槛」谓词",
        "真实实现 True、单口径替身 False",
        f"真实={real_ok}，单口径替身={mutant_ok}",
        "PASS" if (real_ok and not mutant_ok) else "FAIL",
        "none" if (real_ok and not mutant_ok) else "low",
        "谓词要求 gate_records/gate_recall 同时存在、互不相同、且 gate==gate_recall")

    # C12d：info_scope 元数据
    rng = np.random.default_rng(SEED_BASE + 1202)
    yv = (rng.random(60) < 0.4).astype(int)
    sv = rng.normal(yv * 0.8, 1.0)

    def pred_scope(d: dict) -> bool:
        return (d.get("usable_for_deployment") is False and bool(d.get("info_scope_warning")))

    real_ok = pred_scope(E.binary_metrics(yv, score=sv, info_scope=E.INFO_SCOPE_FULL90))
    mutant_ok = pred_scope(E.binary_metrics(yv, score=sv))     # answered_k（未声明 full90）
    add("C12d", "判据分辨力：C10a 的「full90 必须标不可部署」谓词",
        "声明 full90 时 True；默认 answered_k 时 False（说明谓词不是恒真）",
        f"full90={real_ok}，answered_k={mutant_ok}",
        "PASS" if (real_ok and not mutant_ok) else "FAIL",
        "none" if (real_ok and not mutant_ok) else "medium",
        "谓词 = usable_for_deployment is False and info_scope_warning 非空")


def _legacy_cluster_bootstrap_metric(clusters, y, pred, reps, seed):
    """复刻旧版行为（无长度校验）——只用于 C12b 的分辨力检查。"""
    y = np.asarray(y).astype(int).ravel()
    pred = np.asarray(pred).astype(int).ravel()
    rng = np.random.default_rng(seed)
    vals = []
    for idx in cluster_bootstrap_indices(np.asarray(clusters), rng, reps):
        yy, pp = y[idx], pred[idx]
        if (yy == 1).any():
            vals.append(float(pp[yy == 1].mean()))
    return {"point": float(pred[y == 1].mean()), "n_boot": len(vals)}


# --------------------------------------------------------------------------
# 6. 主流程
# --------------------------------------------------------------------------
def main() -> int:
    print(f"EXP-02 统计评估层独立校验  seed_base={SEED_BASE}  n_datasets={N_DATASETS}")
    print(f"主 DGP: n_clusters={N_CLUSTERS}, m={M_PER_CLUSTER}, v={V_CLUSTER}, s={S_NOISE}"
          f" → 真 AUC={TRUE_AUC:.6f}，真召回(thr=0)={true_recall(0.0):.6f}")
    t0 = time.time()
    check_version_pin()
    check_coverage()
    check_paired()
    check_worst_group()
    check_specificity()
    check_bh()
    check_auprc()
    check_gate()
    check_seed()
    check_misc()
    check_scope_guard()
    check_assertion_power()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "validation_checks.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["check_id", "item", "expectation", "measured",
                                          "verdict", "severity", "evidence"])
        w.writeheader()
        w.writerows(CHECKS)

    n_pass = sum(1 for c in CHECKS if c["verdict"] == "PASS")
    n_fail = sum(1 for c in CHECKS if c["verdict"] == "FAIL")
    n_note = sum(1 for c in CHECKS if c["verdict"] == "NOTE")
    summary = {
        "generated_by": "exp02_hidden_stratification/scripts/x_stat_synthetic_validation.py",
        "seed_base": SEED_BASE,
        "n_datasets_coverage": N_DATASETS,
        "reps_cover_recall": REPS_COVER,
        "reps_cover_auc": REPS_COVER_AUC,
        "dgp": {"delta": DELTA, "v_cluster": V_CLUSTER, "s_noise": S_NOISE,
                "n_clusters": N_CLUSTERS, "m_per_cluster": list(M_PER_CLUSTER),
                "true_auc": TRUE_AUC, "true_recall_at_0": true_recall(0.0),
                "high_icc_dgp": {"v": HI_V, "s": HI_S, "n_clusters": HI_K,
                                 "m_per_cluster": list(HI_M)}},
        "n_checks": len(CHECKS), "n_pass": n_pass, "n_fail": n_fail, "n_note": n_note,
        "verdict_vocabulary": {"PASS": "行为符合预期", "FAIL": "实现问题或需修正的口径",
                               "NOTE": "不是缺陷，但必须在报告里写明的隐式假设/使用约束"},
        "elapsed_s": round(time.time() - t0, 1),
        "checks": CHECKS,
    }
    (OUT_DIR / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n总计 {len(CHECKS)} 项：PASS {n_pass} / FAIL {n_fail} / NOTE {n_note}；"
          f"用时 {time.time()-t0:.1f}s")
    print(f"CSV: {csv_path}")
    for c in CHECKS:
        if c["verdict"] != "PASS":
            print(f"  {c['verdict']}[{c['severity']}] {c['check_id']} {c['item']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
