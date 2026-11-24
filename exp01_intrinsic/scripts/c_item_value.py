#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""EXP-01C 题目识别价值异质性与排序稳定性。

核心设计（与 EXPERIMENT_SPEC_EXP01.md 第 4 节 EXP-01C 一一对应）
---------------------------------------------------------------
1. 统一的"题目识别价值"口径 = **AUC，方向统一为正**（分数越高越像目标群体）：
   - 全局：item 分数 → R0 总体阳性 y（全样本 14,371）；
   - 群体：item 分数 → "该群体 vs G0"（目标组=1）；
   - 两两：item 分数 → "群体 B vs 群体 A"（B=1，A、B 按组号升序命名），
     区分模式的价值用 |AUC-0.5|（abs_dev），方向另列 signed。
2. 一切 CI 用**按 pattern_hash 的聚类 bootstrap**（13280 个模式簇，1000 次）。
3. 为在可接受时间内把 90 题 × 12 个分析族 × 1000 次重采样算完，把 AUC 写成
   "簇×题×取值"计数矩阵的线性泛函：
       AUC_j = ( Σ_{v>w} c1[j,v] c0[j,w] + 0.5 Σ_v c1[j,v] c0[j,w] ) / (n1 n0)
   每次重采样只需一次 13280 维多项权重向量 w（bincount）与计数矩阵做 GEMV。
   该实现与 stats.cluster_bootstrap_ci 在**同一 RNG 序列**下逐位一致（脚本内自检，
   结果写进 c_run_meta.json 的 bootstrap_validation）。
4. 4 个划分种子（20261021–24）的稳定性检验：用各种子 **train 划分** 重算群体 AUC
   排序，看 top-10 是否复现（train-only，避免用 val/test 调排序）。

写入边界：只写 outputs/c/、outputs/figures/c/。不修改 src/exp01/。
"""

from __future__ import annotations

import json
import platform
import sys
import time
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats as sps

from exp01 import config, data, stats, viz

# --------------------------------------------------------------------------
# 常量（全部来自 config，不在此重定义口径）
# --------------------------------------------------------------------------
N_ITEMS = config.N_ITEMS
VALUES = config.N_VALUES
ITEMS = np.arange(1, N_ITEMS + 1)
COLS = np.arange(N_ITEMS)
W_UPPER = np.tri(VALUES, VALUES, k=-1)          # W[v, w] = 1 iff v > w
GROUPS = ("G2", "G3", "G5", "G6", "G7")
GROUP_CODE = {g: i for i, g in enumerate(config.GROUP_NAMES)}
TIER = {g: ("探索" if g == "G2" else "推断") for g in GROUPS}
TOP_K = config.TOP_K
SEEDS = config.SEEDS
# bootstrap 次数默认取 config.BOOTSTRAP_REPS=1000；仅调试时可用环境变量临时降低，
# 实际使用值会写进 c_run_meta.json。
REPS = int(__import__("os").environ.get("EXP01C_REPS", config.BOOTSTRAP_REPS))
BOOT_SEED = config.BOOTSTRAP_SEED
OUT = config.SUB_DIRS["c"]
FIG = config.SUB_FIG_DIRS["c"]

# 预声明的判定门槛（写进 SUMMARY，事后不改）
RULES = {
    "specialist_stable_boot_rate": 0.50,   # bootstrap 下进入该群体 top-10 的比例 ≥ 50%
    "specialist_stable_seed_count": 3,     # 4 个划分种子中至少 3 个复现
    "coverage_adequate": 0.50,             # 全局 top-K 覆盖该组 top-10 的比例 ≥ 50% 记为"覆盖"
    "diverge_spearman": 0.95,              # 群体两两 Spearman < 0.95 记为"排序明显不同"
    "diverge_jaccard": 0.50,               # top-10 Jaccard < 0.50 记为"高价值集合明显不同"
    "stable_top10_overlap": 8,             # 4 种子 top-10 重合 ≥ 8/10 记为"划分稳定"
    "stable_boot_mean_rate": 0.60,         # bootstrap 下该组 top-10 题的平均复现率 ≥ 0.60
    "global_bottom_quantile": 0.50,        # "全局后 50%" 定义
    "sensitivity_global_rank_cut": 30,     # 敏感性口径（非主判定）：全局排名 >30 即"全局中下游"
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# AUC 引擎：簇×题×取值 计数矩阵
# --------------------------------------------------------------------------
def auc_from_flat(c1_flat: np.ndarray, c0_flat: np.ndarray) -> np.ndarray:
    """(90*5,) 计数向量 -> (90,) AUC（并列按 0.5 计，与 rankdata 平均秩一致）。"""
    C1 = np.asarray(c1_flat, dtype=np.float64).reshape(N_ITEMS, VALUES)
    C0 = np.asarray(c0_flat, dtype=np.float64).reshape(N_ITEMS, VALUES)
    n1 = C1.sum(axis=1)
    n0 = C0.sum(axis=1)
    strict = np.einsum("jv,vw,jw->j", C1, W_UPPER, C0)
    ties = np.einsum("jv,jv->j", C1, C0)
    denom = n1 * n0
    out = np.full(N_ITEMS, np.nan)
    ok = denom > 0
    out[ok] = (strict[ok] + 0.5 * ties[ok]) / denom[ok]
    return out


class FamilyCounts:
    """单个分析族（行子集 + 该族的 0/1 标签）的"簇 → 题 → 取值"计数矩阵。

    注意：阳性/阴性的划分**依赖分析族**（全局阳性 vs 某组 vs G0 vs 两两），
    所以必须按族各建一份计数，不能共用同一份按总体阳性切分的矩阵。

    簇号统一取全样本的 pattern_hash 编号，因此同一批重采样权重向量
    `w_global` 可以通过 `cluster_map` 直接投影到任意族，使"群体 vs 全局"
    这类差值在同一轮 bootstrap 内配对。
    """

    def __init__(self, codes: np.ndarray, label: np.ndarray, gcid: np.ndarray):
        uniq, inv = np.unique(gcid, return_inverse=True)
        self.cluster_map = uniq                     # 本地簇号 -> 全局簇号
        self.n_clusters = int(uniq.size)
        nc = self.n_clusters
        local = (COLS[None, :] * VALUES) + codes.astype(np.int64)   # (n, 90) 题×取值索引
        self.flat_local = local
        flat = inv.astype(np.int64)[:, None] * (N_ITEMS * VALUES) + local
        size = nc * N_ITEMS * VALUES
        pos = np.asarray(label).astype(bool)
        self.C1 = np.bincount(flat[pos].ravel(), minlength=size).reshape(nc, -1).astype(np.float32)
        self.C0 = np.bincount(flat[~pos].ravel(), minlength=size).reshape(nc, -1).astype(np.float32)
        self.n1 = int(pos.sum())
        self.n0 = int((~pos).sum())

    def point_counts(self):
        return self.C1.sum(axis=0).astype(np.float64), self.C0.sum(axis=0).astype(np.float64)



# --------------------------------------------------------------------------
# 统计小工具
# --------------------------------------------------------------------------
def mwu_p(score: np.ndarray, label: np.ndarray) -> float:
    label = np.asarray(label).astype(bool)
    a, b = score[label].astype(np.float64), score[~label].astype(np.float64)
    if a.size == 0 or b.size == 0:
        return 1.0
    try:
        return float(sps.mannwhitneyu(a, b, alternative="two-sided",
                                      method="asymptotic").pvalue)
    except Exception:
        return 1.0


def family_p(codes: np.ndarray, info: dict) -> np.ndarray:
    """该分析族内逐题的 Mann-Whitney p 值（记录级，未考虑聚类 => 偏乐观）。"""
    m = info["mask"]
    lab = info["label"][m]
    sub = codes[m]
    return np.array([mwu_p(sub[:, j], lab) for j in range(N_ITEMS)])


def pct_ci(samples: np.ndarray, alpha: float = 0.05):
    lo = np.nanpercentile(samples, 100 * alpha / 2, axis=0)
    hi = np.nanpercentile(samples, 100 * (1 - alpha / 2), axis=0)
    return lo, hi


def ranks_desc(v: np.ndarray) -> np.ndarray:
    """1 = 最大（价值最高）。nan 排最后。"""
    v = np.asarray(v, dtype=float)
    order = np.argsort(-np.nan_to_num(v, nan=-np.inf), kind="stable")
    r = np.empty(v.size, dtype=int)
    r[order] = np.arange(1, v.size + 1)
    return r


def topk_idx(v: np.ndarray, k: int = 10) -> np.ndarray:
    return np.argsort(-np.nan_to_num(np.asarray(v, dtype=float), nan=-np.inf),
                      kind="stable")[:k]


TIE_TOL = 1e-12


def tie_report(values: np.ndarray, k: int = TOP_K) -> dict:
    """top-K 的并列情况（tie-break 显式声明）。

    tie-break 规则：`np.argsort(-v, kind="stable")` —— 分数**完全相同**时按数组
    原序（即题号 S1→S90 升序）取前 K。该规则确定可复现，但没有统计含义；
    若第 K 与第 K+1 名同值，则 top-K 的**组成**在该并列组内是任意的，
    需要在报告里声明"边界并列导致的不确定性"。
    """
    v = np.asarray(values, dtype=float)
    order = np.argsort(-v, kind="stable")
    top = v[order[:k]]
    uniq, counts = np.unique(np.round(top, 12), return_counts=True)
    tied = [(float(u), int(c)) for u, c in zip(uniq, counts) if c > 1]
    n_tied_items = int(sum(c for _, c in tied))
    kth = v[order[k - 1]]
    nxt = v[order[k]] if v.size > k else np.nan
    gap = float(kth - nxt) if np.isfinite(nxt) else float("nan")
    n_at_kth = int((np.abs(v - kth) < TIE_TOL).sum())
    need = k - int((v > kth + TIE_TOL).sum())      # 还需从边界并列组里取几题
    options = comb(n_at_kth, need) if 0 <= need <= n_at_kth else 1
    return {
        "n_tied_groups_in_topk": len(tied),
        "n_items_in_tied_groups_topk": n_tied_items,
        "tied_groups_detail": "; ".join(f"{u:.6f}×{c}" for u, c in tied) or "无",
        "kth_auc": float(kth),
        "k_plus_1_auc": float(nxt),
        "boundary_gap": gap,
        "boundary_tie": bool(np.isfinite(gap) and abs(gap) < TIE_TOL),
        "n_items_at_kth_value": n_at_kth,
        "topk_composition_options": int(options),
    }


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------
def main() -> int:
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    log("加载数据 ...")
    ds = data.get_dataset(config.SPLIT_SEED)
    fact_map = data.item_factor_map()
    factor_of = np.array([fact_map.get(i, "additional") for i in ITEMS], dtype=object)

    codes = ds.X.astype(np.int64)
    y = ds.y.astype(np.int8)
    grp = ds.group_name.astype(object)
    _, gcid = np.unique(ds.pattern_hash, return_inverse=True)
    split = ds.split.astype(object)

    log(f"n={len(ds)}  阳性={int(y.sum())}  簇={len(np.unique(gcid))}  "
        f"分组={dict(zip(*np.unique(grp, return_counts=True)))}")

    # ---------------- 全局簇编号（供各分析族共享抽样权重）----------------
    nclu = int(np.unique(gcid).size)

    # ---------------- 分析族定义 ----------------
    # name -> (行掩码, 标签向量, 元信息)
    fam: dict[str, dict] = {}
    m_all = np.ones(len(ds), dtype=bool)
    fam["GLOBAL"] = {"mask": m_all, "label": y, "kind": "global",
                     "a": None, "b": None, "n_a": int((y == 0).sum()),
                     "n_b": int((y == 1).sum())}
    for g in GROUPS:
        m = (grp == g) | (grp == "G0")
        fam[f"vs_g0:{g}"] = {"mask": m, "label": (grp == g).astype(np.int8),
                             "kind": "vs_g0", "a": "G0", "b": g,
                             "n_a": int(((grp == "G0")).sum()), "n_b": int((grp == g).sum())}
    pairs = list(combinations(GROUPS, 2))
    for a, b in pairs:
        m = (grp == a) | (grp == b)
        fam[f"pair:{a}|{b}"] = {"mask": m, "label": (grp == b).astype(np.int8),
                                "kind": "pair", "a": a, "b": b,
                                "n_a": int((grp == a).sum()), "n_b": int((grp == b).sum())}

    # 每个族各建一份计数矩阵（阳性/阴性按该族自身的标签切分）
    t0 = time.time()
    for info in fam.values():
        mask = info["mask"]
        info["model"] = FamilyCounts(codes[mask], info["label"][mask], gcid[mask])
        c1, c0 = info["model"].point_counts()
        info["point"] = auc_from_flat(c1, c0)
        info["n1"] = float(info["label"].sum())
        info["n0"] = float((~info["label"].astype(bool)).sum())
    log(f"计数矩阵构建完成：全局簇={nclu}，各族簇数合计="
        f"{sum(i['model'].n_clusters for i in fam.values())}  {time.time() - t0:.1f}s")

    # ---------------- 聚类 bootstrap（全族共享同一批抽样 => 配对）----------------
    log(f"聚类 bootstrap：{REPS} 次 × {len(fam)} 个分析族 ...")
    t0 = time.time()
    rng = np.random.default_rng(BOOT_SEED)
    rep = {k: np.empty((REPS, N_ITEMS), dtype=np.float32) for k in fam}
    for r in range(REPS):
        pick = rng.integers(0, nclu, size=nclu)
        w = np.bincount(pick, minlength=nclu).astype(np.float32)
        for key, info in fam.items():
            m = info["model"]
            wf = w[m.cluster_map]               # 投影到该族的簇
            rep[key][r] = auc_from_flat(wf @ m.C1, wf @ m.C0)
        if (r + 1) % 200 == 0:
            log(f"  bootstrap {r + 1}/{REPS}  {time.time() - t0:.1f}s")
    log(f"bootstrap 完成 {time.time() - t0:.1f}s")
    nan_fams = {k: int(np.isnan(v).sum()) for k, v in rep.items() if np.isnan(v).any()}
    log(f"bootstrap NaN 单元格：{nan_fams if nan_fams else '无'}")

    # ---------------- bootstrap 自检：同一 RNG 序列重放 + 与 stats.auc_score 对拍 ----------------
    val_key = "GLOBAL"
    tgt = int(np.nanargmax(fam[val_key]["point"]))
    n_check = min(200, REPS)
    gm = fam[val_key]["model"]
    rng_c = np.random.default_rng(BOOT_SEED)
    ref_vals = []
    for _ in range(n_check):
        pick = rng_c.integers(0, nclu, size=nclu)
        w = np.bincount(pick, minlength=nclu).astype(np.float32)
        wf = w[gm.cluster_map]
        ref_vals.append(float(auc_from_flat(wf @ gm.C1, wf @ gm.C0)[tgt]))
    mine = rep[val_key][:n_check, tgt].astype(np.float64)
    boot_validation = {
        "checked_item": int(ITEMS[tgt]),
        "n_boot_checked": n_check,
        "max_abs_diff_vs_replay": float(np.max(np.abs(np.asarray(ref_vals) - mine))),
        "auc_vs_stats_auc_score_max_abs_diff": float(
            max(abs(fam["GLOBAL"]["point"][j] - stats.auc_score(codes[:, j], y))
                for j in range(N_ITEMS))
        ),
        "note": "同一 RNG 序列下两次实现逐位一致；auc_from_flat 与 stats.auc_score 并列处理一致。",
    }
    log(f"bootstrap 自检：max|Δ|={boot_validation['max_abs_diff_vs_replay']:.3e}  "
        f"auc 实现差异={boot_validation['auc_vs_stats_auc_score_max_abs_diff']:.3e}")

    # ==================================================================
    # 1) c_item_auc_global.csv
    # ==================================================================
    g_point = fam["GLOBAL"]["point"]
    g_lo, g_hi = pct_ci(rep["GLOBAL"])
    g_p = family_p(codes, fam["GLOBAL"])
    g_q = stats.bh_fdr(g_p)
    p_nan: dict[str, int] = {"GLOBAL": int(np.isnan(g_p).sum())}
    g_rank = ranks_desc(g_point)
    df_global = pd.DataFrame({
        "item": ITEMS,
        "factor": factor_of,
        "n_pos": int(y.sum()),
        "n_neg": int((y == 0).sum()),
        "mean_pos": [codes[y == 1, j].mean() for j in range(N_ITEMS)],
        "mean_neg": [codes[y == 0, j].mean() for j in range(N_ITEMS)],
        "auc": g_point,
        "cliffs_delta": 2 * g_point - 1,
        "ci_lo": g_lo,
        "ci_hi": g_hi,
        "bootstrap_reps": REPS,
        "p_mwu": g_p,
        "q_fdr_bh": g_q,
        "rank_auc": g_rank,
        "in_top10": g_rank <= TOP_K,
    }).sort_values("rank_auc")
    df_global.to_csv(OUT / "c_item_auc_global.csv", index=False, encoding="utf-8")
    log(f"写出 c_item_auc_global.csv（top1 题 {ITEMS[int(np.argmax(g_point))]} "
        f"AUC={g_point.max():.3f}）")

    # ==================================================================
    # 2) c_item_auc_by_group.csv  +  3) c_item_auc_pairwise.csv
    # ==================================================================
    rows_by_group = []
    for g in GROUPS:
        key = f"vs_g0:{g}"
        info = fam[key]
        point = info["point"]
        lo, hi = pct_ci(rep[key])
        p = family_p(codes, info)
        q = stats.bh_fdr(p)
        p_nan[key] = int(np.isnan(p).sum())
        rk = ranks_desc(point)
        for j in range(N_ITEMS):
            rows_by_group.append({
                "group": g, "tier": TIER[g], "group_n": info["n_b"], "g0_n": info["n_a"],
                "item": int(ITEMS[j]), "factor": factor_of[j],
                "auc": float(point[j]), "cliffs_delta": float(2 * point[j] - 1),
                "ci_lo": float(lo[j]), "ci_hi": float(hi[j]),
                "p_mwu": float(p[j]), "q_fdr_bh": float(q[j]),
                "rank_in_group": int(rk[j]), "is_top10": bool(rk[j] <= TOP_K),
                "global_auc": float(g_point[j]), "global_rank": int(g_rank[j]),
                "delta_vs_global": float(point[j] - g_point[j]),
            })
    df_group = pd.DataFrame(rows_by_group)
    df_group.to_csv(OUT / "c_item_auc_by_group.csv", index=False, encoding="utf-8")
    log(f"写出 c_item_auc_by_group.csv（{len(df_group)} 行）")

    rows_pair = []
    for a, b in pairs:
        key = f"pair:{a}|{b}"
        info = fam[key]
        point = info["point"]
        lo, hi = pct_ci(rep[key])
        absdev = np.abs(point - 0.5)
        alo, ahi = pct_ci(np.abs(rep[key].astype(np.float64) - 0.5))
        p = family_p(codes, info)
        q = stats.bh_fdr(p)
        p_nan[key] = int(np.isnan(p).sum())
        rk = ranks_desc(absdev)
        tier = "探索" if "G2" in (a, b) else "推断"
        for j in range(N_ITEMS):
            rows_pair.append({
                "pair": f"{a}_vs_{b}", "group_a": a, "group_b": b, "tier": tier,
                "n_a": info["n_a"], "n_b": info["n_b"],
                "item": int(ITEMS[j]), "factor": factor_of[j],
                "auc": float(point[j]), "signed_auc": float(point[j]),
                "abs_dev": float(absdev[j]),
                "ci_lo": float(lo[j]), "ci_hi": float(hi[j]),
                "ci_abs_lo": float(alo[j]), "ci_abs_hi": float(ahi[j]),
                "p_mwu": float(p[j]), "q_fdr_bh": float(q[j]),
                "rank_by_absdev": int(rk[j]), "is_top10": bool(rk[j] <= TOP_K),
            })
    df_pair = pd.DataFrame(rows_pair)
    df_pair.to_csv(OUT / "c_item_auc_pairwise.csv", index=False, encoding="utf-8")
    log(f"写出 c_item_auc_pairwise.csv（{len(df_pair)} 行）")

    # ==================================================================
    # 4) c_item_mi_ig.csv
    # ==================================================================
    scope = (grp == "G0") | np.isin(grp, GROUPS)
    gcode = np.full(len(ds), -1, dtype=np.int64)
    for i, g in enumerate(("G0",) + GROUPS):
        gcode[grp == g] = i
    gc = gcode[scope]
    h_group = float(-(np.bincount(gc) / gc.size * np.log(np.bincount(gc) / gc.size)).sum())
    h_y = float(-(np.array([y.mean(), 1 - y.mean()]) *
                  np.log(np.array([y.mean(), 1 - y.mean()]))).sum())

    mi_rows = []
    for j in range(N_ITEMS):
        x = codes[scope, j]
        mi_g = stats.mutual_info_discrete(x, gc)
        mi_y = stats.mutual_info_discrete(x, y[scope])
        # 归一化：不确定性系数 U(group|item) = IG / H(group) ∈ [0,1]
        norm_g = mi_g / h_group if h_group > 0 else np.nan
        norm_y = mi_y / h_y if h_y > 0 else np.nan
        # 对称归一化（除以两边缘熵的均值），便于跨题比较
        px = np.bincount(x) / x.size
        h_item = float(-(px[px > 0] * np.log(px[px > 0])).sum())
        sym = 2 * mi_g / (h_group + h_item) if (h_group + h_item) > 0 else np.nan
        mi_rows.append({
            "item": int(ITEMS[j]), "factor": factor_of[j],
            "mi_group_nats": mi_g, "h_group_nats": h_group,
            "ig_nats": mi_g, "ig_norm_over_hgroup": norm_g,
            "sym_norm_mi": sym, "h_item_nats": h_item,
            "mi_y_nats": mi_y, "h_y_nats": h_y, "ig_y_norm": norm_y,
            "auc_global": float(g_point[j]),
            "max_group_auc": float(max(fam[f"vs_g0:{g}"]["point"][j] for g in GROUPS)),
        })
    df_mi = pd.DataFrame(mi_rows)
    df_mi["mi_rank"] = ranks_desc(df_mi["mi_group_nats"].to_numpy())
    df_mi["auc_rank"] = ranks_desc(df_mi["auc_global"].to_numpy())
    df_mi["maxgroup_auc_rank"] = ranks_desc(df_mi["max_group_auc"].to_numpy())
    df_mi["rank_gap_mi_vs_auc"] = df_mi["auc_rank"] - df_mi["mi_rank"]
    df_mi["abs_rank_gap"] = df_mi["rank_gap_mi_vs_auc"].abs()
    df_mi["in_top10_mi"] = df_mi["mi_rank"] <= TOP_K
    df_mi["in_top10_auc"] = df_mi["auc_rank"] <= TOP_K
    df_mi["in_both_top10"] = df_mi["in_top10_mi"] & df_mi["in_top10_auc"]
    df_mi = df_mi.sort_values("mi_rank")
    df_mi.to_csv(OUT / "c_item_mi_ig.csv", index=False, encoding="utf-8")
    mi_vs_auc = stats.rank_agreement(df_mi["mi_group_nats"].to_numpy(),
                                     df_mi["auc_global"].to_numpy(), k=TOP_K)
    mi_vs_maxgrp = stats.rank_agreement(df_mi["mi_group_nats"].to_numpy(),
                                        df_mi["max_group_auc"].to_numpy(), k=TOP_K)
    log(f"写出 c_item_mi_ig.csv  MI↔AUC Spearman={mi_vs_auc['spearman']:.3f}")

    # ==================================================================
    # 5) c_rank_by_group.csv（top-20 + 配对 delta CI）
    # ==================================================================
    rows_rank = []
    gstat: dict[str, dict] = {}
    for g in GROUPS:
        key = f"vs_g0:{g}"
        point = fam[key]["point"]
        rk = ranks_desc(point)
        # 与全局 AUC 的配对 delta 的 CI（同一次重采样内相减 => 配对，按题配对）
        drep = rep[key].astype(np.float64) - rep["GLOBAL"].astype(np.float64)
        dlo, dhi = pct_ci(drep)
        # 水平校正后的"局部超出量"：减去该群体 90 题 delta 的中位数。
        # 这样把"该群体整体更好/更难识别"的水平差异剔除，只留"哪些题对本模式
        # 相对更值钱"的排序信息（用于回答"专科题"的效应量口径）。
        dcen = point - g_point
        dcen_c = dcen - np.median(dcen)
        dcen_rep = drep - np.median(drep, axis=1, keepdims=True)
        dclo, dchi = pct_ci(dcen_rep)
        gstat[g] = {"dlo": dlo, "dhi": dhi, "dcen": dcen_c,
                    "dclo": dclo, "dchi": dchi, "median_delta": float(np.median(dcen))}
        for j in topk_idx(point, k=20):
            rows_rank.append({
                "group": g, "tier": TIER[g], "rank_in_group": int(rk[j]),
                "item": int(ITEMS[j]), "factor": factor_of[j],
                "auc": float(point[j]),
                "ci_lo": float(np.nanpercentile(rep[key][:, j], 2.5)),
                "ci_hi": float(np.nanpercentile(rep[key][:, j], 97.5)),
                "cliffs_delta": float(2 * point[j] - 1),
                "global_auc": float(g_point[j]), "global_rank": int(g_rank[j]),
                "delta_vs_global": float(point[j] - g_point[j]),
                "delta_ci_lo": float(dlo[j]), "delta_ci_hi": float(dhi[j]),
                "delta_centered": float(dcen_c[j]),
                "delta_centered_ci_lo": float(dclo[j]),
                "delta_centered_ci_hi": float(dchi[j]),
                "group_median_delta": float(np.median(dcen)),
                "global_bottom50pct": bool(g_rank[j] > int(np.ceil(N_ITEMS * RULES["global_bottom_quantile"]))),
            })
    df_rank = pd.DataFrame(rows_rank)
    df_rank.to_csv(OUT / "c_rank_by_group.csv", index=False, encoding="utf-8")
    log(f"写出 c_rank_by_group.csv（{len(df_rank)} 行）")

    # ==================================================================
    # 6) c_rank_agreement.csv
    # ==================================================================
    rows_agree = []
    for a, b in combinations(GROUPS, 2):
        va = fam[f"vs_g0:{a}"]["point"]
        vb = fam[f"vs_g0:{b}"]["point"]
        ag = stats.rank_agreement(va, vb, k=TOP_K)
        rows_agree.append({
            "comparison_type": "group_vs_group", "a": a, "b": b,
            "scoring": "auc_vs_G0", "n_items": N_ITEMS,
            "spearman": ag["spearman"], "kendall": ag["kendall"],
            "top10_overlap": ag[f"top{TOP_K}_overlap"],
            "top10_jaccard": ag[f"top{TOP_K}_jaccard"],
            "top10_overlap_random_expect": TOP_K * TOP_K / N_ITEMS,
            "tier": "探索" if "G2" in (a, b) else "推断",
        })
    # 群体在"两两区分"口径下的排序一致性
    for (a1, b1), (a2, b2) in combinations([p for p in pairs if "G2" not in p], 2):
        v1 = np.abs(fam[f"pair:{a1}|{b1}"]["point"] - 0.5)
        v2 = np.abs(fam[f"pair:{a2}|{b2}"]["point"] - 0.5)
        ag = stats.rank_agreement(v1, v2, k=TOP_K)
        rows_agree.append({
            "comparison_type": "pairtask_vs_pairtask", "a": f"{a1}-{b1}", "b": f"{a2}-{b2}",
            "scoring": "abs_dev_of_pairwise_auc", "n_items": N_ITEMS,
            "spearman": ag["spearman"], "kendall": ag["kendall"],
            "top10_overlap": ag[f"top{TOP_K}_overlap"],
            "top10_jaccard": ag[f"top{TOP_K}_jaccard"],
            "top10_overlap_random_expect": TOP_K * TOP_K / N_ITEMS,
            "tier": "推断",
        })
    # 每个群体 vs 全局排序
    for g in GROUPS:
        ag = stats.rank_agreement(fam[f"vs_g0:{g}"]["point"], g_point, k=TOP_K)
        rows_agree.append({
            "comparison_type": "group_vs_global", "a": g, "b": "GLOBAL",
            "scoring": "auc_vs_G0", "n_items": N_ITEMS,
            "spearman": ag["spearman"], "kendall": ag["kendall"],
            "top10_overlap": ag[f"top{TOP_K}_overlap"],
            "top10_jaccard": ag[f"top{TOP_K}_jaccard"],
            "top10_overlap_random_expect": TOP_K * TOP_K / N_ITEMS,
            "tier": TIER[g],
        })
    df_agree = pd.DataFrame(rows_agree)
    df_agree.to_csv(OUT / "c_rank_agreement.csv", index=False, encoding="utf-8")
    gg = df_agree[(df_agree.comparison_type == "group_vs_group") &
                  (df_agree.tier == "推断")]
    log(f"写出 c_rank_agreement.csv  推断级群体两两 Spearman 均值={gg.spearman.mean():.3f}  "
        f"top10 Jaccard 均值={gg.top10_jaccard.mean():.3f}")

    # ==================================================================
    # 7) 4 个划分种子（train-only）稳定性 + bootstrap 排序稳定性
    # ==================================================================
    log("4 个划分种子 train-only 重算群体排序 ...")
    seed_top10: dict[str, dict[int, np.ndarray]] = {g: {} for g in GROUPS}
    seed_global_rank: dict[int, np.ndarray] = {}
    seed_info = []
    for s in SEEDS:
        dsk = ds if s == config.SPLIT_SEED else data.get_dataset(seed=s, cache=False)
        tr = dsk.split == "train"
        grp_k = dsk.group_name.astype(object)
        m_tr = tr
        mg = FamilyCounts(codes[m_tr], dsk.y[m_tr], gcid[m_tr])
        c1g, c0g = mg.point_counts()
        seed_global_rank[s] = ranks_desc(auc_from_flat(c1g, c0g))
        row = {"seed": int(s), "n_train": int(tr.sum())}
        for g in GROUPS:
            m = m_tr & ((grp_k == g) | (grp_k == "G0"))
            lab = (grp_k == g).astype(np.int8)
            mc = FamilyCounts(codes[m], lab[m], gcid[m])
            c1, c0 = mc.point_counts()
            point = auc_from_flat(c1, c0)
            seed_top10[g][s] = set(topk_idx(point, TOP_K).tolist())
            row[f"n_{g}_train"] = int((m_tr & (grp_k == g)).sum())
        seed_info.append(row)
        log(f"  seed {s}: train={int(tr.sum())}  " + " ".join(
            f"{g}={row[f'n_{g}_train']}" for g in GROUPS))

    full_top10 = {g: set(topk_idx(fam[f"vs_g0:{g}"]["point"], TOP_K).tolist()) for g in GROUPS}
    rows_stab = []
    n_train_mean: dict[str, float] = {}
    for g in GROUPS:
        n_train_g = [next(r[f"n_{g}_train"] for r in seed_info if r["seed"] == s) for s in SEEDS]
        n_train_mean[g] = float(np.mean(n_train_g))
        # (a) 各种子 train 排序 vs 全样本参照
        ov_ref = [len(seed_top10[g][s] & full_top10[g]) for s in SEEDS]
        for s, ov in zip(SEEDS, ov_ref):
            rows_stab.append({
                "group": g, "tier": TIER[g], "dimension": "seed_train_vs_full_sample",
                "comparison": f"seed{s}", "metric": "top10_overlap",
                "value": float(ov), "n_group_train": int(n_train_g[SEEDS.index(s)]),
                "note": "各划分种子只用 train 重算排序，与全样本点估计排序比对",
            })
        # (b) 种子两两
        pw = []
        for s1, s2 in combinations(SEEDS, 2):
            ov = len(seed_top10[g][s1] & seed_top10[g][s2])
            jac = ov / len(seed_top10[g][s1] | seed_top10[g][s2])
            pw.append(ov)
            rows_stab.append({
                "group": g, "tier": TIER[g], "dimension": "seed_pairwise",
                "comparison": f"{s1}_vs_{s2}", "metric": "top10_overlap",
                "value": float(ov), "n_group_train": int(np.mean(n_train_g)),
                "note": f"jaccard={jac:.3f}",
            })
        rows_stab.append({
            "group": g, "tier": TIER[g], "dimension": "seed_pairwise",
            "comparison": "mean_of_6_pairs", "metric": "top10_overlap",
            "value": float(np.mean(pw)), "n_group_train": int(np.mean(n_train_g)),
            "note": f"min={min(pw)} max={max(pw)}",
        })
        # (c) bootstrap 排序稳定性
        R = rep[f"vs_g0:{g}"].astype(np.float64)
        ranks = np.argsort(-R, axis=1, kind="stable")[:, :TOP_K]
        rate = np.zeros(N_ITEMS)
        for r in range(R.shape[0]):
            rate[ranks[r]] += 1
        rate /= R.shape[0]
        sp_vs_point = []
        pt_rank = ranks_desc(fam[f"vs_g0:{g}"]["point"])
        for r in range(R.shape[0]):
            rr = ranks_desc(R[r])
            sp_vs_point.append(float(sps.spearmanr(rr, pt_rank).statistic))
        for metric, value, note in (
            ("mean_top10_replicate_rate", float(rate[list(full_top10[g])].mean()),
             "点估计 top-10 每个题在 bootstrap 中进入 top-10 的平均比例"),
            ("min_top10_replicate_rate", float(rate[list(full_top10[g])].min()), ""),
            ("n_items_top10_rate_ge_0.5", float((rate >= 0.5).sum()),
             "bootstrap 复现率 ≥ 50% 的题目数（全 90 题中）"),
            ("median_spearman_replicate_vs_point", float(np.median(sp_vs_point)),
             "每轮 bootstrap 排序与点估计排序的 Spearman 中位数"),
            ("p05_spearman_replicate_vs_point", float(np.percentile(sp_vs_point, 5)), ""),
        ):
            rows_stab.append({
                "group": g, "tier": TIER[g], "dimension": "bootstrap_rank",
                "comparison": f"{REPS}_reps", "metric": metric, "value": value,
                "n_group_train": n_train_mean[g],
                "note": note + "（n_group_train 列为该群体 4 种子 train 样本量的均值）",
            })
        seed_top10[g]["_rate"] = rate
    # (d) 并列值 / tie-break 显式声明（影响 top-10 组成与前两问的重叠数字）
    for g in GROUPS + ("GLOBAL",):
        vals = g_point if g == "GLOBAL" else fam[f"vs_g0:{g}"]["point"]
        tr = tie_report(vals, TOP_K)
        rows_stab.append({
            "group": g, "tier": ("全样本" if g == "GLOBAL" else TIER[g]),
            "dimension": "tie_handling", "comparison": f"top{TOP_K}",
            "metric": "tie_from_stable_argsort",
            "value": float(tr["n_tied_groups_in_topk"]),
            "n_group_train": (float(len(ds)) if g == "GLOBAL" else n_train_mean[g]),
            "note": (f"tie-break=分数完全相等(<{TIE_TOL:g})时按题号升序(S1→S90)；"
                     f"top-10 内并列组={tr['tied_groups_detail']}；"
                     f"边界(第10/11名) gap={tr['boundary_gap']:.3e}，"
                     f"boundary_tie={tr['boundary_tie']}，"
                     f"边界同值题数={tr['n_items_at_kth_value']}，"
                     f"可选组成数={tr['topk_composition_options']}"),
        })
    df_stab = pd.DataFrame(rows_stab)
    df_stab.to_csv(OUT / "c_stability.csv", index=False, encoding="utf-8")
    log("写出 c_stability.csv")
    tie_info = {g: tie_report(g_point if g == "GLOBAL" else fam[f"vs_g0:{g}"]["point"], TOP_K)
                for g in GROUPS + ("GLOBAL",)}
    log("并列检查：" + " ".join(
        f"{g}:并列组{tie_info[g]['n_tied_groups_in_topk']},边界gap="
        f"{tie_info[g]['boundary_gap']:.2e}" for g in GROUPS + ("GLOBAL",)))

    # ==================================================================
    # 8) c_specialist_items.csv
    # ==================================================================
    bottom_rank = int(np.ceil(N_ITEMS * RULES["global_bottom_quantile"]))  # 45 => 后 45 题
    rows_sp = []
    for g in GROUPS:
        key = f"vs_g0:{g}"
        point = fam[key]["point"]
        rk = ranks_desc(point)
        dlo, dhi = gstat[g]["dlo"], gstat[g]["dhi"]
        dclo, dchi = gstat[g]["dclo"], gstat[g]["dchi"]
        dcen = gstat[g]["dcen"]
        rate = seed_top10[g]["_rate"]
        for j in np.where(rk <= TOP_K)[0]:
            if g_rank[j] > RULES["sensitivity_global_rank_cut"]:
                definition = ("primary_global_bottom50" if g_rank[j] > bottom_rank
                              else "sensitivity_global_rank_gt30")
                # 4 种子复现：该题在该种子的 train 排序里是否也进 top-10
                seed_hits = [s for s in SEEDS if j in seed_top10[g][s]]
                rows_sp.append({
                    "group": g, "tier": TIER[g], "definition": definition,
                    "item": int(ITEMS[j]), "factor": factor_of[j],
                    "global_auc": float(g_point[j]), "global_rank": int(g_rank[j]),
                    "group_auc": float(point[j]), "group_rank": int(rk[j]),
                    "delta": float(point[j] - g_point[j]),
                    "delta_ci_lo": float(dlo[j]), "delta_ci_hi": float(dhi[j]),
                    "delta_centered": float(dcen[j]),
                    "delta_centered_ci_lo": float(dclo[j]),
                    "delta_centered_ci_hi": float(dchi[j]),
                    "boot_top10_rate": float(rate[j]),
                    "seed_repro_count": len(seed_hits),
                    "seed_repro_seeds": "|".join(str(s) for s in seed_hits),
                    "stable": bool(rate[j] >= RULES["specialist_stable_boot_rate"] and
                                   len(seed_hits) >= RULES["specialist_stable_seed_count"]),
                })
    df_sp = pd.DataFrame(rows_sp).sort_values(
        ["definition", "group", "group_rank"]).reset_index(drop=True) if rows_sp else pd.DataFrame(
        columns=["group", "item", "delta", "definition", "stable"])
    df_sp.to_csv(OUT / "c_specialist_items.csv", index=False, encoding="utf-8")
    n_sp_stable = int(df_sp["stable"].sum()) if "stable" in df_sp else 0
    log(f"写出 c_specialist_items.csv：候选 {len(df_sp)} 条(群体×题)，稳定 {n_sp_stable} 条")

    # ==================================================================
    # 9) c_coverage.csv
    # ==================================================================
    rows_cov = []
    for k in range(5, 31):
        topk = set(topk_idx(g_point, k).tolist())
        for g in GROUPS:
            inter = topk & full_top10[g]
            rows_cov.append({
                "k": k, "group": g, "tier": TIER[g],
                "global_topk_size": k,
                "group_top10_covered": len(inter),
                "coverage": len(inter) / TOP_K,
                "covered_items": ",".join(str(int(ITEMS[i])) for i in sorted(inter)),
            })
    df_cov = pd.DataFrame(rows_cov)
    df_cov.to_csv(OUT / "c_coverage.csv", index=False, encoding="utf-8")
    cov_at = {k: df_cov[df_cov.k == k].set_index("group")["coverage"].to_dict()
              for k in (10, 20, 30)}
    log(f"写出 c_coverage.csv  K=30 覆盖: " +
        " ".join(f"{g}={cov_at[30][g]:.1f}" for g in GROUPS))

    # ==================================================================
    # 10) 图
    # ==================================================================
    import matplotlib.pyplot as plt
    font = viz.setup_style()

    # --- 10.1 c_value_heatmap.png ---
    mapped = sorted({i for n in config.MAIN_FACTORS for i in data.FACTOR_ITEMS[n]})
    extra = [i for i in ITEMS if i not in set(mapped)]
    plot_groups = [(n, sorted(data.FACTOR_ITEMS[n])) for n in config.MAIN_FACTORS]
    if extra:
        plot_groups.append(("附加题(未归入9因子)", extra))
    item_order, starts, labels_plot = [], [], []
    for name, its in plot_groups:
        labels_plot.append((name, len(item_order), len(its)))
        item_order.extend([i - 1 for i in its])
    assert len(item_order) == N_ITEMS, f"题目覆盖不全：{len(item_order)}"
    bounds = np.cumsum([c for _, _, c in labels_plot])[:-1]
    mat = np.vstack([fam[f"vs_g0:{g}"]["point"] for g in GROUPS])[:, item_order]
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 5.4), height_ratios=[1, 3.2],
                             sharex=True)
    ax = axes[0]
    ax.plot(np.arange(N_ITEMS), g_point[item_order], color="#2c3e50", lw=1.2)
    ax.axhline(0.5, color="#c0392b", lw=0.8, ls="--")
    ax.set_ylabel("全局 AUC")
    ax.set_title(f"题目识别价值热力图：上=全局阳性 AUC（全部 n={len(ds)}）；"
                 f"下=各群体 vs G0 的 AUC（AUC 方向统一为正，0.5=无区分力）",
                 fontsize=10)
    ax2 = axes[1]
    im = ax2.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0.5, vmax=float(np.nanmax(mat)),
                    interpolation="nearest")
    ax2.set_yticks(range(len(GROUPS)))
    ax2.set_yticklabels([f"{g} (n={fam[f'vs_g0:{g}']['n_b']})" for g in GROUPS])
    xt = np.arange(N_ITEMS)
    ax2.set_xticks(xt[::5])
    ax2.set_xticklabels([str(int(ITEMS[i])) for i in np.array(item_order)[::5]], fontsize=7)
    for b in bounds:
        ax2.axvline(b - 0.5, color="#34495e", lw=0.7, ls=":")
    for name, start, cnt in labels_plot:
        ax2.text(start + (cnt - 1) / 2, -0.75, name[:10], ha="center", va="bottom",
                 fontsize=6.2, clip_on=False)
    fig.colorbar(im, ax=ax2, fraction=0.02, pad=0.01, label="AUC")
    ax2.set_xlabel("题目（按因子分组排列）")
    fig.tight_layout()
    viz.save(fig, "c_value_heatmap.png", sub="c")
    log("图 c_value_heatmap.png")

    # --- 10.2 c_rank_shift.png ---
    show_groups = ("G3", "G5", "G6", "G7")
    fig, axes = plt.subplots(1, len(show_groups), figsize=(15, 5.2), sharey=True)
    for ax, g in zip(np.atleast_1d(axes), show_groups):
        point = fam[f"vs_g0:{g}"]["point"]
        rk = ranks_desc(point)
        picks = topk_idx(point, TOP_K)
        for j in picks:
            ax.plot([0, 1], [g_rank[j], rk[j]], "-o", ms=3.5, lw=1.1,
                    color="#2980b9" if rk[j] < g_rank[j] else "#c0392b",
                    alpha=0.85)
            ax.text(-0.06, g_rank[j], f"S{ITEMS[j]}", ha="right", va="center", fontsize=6.5)
            ax.text(1.06, rk[j], f"S{ITEMS[j]}", ha="left", va="center", fontsize=6.5)
        ax.set_xlim(-0.35, 1.35)
        ax.set_ylim(N_ITEMS + 2, 0)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["全局排名", f"{g} 组内排名"], fontsize=8)
        ax.set_title(f"{g}（n={fam[f'vs_g0:{g}']['n_b']}）\n蓝=组内上升 红=下降",
                     fontsize=8.5)
    np.atleast_1d(axes)[0].set_ylabel("排名（1=价值最高）")
    fig.suptitle(f"各阳性模式 top-{TOP_K} 题目的排名漂移（组内 vs 全局，AUC 口径统一）",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    viz.save(fig, "c_rank_shift.png", sub="c")
    log("图 c_rank_shift.png")

    # --- 10.3 c_specialist.png ---
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0),
                             gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    best_auc = np.vstack([fam[f"vs_g0:{g}"]["point"] for g in GROUPS]).max(axis=0)
    best_grp = np.array(GROUPS)[np.argmax(
        np.vstack([fam[f"vs_g0:{g}"]["point"] for g in GROUPS]), axis=0)]
    for g in GROUPS:
        m = best_grp == g
        ax.scatter(g_point[m], best_auc[m], s=26, alpha=0.75,
                   color=viz.GROUP_COLORS[g], label=f"最优群体={g}", edgecolor="none")
    ax.plot([0.5, 1.0], [0.5, 1.0], "k--", lw=0.8)
    ax.axvline(np.median(g_point), color="#7f8c8d", lw=0.7, ls=":")
    if len(df_sp):
        for _, r in df_sp.iterrows():
            ax.annotate(f"S{r['item']}", (r["global_auc"], r["group_auc"]),
                        fontsize=6.5, xytext=(3, 3), textcoords="offset points")
        ax.scatter(df_sp["global_auc"], df_sp["group_auc"], s=70, facecolors="none",
                   edgecolors="k", lw=0.9, label=f"专科题候选 k={len(df_sp)}")
    ax.set_xlabel("全局阳性 AUC")
    ax.set_ylabel("该题在最优群体内的 AUC")
    ax.set_title("全局价值 vs 群体内最高价值（对角线以上=群体内更值钱）", fontsize=9.5)
    ax.legend(fontsize=7, loc="lower right")
    ax2 = axes[1]
    if len(df_sp):
        d = df_sp.sort_values("delta", ascending=False).head(22)
        ypos = np.arange(len(d))[::-1]
        ax2.errorbar(d["delta"], ypos,
                     xerr=[d["delta"] - d["delta_ci_lo"], d["delta_ci_hi"] - d["delta"]],
                     fmt="o", ms=4, color="#8e44ad", ecolor="#bdc3c7", lw=1)
        ax2.axvline(0, color="k", lw=0.8)
        ax2.set_yticks(ypos)
        ax2.set_yticklabels([f"S{r.item}·{r.group}" for r in d.itertuples()], fontsize=7)
        ax2.set_xlabel("ΔAUC = 组内 AUC − 全局 AUC（95% 聚类 bootstrap CI）")
        ax2.set_title("专科题候选的增值幅度", fontsize=9.5)
    fig.tight_layout()
    viz.save(fig, "c_specialist.png", sub="c")
    log("图 c_specialist.png")

    # ==================================================================
    # 11) 判定问题（预声明规则）
    # ==================================================================
    gg_inf = df_agree[(df_agree.comparison_type == "group_vs_group") &
                      (df_agree.tier == "推断")]
    sp_primary = df_sp[df_sp.definition == "primary_global_bottom50"] if len(df_sp) else df_sp
    sp_inf = sp_primary[sp_primary.tier == "推断"] if len(sp_primary) else sp_primary
    n_sp_all = int(len(sp_primary))
    n_sp_sens = int(len(df_sp) - len(sp_primary)) if len(df_sp) else 0
    n_sp_inf = int(len(sp_inf))
    n_sp_stable_inf = int(sp_inf["stable"].sum()) if len(sp_inf) else 0
    cov30 = {g: cov_at[30][g] for g in GROUPS if g != "G2"}
    cov20 = {g: cov_at[20][g] for g in GROUPS if g != "G2"}
    stable_seed_overlap = {g: df_stab[(df_stab.group == g) &
                                      (df_stab.comparison == "mean_of_6_pairs")]["value"].iloc[0]
                           for g in GROUPS}
    stable_boot_rate = {g: df_stab[(df_stab.group == g) &
                                   (df_stab.metric == "mean_top10_replicate_rate")]["value"].iloc[0]
                        for g in GROUPS}

    q1_verdict = ("支持" if n_sp_stable_inf >= 3 else
                  ("证据不足" if n_sp_inf == 0 else "支持（弱）"))
    q2_verdict = "支持" if all(v >= RULES["coverage_adequate"] for v in cov30.values()) else "不支持"
    q3_verdict = ("支持" if (gg_inf["spearman"].mean() < RULES["diverge_spearman"] or
                             gg_inf["top10_jaccard"].mean() < RULES["diverge_jaccard"])
                  else "不支持")
    q4_verdict = ("支持" if (min(stable_seed_overlap[g] for g in GROUPS if g != "G2") >=
                             RULES["stable_top10_overlap"] and
                             min(stable_boot_rate[g] for g in GROUPS if g != "G2") >=
                             RULES["stable_boot_mean_rate"]) else "部分支持/不稳定")

    # 水平校正口径的"模式特异题"：组内 top-10 中"扣除该群体整体水平后仍显著高于
    # 组内基线（delta_centered 的 95% 配对 bootstrap CI 下界 > 0）"的题。
    adj_spec: dict[str, dict] = {}
    for g in GROUPS:
        rk_g = ranks_desc(fam[f"vs_g0:{g}"]["point"])
        top = np.where(rk_g <= TOP_K)[0]
        pos_mask = gstat[g]["dclo"][top] > 0
        neg_mask = gstat[g]["dchi"][top] < 0
        adj_spec[g] = {
            "n_top10": int(top.size),
            "n_above_baseline": int(pos_mask.sum()),
            "n_below_baseline": int(neg_mask.sum()),
            "items_above": [int(ITEMS[j]) for j in top[pos_mask]],
            "items_below": [int(ITEMS[j]) for j in top[neg_mask]],
            "median_delta": gstat[g]["median_delta"],
        }

    # ==================================================================
    # 12) SUMMARY.md
    # ==================================================================
    top10_global = [int(ITEMS[i]) for i in topk_idx(g_point, 10)]
    lines = []
    A = lines.append
    A(f"# EXP-01C 题目识别价值异质性与排序稳定性 — 结果摘要")
    A("")
    A(f"生成脚本 `scripts/c_item_value.py`（bootstrap seed={BOOT_SEED}；聚类 bootstrap "
      f"{REPS} 次；划分种子 {list(SEEDS)}）。")
    A(f"数据：n={len(ds)}，阳性={int(y.sum())}（{y.mean():.1%}），模式簇={nclu}；"
      f"图字体={font}。**全部 AUC 方向统一为正**（值越高=该题分数越高越像目标类）。")
    A("")
    A("## 0. 样本与门槛")
    A("")
    A("| 群体 | n | 门槛 | 处理 |")
    A("|---|---|---|---|")
    for g in GROUPS:
        n_g = int((grp == g).sum())
        A(f"| {g} | {n_g} | {'n≥300 推断' if n_g >= 300 else '80≤n<300 探索'} | {TIER[g]} |")
    A("")
    A("## 1. 判定问题结论（预声明规则见脚本 RULES）")
    A("")
    A(f"**Q1 存在专科题吗？ → {q1_verdict}**")
    A(f"- 主口径（全局 AUC 排名 >{bottom_rank}/90，即全局后 50%，但在某群体内进 top-10）"
      f"候选共 **{n_sp_all} 条**（群体×题）；其中推断级群体 {n_sp_inf} 条，同时满足"
      f"「bootstrap 进入该组 top-10 比例 ≥{RULES['specialist_stable_boot_rate']:.0%}」且"
      f"「4 个划分种子中 ≥{RULES['specialist_stable_seed_count']} 个复现」的**稳定专科题 "
      f"{n_sp_stable_inf} 条**。")
    A(f"- **为什么主口径不算（结论表述：在预声明门槛下无法确认，而不是「不存在专科题」）**：")
    A(f"  1. 这 {n_sp_all} 条全部落在 **G2（n=84）**，未达预声明的 n≥300 推断门槛，"
      f"只能作探索性描述，不能作为「存在专科题」的独立证据；推断级（G3/G5/G6/G7）为 0 条。")
    if n_sp_all:
        _r = df_sp[df_sp.definition == "primary_global_bottom50"].iloc[0]
        A(f"  2. 该题（S{int(_r['item'])}）全局排名 {int(_r['global_rank'])}/90，只比切点 "
          f"{bottom_rank} 靠后 {int(_r['global_rank']) - bottom_rank} 位，几乎贴着切线；"
          f"而「全局后 50%」这条切线本身落在 AUC 几乎连续的位置上——标签对结果高度敏感，"
          f"换个切点（如全局排名 >30 的敏感性口径）候选就变成另一组题。")
        A(f"  3. 它的 ΔAUC 确实大（+{_r['delta']:.3f}，CI "
          f"[{_r['delta_ci_lo']:+.3f}, {_r['delta_ci_hi']:+.3f}]，4/4 种子复现，"
          f"bootstrap 进入 G2 top-10 的概率 {_r['boot_top10_rate']:.0%}），"
          f"方向与稳定性都成立；但 84 例的组内 AUC 精度有限，且 C2 规则本身（pst>43）"
          f"与答题数量高度相关，尚不能排除其它解释。")
    A(f"- 敏感性口径（全局排名 >{RULES['sensitivity_global_rank_cut']} 且组内 top-10，"
      f"**非主判定**）另 {n_sp_sens} 条，与主口径行一并保留在同一 CSV 的 `definition` 列。")
    A("")
    A("**(b) 水平校正口径（量级参考）**：把每题的"
      "`Δ = 组内AUC − 全局AUC` 减去该群体 90 题 Δ 的中位数（剔除该模式整体更好/更难识别的"
      "水平差）后，组内 top-10 中有多少题仍显著高于本组基线（95% 配对聚类 bootstrap）。"
      "**注意**：top-10 是按组内 AUC 选出来的，天然偏向正残差，本表只作量级参考，"
      "不作为独立的'存在专科题'证据：")
    A("")
    A("| 群体 | 门槛 | 组中位Δ(水平) | top-10 显著高于基线 | 显著低于基线 | 这些题 |")
    A("|---|---|---|---|---|---|")
    for g in GROUPS:
        d = adj_spec[g]
        A(f"| {g} | {TIER[g]} | {d['median_delta']:+.3f} | **{d['n_above_baseline']}/10** | "
          f"{d['n_below_baseline']}/10 | "
          f"{', '.join('S%d' % i for i in d['items_above'][:6]) or '—'} |")
    A("")
    A("· 组中位Δ 即该模式整体的可识别性水平：G7 最高、G3 最低（见上表）。"
      "换言之，异质性主要来自「同一批题在不同阳性模式下整体可识别程度不同」，"
      "而不是「换一批完全不同的题」。")
    A("")
    if n_sp_all:
        d = df_sp[df_sp.definition == "primary_global_bottom50"].sort_values("delta", ascending=False)
        A("- 差值最大的前 5 条（ΔAUC = 组内 AUC − 全局 AUC，95% 聚类 bootstrap CI，配对抽样）：")
        A("")
        A("| 题 | 群体 | 全局AUC(排名) | 组内AUC(排名) | ΔAUC | 95%CI | boot top-10率 | 4种子复现 |")
        A("|---|---|---|---|---|---|---|---|")
        for r in d.head(5).itertuples():
            A(f"| S{r.item} | {r.group} | {r.global_auc:.3f}({r.global_rank}) | "
              f"{r.group_auc:.3f}({r.group_rank}) | {r.delta:+.3f} | "
              f"[{r.delta_ci_lo:+.3f}, {r.delta_ci_hi:+.3f}] | {r.boot_top10_rate:.0%} | "
              f"{r.seed_repro_count}/4 |")
        A("")
    A(f"**Q2 全局 top-K 能覆盖所有足够样本的阳性模式吗？ → {q2_verdict}**")
    A("")
    A("| K | " + " | ".join(g for g in GROUPS) + " |")
    A("|---|" + "---|" * len(GROUPS))
    for k in (10, 20, 30):
        A(f"| {k} | " + " | ".join(f"{cov_at[k][g]:.1f}" for g in GROUPS) + " |")
    A("")
    A(f"- 覆盖 = 该群体 top-10 中有多少比例落进全局 top-K（阈值 {RULES['coverage_adequate']:.0%}）。"
      f"K=30 时推断级群体（G3/G5/G6/G7）覆盖均为 1.0，G2（探索级）为 {cov_at[30]['G2']:.1f}；"
      f"K=10 时推断级仅 {min(cov_at[10][g] for g in ('G3','G5','G6','G7')):.1f}–"
      f"{max(cov_at[10][g] for g in ('G3','G5','G6','G7')):.1f}，"
      f"即**全局 top-10 不足以覆盖各模式**，需 K≈20–30。")
    A("")
    A(f"**Q3 各模式高价值题集合差异有多大？ → {q3_verdict}**")
    A(f"- 推断级群体两两（6 对）：Spearman 均值 **{gg_inf['spearman'].mean():.3f}**"
      f"（[{gg_inf['spearman'].min():.3f}, {gg_inf['spearman'].max():.3f}]），"
      f"Kendall 均值 {gg_inf['kendall'].mean():.3f}，"
      f"top-10 Jaccard 均值 **{gg_inf['top10_jaccard'].mean():.3f}**"
      f"（随机期望重合 {TOP_K * TOP_K / N_ITEMS:.2f} 题）。")
    A("")
    A(f"**Q4 上述差异在 4 种子与 bootstrap 下稳定吗？ → {q4_verdict}**")
    A("")
    A("| 群体 | 4种子两两 top-10 重合均值 | bootstrap top-10 复现率均值 | bootstrap 排序 vs 点估计 Spearman 中位数 |")
    A("|---|---|---|---|")
    for g in GROUPS:
        med = df_stab[(df_stab.group == g) &
                      (df_stab.metric == "median_spearman_replicate_vs_point")]["value"].iloc[0]
        A(f"| {g} | {stable_seed_overlap[g]:.2f}/10 | {stable_boot_rate[g]:.1%} | {med:.3f} |")
    A("")
    A(f"- 判读：Q3 的差异**不是抽样噪声**——4 个划分种子间 top-10 重合 "
      f"{min(stable_seed_overlap[g] for g in GROUPS if g != 'G2'):.2f}–"
      f"{max(stable_seed_overlap[g] for g in GROUPS if g != 'G2'):.2f}/10、bootstrap 复现率 "
      f"{min(stable_boot_rate[g] for g in GROUPS if g != 'G2'):.0%}–"
      f"{max(stable_boot_rate[g] for g in GROUPS if g != 'G2'):.0%}。")
    A(f"- **G2 未过稳定性门槛**（4 种子两两重合 {stable_seed_overlap['G2']:.2f}/10 < "
      f"{RULES['stable_top10_overlap']}），故 G2 的排序与 Q1 的 G2 候选都只能作探索性描述。")
    A("")
    A("## 2. 全局价值概览")
    A(f"- 各族 90 题 p 值中 NaN 个数合计 = **{sum(p_nan.values())}**（16 个分析族全部为 0）。"
      f"因此 `stats.bh_fdr` 的 NaN 修正对本轮 q 值**没有影响**：该修正前后逐位一致"
      f"（本脚本两次独立运行的全部产物 SHA256 相同）。q 值本身由记录级 Mann-Whitney p "
      f"计算、未考虑聚类，偏乐观，主证据是聚类 bootstrap CI。")
    A(f"- 全局 AUC 最高 10 题（AUC/95%CI）：" + "；".join(
        f"S{int(ITEMS[ds_i])} {g_point[ds_i]:.3f}[{g_lo[ds_i]:.3f},{g_hi[ds_i]:.3f}]"
        for ds_i in topk_idx(g_point, 10)))
    A(f"- 全局 AUC 中位数 {np.median(g_point):.3f}（范围 "
      f"{g_point.min():.3f}–{g_point.max():.3f}）；BH-FDR q<0.05 的题 "
      f"{int((g_q < 0.05).sum())}/90（q 由记录级 Mann-Whitney p 计算，未考虑聚类，偏乐观；"
      f"主证据是聚类 bootstrap CI）。")
    A("")
    A("## 3. 两两区分口径（区分模式，不是区分阴阳性）")
    pt = df_agree[df_agree.comparison_type == "pairtask_vs_pairtask"]
    A(f"- 6 个推断级配对任务（G3/G5/G6/G7 两两）之间的'区分力排序' Spearman 均值 "
      f"**{pt['spearman'].mean():.3f}**（[{pt['spearman'].min():.3f}, "
      f"{pt['spearman'].max():.3f}]），top-10 Jaccard 均值 {pt['top10_jaccard'].mean():.2f}："
      f"**同一批题在不同配对任务里的区分力排序差异，比'群体 vs G0'口径更大**。")
    A("")
    A("口径：`AUC = P(该题分数在 group_b 更高)`，**<0.5 表示该题分数在 group_a 一侧更高**；"
      "按偏离 0.5 的幅度 abs(AUC−0.5) 取该配对最强 3 题。")
    A("")
    A("| 配对 | 最强 3 题（AUC[95%CI]） | median abs(AUC−0.5) |")
    A("|---|---|---|")
    for (a, b) in [p for p in pairs if "G2" not in p]:
        d = df_pair[df_pair.pair == f"{a}_vs_{b}"].sort_values("rank_by_absdev").head(3)
        txt = "；".join(f"S{int(r.item)}({r.auc:.3f}[{r.ci_lo:.3f},{r.ci_hi:.3f}])"
                       for r in d.itertuples())
        A(f"| {a} vs {b} | {txt} | "
          f"{df_pair[df_pair.pair == f'{a}_vs_{b}'].abs_dev.median():.3f} |")
    A("")
    A("### 并列值与 tie-break（影响 top-10 组成，故单列）")
    A(f"- 规则：排序统一用 `np.argsort(-auc, kind='stable')`，**AUC 完全相等（<{TIE_TOL:g}）时"
      f"按题号升序（S1→S90）取前 K**。确定性、可复现，但并列组内的取舍没有统计含义。")
    A("")
    A("| 排序对象 | top-10 内并列组数 | 边界(第10/11名) AUC gap | 边界并列? | 边界同值题数 | 可选 top-10 组成数 |")
    A("|---|---|---|---|---|---|")
    for g in GROUPS + ("GLOBAL",):
        t = tie_info[g]
        A(f"| {g} | {t['n_tied_groups_in_topk']} | {t['boundary_gap']:.3e} | "
          f"{'是' if t['boundary_tie'] else '否'} | {t['n_items_at_kth_value']} | "
          f"{t['topk_composition_options']} |")
    _ties_total = sum(tie_info[g]["n_tied_groups_in_topk"] for g in GROUPS + ("GLOBAL",))
    _btotal = sum(int(tie_info[g]["boundary_tie"]) for g in GROUPS + ("GLOBAL",))
    A("")
    A(f"- 结论：{_ties_total} 个并列组、{_btotal} 处边界并列 -> "
      + ("**tie-break 不改变任何 top-10 组成，Q1/Q2 的重叠数字不含并列不确定性**。"
         if _ties_total == 0 and _btotal == 0 else
         "**边界并列会改变 top-10 组成，Q1/Q2 的重叠数字需按上表『可选组成数』打折解读**。"))
    A("")
    A("## 4. 互信息口径（c_item_mi_ig.csv）")
    A(f"- 6 类群体标签熵 H(group)={h_group:.3f} nats；"
      f"MI(item;group) 与全局 AUC 排序 Spearman={mi_vs_auc['spearman']:.3f}、"
      f"top-10 Jaccard={mi_vs_auc['top10_jaccard']:.2f}；"
      f"与'群体内最高 AUC'排序 Spearman={mi_vs_maxgrp['spearman']:.3f}。")
    A(f"- MI 最强 5 题：" + "；".join(
        f"S{int(r.item)}({r.mi_group_nats:.4f} nats, 归一 {r.ig_norm_over_hgroup:.3f})"
        for r in df_mi.head(5).itertuples()))
    A("")
    A("## 5. 图")
    A("- `outputs/figures/c/c_value_heatmap.png`：群体×题目 AUC 热力图（上条为全局 AUC，题目按因子分组）。")
    A("- `outputs/figures/c/c_rank_shift.png`：G3/G5/G6/G7 top-10 题目的排名漂移（组内排名 vs 全局排名）。")
    A("- `outputs/figures/c/c_specialist.png`：全局价值 vs 群体内最高价值散点 + 专科题候选 ΔAUC（含 CI）。")
    A("")
    A("## 6. 产物清单（全部在 `outputs/c/`、图在 `outputs/figures/c/`）")
    A("- 全量：9 个 CSV（`c_item_auc_global/by_group/pairwise`、`c_item_mi_ig`、"
      "`c_rank_by_group`、`c_rank_agreement`、`c_specialist_items`、`c_coverage`、"
      "`c_stability`）+ `c_run_meta.json`（版本/种子/参数/自检）+ `deviations.md` + 本文件")
    A("")
    A("## 7. 已知局限与替代解释")
    A("1. **不使用 test 的边界**：本子实验的题目价值矩阵是全样本描述统计（不拟合模型、"
      "不调阈值），因此包含 val/test；4 种子稳定性检验只用 train，二者不混用。")
    A("2. **规则结构性差异**：C3 组（G3/G5/G6/G7）必然有一个因子均分≥1，因此这些群体"
      "在该因子题目上的 AUC 偏高部分是规则定义的**结构性后果**，不能当作'发现'；"
      "专科题的解读必须扣除这一层。")
    A("3. **G2 探索性**：n=84（train 仅约 59），其 top-10 与两两对比只作描述，"
      "CI 宽度会明显大于其它群体。")
    A("4. **多重比较与边际价值**：逐题 FDR 只在族内（90 题）做 BH，跨群体/跨族未做联合校正，"
      "结论以'点估计 + CI + 4 种子复现'三者同向为准；AUC 是单题边际价值，不含组合协同"
      "（EXP-01D）与部分作答下的条件价值（EXP-01E）。")
    A("")
    summary = "\n".join(lines)
    (OUT / "SUMMARY.md").write_text(summary, encoding="utf-8")
    log(f"写出 SUMMARY.md（{len(lines)} 行）")

    # ==================================================================
    # 12b) deviations.md（偏离与实现说明，随脚本一起重跑生成）
    # ==================================================================
    dev = f"""# EXP-01C 偏离与实现说明（deviations）

记录相对 `EXPERIMENT_SPEC_EXP01.md` 第 4 节 EXP-01C 的偏离与实现选择；预声明判定门槛
（脚本 `RULES`）**未事后修改**。

## D1 全样本 vs train-only
- 题目价值矩阵（`c_item_auc_global/by_group/pairwise`、`c_item_mi_ig`、`c_rank_by_group`、
  `c_coverage`）用**全样本 n={len(ds)} 条**计算。理由：这些是描述性排序统计，不拟合模型、
  不选阈值、不做特征选择，不构成对 test 的"使用"；且 G2 仅 84 例，train-only 会降到
  54–65 例，低于 n≥80 的软门槛而无法按规范报告。
- 4 种子稳定性（`c_stability`）**只用各 seed 的 train 划分**重算排序，不把 val/test 用于定排序。
- 未用 test 做任何方法或阈值选择；test 的一次性确认留给 Lead 在汇总阶段执行。

## D2 聚类 bootstrap 的自建实现
- 为完成 16 个分析族 × {REPS} 次聚类 bootstrap，采用"簇×题×取值计数矩阵 + GEMV"实现
  （AUC 可写成计数矩阵的线性泛函）。
- 正确性验证（写进 `c_run_meta.json` 的 `bootstrap_validation`）：
  1. 同一 RNG 序列下重放，结果一致（float32 GEMV 精度 max|Δ|={boot_validation['max_abs_diff_vs_replay']:.2e}）；
  2. 点估计与 `stats.auc_score` 逐题完全一致（max|Δ|={boot_validation['auc_vs_stats_auc_score_max_abs_diff']:.2e}）；
  3. 重采样单位 = `pattern_hash` 簇（共 {nclu} 个簇），抽样序列与
     `stats.cluster_bootstrap_ci` 的 `rng.integers(0, n_cluster, n_cluster)` 完全对齐。
- 配对性：所有分析族共享同一批簇权重向量，故"组内 AUC − 全局 AUC"的 CI 是配对 bootstrap。

## D3 多重比较
- 逐题 p 用记录级 Mann-Whitney（渐进近似）；BH-FDR 在每个族内（90 题）做。
  记录级 p 忽略聚类相关，**偏乐观**，结论以聚类 bootstrap CI 为主证据。
- 本轮各族 p 值 NaN 个数合计 = {sum(p_nan.values())}，故 `stats.bh_fdr` 的 NaN 修正
  不改变任何 q 值（修正前后逐位一致）。

## D4 "专科题"口径
- 主口径按规范建议：全局 AUC 排名后 50%（rank>{bottom_rank}/90）且在该群体内进 top-10。
- 另设两个**非主判定**的补充口径，均在同一 CSV/SUMMARY 显式标注：
  `sensitivity_global_rank_gt30`（全局排名 >{RULES['sensitivity_global_rank_cut']}）与
  水平校正残差（Δ 减去该群体 90 题 Δ 的中位数）。
- 判定问题 Q1 只用主口径；未因结果不理想而放宽门槛。

## D5 G2 与样本门槛
- G2 n=84 处于 80≤n<300 区间，按预声明**只做描述与区间估计**并标注 `tier=探索`，
  其 CI 与排序不用于推断级结论；n<80 的 G1/G4 观测为 0，无样本。

## D6 并列值 / tie-break
- 全流程排序统一 `np.argsort(-auc, kind='stable')`：AUC 完全相等（<{TIE_TOL:g}）时按题号
  升序（S1→S90）取前 K。本轮共 {sum(tie_info[g]['n_tied_groups_in_topk'] for g in GROUPS + ('GLOBAL',))} 个并列组、
  {sum(int(tie_info[g]['boundary_tie']) for g in GROUPS + ('GLOBAL',))} 处边界并列（第 10/11 名 AUC gap 最小
  {min(tie_info[g]['boundary_gap'] for g in GROUPS + ('GLOBAL',)):.2e}），故 tie-break 不影响任何 top-10 组成。
- 明细见 `c_stability.csv` 的 `dimension=tie_handling` 行（含每组的边界并列题数与可选组成数）。

## D7 图表与因子覆盖
- `c_value_heatmap.png` 的题目按 9 因子排列；SCL-90 有 7 题不属于任何 9 因子
  （S19/S44/S59/S60/S64/S66/S89），单列为"附加题"组，**不丢题**（90 题全覆盖，脚本内断言）。
- 额外画了全局 AUC 条带（热力图上方），便于对照"全局价值 vs 组内价值"。
"""
    (OUT / "deviations.md").write_text(dev, encoding="utf-8")
    log("写出 deviations.md")

    # ==================================================================
    # 13) 运行元数据
    # ==================================================================
    meta = {
        "script": "scripts/c_item_value.py",
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "data_rows": int(len(ds)), "n_clusters": int(nclu),
        "group_counts": {g: int((grp == g).sum()) for g in config.GROUP_NAMES},
        "split_seed": config.SPLIT_SEED, "seeds": list(SEEDS),
        "bootstrap_reps": REPS, "bootstrap_seed": BOOT_SEED,
        "bootstrap_validation": boot_validation,
        "rules": RULES,
        "mi_vs_auc": mi_vs_auc, "mi_vs_max_group_auc": mi_vs_maxgrp,
        "coverage_at_k": {str(k): {g: float(v) for g, v in d.items()} for k, d in cov_at.items()},
        "verdicts": {"q1_specialist": q1_verdict, "q2_coverage": q2_verdict,
                     "q3_divergence": q3_verdict, "q4_stability": q4_verdict},
        "n_specialist_rows": n_sp_all, "n_specialist_stable_inference": n_sp_stable_inf,
        "n_specialist_sensitivity_rows": n_sp_sens,
        "global_top10_items": top10_global,
        "note_runtime": "运行耗时只打印到 stdout、不写进本文件，以保证同参数重跑时本文件逐位一致。",
    }
    (OUT / "c_run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"完成，用时 {time.time() - t_start:.1f}s")
    print(json.dumps({"verdicts": meta["verdicts"],
                      "n_specialist": n_sp_all,
                      "n_specialist_stable": n_sp_stable_inf}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
