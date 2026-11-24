#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""EXP-01A 阳性判定结构与群体分布。

只读：analysis_ready.csv（经 exp01.data 共享模块）、src/exp01/*
只写：outputs/a/*.csv|json、outputs/figures/a/*.png

产物
----
outputs/a/a_group_distribution.csv     G0..G7 计数/占全体/占阳性 + Wilson CI（附聚类 bootstrap CI）
outputs/a/a_components_overlap.csv      单/两两/三项条件命中、φ、互信息、条件概率、经验 vs 逻辑蕴含、边界缺口
outputs/a/a_group_descriptives.csv      各群体 total/pst/max_factor_mean/9 因子均分 的均值·sd·分位数·偏度 + bootstrap CI
outputs/a/a_c3_factor_trigger.csv       C3 触发群体内 argmax 因子分布、多因子并列
outputs/a/a_boundary_margins.csv        各群体 m1/m2/m3/min_satisfied_margin/dist_to_boundary 分位数 + 绑定条件
outputs/a/a_sample_adequacy.csv         n、300/80 门槛、对后续实验影响
outputs/a/a_rule_witness.json           规则层见证答卷（G1/G4 可达性构造，**不进入任何统计**）
outputs/a/a_run_meta.json               版本/种子/SHA/关键数字
outputs/figures/a/a_overlap.png, a_group_sizes.png, a_margin_dist.png

运行（新进程）
    $env:PYTHONPATH="src"; $env:PYTHONIOENCODING="utf-8"; python scripts/a_group_structure.py
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats as sps

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parents[1] / "src"))

from exp01 import config, data, stats, viz  # noqa: E402

import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

RNG_SEED = config.BOOTSTRAP_SEED          # 20261124
N_BOOT = config.BOOTSTRAP_REPS            # 1000
SEEDS = config.SEEDS
ALPHA = config.ALPHA
EPS = 1e-12

OUT_A = config.SUB_DIRS["a"]
FIG_A = config.SUB_FIG_DIRS["a"]

MAIN_FACTORS = list(config.MAIN_FACTORS)
GROUP_NAMES = list(config.GROUP_NAMES)
FACTOR_ITEMS = {k: list(v) for k, v in data.FACTOR_ITEMS.items()}


# ==========================================================================
# 0. 工具
# ==========================================================================
def log(msg: str = "") -> None:
    print(msg, flush=True)


def wilson(k: int, n: int) -> tuple[float, float]:
    return stats.wilson_ci(int(k), int(n))


def code_from_bits(c1, c2, c3):
    """bit0=C1, bit1=C2, bit2=C3 → 0..7（与 p3c 的 group 编码一致，本脚本复算后断言）。"""
    return (np.asarray(c1, dtype=np.int64)
            + 2 * np.asarray(c2, dtype=np.int64)
            + 4 * np.asarray(c3, dtype=np.int64))


BIT_CODE = {  # group → cell code
    "G0": 0, "G1": 1, "G2": 2, "G4": 3, "G3": 4, "G5": 5, "G6": 6, "G7": 7,
}
CODE_GROUP = {v: k for k, v in BIT_CODE.items()}


def group_index(ds) -> np.ndarray:
    """按 GROUP_NAMES 顺序的 0..7 索引。"""
    return np.searchsorted(np.array(GROUP_NAMES), ds.group_name).astype(np.int64)


class ClusterBoot:
    """按 pattern_hash 聚类的加权 bootstrap。

    核心技巧：一次多项式抽样得到每个聚类的重抽样次数 W (B, K)，则
    任意"记录级求和"统计的每次重复值 = W @ (按聚类聚合后的向量)，避免
    逐次 concat 索引，重复间完全一致（同一 seed）。
    """

    def __init__(self, clusters: np.ndarray, n_boot: int, seed: int):
        uniq, inv = np.unique(np.asarray(clusters), return_inverse=True)
        self.uniq = uniq
        self.inv = inv
        self.K = int(uniq.size)
        self.n_boot = int(n_boot)
        rng = np.random.default_rng(seed)
        self.W = rng.multinomial(self.K, np.full(self.K, 1.0 / self.K),
                                 size=self.n_boot).astype(np.float64)
        log(f"  [cluster bootstrap] 聚类数 K={self.K}，重复 {self.n_boot} 次，seed={seed}")

    def cluster_sums(self, values: np.ndarray, cols: np.ndarray | None = None,
                     n_cols: int | None = None) -> np.ndarray:
        """按聚类（可再按 cols 分列）聚合求和 → (K, n_cols)。"""
        values = np.asarray(values, dtype=np.float64)
        if cols is None:
            out = np.zeros((self.K, 1))
            np.add.at(out, (self.inv, np.zeros_like(self.inv)), values)
            return out
        out = np.zeros((self.K, int(n_cols)))
        np.add.at(out, (self.inv, cols), values)
        return out

    def reps_ratio(self, num_cluster_sums: np.ndarray, den_cluster_sums: np.ndarray) -> np.ndarray:
        """(B, n_cols) 比值重复值：Σw·num / Σw·den。"""
        num = self.W @ num_cluster_sums
        den = self.W @ den_cluster_sums
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(np.abs(den) > EPS, num / den, np.nan)

    @staticmethod
    def ci(reps: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
        v = reps[np.isfinite(reps)]
        if v.size < 20:
            return (float("nan"), float("nan"))
        lo, hi = np.percentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        return (float(lo), float(hi))


# ==========================================================================
# 1. 数据 + 独立复算分组（不复用 ds.group_code 结论，只用来对拍）
# ==========================================================================
def load_and_recompute():
    ds = data.get_dataset()
    n = len(ds)
    X = ds.X.astype(np.int64)
    total = X.sum(1)
    pst = (X > 0).sum(1)
    fac_means = np.column_stack([X[:, np.asarray(FACTOR_ITEMS[f]) - 1].mean(1)
                                for f in MAIN_FACTORS])
    max_fac = fac_means.max(1)

    c1 = total >= config.C1_TOTAL_THRESHOLD
    c2 = pst > config.C2_PST_THRESHOLD
    c3 = max_fac >= config.C3_FACTOR_THRESHOLD
    code = code_from_bits(c1, c2, c3)
    grp = np.array([CODE_GROUP[k] for k in code], dtype=object)

    checks = {
        "recompute total == ds.total": bool(np.array_equal(total, np.asarray(ds.total))),
        "recompute pst == ds.pst": bool(np.array_equal(pst, np.asarray(ds.pst))),
        "recompute factor_means == ds.factor_means": bool(
            np.allclose(fac_means, np.asarray(ds.factor_means), atol=1e-12)),
        "recompute max_factor_mean == ds.max_factor_mean": bool(
            np.allclose(max_fac, np.asarray(ds.max_factor_mean), atol=1e-12)),
        "recompute c1 == ds.c1": bool(np.array_equal(c1, ds.c1.astype(bool))),
        "recompute c2 == ds.c2": bool(np.array_equal(c2, ds.c2.astype(bool))),
        "recompute c3 == ds.c3": bool(np.array_equal(c3, ds.c3.astype(bool))),
        "recompute group == ds.group_name": bool(np.array_equal(grp, np.asarray(ds.group_name))),
        "group>0 <=> y": bool(np.array_equal(code > 0, ds.y.astype(bool))),
        "n == 14371": bool(n == config.EXPECTED_ROWS),
        "sha256 ok": bool(ds.sha256_ok),
    }
    for k, v in checks.items():
        log(f"  [check] {k}: {v}")
    if not all(checks.values()):
        raise RuntimeError(f"独立复算与冻结口径不一致：{[k for k, v in checks.items() if not v]}")

    return dict(ds=ds, n=n, X=X, total=total, pst=pst, fac_means=fac_means,
                max_fac=max_fac, c1=c1, c2=c2, c3=c3, code=code, grp=grp, checks=checks)


# ==========================================================================
# 2. 规则层可达性：容量上界 + 见证答卷构造（不进入统计）
# ==========================================================================
def rule_layer(ds, c1, c2, c3, total, pst, max_fac):
    fac_sizes = {f: len(v) for f, v in FACTOR_ITEMS.items()}
    n_fac_items = sum(fac_sizes.values())
    n_free_items = config.N_ITEMS - n_fac_items
    caps = {f: fac_sizes[f] - 1 for f in MAIN_FACTORS}   # ¬C3 ⇒ 每因子和 ≤ n_k-1
    cap_sum = sum(caps.values())
    # ¬C3 时的 total / pst 理论上界（factor item 全部取 4 / 全部取 1，非因子题目不受约束）
    ub_total_not_c3 = cap_sum + 4 * n_free_items
    ub_pst_not_c3 = cap_sum + n_free_items

    def recompute_group(X):
        X = np.asarray(X, dtype=np.int64)
        t = int(X.sum())
        p = int((X > 0).sum())
        fm = np.array([X[np.asarray(FACTOR_ITEMS[f]) - 1].mean() for f in MAIN_FACTORS])
        return dict(total=t, pst=p, max_factor_mean=float(fm.max()),
                    c1=bool(t >= config.C1_TOTAL_THRESHOLD),
                    c2=bool(p > config.C2_PST_THRESHOLD),
                    c3=bool(fm.max() >= config.C3_FACTOR_THRESHOLD),
                    argmax_factor=MAIN_FACTORS[int(np.argmax(fm))])

    def build(total_target: int, nz_target: int):
        """构造满足 ¬C3（每因子至少留 1 个 0 分）且 total=total_target、非零题数=nz_target 的答卷。

        两阶段贪心：先按最稀疏因子轮转铺满非零题（每因子至多 n_k-1 题），
        再把剩余分数加到仍有容量（每因子和 ≤ n_k-1、单题 ≤4）的因子上。
        失败返回 None。
        """
        caps = {f: fac_sizes[f] - 1 for f in MAIN_FACTORS}       # 因子和上限（¬C3）
        nz_cap = {f: min(fac_sizes[f] - 1, caps[f]) for f in MAIN_FACTORS}
        m = {f: 0 for f in MAIN_FACTORS}
        s = {f: 0 for f in MAIN_FACTORS}
        # 阶段 A：铺非零题，优先给"题数最少"的因子，保证因子间均衡
        for _ in range(int(nz_target)):
            cand = [f for f in MAIN_FACTORS if m[f] < nz_cap[f] and s[f] + 1 <= caps[f]]
            if not cand:
                return None
            f = min(cand, key=lambda x: (m[x], -caps[x]))
            m[f] += 1
            s[f] += 1
        # 阶段 B：补足总分，优先给"剩余容量最大"的因子
        need = int(total_target) - int(nz_target)
        if need < 0:
            return None
        guard = 0
        while need > 0:
            cand = [f for f in MAIN_FACTORS if s[f] < caps[f] and s[f] < 4 * m[f]]
            if not cand:
                return None
            f = max(cand, key=lambda x: (caps[x] - s[x], x))
            s[f] += 1
            need -= 1
            guard += 1
            if guard > 10_000:
                return None
        X = np.zeros(config.N_ITEMS, dtype=np.int64)
        for f in MAIN_FACTORS:
            items = np.asarray(FACTOR_ITEMS[f])[: m[f]]
            if items.size:
                X[items - 1] = 1
            extra = s[f] - m[f]
            for it in items:
                if extra <= 0:
                    break
                add = int(min(3, extra))
                X[it - 1] += add
                extra -= add
            if extra > 0:
                return None
        return X

    witnesses = {}
    for gname, cond in (
        ("G1", lambda r: r["c1"] and not r["c2"] and not r["c3"]),
        ("G4", lambda r: r["c1"] and r["c2"] and not r["c3"]),
    ):
        found = None
        pst_range = list(range(18, 44)) if gname == "G1" else list(range(44, 71))
        for t in range(config.C1_TOTAL_THRESHOLD, ub_total_not_c3 + 1):
            for nz in pst_range:
                Xw = build(t, nz)
                if Xw is None:
                    continue
                info = recompute_group(Xw)
                if cond(info) and info["total"] == t and info["pst"] == nz:
                    found = dict(target=gname, total=t, pst=nz,
                                 max_factor_mean=info["max_factor_mean"],
                                 argmax_factor=info["argmax_factor"],
                                 nonzero_items={f"S{i+1}": int(v) for i, v in enumerate(Xw) if v > 0},
                                 recomputed_group=gname)
                    break
            if found:
                break
        witnesses[gname] = found

    observed = {g: int((ds.group_name == g).sum()) for g in GROUP_NAMES}
    out = {
        "factor_sizes": fac_sizes,
        "n_factor_items": n_fac_items,
        "n_free_items_not_in_any_factor": n_free_items,
        "not_c3_capacity_per_factor": caps,
        "upper_bound_total_when_not_C3": ub_total_not_c3,
        "upper_bound_pst_when_not_C3": ub_pst_not_c3,
        "c1_threshold": config.C1_TOTAL_THRESHOLD,
        "c2_threshold_strict_gt": config.C2_PST_THRESHOLD,
        "c3_threshold_ge": config.C3_FACTOR_THRESHOLD,
        "logically_reachable": {"G1": witnesses["G1"] is not None,
                                "G4": witnesses["G4"] is not None},
        "witnesses": witnesses,
        "observed_n": observed,
        "note": ("见证答卷仅在规则层构造并逐条复算验证，用于证明 G1/G4 不是规则禁止；"
                 "不写入任何统计与模型，也不改动 analysis_ready.csv。"),
    }

    # 经验边界缺口：离空单元最近的观测有多远
    not_c3 = ~c3
    gap = {
        "max_total_when_not_C3": float(total[not_c3].max()),
        "max_pst_when_not_C3": float(pst[not_c3].max()),
        "max_total_when_not_C3_and_not_C2": float(total[not_c3 & ~c2].max()),
        "max_pst_when_not_C3_and_not_C1": float(pst[not_c3 & ~c1].max()),
        "min_max_factor_mean_when_C1": float(max_fac[c1].min()),
        "n_not_C3_with_total_ge_60": int((not_c3 & (total >= 60)).sum()),
        "n_not_C3_with_total_ge_65": int((not_c3 & (total >= 65)).sum()),
        "n_not_C3_with_total_ge_68": int((not_c3 & (total >= 68)).sum()),
        "n_C1": int(c1.sum()),
        "gap_total_to_C1_threshold": float(config.C1_TOTAL_THRESHOLD - total[not_c3].max()),
        "n_C1_and_not_C3": int((c1 & not_c3).sum()),
        "c1_implies_c3_violations": int((c1 & not_c3).sum()),
    }
    log(f"  [rule] ¬C3 时 total 上界={ub_total_not_c3}（≥阈值 {config.C1_TOTAL_THRESHOLD}）"
        f"，pst 上界={ub_pst_not_c3}；G1 见证={witnesses['G1'] is not None}，"
        f"G4 见证={witnesses['G4'] is not None}")
    log(f"  [gap] 观测最大 total|¬C3 = {gap['max_total_when_not_C3']:.0f}"
        f"（距 C1 阈值 {gap['gap_total_to_C1_threshold']:.0f} 分）")
    return out, gap, recompute_group


# ==========================================================================
# 3. 表 1：群体分布
# ==========================================================================
def table_group_distribution(ds, boot: ClusterBoot, gidx: np.ndarray, n: int):
    code = code_from_bits(ds.c1, ds.c2, ds.c3)
    cell_counts = np.bincount(code, minlength=8).astype(float)                 # (8,)
    S8 = boot.cluster_sums(np.ones(n), cols=code, n_cols=8)                    # (K,8)
    reps = boot.W @ S8                                                          # (B,8)
    share_reps = reps / reps.sum(1, keepdims=True)
    pos_reps = reps[:, 1:].sum(1, keepdims=True)

    y = np.asarray(ds.y, dtype=bool)
    rows = []
    for g in GROUP_NAMES:
        k = int(cell_counts[BIT_CODE[g]])
        c1b, c2b, c3b = config.GROUP_BITS[g]
        wl, wh = wilson(k, n)
        bl, bh = ClusterBoot.ci(share_reps[:, BIT_CODE[g]])
        if g == "G0":
            spl, sph = float("nan"), float("nan")
            pbl, pbh = (float("nan"), float("nan"))
            sp = float("nan")
        else:
            sp = k / int(y.sum())
            spl, sph = wilson(k, int(y.sum()))
            pr = reps[:, BIT_CODE[g]] / np.maximum(pos_reps[:, 0], EPS)
            pbl, pbh = ClusterBoot.ci(pr)
        m = np.asarray(ds.group_name) == g
        rows.append({
            "group": g,
            "label_zh": config.GROUP_LABELS_ZH[g],
            "combo_key": "+".join([x for x, b in (("C1", c1b), ("C2", c2b), ("C3", c3b)) if b]) or "none",
            "c1": int(c1b), "c2": int(c2b), "c3": int(c3b),
            "n": k,
            "share_of_all": k / n,
            "share_of_all_wilson_lo": wl, "share_of_all_wilson_hi": wh,
            "share_of_all_boot_lo": bl, "share_of_all_boot_hi": bh,
            "share_of_positive": sp,
            "share_of_positive_wilson_lo": spl, "share_of_positive_wilson_hi": sph,
            "share_of_positive_boot_lo": pbl, "share_of_positive_boot_hi": pbh,
            "n_train": int((m & (ds.split == "train")).sum()),
            "n_val": int((m & (ds.split == "val")).sum()),
            "n_test": int((m & (ds.split == "test")).sum()),
            "observed": k > 0,
            "note": ("规则可达但经验稀有：0 条观测，见证答卷见 a_rule_witness.json"
                     if (k == 0 and g in ("G1", "G4")) else
                     ("仅描述 / 探索（80 ≤ n < 300）" if 80 <= k < 300 else
                      ("仅计数（n < 80）" if k < 80 else ""))),
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_A / "a_group_distribution.csv", index=False, encoding="utf-8")
    log(f"  → a_group_distribution.csv（{len(df)} 行；阳性合计 {int(y.sum())}）")
    return df, reps, share_reps


# ==========================================================================
# 4. 表 2：条件重叠、依赖效应量、蕴含关系、边界缺口
# ==========================================================================
def _phi_from_cells(a11, a10, a01, a00):
    a11, a10, a01, a00 = (np.asarray(x, dtype=float) for x in (a11, a10, a01, a00))
    num = a11 * a00 - a10 * a01
    den = np.sqrt((a11 + a10) * (a01 + a00) * (a11 + a01) * (a10 + a00))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > EPS, num / den, np.nan)


def _mi_from_2x2(a11, a10, a01, a00):
    m = np.stack([a11, a10, a01, a00], axis=-1).astype(float)
    tot = m.sum(-1, keepdims=True)
    p = m / np.maximum(tot, EPS)
    px = p[..., 0] + p[..., 1]
    py = p[..., 0] + p[..., 2]
    out = np.zeros_like(px)
    joint = p
    for idx, (i, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        pxy = joint[..., idx]
        # 索引顺序 [p11,p10,p01,p00]：i=0 表示 X=1，j=0 表示 Y=1
        denom = (px if i == 0 else 1 - px) * (py if j == 0 else 1 - py)
        with np.errstate(invalid="ignore", divide="ignore"):
            term = np.where((pxy > 0) & (denom > 0), pxy * np.log(pxy / denom), 0.0)
        out = out + term
    return out


def table_components(ds, boot: ClusterBoot, n: int, gap: dict, rule: dict):
    c1 = np.asarray(ds.c1, dtype=bool)
    c2 = np.asarray(ds.c2, dtype=bool)
    c3 = np.asarray(ds.c3, dtype=bool)

    C = boot.W @ boot.cluster_sums(np.ones(n), cols=code_from_bits(c1, c2, c3), n_cols=8)  # (B,8)
    tot = C.sum(1)

    def boot_count(mask) -> np.ndarray:
        """聚类 bootstrap 下该布尔条件的计数重复值 (B,)。"""
        s = boot.cluster_sums(mask.astype(float), n_cols=1)
        return (boot.W @ s)[:, 0]

    NTOT_REP = boot_count(np.ones(n, dtype=bool))       # 每次重复的总记录数（≠K，duplicates 会改变）

    rows = []

    def add(**kw):
        rows.append(kw)

    # --- 单项 -------------------------------------------------------------
    singles = {"C1 总分≥70": c1, "C2 阳性题数>43": c2, "C3 最大因子均分≥1": c3,
               "C1∨C2∨C3（R0 阳性）": (c1 | c2 | c3)}
    for name, m in singles.items():
        k = int(m.sum())
        rep_p = boot_count(m) / NTOT_REP
        bl, bh = ClusterBoot.ci(rep_p)
        wl, wh = wilson(k, n)
        add(row_type="single", term=name, n=k, share_of_all=k / n,
            wilson_lo=wl, wilson_hi=wh, boot_lo=bl, boot_hi=bh,
            relation_type="经验计数", note="")

    # --- 两两 / 三项 ------------------------------------------------------
    pairs = [("C1&C2", c1 & c2), ("C1&C3", c1 & c3), ("C2&C3", c2 & c3),
             ("C1|C2", c1 | c2), ("C1|C3", c1 | c3), ("C2|C3", c2 | c3)]
    for name, m in pairs:
        k = int(m.sum())
        rep_p = boot_count(m) / NTOT_REP
        bl, bh = ClusterBoot.ci(rep_p)
        wl, wh = wilson(k, n)
        add(row_type="pairwise", term=name, n=k, share_of_all=k / n,
            wilson_lo=wl, wilson_hi=wh, boot_lo=bl, boot_hi=bh,
            relation_type="经验计数", note="")
    m3 = c1 & c2 & c3
    k3 = int(m3.sum())
    bl, bh = ClusterBoot.ci(boot_count(m3) / NTOT_REP)
    wl, wh = wilson(k3, n)
    add(row_type="triple", term="C1&C2&C3", n=k3, share_of_all=k3 / n,
        wilson_lo=wl, wilson_hi=wh, boot_lo=bl, boot_hi=bh,
        relation_type="经验计数", note="")

    # --- 条件概率（效应量：P(B|A) 及其聚类 bootstrap CI） ------------------
    pairs_cond = [("C1", "C2"), ("C2", "C1"), ("C1", "C3"), ("C3", "C1"),
                  ("C2", "C3"), ("C3", "C2")]
    cmap = {"C1": c1, "C2": c2, "C3": c3}
    for a, b in pairs_cond:
        ma, mb = cmap[a], cmap[b]
        joint = ma & mb
        num = boot_count(joint)
        den = boot_count(ma)
        with np.errstate(invalid="ignore", divide="ignore"):
            rep = np.where(den > EPS, num / den, np.nan)
        bl, bh = ClusterBoot.ci(rep)
        point = float(joint.sum() / max(1, ma.sum()))
        wl, wh = wilson(int(joint.sum()), int(ma.sum()))
        add(row_type="conditional", term=f"P({b}|{a})", n=int(joint.sum()),
            share_of_all=point, wilson_lo=wl, wilson_hi=wh, boot_lo=bl, boot_hi=bh,
            relation_type="条件概率（效应量）",
            note=f"分母 P({a}) n={int(ma.sum())}")

    # --- 依赖强度：φ 与互信息（nats） --------------------------------------
    def cells4(x, y):
        return ((x & y).sum(), (x & ~y).sum(), (~x & y).sum(), (~x & ~y).sum())

    for a, b in [("C1", "C2"), ("C1", "C3"), ("C2", "C3")]:
        ma, mb = cmap[a], cmap[b]
        a11, a10, a01, a00 = cells4(ma, mb)
        phi_p = float(_phi_from_cells(a11, a10, a01, a00))
        b11 = boot_count(ma & mb)
        b10 = boot_count(ma & ~mb)
        b01 = boot_count(~ma & mb)
        b00 = boot_count(~ma & ~mb)
        phi_rep = _phi_from_cells(b11, b10, b01, b00)
        mi_rep = _mi_from_2x2(b11, b10, b01, b00)
        mi_p = float(stats.mutual_info_discrete(ma.astype(np.int64), mb.astype(np.int64)))
        bl, bh = ClusterBoot.ci(phi_rep)
        ml, mh = ClusterBoot.ci(mi_rep)
        odd = "含零格" if min(b11.min(), b10.min(), b01.min(), b00.min()) < 1 else ""
        # Haldane-Anscombe 修正 OR（仅量级参考）
        or_ha = float(((a11 + 0.5) * (a00 + 0.5)) / ((a10 + 0.5) * (a01 + 0.5)))
        add(row_type="effect", term=f"phi({a},{b})", n=n, effect_name="phi",
            effect_value=phi_p, effect_lo=bl, effect_hi=bh,
            relation_type="依赖效应量", note=f"2x2={a11}/{a10}/{a01}/{a00}")
        add(row_type="effect", term=f"MI({a};{b})", n=n, effect_name="mutual_info_nats",
            effect_value=mi_p, effect_lo=ml, effect_hi=mh,
            relation_type="依赖效应量", note="离散互信息（nats）")
        add(row_type="effect", term=f"OR({a},{b})", n=n, effect_name="odds_ratio_haldane",
            effect_value=or_ha, effect_lo=float("nan"), effect_hi=float("nan"),
            relation_type="依赖效应量", note=f"Haldane-Anscombe +0.5 修正，有限样本仅作量级参考 {odd}")
        # φ 在给定边际下存在上界；观测/上界 之比才是"蕴含强度"，避免 2x2 边缘不均导致低估
        pa_, pb_ = float(ma.mean()), float(mb.mean())
        with np.errstate(invalid="ignore", divide="ignore"):
            phi_max = float(np.sqrt((pa_ * (1 - pb_)) / (pb_ * (1 - pa_)))) if pa_ < pb_ else \
                float(np.sqrt((pb_ * (1 - pa_)) / (pa_ * (1 - pb_))))
        add(row_type="effect", term=f"phi_max|marginals({a},{b})", n=n,
            effect_name="phi_upper_bound_given_marginals", effect_value=phi_max,
            effect_lo=float("nan"), effect_hi=float("nan"),
            relation_type="效应量上界",
            note=f"P({a})={pa_:.4f}, P({b})={pb_:.4f}；观测/上界 = {phi_p / phi_max:.4f}"
                 + ("（=1 → 单侧完全蕴含）" if abs(phi_p / phi_max - 1) < 1e-3 else ""))

    # --- 经验蕴含 vs 逻辑蕴含 ---------------------------------------------
    n_c1 = int(c1.sum())
    viol = int((c1 & ~c3).sum())
    add(row_type="implication", term="C1 ⇒ C3", n=n_c1,
        effect_name="violation_share", effect_value=viol / max(1, n_c1),
        relation_type="经验蕴含（观测 0 反例）",
        note=(f"C1∧¬C3 = {viol} / {n_c1}；聚类 bootstrap 下反例计数恒为 0。"
              f"逻辑层不可推出：¬C3 时 total 上界 = {rule['upper_bound_total_when_not_C3']} "
              f"≥ 阈值 {config.C1_TOTAL_THRESHOLD}，见证答卷见 a_rule_witness.json"))
    add(row_type="implication", term="C3 ⇒ C1", n=int(c3.sum()),
        effect_name="violation_share", effect_value=float((c3 & ~c1).sum() / max(1, c3.sum())),
        relation_type="反向不成立",
        note=f"C3∧¬C1 = {int((c3 & ~c1).sum())} / {int(c3.sum())}（C3 的 {100*(c3&~c1).sum()/max(1,c3.sum()):.1f}% 不由 C1 触发）")
    add(row_type="implication", term="C1∧C3 == C1", n=n_c1,
        effect_name="set_equality", effect_value=float(int((c1 & c3).sum()) / max(1, n_c1)),
        relation_type="经验蕴含（集合完全重合）",
        note="G1/G4 观测为 0 的直接原因；不是规则禁止")
    add(row_type="implication", term="G2 == C2∧¬C3（唯一纯 C2 单元）", n=int((c2 & ~c3).sum()),
        effect_name="purity", effect_value=1.0,
        relation_type="经验事实", note=f"C2 共 {int(c2.sum())} 条，其中 {int((c2&c3).sum())} 条同时命中 C3")

    # --- 边界缺口（离空单元最近的观测） ------------------------------------
    for name, val, note in [
        ("max_total|¬C3", gap["max_total_when_not_C3"],
         f"距 C1 阈值 {gap['gap_total_to_C1_threshold']:.0f} 分（{100*gap['gap_total_to_C1_threshold']/config.C1_TOTAL_THRESHOLD:.1f}%）"),
        ("max_total|¬C3∧¬C2", gap["max_total_when_not_C3_and_not_C2"],
         "G1 需要 C1 且 ¬C2，此值仍远低于 70"),
        ("min_max_factor_mean|C1", gap["min_max_factor_mean_when_C1"],
         "C1 记录中 max 因子均分的最小值恰在 1.0 → C1 群体对 C3 毫无回退空间"),
        ("n(¬C3 ∧ total≥60)", gap["n_not_C3_with_total_ge_60"], "仅有的“接近 C1”的候选"),
        ("n(¬C3 ∧ total≥68)", gap["n_not_C3_with_total_ge_68"], "最接近的 1 条"),
        ("upper_bound_total|¬C3", rule["upper_bound_total_when_not_C3"],
         "规则层允许 total 到该值；经验上最大仅 68 → 空单元是分布问题"),
        ("upper_bound_pst|¬C3", rule["upper_bound_pst_when_not_C3"],
         "规则层允许 pst 到该值；C2 在 ¬C3 下确实实现（G2）"),
    ]:
        add(row_type="boundary_gap", term=name, effect_name="value", effect_value=float(val),
            relation_type="经验缺口", note=note)

    cols = ["row_type", "term", "n", "share_of_all", "wilson_lo", "wilson_hi",
            "boot_lo", "boot_hi", "effect_name", "effect_value", "effect_lo", "effect_hi",
            "relation_type", "note"]
    df = pd.DataFrame(rows).reindex(columns=cols)
    df.to_csv(OUT_A / "a_components_overlap.csv", index=False, encoding="utf-8")
    log(f"  → a_components_overlap.csv（{len(df)} 行）")
    return df


# ==========================================================================
# 5. 表 3：群体描述统计（含聚类 bootstrap CI）
# ==========================================================================
def table_descriptives(ds, boot: ClusterBoot, gidx: np.ndarray, n: int):
    vars_ = [("total", np.asarray(ds.total, dtype=float)),
             ("pst", np.asarray(ds.pst, dtype=float)),
             ("max_factor_mean", np.asarray(ds.max_factor_mean, dtype=float))]
    for j, f in enumerate(MAIN_FACTORS):
        vars_.append((f"fac_{f}", np.asarray(ds.factor_means[:, j], dtype=float)))

    gcount = np.bincount(gidx, minlength=8).astype(float)
    Sg = boot.cluster_sums(np.ones(n), cols=gidx, n_cols=8)     # (K,8) 聚类×群体 计数
    Ng = boot.W @ Sg                                            # (B,8)
    qs = [0, 5, 25, 50, 75, 95, 100]

    rows = []
    for name, v in vars_:
        S1 = boot.cluster_sums(v, cols=gidx, n_cols=8)
        S2 = boot.cluster_sums(v * v, cols=gidx, n_cols=8)
        S3 = boot.cluster_sums(v ** 3, cols=gidx, n_cols=8)
        N = np.maximum(Ng, EPS)
        m1 = (boot.W @ S1) / N
        m2 = (boot.W @ S2) / N
        m3 = (boot.W @ S3) / N
        var_ = np.maximum(m2 - m1 * m1, 0.0)
        sd_ = np.sqrt(var_)
        with np.errstate(invalid="ignore", divide="ignore"):
            skew_ = np.where(sd_ > EPS, (m3 - 3 * m1 * m2 + 2 * m1 ** 3) / sd_ ** 3, np.nan)
        for gi, g in enumerate(GROUP_NAMES):
            m = gidx == gi
            cnt = int(m.sum())
            if cnt == 0:
                continue
            x = v[m]
            mlo, mhi = ClusterBoot.ci(m1[:, gi])
            slo, shi = ClusterBoot.ci(sd_[:, gi])
            klo, khi = ClusterBoot.ci(skew_[:, gi])
            qv = np.percentile(x, qs)
            rows.append({
                "group": g,
                "variable": name,
                "n": cnt,
                "mean": float(x.mean()), "mean_ci_lo": mlo, "mean_ci_hi": mhi,
                "sd": float(x.std(ddof=1)) if cnt > 1 else float("nan"),
                "sd_ci_lo": slo, "sd_ci_hi": shi,
                "skew": float(sps.skew(x, bias=False)) if cnt > 2 else float("nan"),
                "skew_ci_lo": klo, "skew_ci_hi": khi,
                **{f"q{int(q):02d}": float(qv[i]) for i, q in enumerate(qs)},
                "ci_method": "均值/sd/偏度的 CI = 按 pattern_hash 的聚类 bootstrap 百分位区间；分位数为点估计",
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_A / "a_group_descriptives.csv", index=False, encoding="utf-8")
    log(f"  → a_group_descriptives.csv（{len(df)} 行 = {len(vars_)} 变量 × 非空群体）")
    return df


# ==========================================================================
# 6. 表 4：C3 触发因子结构
# ==========================================================================
def table_c3_trigger(ds, boot: ClusterBoot, gidx: np.ndarray, n: int):
    fm = np.asarray(ds.factor_means, dtype=float)
    argmax = np.argmax(fm, axis=1)
    mx = fm.max(1)
    n_ge1 = (fm >= config.C3_FACTOR_THRESHOLD - 1e-12).sum(1)
    tol = 1e-12
    n_tied = (np.isclose(fm, mx[:, None], atol=tol)).sum(1)
    c3 = np.asarray(ds.c3, dtype=bool)
    groups_c3 = ["G3", "G5", "G6", "G7"]

    # 组内 argmax 的聚类 bootstrap CI
    def boot_share_in_group(gi, mask_event):
        mg = (gidx == gi).astype(float)
        num = boot.cluster_sums((np.asarray(mask_event, dtype=bool) & (gidx == gi)).astype(float),
                                n_cols=1)[:, 0]
        den = boot.cluster_sums(mg, n_cols=1)[:, 0]
        n_rep = boot.W @ num
        d_rep = boot.W @ den
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(d_rep > EPS, n_rep / np.maximum(d_rep, EPS), np.nan)

    rows = []
    for g in groups_c3:
        gi = GROUP_NAMES.index(g)
        m = (gidx == gi)
        k_g = int(m.sum())
        # A. argmax 因子分布
        for j, f in enumerate(MAIN_FACTORS):
            ev = (argmax == j)
            k = int((m & ev).sum())
            rep = boot_share_in_group(gi, ev)
            bl, bh = ClusterBoot.ci(rep)
            wl, wh = wilson(k, k_g)
            rows.append({
                "row_type": "argmax_factor", "group": g, "key": f, "n": k,
                "denominator_n": k_g, "share": k / k_g if k_g else float("nan"),
                "share_wilson_lo": wl, "share_wilson_hi": wh,
                "share_boot_lo": bl, "share_boot_hi": bh,
                "n_items_in_factor": len(FACTOR_ITEMS[f]),
                "mean_max_factor_mean": float(mx[m & ev].mean()) if k else float("nan"),
                "note": "argmax 只取第一个最大值因子（并列时会被归到靠前的因子）；"
                        "并列与多触发情况见 argmax_tie / n_factors_ge1_collapsed 行，"
                        "不得把本列读作“唯一触发因子”",
            })
        # B. 触发因子个数（≥1 的因子数）
        for k_trigger in range(1, len(MAIN_FACTORS) + 1):
            ev = n_ge1 == k_trigger
            k = int((m & ev).sum())
            rep = boot_share_in_group(gi, ev)
            bl, bh = ClusterBoot.ci(rep)
            wl, wh = wilson(k, k_g)
            rows.append({
                "row_type": "n_factors_ge1", "group": g, "key": f"{k_trigger} 个因子≥1",
                "n": k, "denominator_n": k_g,
                "share": k / k_g if k_g else float("nan"),
                "share_wilson_lo": wl, "share_wilson_hi": wh,
                "share_boot_lo": bl, "share_boot_hi": bh,
                "n_items_in_factor": np.nan, "mean_max_factor_mean": np.nan, "note": "",
            })
        # C. argmax 并列
        for t_lab, ev in (("唯一 argmax", n_tied == 1), ("argmax 并列=2", n_tied == 2),
                          ("argmax 并列≥3", n_tied >= 3)):
            k = int((m & ev).sum())
            rep = boot_share_in_group(gi, ev)
            bl, bh = ClusterBoot.ci(rep)
            wl, wh = wilson(k, k_g)
            rows.append({
                "row_type": "argmax_tie", "group": g, "key": t_lab, "n": k,
                "denominator_n": k_g, "share": k / k_g if k_g else float("nan"),
                "share_wilson_lo": wl, "share_wilson_hi": wh,
                "share_boot_lo": bl, "share_boot_hi": bh,
                "n_items_in_factor": np.nan, "mean_max_factor_mean": np.nan, "note": "",
            })
        # D. 触发裕度（max_factor_mean - 1，规则定义量，只作机制描述）
        marg = mx[m] - config.C3_FACTOR_THRESHOLD
        for lab, val, nt in (
            ("mean_margin_over_c3_threshold", float(marg.mean()), "规则定义量，仅机制描述"),
            ("median_margin_over_c3_threshold", float(np.median(marg)), "规则定义量，仅机制描述"),
            ("share_margin_lt_0.05", float((marg < 0.05).mean()), "触发裕度<0.05（贴阈值触发）"),
            ("share_margin_ge_1.0", float((marg >= 1.0).mean()), "最大因子均分≥2（重度）"),
            ("mean_n_factors_ge1", float(n_ge1[m].mean()), ""),
            ("mean_argmax_tie_count", float(n_tied[m].mean()), ""),
        ):
            rows.append({
                "row_type": "trigger_margin", "group": g, "key": lab, "n": int(m.sum()),
                "denominator_n": k_g, "share": val,
                "share_wilson_lo": np.nan, "share_wilson_hi": np.nan,
                "share_boot_lo": np.nan, "share_boot_hi": np.nan,
                "n_items_in_factor": np.nan, "mean_max_factor_mean": np.nan, "note": nt,
            })

    # S06：并列/多触发折叠分布（覆盖全部非空群体，含 0 个因子≥1 的 G0/G2）
    bins = [("0 个因子≥1（C3 未触发）", n_ge1 == 0), ("1 个因子≥1（唯一触发）", n_ge1 == 1),
            ("2 个因子≥1（并列 2）", n_ge1 == 2), ("≥3 个因子≥1（并列 3+）", n_ge1 >= 3)]
    for gi, g in enumerate(GROUP_NAMES):
        m_allg = gidx == gi
        k_g = int(m_allg.sum())
        if k_g == 0:
            continue
        for lab, ev in bins:
            k = int((m_allg & ev).sum())
            rep = boot_share_in_group(gi, ev)
            bl, bh = ClusterBoot.ci(rep)
            wl, wh = wilson(k, k_g)
            rows.append({
                "row_type": "n_factors_ge1_collapsed", "group": g, "key": lab, "n": k,
                "denominator_n": k_g, "share": k / k_g,
                "share_wilson_lo": wl, "share_wilson_hi": wh,
                "share_boot_lo": bl, "share_boot_hi": bh,
                "n_items_in_factor": np.nan, "mean_max_factor_mean": np.nan,
                "note": "S06：解决 argmax 并列被折叠的问题；1 个因子≥1 才是“唯一触发”",
            })

    # 全 C3 命中样本的合并分布（G3/G5/G6/G7 合并，仅供对照；含 G7 主导）
    m_all = c3 & np.isin(np.asarray(ds.group_name), groups_c3)
    for j, f in enumerate(MAIN_FACTORS):
        k = int((m_all & (argmax == j)).sum())
        rows.append({
            "row_type": "argmax_factor_pooled", "group": "ALL_C3", "key": f, "n": k,
            "denominator_n": int(m_all.sum()), "share": k / max(1, int(m_all.sum())),
            "share_wilson_lo": wilson(k, int(m_all.sum()))[0],
            "share_wilson_hi": wilson(k, int(m_all.sum()))[1],
            "share_boot_lo": np.nan, "share_boot_hi": np.nan,
            "n_items_in_factor": len(FACTOR_ITEMS[f]),
            "mean_max_factor_mean": float(mx[m_all & (argmax == j)].mean()) if k else np.nan,
            "note": "合并分布受 G7 体量主导，不能当群体间比较",
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_A / "a_c3_factor_trigger.csv", index=False, encoding="utf-8")
    log(f"  → a_c3_factor_trigger.csv（{len(df)} 行）")
    return df, dict(argmax=argmax, n_ge1=n_ge1, n_tied=n_tied, mx=mx)


# ==========================================================================
# 7. 表 5：边界裕度 + 绑定条件（论证"判定难度≠总分距离"）
# ==========================================================================
def table_margins(ds, boot: ClusterBoot, gidx: np.ndarray, n: int):
    M = np.asarray(ds.margins, dtype=float)      # m1,m2,m3,min_sat,dist
    names = ["m1_total", "m2_pst", "m3_factor", "min_satisfied_margin", "dist_to_boundary"]
    qs = [0, 5, 25, 50, 75, 95, 100]
    sd = M.std(0)
    Z = M[:, :3] / sd[:3]                        # 标准化裕度（与 compute_margins 同尺度）
    rows = []
    for name in names:
        v = M[:, names.index(name)]
        for gi, g in enumerate(GROUP_NAMES):
            m = gidx == gi
            cnt = int(m.sum())
            if cnt == 0:
                continue
            x = v[m]
            finite = x[np.isfinite(x)]
            if finite.size == 0:
                qv = np.full(len(qs), np.nan)
                mean = sdv = meanlo = meanhi = float("nan")
                share_near = float("nan")
            else:
                qv = np.percentile(finite, qs)
                mean = float(finite.mean())
                sdv = float(finite.std(ddof=1)) if finite.size > 1 else float("nan")
                S1 = boot.cluster_sums(np.where(m & np.isfinite(v), v, 0.0), n_cols=1)
                Sw = boot.cluster_sums((m & np.isfinite(v)).astype(float), n_cols=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    rep = np.where((boot.W @ Sw)[:, 0] > EPS,
                                   (boot.W @ S1)[:, 0] / (boot.W @ Sw)[:, 0], np.nan)
                meanlo, meanhi = ClusterBoot.ci(rep)
                near = np.abs(finite) < 0.10
                kel = int(near.sum())
                share_near = float(near.mean())
                nwl, nwh = wilson(kel, int(finite.size))
            rows.append({
                "row_type": "quantile", "group": g, "variable": name, "n": cnt,
                "n_valid": int(finite.size if finite.size else 0),
                "mean": mean, "sd": sdv, "mean_ci_lo": meanlo, "mean_ci_hi": meanhi,
                **{f"q{int(q):02d}": float(qv[i]) for i, q in enumerate(qs)},
                "share_abs_lt_0.10": share_near,
                "share_abs_lt_0.10_wilson_lo": nwl if finite.size else float("nan"),
                "share_abs_lt_0.10_wilson_hi": nwh if finite.size else float("nan"),
                "on_boundary": False,
                "on_boundary_n": int(np.sum(np.abs(finite) < 1e-12)) if finite.size else 0,
                "on_boundary_share": float(np.mean(np.abs(finite) < 1e-12)) if finite.size else float("nan"),
                "note": ("带符号：>0 = 已越过最近阈值多少（越稳），=0 = 正好压线，<0 = 尚差多少"
                         if name in ("min_satisfied_margin", "dist_to_boundary") else ""),
            })
    # 绑定条件：阳性记录中"最小满足裕度"由哪个条件决定
    sat = np.column_stack([M[:, 0] >= 0, M[:, 1] > 0, M[:, 2] >= 0])
    Zsat = np.where(sat, Z, np.inf)
    binding = np.argmin(Zsat, axis=1)
    y = np.asarray(ds.y, dtype=bool)
    for gi, g in enumerate(GROUP_NAMES):
        m = (gidx == gi) & y
        cnt = int(m.sum())
        if cnt == 0:
            continue
        for j, nm in enumerate(["绑定=C1 总分", "绑定=C2 阳性题数", "绑定=C3 因子均分"]):
            k = int((m & (binding == j)).sum())
            wl, wh = wilson(k, cnt)
            rows.append({
                "row_type": "binding_condition", "group": g, "variable": nm, "n": k,
                "n_valid": cnt, "mean": k / cnt, "sd": np.nan,
                "mean_ci_lo": np.nan, "mean_ci_hi": np.nan,
                "share_abs_lt_0.10": np.nan,
                "share_abs_lt_0.10_wilson_lo": wl, "share_abs_lt_0.10_wilson_hi": wh,
                "note": "阳性记录中标准化裕度最小的已满足条件",
            })
    # 距离不一致性：总分裕度大 ≠ 判定稳健
    dist = M[:, 4]
    z1 = Z[:, 0]
    pos = y
    rows.append({
        "row_type": "distance_disagreement", "group": "ALL_POSITIVE", "variable": "share_total_below_threshold", "n": int((pos & (M[:, 0] < 0)).sum()),
        "n_valid": int(pos.sum()), "mean": float((pos & (M[:, 0] < 0)).sum() / max(1, pos.sum())),
        "sd": np.nan, "mean_ci_lo": np.nan, "mean_ci_hi": np.nan,
        "share_abs_lt_0.10": np.nan,
        "share_abs_lt_0.10_wilson_lo": wilson(int((pos & (M[:, 0] < 0)).sum()), int(pos.sum()))[0],
        "share_abs_lt_0.10_wilson_hi": wilson(int((pos & (M[:, 0] < 0)).sum()), int(pos.sum()))[1],
        "note": "阳性样本中总分<70 的比例：用“总分距阈值”代表判定裕度会把这一部分全判错",
    })
    near = pos & (M[:, 3] < 0.25)          # 最"紧"的已满足条件距其阈值 <0.25 SD
    frag = near & (z1 >= 0.25)             # 同时总分裕度看起来还算宽裕（≥0.25 SD）
    rows.append({
        "row_type": "distance_disagreement", "group": "ALL_POSITIVE",
        "variable": "share_binding_lt_0.25_but_total_z_ge_0.25",
        "n": int(frag.sum()), "n_valid": int(near.sum()),
        "mean": float(frag.sum() / max(1, near.sum())),
        "sd": np.nan, "mean_ci_lo": np.nan, "mean_ci_hi": np.nan,
        "share_abs_lt_0.10": np.nan,
        "share_abs_lt_0.10_wilson_lo": wilson(int(frag.sum()), int(near.sum()))[0],
        "share_abs_lt_0.10_wilson_hi": wilson(int(frag.sum()), int(near.sum()))[1],
        "note": "分母=最紧条件距阈值<0.25SD 的阳性记录；其中总分标准化裕度≥0.25SD（看起来离 70 分不近）的比例——总分距离会系统性高估判定稳健性",
    })
    rho = float(sps.spearmanr(z1[pos], dist[pos]).statistic)
    rows.append({
        "row_type": "distance_disagreement", "group": "ALL_POSITIVE", "variable": "spearman_z1_vs_dist",
        "n": int(pos.sum()), "n_valid": int(pos.sum()), "mean": rho, "sd": np.nan,
        "mean_ci_lo": np.nan, "mean_ci_hi": np.nan, "share_abs_lt_0.10": np.nan,
        "share_abs_lt_0.10_wilson_lo": np.nan, "share_abs_lt_0.10_wilson_hi": np.nan,
        "note": "总分标准化裕度与“距最近边界”的秩相关：远低于 1 即说明两者不是同一件事",
    })
    # 阈值原子点：严格不等号把 pst=43 定为阴性，这是一个真实存在的"贴边界人群"
    pst_v = np.asarray(ds.pst)
    tot_v = np.asarray(ds.total)
    grp_name = np.asarray(ds.group_name)
    for lab, mask, note in (
        (f"n(pst == {config.C2_PST_THRESHOLD})", pst_v == config.C2_PST_THRESHOLD,
         "C2 用严格不等号（>43），因此 pst=43 全部为 C2 阴性但裕度恰为 0：判定难度最大的阴性人群"),
        (f"n(total == {config.C1_TOTAL_THRESHOLD})", tot_v == config.C1_TOTAL_THRESHOLD,
         "C1 用 >=70，total=70 的阳性记录 C1 裕度恰为 0"),
        ("n(C2 阴性但 pst 在 [41,43])", (~np.asarray(ds.c2, dtype=bool)) & (pst_v >= 41) & (pst_v <= 43),
         "C2 阴性侧 3 分带宽内的人数；这些人的阴性判定对阈值移动最敏感"),
        ("n(C1 阳性但 total 在 [70,74])", np.asarray(ds.c1, dtype=bool) & (tot_v <= 74),
         "C1 阳性侧 5 分带宽内的人数"),
    ):
        k = int(mask.sum())
        wl, wh = wilson(k, n)
        rows.append({
            "row_type": "threshold_atom", "group": "ALL",
            "variable": lab, "n": k, "n_valid": n, "mean": k / n, "sd": np.nan,
            "mean_ci_lo": np.nan, "mean_ci_hi": np.nan, "share_abs_lt_0.10": np.nan,
            "share_abs_lt_0.10_wilson_lo": wl, "share_abs_lt_0.10_wilson_hi": wh,
            "note": note,
        })
        if lab.startswith("n(pst"):
            rows.append({
                "row_type": "threshold_atom", "group": "GROUP_MIX", "variable": lab + " 的群体构成",
                "n": k, "n_valid": n, "mean": float("nan"), "sd": np.nan,
                "mean_ci_lo": np.nan, "mean_ci_hi": np.nan, "share_abs_lt_0.10": np.nan,
                "share_abs_lt_0.10_wilson_lo": np.nan, "share_abs_lt_0.10_wilson_hi": np.nan,
                "note": str(pd.Series(grp_name[mask]).value_counts().to_dict()),
            })
    # 压线人群（带符号口径）：|dist_to_boundary| < 1e-12
    onb = np.abs(dist) < 1e-12
    for lab, mask, den in (
        ("阳性压线（dist == 0，最不稳的阳性）", pos & onb, pos),
        ("阴性压线（dist == 0，恰在严格不等号边界上）", (~pos) & onb, ~pos),
    ):
        k = int(mask.sum())
        wl, wh = wilson(k, int(den.sum()))
        rows.append({
            "row_type": "on_boundary", "group": "ALL", "variable": lab, "n": k,
            "n_valid": int(den.sum()), "mean": k / max(1, int(den.sum())), "sd": np.nan,
            "mean_ci_lo": np.nan, "mean_ci_hi": np.nan, "share_abs_lt_0.10": np.nan,
            "share_abs_lt_0.10_wilson_lo": wl, "share_abs_lt_0.10_wilson_hi": wh,
            "on_boundary": True, "on_boundary_n": k,
            "on_boundary_share": k / max(1, int(den.sum())),
            "note": "按 Lead 修正后的带符号口径：dist=0 表示正好压在最近的判定阈值上",
        })
    for g in ["G2", "G3", "G5", "G6", "G7"]:
        mm = pos & onb & (grp_name == g)
        k = int(mm.sum())
        den_g = int((pos & (grp_name == g)).sum())
        wl, wh = wilson(k, den_g)
        rows.append({
            "row_type": "on_boundary", "group": g, "variable": "阳性压线条数", "n": k,
            "n_valid": den_g, "mean": k / max(1, den_g), "sd": np.nan,
            "mean_ci_lo": np.nan, "mean_ci_hi": np.nan, "share_abs_lt_0.10": np.nan,
            "share_abs_lt_0.10_wilson_lo": wl, "share_abs_lt_0.10_wilson_hi": wh,
            "on_boundary": True, "on_boundary_n": k,
            "on_boundary_share": k / max(1, den_g),
            "note": "分组内的压线阳性（多为触发因子均分恰为 1.0，见 a_c3_factor_trigger.csv）",
        })

    # M03：口径声明（不得与历史 phase3 边界层混用）
    rows.append({
        "row_type": "caliber_note", "group": "ALL", "variable": "判定口径声明", "n": n,
        "n_valid": n, "mean": float("nan"), "sd": np.nan,
        "mean_ci_lo": np.nan, "mean_ci_hi": np.nan, "share_abs_lt_0.10": np.nan,
        "share_abs_lt_0.10_wilson_lo": np.nan, "share_abs_lt_0.10_wilson_hi": np.nan,
        "on_boundary": False, "on_boundary_n": 0, "on_boundary_share": float("nan"),
        "note": ("本文件全部使用 exp01 冻结 R0 口径：C1 为 total>=70、C2 为 pst>43（严格）、"
                 "C3 为 max 因子均分>=1。历史 phase3_positive_heterogeneity/scripts/run_c1.py 的"
                 "边界裕度把 pst>=43 当作 C2 已满足（n_satisfied 分歧 115 条、"
                 "min_satisfied_margin 分歧 94 条、8 条会翻标签），因此其 "
                 "threshold_margin_analysis.csv 数字不得与本文件对比或混用；"
                 "凡引用历史“边界易漏”结论都必须注明该历史边界层含 8 条 R0 阴性。"),
    })

    df = pd.DataFrame(rows)
    df["on_boundary"] = df["on_boundary"].fillna(False).astype(bool)
    df.to_csv(OUT_A / "a_boundary_margins.csv", index=False, encoding="utf-8")
    log(f"  → a_boundary_margins.csv（{len(df)} 行）")
    return df, dict(binding=binding, Z=Z, dist=dist, sd=sd, on_boundary=onb)


# ==========================================================================
# 8. 表 6：样本充分性
# ==========================================================================
def table_adequacy(dist_df: pd.DataFrame, bom: dict):
    y = np.asarray(dist_df["n"].to_numpy(), dtype=float)
    rows = []
    impact = {
        "G0": "阴性基线充足（n≫300）；EXP-01B 组内 90 题 profile、EXP-01C “组vs G0” 对照均可做且 CI 很窄。",
        "G1": "不可建模（0 条）；EXP-02/03/04 不得把“仅 C1”当类别，任何相关分析只能停留在规则层讨论。",
        "G2": "仅描述/探索（80≤n<300，且实际 84 条）：EXP-03 的群体内逐题 AUC、EXP-01E 的群体多分类在该格上只能报描述区间并标注探索，不能做强推断；进模型时建议并入更大类别或仅作敏感性分析。",
        "G3": "可独立建模（n≫300）：是“仅 C3”的唯一大样本单元，且其内部 argmax 因子分布高度集中（见 a_c3_factor_trigger.csv），EXP-02 若按阳性模式分层应把“触发因子类别”作为二级划分。",
        "G4": "不可建模（0 条）；与 G1 同理，属规则可达、经验稀有。",
        "G5": "过 300 门槛（≈409），可做独立实验级推断，但 val/test 各约 60–70，分组别 CI 会明显变宽；EXP-01E 的“每群体留出评估”需按组内聚类给 CI。",
        "G6": "过 300 门槛（≈471），可做独立实验级推断；与 G5 同为“两条件命中”，样本量相近，二者可合并为“双条件组”做敏感性分析。",
        "G7": "可独立建模（n≫300）：三项全中，是“重度阳性”主体（占阳性约四成），EXP-01B/01C/01E 的主力群体。",
    }
    can_model = {
        "G0": "可（阴性基线）", "G1": "不可", "G2": "不可（仅描述/探索）", "G3": "可",
        "G4": "不可", "G5": "可", "G6": "可", "G7": "可",
    }
    for _, r in dist_df.iterrows():
        g = r["group"]
        k = int(r["n"])
        tier = ("观测 0 条（规则可达·经验稀有，不可建模）" if k == 0 else
                ("独立实验级（n≥300）" if k >= config.MIN_GROUP_N else
                 ("仅描述/探索（80≤n<300）" if k >= config.MIN_GROUP_N_SOFT else "仅计数（n<80）")))
        rows.append({
            "group": g,
            "label_zh": r["label_zh"],
            "n": k,
            "share_of_all": float(r["share_of_all"]),
            "n_train": int(r["n_train"]), "n_val": int(r["n_val"]), "n_test": int(r["n_test"]),
            "gate_300": bool(k >= config.MIN_GROUP_N),
            "gate_80": bool(k >= config.MIN_GROUP_N_SOFT),
            "tier": tier,
            "single_condition_trigger": g in ("G2", "G3"),
            "can_model_independently": can_model[g],
            "min_n_short_for_300": max(0, config.MIN_GROUP_N - k),
            "impact_on_downstream": impact[g],
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_A / "a_sample_adequacy.csv", index=False, encoding="utf-8")
    log(f"  → a_sample_adequacy.csv（{len(df)} 行）")
    return df


# ==========================================================================
# 9. 图
# ==========================================================================
def make_figures(dist_df, comp_df, bom, rule, gap, marg):
    font = viz.setup_style()
    figures = []

    # --- a_overlap.png ------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    order = ["G0", "G1", "G2", "G4", "G3", "G5", "G6", "G7"]
    lab = {"G0": "none\n(G0)", "G1": "C1\n(G1)", "G2": "C2\n(G2)", "G4": "C1+C2\n(G4)",
           "G3": "C3\n(G3)", "G5": "C1+C3\n(G5)", "G6": "C2+C3\n(G6)", "G7": "C1+C2+C3\n(G7)"}
    ns = [int(dist_df.set_index("group").loc[g, "n"]) for g in order]
    shares = [float(dist_df.set_index("group").loc[g, "share_of_all"]) for g in order]
    colors = [viz.GROUP_COLORS[g] for g in order]
    bars = ax.bar(range(len(order)), ns, color=colors, width=0.68)
    empties = [i for i, v in enumerate(ns) if v == 0]
    for i in empties:
        bars[i].set_hatch("//")
        bars[i].set_edgecolor("#333333")
    for i, (g, v, s) in enumerate(zip(order, ns, shares)):
        txt = f"{v}\n({100*s:.2f}%)" if v else "0\n规则可达·经验稀有"
        ax.annotate(txt, (i, max(v, 0.0)), textcoords="offset points", xytext=(0, 5),
                    ha="center", va="bottom", fontsize=7.5)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([lab[g] for g in order], fontsize=8)
    ax.set_ylabel("答卷数（symlog 轴）")
    ax.set_title("图 A-1  三条件 8 种组合的观测命中性（含 Wilson 95%CI 见 CSV）")
    ax.set_ylim(0, max(ns) * 2.2)
    ax.text(0.015, 0.97,
            "经验层：观测中不存在「有 C1 而无 C3」的答卷（0 条）\n"
            f"逻辑层：无 C3 时总分理论最大 = {rule['upper_bound_total_when_not_C3']} 分，"
            f"仍高于阈值 {config.C1_TOTAL_THRESHOLD} 分 -> 规则并不禁止 G1/G4\n"
            "斜线柱 = 规则可达但观测为 0（见证答卷见 a_rule_witness.json）",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.35", fc="#ffffff", ec="#999999", alpha=0.9))
    fig.tight_layout()
    figures.append(viz.save(fig, "a_overlap.png", sub="a"))

    # --- a_group_sizes.png -------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1),
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    gs = list(dist_df["group"])
    ns = dist_df["n"].to_numpy().astype(float)
    N_TOTAL = int(dist_df["n"].sum())
    lo = np.array([max(0.0, float(r["share_of_all_wilson_lo"])) for _, r in dist_df.iterrows()]) * N_TOTAL
    hi = np.array([max(0.0, float(r["share_of_all_wilson_hi"])) for _, r in dist_df.iterrows()]) * N_TOTAL
    err = np.vstack([np.clip(ns - lo, 0, None), np.clip(hi - ns, 0, None)])
    ax.bar(range(len(gs)), ns, color=[viz.GROUP_COLORS[g] for g in gs], width=0.66,
           yerr=err, capsize=3, error_kw=dict(lw=0.9, ecolor="#333333"))
    for thr, c, t in ((config.MIN_GROUP_N_SOFT, "#d35400", "80 门槛（仅描述/探索）"),
                      (config.MIN_GROUP_N, "#c0392b", "300 门槛（独立实验级）")):
        ax.axhline(thr, color=c, ls="--", lw=1.1)
        ax.annotate(t, (len(gs) - 0.4, thr), fontsize=7, color=c, ha="right", va="bottom")
    for i, v in enumerate(ns):
        ax.annotate(f"{int(v)}", (i, v), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=7.5)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xticks(range(len(gs)))
    ax.set_xticklabels(gs)
    ax.set_ylabel("n（symlog，误差棒 = Wilson 95%CI×N）")
    ax.set_title("图 A-2a  各群体样本量与门槛")

    ax = axes[1]
    tr = dist_df["n_train"].to_numpy().astype(float)
    va = dist_df["n_val"].to_numpy().astype(float)
    te = dist_df["n_test"].to_numpy().astype(float)
    ax.barh(np.arange(len(gs)), tr, color="#34627a", label="train")
    ax.barh(np.arange(len(gs)), va, left=tr, color="#7aa8c0", label="val")
    ax.barh(np.arange(len(gs)), te, left=tr + va, color="#c0d6e2", label="test")
    ax.set_yticks(np.arange(len(gs)))
    ax.set_yticklabels(gs)
    ax.invert_yaxis()
    ax.set_xlabel("按冻结划分 70/15/15 的条数")
    ax.set_title("图 A-2b  群体 × 划分")
    ax.legend(fontsize=7, loc="lower right")
    for i in range(len(gs)):
        if tr[i] + va[i] + te[i] > 0:
            ax.annotate(f"{int(tr[i])}/{int(va[i])}/{int(te[i])}", (tr[i] + va[i] + te[i], i),
                        xytext=(3, 0), textcoords="offset points", va="center", fontsize=6.5)
    fig.tight_layout()
    figures.append(viz.save(fig, "a_group_sizes.png", sub="a"))

    # --- a_margin_dist.png -------------------------------------------
    ds_m = marg
    M = np.asarray(ds_m["M"])
    names = ["m1_total", "m2_pst", "m3_factor", "min_satisfied_margin", "dist_to_boundary"]
    min_sat = M[:, 3]
    dist = M[:, 4]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
    ax = axes[0]
    pos_groups = ["G2", "G3", "G5", "G6", "G7"]
    data, labels, colors = [], [], []
    for g in pos_groups:
        m = (np.asarray(ds_m["gidx_name"]) == g) & np.isfinite(min_sat)
        if m.sum() == 0:
            continue
        data.append(min_sat[m])
        labels.append(f"{g}\nn={int(m.sum())}")
        colors.append(viz.GROUP_COLORS[g])
    parts = ax.violinplot(data, showextrema=False, widths=0.8)
    for pc, c in zip(parts["bodies"], colors):
        pc.set_facecolor(c)
        pc.set_alpha(0.55)
        pc.set_edgecolor("#333333")
        pc.set_linewidth(0.6)
    bp = ax.boxplot(data, widths=0.16, showfliers=False, patch_artist=True,
                    medianprops=dict(color="#111111", lw=1.1))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor("white")
        patch.set_edgecolor(c)
    ax.axhline(0, color="#c0392b", lw=1.1, ls="--")
    ax.annotate("阈值边界（裕度=0）", (0.99, 0), xycoords=("axes fraction", "data"),
                fontsize=7, color="#c0392b", ha="right", va="bottom")
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("min_satisfied_margin（带符号标准化）")
    ax.set_title("图 A-3a  阳性群体：最“紧”的已满足条件裕度（>0 已越过，0 = 压线）")
    n_onb = int(np.sum(bom.get("on_boundary", np.zeros(1, dtype=bool))))
    ax.annotate(f"压线阳性（|裕度|<1e-12）：{n_onb} 条 / {int(np.isfinite(min_sat).sum())}",
                (0.02, 0.02), xycoords="axes fraction", fontsize=7.2,
                bbox=dict(boxstyle="round,pad=0.3", fc="#ffffff", ec="#c0392b", alpha=0.9))

    ax = axes[1]
    all_groups = list(dist_df["group"])
    data, labels, colors = [], [], []
    for g in all_groups:
        m = (np.asarray(ds_m["gidx_name"]) == g)
        if m.sum() == 0:
            continue
        data.append(dist[m])
        labels.append(f"{g}\nn={int(m.sum())}")
        colors.append(viz.GROUP_COLORS[g])
    parts = ax.violinplot(data, showextrema=False, widths=0.8)
    for pc, c in zip(parts["bodies"], colors):
        pc.set_facecolor(c)
        pc.set_alpha(0.55)
        pc.set_edgecolor("#333333")
        pc.set_linewidth(0.6)
    ax.axhline(0, color="#c0392b", lw=1.1, ls="--")
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("dist_to_boundary（带符号标准化）")
    ax.set_title("图 A-3b  全部群体：距最近判定边界（>0 已越过 / 0 压线 / <0 尚差）")
    ax.annotate("虚线 = 判定阈值（带符号零点）", (0.99, 0), xycoords=("axes fraction", "data"),
                fontsize=7, color="#c0392b", ha="right", va="bottom")
    fig.tight_layout()
    figures.append(viz.save(fig, "a_margin_dist.png", sub="a"))
    return figures, font


# ==========================================================================
# 10. 主流程
# ==========================================================================
def main() -> int:
    t0 = time.time()
    config.ensure_dirs()
    log("=" * 78)
    log("EXP-01A 阳性判定结构与群体分布")
    log("=" * 78)
    log(f"Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} "
        f"| scipy {scipy.__version__} | matplotlib {matplotlib.__version__}")
    log(f"种子：BOOTSTRAP_SEED={RNG_SEED}，REPS={N_BOOT}，SPLIT_SEED={config.SPLIT_SEED}，SEEDS={SEEDS}")

    log("\n[1/8] 载入数据并独立复算分组")
    R = load_and_recompute()
    ds, n = R["ds"], R["n"]
    log(f"  n={n}，阳性 {int(ds.y.sum())}（{100*float(ds.y.mean()):.3f}%）")

    # 4 个划分种子下分组计数是否恒定（分组是全局标签，与划分无关；此处显式验证）
    seed_counts = {}
    for s in SEEDS:
        d2 = data.get_dataset(seed=s, cache=False)   # cache=False：不向 outputs/cache 写文件
        seed_counts[str(s)] = {g: int((d2.group_name == g).sum()) for g in GROUP_NAMES}
        del d2
    identical = len({json.dumps(v, sort_keys=True) for v in seed_counts.values()}) == 1
    log(f"  [stability] 4 个划分种子下群体计数完全一致: {identical}")

    log("\n[2/8] 规则层可达性（G1/G4）")
    rule, gap, recompute_group = rule_layer(
        ds, R["c1"], R["c2"], R["c3"], R["total"], R["pst"], R["max_fac"])
    with open(OUT_A / "a_rule_witness.json", "w", encoding="utf-8") as fh:
        json.dump(rule, fh, ensure_ascii=False, indent=2)

    log("\n[3/8] 聚类 bootstrap 框架")
    boot = ClusterBoot(ds.pattern_hash, N_BOOT, RNG_SEED)
    gidx = group_index(ds)

    log("\n[4/8] 表 1：群体分布")
    dist_df, cell_reps, share_reps = table_group_distribution(ds, boot, gidx, n)

    log("\n[5/8] 表 2：条件重叠与依赖")
    comp_df = table_components(ds, boot, n, gap, rule)

    log("\n[6/8] 表 3-4：描述统计与 C3 触发结构")
    desc_df = table_descriptives(ds, boot, gidx, n)
    trig_df, trig = table_c3_trigger(ds, boot, gidx, n)

    log("\n[7/8] 表 5-6：边界裕度与样本充分性")
    M = np.asarray(ds.margins, dtype=float)
    bom = dict(M=M, gidx=np.asarray(ds.group_name), binding=None, Z=None, dist=M[:, 4], sd=M.std(0))
    marg_df, bom2 = table_margins(ds, boot, gidx, n)
    bom.update(bom2)
    adq_df = table_adequacy(dist_df, bom)

    log("\n[8/8] 图")
    figs, font = make_figures(dist_df, comp_df, bom, rule, gap,
                              dict(M=M, gidx_name=np.asarray(ds.group_name)))
    for p in figs:
        log(f"  → {p}")

    # ---- 关键数字（stdout + meta） ------------------------------------
    g = dist_df.set_index("group")
    key = {
        "n_total": int(n),
        "n_positive": int(ds.y.sum()),
        "positive_rate": float(ds.y.mean()),
        "group_n": {k: int(g.loc[k, "n"]) for k in GROUP_NAMES},
        "group_share_of_all": {k: float(g.loc[k, "share_of_all"]) for k in GROUP_NAMES},
        "G0_share": float(g.loc["G0", "share_of_all"]),
        "G0_share_ci": [float(g.loc["G0", "share_of_all_wilson_lo"]),
                        float(g.loc["G0", "share_of_all_wilson_hi"])],
        "G3_share_of_positive": float(g.loc["G3", "share_of_positive"]),
        "G7_share_of_positive": float(g.loc["G7", "share_of_positive"]),
        "c1_implies_c3_violations": int(gap["c1_implies_c3_violations"]),
        "n_unique_patterns": int(pd.Series(ds.pattern_hash).nunique()),
        "c3_binding_share": {},
        "positive_share_total_below_70": float(
            marg_df.query("row_type=='distance_disagreement' and variable=='share_total_below_threshold'")["mean"].iloc[0]),
        "positive_share_binding_lt_0.25_but_total_z_ge_0.25": float(
            marg_df.query("row_type=='distance_disagreement' and variable=='share_binding_lt_0.25_but_total_z_ge_0.25'")["mean"].iloc[0]),
        "spearman_z1_vs_dist_positive": float(
            marg_df.query("row_type=='distance_disagreement' and variable=='spearman_z1_vs_dist'")["mean"].iloc[0]),
        "n_on_boundary_positive": int(marg_df[(marg_df.row_type == "on_boundary")
                                              & (marg_df.group == "ALL")].iloc[0]["n"]),
        "n_on_boundary_negative": int(marg_df[(marg_df.row_type == "on_boundary")
                                              & (marg_df.group == "ALL")].iloc[1]["n"]),
        "unique_trigger_share": {
            gg: float(trig_df[(trig_df.row_type == "n_factors_ge1_collapsed")
                              & (trig_df.group == gg) & (trig_df.key == "1 个因子≥1（唯一触发）")]["share"].iloc[0])
            for gg in ["G2", "G3", "G5", "G6", "G7"]
        },
        "max_total_when_not_C3": gap["max_total_when_not_C3"],
        "boot_seed": RNG_SEED, "n_boot": N_BOOT, "split_seeds": list(SEEDS),
        "four_seed_group_counts_identical": identical,
        "font": font,
    }
    for bb in marg_df.query("row_type=='binding_condition'").itertuples():
        key["c3_binding_share"].setdefault(bb.group, {})[bb.variable] = float(bb.mean)

    meta = {
        "experiment": "EXP-01A 阳性判定结构与群体分布",
        "script": "scripts/a_group_structure.py",
        "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
        "sklearn": __import__("sklearn").__version__,
        "data_sha256_ok": bool(ds.sha256_ok),
        "data_sha256_expected": config.ANALYSIS_READY_SHA256,
        "n_rows": int(n),
        "checks": R["checks"],
        "rule_layer": {k: v for k, v in rule.items() if k != "witnesses"},
        "gap": gap,
        "key_numbers": key,
        "outputs": [
            "outputs/a/a_group_distribution.csv",
            "outputs/a/a_components_overlap.csv",
            "outputs/a/a_group_descriptives.csv",
            "outputs/a/a_c3_factor_trigger.csv",
            "outputs/a/a_boundary_margins.csv",
            "outputs/a/a_sample_adequacy.csv",
            "outputs/a/a_rule_witness.json",
            "outputs/figures/a/a_overlap.png",
            "outputs/figures/a/a_group_sizes.png",
            "outputs/figures/a/a_margin_dist.png",
        ],
    }
    with open(OUT_A / "a_run_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    log("\n" + "=" * 78)
    log("关键数字")
    log("=" * 78)
    log(json.dumps(key, ensure_ascii=False, indent=2))
    log(f"\n完成，用时 {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
