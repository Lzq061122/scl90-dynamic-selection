# -*- coding: utf-8 -*-
"""EXP-01-R6：总体判定翻转距离（exact flip distance）。

产出
----
outputs/r6/r6_flip_distance_agg.csv     按 群体 × 翻转距离档 的聚合分布（入库）
outputs/r6/r6_boundary_crosstab.csv     压线阳性 × 翻转距离 交叉表（入库）
outputs/r6/r6_validation.json           人工样本 + 小规模穷举验证（入库）
outputs/r6/_detail/flip_distance.csv    逐条明细（**不入库**，含 record_id）
outputs/figures/r6/*.png                图 2 张
"""
from __future__ import annotations

import io
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "exp01_intrinsic" / "src"))
sys.path.insert(0, str(REPO / "exp01_revision" / "src"))

from exp01 import config, data, stats, viz  # noqa: E402
from p3c.config import FACTOR_ITEMS, MAIN_FACTORS  # noqa: E402
from exp01_revision.flip_distance import (  # noqa: E402
    FACTOR_THR,
    PST_THR,
    TOTAL_THR,
    compute_flip_distance,
    flip_distance_negative,
    flip_distance_positive,
)

OUT = REPO / "exp01_revision" / "outputs" / "r6"
DETAIL = OUT / "_detail"
FIG = REPO / "exp01_revision" / "outputs" / "figures" / "r6"
for p in (OUT, DETAIL, FIG):
    p.mkdir(parents=True, exist_ok=True)

FACTOR_INDEX = [np.asarray(FACTOR_ITEMS[n], dtype=int) - 1 for n in MAIN_FACTORS]
LOG = []


def log(msg: str) -> None:
    print(msg, flush=True)
    LOG.append(msg)


def rule_flags(x: np.ndarray) -> tuple[float, int, float, bool, bool, bool]:
    t = float(x.sum())
    p = int((x > 0).sum())
    mf = max(float(x[f].mean()) if len(f) else 0.0 for f in FACTOR_INDEX)
    c1, c2, c3 = t >= TOTAL_THR, p > PST_THR, mf >= FACTOR_THR
    return t, p, mf, c1, c2, c3


# ==========================================================================
# 1. 人工构造样本（期望值可手算）
# ==========================================================================
def build_handmade() -> list[dict]:
    cases = []

    # A. 前 70 题各 1 分：total 70 / pst 70 / maxfac 1.0（阳性）
    #    下界：pst 需从 70 降到 43 → 至少清零 27 题 → 降 27 分
    #    同时 total 43 ≤ 69、各因子 sum 从 n_f 降到 ≤ n_f-1（被这 27 题覆盖）
    x = np.zeros(90); x[:70] = 1
    cases.append({"case": "A_uniform1_total70", "x": x, "expect": 27,
                  "why": "pst 70->43 需清零27题，同时满足 total<=69 与各因子<=n_f-1"})

    # B. 全 4 分：total 360 → 需 total<=69，且非零题<=43（69/4=17.25→18 题够）、因子<=n_f-1（容量74>=69）
    x = np.full(90, 4.0)
    cases.append({"case": "B_all4", "x": x, "expect": 291,
                  "why": "total 约束绑定：360-69=291；因子容量74与pst43均不绑定"})

    # C. 44 题各 1 分：total 44 / pst 44 → 仅 C2 成立（G2）
    #    下界：pst 需 44->43（降 1）；每因子 sum 需 <= n_f-1，但只有"该因子全部题目都落在
    #    前 44 题内"时才真正绑定。故理论上界为 1，实际上界取决于因子映射，不手写期望。
    x = np.zeros(90); x[:44] = 1
    cases.append({"case": "C_pst44_total44", "x": x, "expect": None,
                  "why": "pst 44->43 至少降 1；是否更高取决于是否有因子被完整填满（见 actual）"})

    # D. 单因子峰：Hostility(6题) 全 4 分 = 24，其余 0 → G3
    #    需该因子 sum < 6 → sum<=5 → 降 19
    h = FACTOR_INDEX[MAIN_FACTORS.index("Hostility")]
    x = np.zeros(90); x[h] = 4.0
    cases.append({"case": "D_single_peak_Hostility", "x": x, "expect": 19,
                  "why": "sum 24 -> 需<=5（均分<1），降 19"})

    # E. 双因子峰：Hostility(6x4=24) + paranoia(6x4=24) → total 48
    pr = FACTOR_INDEX[MAIN_FACTORS.index("paranoia")]
    x = np.zeros(90); x[h] = 4.0; x[pr] = 4.0
    cases.append({"case": "E_two_peaks", "x": x, "expect": 38,
                  "why": "两个因子各 sum 24 -> 各需<=5，共降 38"})

    # F. 单因子恰好均分 1.0：Hostility 6 题各 1 分 → sum 6，maxfac 1.0（C3 成立，压线）
    #    需 sum<=5 → 降 1
    x = np.zeros(90); x[h] = 1.0
    cases.append({"case": "F_boundary_exact_1.0", "x": x, "expect": 1,
                  "why": "sum 6 -> 5 即离线，降 1（真正压线）"})

    # G. Hostility 5 题各 1 + 另 1 题 = 3 → sum 8，maxfac 8/6=1.333
    #    需 sum<=5 → 降 3
    x = np.zeros(90); x[h[:5]] = 1.0; x[h[5]] = 3.0
    cases.append({"case": "G_peak_shifted", "x": x, "expect": 3,
                  "why": "sum 8 -> 5，降 3"})

    # H. 全部 9 个因子各 1 题 = 4 分：total 36 / pst 9 / maxfac 4.0（每因子均分 4/n_f <1? ）
    #    n_f 最小 6 → 4/6=0.667 <1 → C3 不成立；total 36<70；pst 9<=43 → 阴性
    x = np.zeros(90)
    for f in FACTOR_INDEX:
        x[f[0]] = 4.0
    cases.append({"case": "H_negative_9items", "x": x, "expect": 2,
                  "why": "阴性：C3 路径最短。Hostility(n_f=6) 现有 sum=4，需 +2 达均分 1.0；"
                         "C2 需 44-9=35，C1 需 70-36=34"})

    # I. 阴性单题 4 分（属 Hostility）：sum=4，需 +2 达 sum=6（均分 1.0）
    x = np.zeros(90); x[h[0]] = 4.0
    cases.append({"case": "I_negative_one_item", "x": x, "expect": 2,
                  "why": "阴性：给 Hostility 另两题各 +1 => sum 6，均分 1.0，共 2 分"})

    # J. 阳性满分散布：90 题各 4 分（同 B 的变体，用以核对一致性）
    x = np.full(90, 4.0)
    cases.append({"case": "J_all4_dup", "x": x, "expect": 291, "why": "同 B"})

    return cases


def run_handmade() -> list[dict]:
    rows = []
    for c in build_handmade():
        x = c["x"]
        t, p, mf, c1, c2, c3 = rule_flags(x)
        pos = bool(c1 or c2 or c3)
        if pos:
            d, ok, kept, xp = flip_distance_positive(x, FACTOR_INDEX)
            t2, p2, mf2, cc1, cc2, cc3 = rule_flags(xp)
            flipped = not (cc1 or cc2 or cc3)
            path = "ALL"
        else:
            d, path, feas = flip_distance_negative(x, FACTOR_INDEX)
            xp = None
            t2 = p2 = mf2 = np.nan
            flipped = bool(feas)
            ok = True
        exp = c["expect"]
        rows.append({
            "case": c["case"], "total": t, "pst": p, "maxfac": round(mf, 4),
            "c1": bool(c1), "c2": bool(c2), "c3": bool(c3), "positive": pos,
            "expect": exp, "computed": int(d),
            "match": (None if exp is None else int(d) == exp),
            "flip_path": path, "flipped": bool(flipped),
            "x_total": None if xp is None else t2,
            "x_pst": None if xp is None else p2,
            "x_maxfac": None if xp is None else round(float(mf2), 4),
            "why": c["why"],
        })
    return rows


# ==========================================================================
# 2. 小规模穷举验证（隔离 C3 约束）
# ==========================================================================
def brute_force_c3(x: np.ndarray, h: np.ndarray) -> int:
    """只在 h 这 6 个题上有分数时，穷举所有 x' 组合求最小降分使全阴性。"""
    sub = x[h].astype(int)
    best = None
    for combo in itertools.product(*[range(int(v) + 1) for v in sub]):
        xp = np.zeros(90)
        xp[h] = np.asarray(combo, dtype=float)
        t2, p2, mf2, cc1, cc2, cc3 = rule_flags(xp)
        if cc1 or cc2 or cc3:
            continue
        d = int(round(x.sum() - xp.sum()))
        if best is None or d < best:
            best = d
    return -1 if best is None else best


def run_bruteforce(n_cases: int = 40, seed: int = 20261124) -> dict:
    h = FACTOR_INDEX[MAIN_FACTORS.index("Hostility")]
    rng = np.random.default_rng(seed)
    cases, agree, mism = [], 0, []
    for k in range(n_cases):
        x = np.zeros(90)
        x[h] = rng.integers(0, 5, size=len(h)).astype(float)
        t, p, mf, c1, c2, c3 = rule_flags(x)
        if not (c1 or c2 or c3):
            continue                      # 只验阳性（阴性走闭式，另有手工样本覆盖）
        if int((x > 0).sum()) > 6:
            continue
        bf = brute_force_c3(x, h)
        d, ok, _kept, xp = flip_distance_positive(x, FACTOR_INDEX)
        okk = (bf == int(d))
        agree += int(okk)
        cases.append({"k": k, "hostility_scores": x[h].astype(int).tolist(),
                      "total": t, "maxfac": round(mf, 4),
                      "milp": int(d), "bruteforce": int(bf), "match": bool(okk)})
        if not okk:
            mism.append(cases[-1])
    return {"n_tested": len(cases), "n_agree": agree,
            "n_mismatch": len(mism), "mismatches": mism,
            "cases": cases[:10]}


# ==========================================================================
# main
# ==========================================================================
def main() -> None:
    t0 = time.time()
    ds = data.get_dataset()
    log(f"[data] n={len(ds)}  n_items={ds.X.shape[1]}  阳性={int(ds.y.sum())}")

    # ---- 人工样本
    hm = run_handmade()
    n_with_exp = sum(1 for r in hm if r["expect"] is not None)
    hm_ok = sum(1 for r in hm if r["expect"] is not None and r["match"] and r["flipped"])
    hm_flip_ok = sum(1 for r in hm if r["flipped"])
    log(f"[hand] 有手算期望的 {n_with_exp}/{len(hm)} 条：{hm_ok}/{n_with_exp} 与期望一致；"
        f"全部 {hm_flip_ok}/{len(hm)} 条翻转可行性验证通过")
    for r in hm:
        if r["expect"] is not None and not (r["match"] and r["flipped"]):
            log(f"  [MISMATCH] {r['case']}: expect={r['expect']} got={r['computed']} flipped={r['flipped']}")
        elif r["expect"] is None:
            log(f"  [info] {r['case']}: 无手写期望，actual={r['computed']}（{r['why']}）")

    # ---- 小规模穷举
    bf = run_bruteforce()
    log(f"[bruteforce] C3 域穷举 {bf['n_agree']}/{bf['n_tested']} 与 MILP 一致（mismatch={bf['n_mismatch']}）")

    # ---- 全量
    t1 = time.time()
    res = compute_flip_distance(
        ds.X, ds.total, ds.pst, ds.c1, ds.c2, ds.c3, FACTOR_INDEX, verbose=True,
    )
    fd = res["flip_distance"]
    log(f"[full] 全量完成 {time.time()-t1:.1f}s  阳性 MILP 已全部求解")

    # ---- 逐条明细（不入库）
    detail = pd.DataFrame({
        "record_id": ds.record_id,
        "pattern_hash": ds.pattern_hash,
        "split": ds.split,
        "group": ds.group_name,
        "y": ds.y,
        "total": ds.total,
        "pst": ds.pst,
        "max_factor_mean": ds.max_factor_mean,
        "m1_total": ds.margins[:, 0],
        "m2_pst": ds.margins[:, 1],
        "m3_factor": ds.margins[:, 2],
        "min_satisfied_margin": ds.margins[:, 3],
        "dist_to_boundary": ds.margins[:, 4],
        "flip_distance": fd,
        "fd_path": res["fd_path"],
        "fd_optimal": res["fd_optimal"],
        "fd_verified": res["fd_verified"],
    })
    detail.to_csv(DETAIL / "flip_distance.csv", index=False, encoding="utf-8")
    log(f"[out] 明细（不入库）：{DETAIL / 'flip_distance.csv'}")

    # ---- 翻转距离分档
    def bucket(d: int) -> str:
        if d <= 1:
            return "0. <=1 分"
        if d <= 5:
            return "1. 2-5 分"
        if d <= 10:
            return "2. 6-10 分"
        if d <= 20:
            return "3. 11-20 分"
        if d <= 40:
            return "4. 21-40 分"
        return "5. >40 分"

    detail["fd_bucket"] = detail["flip_distance"].map(bucket)

    # ---- 聚合表（入库）
    agg = (detail.groupby(["group", "fd_bucket"], observed=True)
           .agg(n=("flip_distance", "size"),
                median_fd=("flip_distance", "median"),
                p10=("flip_distance", lambda s: float(np.percentile(s, 10))),
                p90=("flip_distance", lambda s: float(np.percentile(s, 90))))
           .reset_index())
    tot = detail.groupby("group", observed=True)["flip_distance"].size().rename("group_n").reset_index()
    agg = agg.merge(tot, on="group")
    agg["share_in_group"] = agg["n"] / agg["group_n"]
    agg.to_csv(OUT / "r6_flip_distance_agg.csv", index=False, encoding="utf-8")

    # ---- 群体汇总
    gsum = (detail.groupby(["group", "y"], observed=True)["flip_distance"]
            .agg(["size", "median", "mean", "min", "max"]).reset_index()
            .rename(columns={"size": "n"}))
    gsum.to_csv(OUT / "r6_group_summary.csv", index=False, encoding="utf-8")

    # ---- 压线阳性 vs 翻转距离（交叉表）
    pos = detail[detail.y == 1].copy()
    pos["on_boundary"] = pos["dist_to_boundary"].abs() < 1e-9
    ct = pd.crosstab(pos["on_boundary"], pos["fd_bucket"], normalize="index")
    ct.to_csv(OUT / "r6_boundary_crosstab.csv", encoding="utf-8")

    # 关键量：压线阳性里，flip_distance 仍然很大的比例
    onb = pos[pos.on_boundary]
    offb = pos[~pos.on_boundary]
    key = {
        "n_positive": int(len(pos)),
        "n_on_boundary_dist0": int(len(onb)),
        "n_off_boundary": int(len(offb)),
        "on_boundary_median_fd": float(onb["flip_distance"].median()) if len(onb) else None,
        "off_boundary_median_fd": float(offb["flip_distance"].median()) if len(offb) else None,
        "on_boundary_share_fd_gt20": float((onb["flip_distance"] > 20).mean()) if len(onb) else None,
        "off_boundary_share_fd_gt20": float((offb["flip_distance"] > 20).mean()) if len(offb) else None,
        "on_boundary_fd_quantiles": (
            {q: float(np.percentile(onb["flip_distance"], q)) for q in (5, 25, 50, 75, 95)}
            if len(onb) else None
        ),
    }
    log(f"[key] 阳性 {key['n_positive']}，其中 dist=0 压线 {key['n_on_boundary_dist0']}")
    log(f"[key] 压线阳性 flip_distance 中位 = {key['on_boundary_median_fd']:.1f} 分；"
        f"非压线 = {key['off_boundary_median_fd']:.1f} 分")
    log(f"[key] 压线阳性中 flip_distance>20 的比例 = {key['on_boundary_share_fd_gt20']:.1%}"
        f"（非压线 {key['off_boundary_share_fd_gt20']:.1%}）")

    # ---- 阴性侧的翻转距离（距阳性多远）
    neg = detail[detail.y == 0]
    neg_summary = {
        "n_negative": int(len(neg)),
        "median_fd": float(neg["flip_distance"].median()),
        "min_fd": int(neg["flip_distance"].min()),
        "path_share": {k: float(v) for k, v in neg["fd_path"].value_counts(normalize=True).items()},
    }
    log(f"[key] 阴性 flip_distance 中位 = {neg_summary['median_fd']:.1f} 分，"
        f"最小 = {neg_summary['min_fd']}，路径分布 = {neg_summary['path_share']}")

    # ---- 验证 JSON
    validation = {
        "definition": {
            "positive": "最小降分使 C1∧C2∧C3 全部失效（total'<=69, pst'<=43, 每因子 sum<=n_f-1）",
            "negative": "最小加分使任一条件成立，三条路径取最小",
            "solver": "scipy.optimize.milp（HiGHS），整数规划，time_limit=30s",
            "scale": "标准化尺度由训练集确定（本文件只报原始分单位；标准化版本见 r6_standardized）",
        },
        "handmade": {
            "n": len(hm), "n_pass": int(hm_ok),
            "rows": hm,
        },
        "bruteforce": bf,
        "full_run": {
            "n": int(len(ds)),
            "n_positive": int(ds.y.sum()),
            "n_negative": int((ds.y == 0).sum()),
            "all_optimal": bool(res["fd_optimal"].all()),
            "all_feasible": bool(res["fd_feasible"].all()),
            "all_verified": bool(res["fd_verified"].all()),
            "n_verified": int(res["fd_verified"].sum()),
        },
        "key_numbers": key,
        "negative_side": neg_summary,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    io.open(OUT / "r6_validation.json", "w", encoding="utf-8").write(
        json.dumps(validation, ensure_ascii=False, indent=2, default=str)
    )

    # ---- 训练集标准化尺度（供 exp02 分层使用）
    tr = detail[detail.split == "train"]
    sd = float(tr["flip_distance"].std(ddof=1))
    mu = float(tr["flip_distance"].mean())
    io.open(OUT / "r6_standardization.json", "w", encoding="utf-8").write(
        json.dumps({"train_mean": mu, "train_sd": sd, "n_train": int(len(tr)),
                    "note": "标准化尺度由训练集确定，不用于模型，只用于跨条件可比"},
                   ensure_ascii=False, indent=2)
    )
    log(f"[std] 训练集 flip_distance 均值={mu:.2f} sd={sd:.2f}")

    # ---- 图
    viz.setup_style()
    import matplotlib.pyplot as plt

    def save_fig(fig, name: str) -> None:
        fig.savefig(FIG / name)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    order = [g for g in config.GROUP_NAMES if g in set(detail.group)]
    data_box = [detail.loc[detail.group == g, "flip_distance"].values for g in order]
    ax.boxplot(data_box, tick_labels=order, showfliers=False)
    ax.set_ylabel("flip distance (score points)")
    ax.set_title("Flip distance to overall-negative boundary, by group")
    ax.grid(alpha=0.3, axis="y")
    save_fig(fig, "r6_flip_distance_by_group.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(onb["flip_distance"], bins=40, alpha=0.65, label=f"on-boundary (dist=0), n={len(onb)}")
    ax.hist(offb["flip_distance"], bins=40, alpha=0.65, label=f"off-boundary, n={len(offb)}")
    ax.set_xlabel("flip distance (score points)")
    ax.set_ylabel("count")
    ax.set_title("'On-boundary' positives are not necessarily near the overall flip")
    ax.legend()
    ax.grid(alpha=0.3)
    save_fig(fig, "r6_boundary_vs_flip.png")

    io.open(OUT / "SUMMARY.md", "w", encoding="utf-8").write("# R6 运行日志\n\n```\n"
                                                              + "\n".join(LOG) + "\n```\n")
    log(f"[done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
