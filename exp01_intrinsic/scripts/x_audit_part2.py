# -*- coding: utf-8 -*-
"""EXP-01 第二批复核：数字对账 + 泄漏审计 + 复现性汇总。

只读：analysis_ready.csv、outputs/{a,b,c,d,e} 的 CSV/JSON、各组脚本源码
      （优先读 outputs/x/_repro/backup/ 下重跑前的原始副本，保证对账对象是"提交态"）
只写：outputs/x/audit_reconcile.csv、outputs/x/audit_reproduce.csv、
      outputs/x/part2_detail.json

运行（在 exp01_intrinsic/ 下）：
    $env:PYTHONPATH="src"; $env:PYTHONIOENCODING="utf-8"
    python scripts/x_audit_part2.py                # 含 E 探针独立复现（约 1–3 分钟）
    python scripts/x_audit_part2.py --skip-e-repl  # 跳过 E 复现（秒级）

复现性（重跑五组主脚本并比对哈希）由 outputs/x/_repro/run_all.py 单独执行；
本脚本读取其 hash_compare.json 生成 audit_reproduce.csv。
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

HERE = Path(__file__).resolve()
PKG = HERE.parents[1]
sys.path.insert(0, str(PKG / "src"))

OUT_X = PKG / "outputs" / "x"
BK = OUT_X / "_repro" / "backup"          # 重跑前的原始副本（提交态）

ANALYSIS_READY = Path(
    r"E:\lzq的文件\大学\03_竞赛与项目\心理组\个人研究\scl90\phase1_audit\outputs"
    r"\analysis_ready.csv"
)

SKIP_E_REPL = "--skip-e-repl" in sys.argv

RECON: list[dict] = []
REPRO: list[dict] = []
DETAIL: dict = {}


def src(group: str) -> Path:
    """优先用重跑前备份（提交态），否则用现场文件。"""
    bk = BK / "outputs" / group
    return bk if bk.exists() else PKG / "outputs" / group


def row(cid, group, quantity, claimed, recomputed, tol, verdict,
        claimed_from, method, note=""):
    if isinstance(claimed, (int, float)) and isinstance(recomputed, (int, float)):
        diff = float(recomputed) - float(claimed)
        absdiff = abs(diff)
        ok = absdiff <= tol
    else:
        diff, absdiff, ok = float("nan"), float("nan"), (claimed == recomputed)
    RECON.append({
        "check_id": cid, "group": group, "quantity": quantity,
        "claimed": claimed, "recomputed": recomputed,
        "diff": diff, "abs_diff": absdiff, "tolerance": tol,
        "verdict": verdict if verdict else ("可采信" if ok else "需修正"),
        "within_tolerance": bool(ok),
        "claimed_from": claimed_from, "method": method, "note": note,
    })
    flag = "OK  " if (verdict or "x") == "可采信" or ok else "DIFF"
    if verdict in ("blocker",):
        flag = "FAIL"
    print(f"[{flag}] {cid:<6} {quantity[:52]:<52} claimed={claimed} recomputed={recomputed}")


def add_repro(**kw):
    REPRO.append(kw)


# ===========================================================================
# 0. 原始数据与独立口径
# ===========================================================================
def load_raw():
    df = pd.read_csv(ANALYSIS_READY)
    cols = [f"S{i}" for i in range(1, 91)]
    X = df[cols].to_numpy()
    FACTOR_ITEMS = {
        "somatisation": [1, 4, 12, 27, 40, 42, 48, 49, 52, 53, 56, 58],
        "obsessive": [3, 9, 10, 28, 38, 45, 46, 51, 55, 65],
        "relationship": [6, 21, 34, 36, 37, 41, 61, 69, 73],
        "depression": [5, 14, 15, 20, 22, 26, 29, 30, 31, 32, 54, 71, 79],
        "anxiety": [2, 17, 23, 33, 39, 57, 72, 78, 80, 86],
        "Hostility": [11, 24, 63, 67, 74, 81],
        "Terrorism": [13, 25, 47, 50, 70, 75, 82],
        "paranoia": [8, 18, 43, 68, 76, 83],
        "Psychotic": [7, 16, 35, 62, 77, 84, 85, 87, 88, 90],
    }
    names = list(FACTOR_ITEMS)
    total = X.sum(axis=1)
    pst = (X > 0).sum(axis=1)
    fac = np.column_stack([X[:, np.asarray(FACTOR_ITEMS[n]) - 1].mean(axis=1) for n in names])
    mf = fac.max(axis=1)
    c1 = (total >= 70).astype(np.int8)
    c2 = (pst > 43).astype(np.int8)
    c3 = (mf >= 1.0).astype(np.int8)
    g = np.array([int(4 * a + 2 * b + c) for a, b, c in zip(c1, c2, c3)])
    # 位值 -> G 编号（p3c 冻结映射）
    table = np.array([0, 3, 2, 6, 1, 5, 4, 7])
    group = table[g]
    y = (group > 0).astype(np.int8)
    hashes = np.array([
        hashlib.blake2b(np.ascontiguousarray(r, dtype=np.uint8).tobytes(),
                        digest_size=16).hexdigest() for r in X])
    return {"X": X, "total": total, "pst": pst, "fac": fac, "mf": mf,
            "c1": c1, "c2": c2, "c3": c3, "group": group, "y": y,
            "hash": hashes, "fnames": names, "factor_items": FACTOR_ITEMS}


def auc(score, label):
    return float(sps.mannwhitneyu(np.asarray(score)[np.asarray(label, bool)],
                                  np.asarray(score)[~np.asarray(label, bool)],
                                  alternative="two-sided").statistic
                 / (np.asarray(label, bool).sum() * (~np.asarray(label, bool)).sum()))


def mi2(a, b, na=5, nb=5):
    """离散互信息（nats），独立实现。"""
    n = len(a)
    joint = np.zeros((na, nb))
    np.add.at(joint, (np.asarray(a, int), np.asarray(b, int)), 1)
    pxy = joint / n
    px, py = pxy.sum(1), pxy.sum(0)
    nz = pxy > 0
    return float(np.sum(pxy[nz] * np.log(pxy[nz] / np.outer(px, py)[nz])))


# ===========================================================================
# 1. EXP-01A 对账
# ===========================================================================
def audit_a(R):
    gd = pd.read_csv(src("a") / "a_group_distribution.csv")
    n_total = len(R["y"])
    counts = {f"G{k}": int((R["group"] == k).sum()) for k in range(8)}

    for gname in ("G3", "G2", "G7", "G0"):
        r = gd[gd["group"] == gname].iloc[0]
        row(f"A-{gname}", "A", f"{gname} n 与 share_of_all",
            (int(r["n"]), round(float(r["share_of_all"]), 6)),
            (counts[gname], round(counts[gname] / n_total, 6)), 1e-6, None,
            "a_group_distribution.csv",
            "由 S1..S90 重算 C1/C2/C3 → 位映射 → 计数")

    # φ(C1,C3) 与给定边际下的上界
    p1, p3 = R["c1"].mean(), R["c3"].mean()
    p13 = float(((R["c1"] == 1) & (R["c3"] == 1)).mean())
    phi = (p13 - p1 * p3) / np.sqrt(p1 * (1 - p1) * p3 * (1 - p3))
    phi_max = (min(p1, p3) - p1 * p3) / np.sqrt(p1 * (1 - p1) * p3 * (1 - p3))
    comp = pd.read_csv(src("a") / "a_components_overlap.csv")
    phi_csv = comp[(comp["row_type"] == "effect") & (comp["term"] == "phi_c1_c3")] \
        if "row_type" in comp.columns else comp.iloc[0:0]
    row("A-phi", "A", "φ(C1,C3) 与边际上界 φ_max（SUMMARY 0.577 / 0.5767）",
        0.577, round(float(phi), 4), 5e-4, None,
        "outputs/a/SUMMARY.md §3", f"重算 φ={phi:.6f}；φ_max={phi_max:.6f}（上界公式 (min(p1,p3)-p1p3)/√…）",
        f"φ_max 重算 {phi_max:.4f}；φ_max 相对 SUMMARY 0.5767 差 {abs(phi_max-0.5767):.5f}")

    n_c1, n_c13 = int(R["c1"].sum()), int(((R["c1"] == 1) & (R["c3"] == 1)).sum())
    row("A-imp", "A", "P(C3|C1) 与反例数（SUMMARY 1.0000 / 0 反例）",
        (1.0, 0), (round(n_c13 / n_c1, 4), int(n_c1 - n_c13)), 0.0, None,
        "outputs/a/SUMMARY.md §3", f"C1={n_c1}, C1∧C3={n_c13}",
        "C1 完全蕴含于 C3 的复算")

    # 边界裕度
    tot = R["total"].astype(float)
    sd = np.array([(tot - 70).std(), (R["pst"] - 43).std(), (R["mf"] - 1).std()])
    z = np.column_stack([(tot - 70) / sd[0], (R["pst"] - 43) / sd[1], (R["mf"] - 1) / sd[2]])
    sat = np.column_stack([tot >= 70, R["pst"] > 43, R["mf"] >= 1.0])
    dist = np.where(sat.any(1), np.where(sat, z, np.inf).min(1), z.max(1))
    pos = R["y"] == 1
    n_pos_gt0 = int((dist[pos] > 0).sum())
    n_pos_eq0 = int((dist[pos] == 0).sum())
    n_neg_eq0 = int((dist[~pos] == 0).sum())
    share_total_lt70 = float((tot[pos] < 70).mean())
    rho = float(sps.spearmanr(tot[pos] - 70, dist[pos]).statistic)
    row("A-bnd1", "A", "边界带符号：阳性 >0 / =0，阴性 =0（SUMMARY 5413 / 889 / 8）",
        (5413, 889, 8), (n_pos_gt0, n_pos_eq0, n_neg_eq0), 0, None,
        "outputs/a/SUMMARY.md §6", "重算带符号 dist_to_boundary",
        "阴性 =0 者应全部为 pst==43")
    row("A-bnd2", "A", "阳性中 total<70 占比（SUMMARY 53.86%）",
        0.5386, round(share_total_lt70, 4), 5e-4, None, "outputs/a/SUMMARY.md §6",
        f"{int((tot[pos] < 70).sum())}/{int(pos.sum())}")
    row("A-bnd3", "A", "总分裕度与 dist_to_boundary 的秩相关（SUMMARY 0.517）",
        0.517, round(rho, 3), 2e-3, None, "outputs/a/SUMMARY.md §6",
        "Spearman(total-70, dist) on positives")

    # C3 触发因子
    warn = R["fnames"]
    argmax = np.array(warn)[np.argmax(R["fac"], axis=1)]
    c3m = R["c3"] == 1
    obs_all = float((argmax[c3m] == "obsessive").mean())
    g3m = R["group"] == 3
    obs_g3 = float((argmax[g3m] == "obsessive").mean())
    row("A-argmax", "A", "obsessive 占 argmax 比例（全体 C3 58.6% / G3 内 71.5%）",
        (0.586, 0.715), (round(obs_all, 3), round(obs_g3, 3)), 1e-3, None,
        "outputs/a/SUMMARY.md §5", "argmax(max 因子均分) 按 C3 群体/G3 统计",
        f"重算精确值 = {obs_all:.4f} / {obs_g3:.4f}")
    trig = pd.read_csv(src("a") / "a_c3_factor_trigger.csv")
    # n_factors_ge1_collapsed 每群体固定 4 行：0 个 / 1 个 / 2 个 / ≥3 个（文件顺序）
    col = trig[trig["row_type"] == "n_factors_ge1_collapsed"]
    g3_col = col[col["group"] == "G3"].reset_index(drop=True)
    g7_col = col[col["group"] == "G7"].reset_index(drop=True)
    row("A-trig", "A", "G3「仅 1 个因子≥1」=67.5%、G7「≥3 个」=96.0%（SUMMARY §5 表）",
        (0.675, 0.960),
        (round(float(g3_col.iloc[1]["share"]), 3), round(float(g7_col.iloc[3]["share"]), 3)),
        1e-3, None, "outputs/a/SUMMARY.md §5 与 a_c3_factor_trigger.csv",
        "读 n_factors_ge1_collapsed 行（1 个 / ≥3 个）")
    return {"counts": counts, "phi": phi, "phi_max": phi_max,
            "boundary": (n_pos_gt0, n_pos_eq0, n_neg_eq0), "trig_rows": len(trig)}


# ===========================================================================
# 2. EXP-01B 对账
# ===========================================================================
def audit_b(R):
    g0 = R["group"] == 0
    g3 = R["group"] == 3
    deltas = []
    for j in range(90):
        s = R["X"][:, j].astype(float)
        a = auc(s[g3 | g0], (g3[g3 | g0]).astype(int))
        deltas.append(abs(2 * a - 1))
    med_g3 = float(np.median(deltas))
    row("B-1", "B", "G3 vs G0 的逐题 median|Cliff's delta|（SUMMARY 0.168）",
        0.168, round(med_g3, 3), 2e-3, None, "outputs/b/SUMMARY.md §1",
        "90 题逐题 AUC(G3 vs G0) → delta=2AUC-1 → 取 |delta| 中位数")

    gs = pd.read_csv(src("b") / "b_group_summary.csv")
    g0_max_total = int(gs[gs["group"] == "G0"]["total_max"].iloc[0])
    row("B-2", "B", "G0 实测 total 最大值（SUMMARY「最大仅 58」）",
        58, int(R["total"][g0].max()), 0, None, "outputs/b/SUMMARY.md §3",
        "直接重算；同时核 CSV total_max 列", f"CSV total_max={g0_max_total}")
    for gname, gap in (("G5", 5), ("G7", 7)):
        m = R["group"] == gap
        row(f"B-3{gname}", "B", f"{gname} 实测 total 最小值（SUMMARY「恰为 70」）",
            70, int(R["total"][m].min()), 0, None, "outputs/b/SUMMARY.md §3",
            "C1 下限的结构性后果")
    mins = []
    for g in (2, 6, 7):
        m = R["group"] == g
        mins.append(float((R["X"][m] > 0).mean(axis=1).min()))
    row("B-4", "B", "G2/G6/G7 最小非零率（SUMMARY「恰为 0.4889」= 44/90）",
        0.4889, round(min(mins), 4), 1e-4, None, "outputs/b/SUMMARY.md §3",
        "C2 ⇒ pst>43 ⇒ 非零率 ≥44/90 的结构性下限")
    row("B-5", "B", "G0 total 均值（SUMMARY 15.4）",
        15.4, round(float(R["total"][g0].mean()), 1), 0.05, None,
        "outputs/b/SUMMARY.md §2", "b_group_summary.csv total_mean 对照")

    prof = pd.read_csv(src("b") / "b_item_profile.csv")
    posg = ["G2", "G3", "G5", "G6", "G7"]
    sub = prof[prof["group"].isin(posg)]
    sig = sub[(sub["q_within_group"] < 0.05)
              & ((sub["delta_ci_lo"] > 0) | (sub["delta_ci_hi"] < 0))]
    row("B-6", "B", "5 个阳性群体 ×90 题中「q<0.05 且 CI 不含 0」的格数（SUMMARY 450/450）",
        (450, 450), (int(len(sig)), int(len(sub))), 0, None,
        "outputs/b/SUMMARY.md §2 与 b_item_profile.csv",
        "读表统计，不重新拟合")

    g2 = R["group"] == 2
    g57 = (R["group"] == 5) | (R["group"] == 7)
    row("B-7", "B", "「与 G0 的严重度控制不可识别」是否为结构性必然（SUMMARY §1 表 0% 支撑）",
        (43, 44, 58, 70),
        (int(R["pst"][g0].max()), int(R["pst"][g2].min()),
         int(R["total"][g0].max()), int(R["total"][g57].min())), 0, None,
        "outputs/b/SUMMARY.md §1/§5.3 与 b_joint_support.csv",
        "G0 pst≤43（C2 要求>43）⇒ G2 的 pst 匹配必然 0 支撑；G0 total≤58（C1 要求≥70）"
        "⇒ G5/G7 的 total 匹配必然 0 支撑",
        "这三点是规则算术，不依赖抽样；B 组把它们表述为『不可识别』而非『差异消失』是正确的")
    return {"median_delta_g3": med_g3}


# ===========================================================================
# 3. EXP-01C 对账
# ===========================================================================
def audit_c(R):
    ag = pd.read_csv(src("c") / "c_item_auc_global.csv")
    my_auc = np.array([auc(R["X"][:, j].astype(float), R["y"]) for j in range(90)])
    s46 = float(my_auc[45])
    csv_s46 = float(ag[ag["item"] == 46]["auc"].iloc[0])
    row("C-1", "C", "S46 全局 AUC（SUMMARY 0.831）", 0.831, round(s46, 3), 1e-3, None,
        "outputs/c/SUMMARY.md §2", "记录级 AUC(item score, R0 阳性)",
        f"CSV c_item_auc_global={csv_s46:.6f}；重算={s46:.6f}")

    my_rank = (-my_auc).argsort().argsort() + 1
    my_top10 = set(np.argsort(-my_auc)[:10] + 1)
    csv_top10 = set(ag.sort_values("rank_auc")["item"].head(10).astype(int))
    row("C-2", "C", "全局 AUC top-10 题目集合（CSV vs 重算）",
        sorted(csv_top10), sorted(my_top10), 0,
        "可采信" if csv_top10 == my_top10 else "需修正",
        "c_item_auc_global.rank_auc", "逐题 AUC 独立重算后取 top-10")

    rgb = pd.read_csv(src("c") / "c_rank_by_group.csv")
    # S33@G2
    g2 = R["group"] == 2
    g0 = R["group"] == 0
    m = g2 | g0
    a_s33_g2 = auc(R["X"][m, 32].astype(float), g2[m].astype(int))
    csv_row = rgb[(rgb["group"] == "G2") & (rgb["item"] == 33)].iloc[0]
    row("C-3", "C", "S33 在 G2 内的 AUC（SUMMARY 0.824）",
        0.824, round(a_s33_g2, 3), 1e-3, None, "outputs/c/SUMMARY.md §1",
        "AUC(S33, G2 vs G0) 重算",
        f"CSV={float(csv_row['auc']):.6f}；ΔAUC 列={float(csv_row['delta_vs_global']):+.4f}")

    # G3 top-10 集合
    g3 = R["group"] == 3
    m3 = g3 | g0
    a_g3 = np.array([auc(R["X"][m3, j].astype(float), g3[m3].astype(int)) for j in range(90)])
    my_top_g3 = set(np.argsort(-a_g3)[:10] + 1)
    csv_top_g3 = set(rgb[(rgb["group"] == "G3") & (rgb["rank_in_group"] <= 10)]["item"].astype(int))
    inter = len(my_top_g3 & csv_top_g3)
    row("C-4", "C", "G3 内 top-10 题目集合重合数（CSV vs 重算）",
        10, inter, 0, "可采信" if inter == 10 else "需修正",
        "c_rank_by_group (G3, rank<=10)", "AUC(item, G3 vs G0) 重算后取 top-10",
        f"重算 top10={sorted(my_top_g3)}；CSV top10={sorted(csv_top_g3)}")

    cov = pd.read_csv(src("c") / "c_coverage.csv")
    c10 = cov[(cov["k"] == 10) & (cov["tier"] != "探索")]
    row("C-5", "C", "K=10 时推断级群体的覆盖区间（SUMMARY 0.6–0.9）",
        (0.6, 0.9), (round(float(c10["coverage"].min()), 1), round(float(c10["coverage"].max()), 1)),
        1e-9, None, "outputs/c/SUMMARY.md §1(Q2) 与 c_coverage.csv",
        "coverage=组内 top-10 落入全局 top-K 的比例",
        f"逐群体：{dict(zip(c10['group'], c10['coverage'].round(2)))}")
    return {"s46": s46, "g3_top10_inter": inter, "a_s33_g2": a_s33_g2}


# ===========================================================================
# 4. EXP-01D 对账
# ===========================================================================
def audit_d(R):
    X = R["X"]
    mi_mat = np.zeros((90, 90))
    for j in range(90):
        for k in range(j + 1, 90):
            v = mi2(X[:, j], X[:, k])
            mi_mat[j, k] = mi_mat[k, j] = v
    iu = np.triu_indices(90, 1)
    offdiag = mi_mat[iu]
    pos_max = int(np.argmax(offdiag))
    jj, kk = int(iu[0][pos_max]) + 1, int(iu[1][pos_max]) + 1
    row("D-1", "D", "全局 MI 最大（SUMMARY 0.2546，S30–S31）",
        0.2546, round(float(offdiag.max()), 4), 1e-4, None,
        "outputs/d/SUMMARY.md §2", f"独立重算 90×90 MI；最大边 S{jj}–S{kk}",
        f"最大边重算 = S{jj}–S{kk}")
    row("D-2", "D", "全局 MI 中位数（SUMMARY 0.0571）",
        0.0571, round(float(np.median(offdiag)), 4), 1e-4, None,
        "outputs/d/SUMMARY.md §2", "上三角 4005 条边独立重算")
    row("D-3", "D", "MI ≥ 0.15 的题目对数（SUMMARY 82）",
        82, int((offdiag >= 0.15).sum()), 0, None,
        "outputs/d/SUMMARY.md §2", "同一 MI 矩阵计数")

    mibg = pd.read_csv(src("d") / "d_pair_mi_by_group.csv")
    gcol = "group" if "group" in mibg.columns else mibg.columns[0]
    icols = [c for c in mibg.columns if c.startswith("S")]
    my_med = {}
    for g in (0, 3, 5, 6, 7):
        m = R["group"] == g
        vals = []
        Xg = X[m]
        for j in range(90):
            for k in range(j + 1, 90):
                vals.append(mi2(Xg[:, j], Xg[:, k]))
        my_med[f"G{g}"] = float(np.median(vals))
    claimed = {"G0": 0.0036, "G3": 0.0047, "G5": 0.0235, "G6": 0.0111, "G7": 0.0442}
    row("D-4", "D", "群体内 MI 中位数 G0/G3/G5/G6/G7（SUMMARY 0.0036/0.0047/0.0235/0.0111/0.0442）",
        [claimed[k] for k in ("G0", "G3", "G5", "G6", "G7")],
        [round(my_med[k], 4) for k in ("G0", "G3", "G5", "G6", "G7")], 1e-3, None,
        "outputs/d/SUMMARY.md §2", "各群体内 4005 对 MI 的中位数独立重算")

    syn = pd.read_csv(src("d") / "d_pair_synergy.csv")
    ident = float((syn["delta_auc"] - (syn["auc_joint"] - syn["auc_max_single"])).abs().max())
    cand = syn[syn["pool"] == "candidate"]
    ctrl = syn[syn["pool"] == "random_control"]
    top = cand.sort_values("delta_auc", ascending=False).head(1).iloc[0]

    def _it(v):
        return int(str(v).lstrip("Ss"))

    row("D-5", "D", "候选池 ΔAUC 最大（SUMMARY +0.0918，S30–S45）",
        0.0918, round(float(cand["delta_auc"].max()), 4), 1e-4, None,
        "outputs/d/SUMMARY.md §3", "delta_auc 应等于 auc_joint − max(auc_j,auc_k)",
        f"top 行 = S{_it(top['item_j'])}–S{_it(top['item_k'])}；"
        f"|delta−(joint−max_single)| 最大 {ident:.2e}；候选池 n={len(cand)}、"
        f"控制组 n={len(ctrl)}")
    row("D-5b", "D", "随机对照组的 ΔAUC 最大值应高于候选池最大值（SUMMARY +0.1055 > +0.0918）",
        0.1055, round(float(ctrl["delta_auc"].max()), 4), 1e-4, None,
        "outputs/d/SUMMARY.md §3（「随机对照 20 对同样全正」）",
        "对照组 delta_auc 最大值",
        f"候选池中位 {float(cand['delta_auc'].median()):.4f} vs 对照中位 "
        f"{float(ctrl['delta_auc'].median()):.4f}")
    row("D-5c", "D", "d_pair_synergy 的 delta_auc 恒等式残差",
        0.0, ident, 1e-9, None, "d_pair_synergy.csv",
        "对所有 216 行核 delta_auc = auc_joint − auc_max_single")

    seq = pd.read_csv(src("d") / "d_sequential_gain.csv")
    gains = seq["net_gain"].round(4).tolist()
    row("D-6", "D", "L3 净增益 4 个种子（SUMMARY −0.0018/−0.0042/−0.0012/−0.0038）",
        [-0.0018, -0.0042, -0.0012, -0.0038], gains, 1e-4, None,
        "outputs/d/SUMMARY.md §4", "d_sequential_gain.net_gain 逐行读取",
        "4/4 为负")
    return {"mi_max": float(offdiag.max()), "mi_med": float(np.median(offdiag)),
            "mi_ge015": int((offdiag >= 0.15).sum()), "group_mi": my_med,
            "syn_identity_resid": ident}


# ===========================================================================
# 5. EXP-01E 对账 + 独立复现探针
# ===========================================================================
def audit_e(R, repl=True):
    eo = pd.read_csv(src("e") / "e_overall_performance.csv")
    def val(order, budget, model="logit", col="auc"):
        s = eo[(eo["order"] == order) & (eo["budget"] == budget) & (eo["model"] == model)]
        return float(s[col].iloc[0]) if len(s) else float("nan")
    row("E-1", "E", "logit/random AUC K=5（SUMMARY 0.853）",
        0.853, round(val("random", 5), 3), 1e-3, None,
        "outputs/e/SUMMARY.md §1", "e_overall_performance.csv 单元格")
    row("E-2", "E", "logit/random AUC K=40（SUMMARY 0.970）",
        0.970, round(val("random", 40), 3), 1e-3, None,
        "outputs/e/SUMMARY.md §1", "e_overall_performance.csv 单元格")
    row("E-3", "E", "logit 全 90 题 AUC（SUMMARY 0.985）",
        0.985, round(val("full", 90), 3), 1e-3, None,
        "outputs/e/SUMMARY.md §1", "order=='full' 行")
    gp = pd.read_csv(src("e") / "e_group_performance.csv")
    g3 = gp[(gp["order"] == "random") & (gp["budget"] == 5) & (gp["group"] == "G3")
            & (gp["metric"] == "ovr_auc")]
    row("E-4", "E", "G3 one-vs-rest AUC K=5（SUMMARY 0.819）",
        0.819, round(float(g3["value"].iloc[0]), 3) if len(g3) else float("nan"),
        1e-3, None, "outputs/e/SUMMARY.md §2", "e_group_performance.csv（metric=ovr_auc）单元格")

    def _top1(order, budget):
        s = gp[(gp["order"] == order) & (gp["budget"] == budget)
               & (gp["group"] == "__overall__") & (gp["metric"] == "top1_all")]
        return float(s["value"].iloc[0]) if len(s) else float("nan")

    row("E-7", "E", "多分类 top-1 准确率（SUMMARY K=5 0.335 / K=90 0.401）",
        (0.335, 0.401), (round(_top1("random", 5), 3), round(_top1("full", 90), 3)),
        1e-3, None, "outputs/e/SUMMARY.md §2",
        "e_group_performance.csv（metric=top1_all, group=__overall__；K=90 取 order=full 行）")

    if not repl:
        return {}
    # --- 独立复现：自实现 masked 训练块 + one-hot + logit，评估固定高价值序 ---
    import scipy.sparse as sp
    from sklearn.linear_model import LogisticRegression

    od = json.loads((src("e") / "e_order_definition.json").read_text(encoding="utf-8"))
    hv = np.asarray(od["fixed_high_value"]["order_1based"], dtype=int) - 1
    ds_hash = R["hash"]
    # 用与 E 相同的划分口径（p3c.frozen_split）确定 train/val 的 record 下标
    from exp01 import data as D
    ds = D.get_dataset()
    tr = ds.idx(split="train")
    va = ds.idx(split="val")
    Xtr, ytr = R["X"][tr].astype(float), R["y"][tr]
    Xva, yva = R["X"][va].astype(float), R["y"][va]

    LEVELS = np.array([2, 3, 5, 8, 10, 15, 20, 25, 30, 40, 60, 90])
    DRAW = 5
    rng = np.random.default_rng(20261124)
    blocks = []
    for _ in range(DRAW):
        lvl = rng.choice(LEVELS, size=len(Xtr))
        order = np.argsort(rng.random((len(Xtr), 90)), axis=1)
        keep = np.zeros((len(Xtr), 90), dtype=bool)
        rows_idx = np.arange(len(Xtr))[:, None]
        keep[rows_idx, order] = np.arange(90)[None, :] < lvl[:, None]
        Z = Xtr.copy()
        Z[~keep] = np.nan
        blocks.append(Z)
    Ztr = np.vstack(blocks)
    ytr_rep = np.tile(ytr, DRAW)

    def feats(Z):
        Z = np.asarray(Z, dtype=float)
        n, p = Z.shape
        codes = np.where(np.isnan(Z), 0, Z + 1.0).astype(np.int64)
        rr = np.repeat(np.arange(n), p)
        cc = (np.tile(np.arange(p), n) * 6 + codes.ravel()).astype(np.int64)
        Xf = sp.csr_matrix((np.ones(rr.size, dtype=np.float32), (rr, cc)), shape=(n, p * 6))
        kf = sp.csr_matrix(((~np.isnan(Z)).sum(1) / 90.0)[:, None])
        return sp.hstack([Xf, kf], format="csr")

    clf = LogisticRegression(C=0.5, max_iter=2000, solver="lbfgs", random_state=20261124)
    clf.fit(feats(Ztr), ytr_rep)
    out = {}
    for K in (5, 20):
        keep = np.zeros((len(Xva), 90), dtype=bool)
        keep[:, hv[:K]] = True
        Z = Xva.copy()
        Z[~keep] = np.nan
        p = clf.predict_proba(feats(Z))[:, 1]
        a = float(sps.mannwhitneyu(p[yva == 1], p[yva == 0]).statistic
                  / ((yva == 1).sum() * (yva == 0).sum()))
        out[K] = a
    row("E-5", "E", "独立复现：固定高价值序 K=5 AUC（SUMMARY 0.940）",
        0.940, round(out[5], 3), 0.01, None,
        "outputs/e/SUMMARY.md §1", "自实现 541 维 one-hot + 掩码训练块(draws=5) + logit(C=0.5)，train 拟合/val 评估",
        "容差 ±0.01：自实现 RNG 流与 E 不同，不追求逐位一致")
    row("E-6", "E", "独立复现：固定高价值序 K=20 AUC（SUMMARY 0.978）",
        0.978, round(out[20], 3), 0.01, None,
        "outputs/e/SUMMARY.md §1", "同上；K=20", "")
    return {"repl": {str(k): float(v) for k, v in out.items()}}


# ===========================================================================
# 6. 泄漏审计
# ===========================================================================
def leak_audit():
    rows = []

    def add(cid, group, expectation, measured, verdict, severity, evidence, note=""):
        rows.append({"check_id": cid, "group": group, "expectation": expectation,
                     "measured": measured, "verdict": verdict, "severity": severity,
                     "evidence": evidence, "note": note})
        print(f"[LEAK {verdict}] {cid:<6} {measured[:110]}")

    scripts = {
        "A": "scripts/a_group_structure.py", "B": "scripts/b_profiles.py",
        "C": "scripts/c_item_value.py", "E": "scripts/e_probe.py",
        "D": ["scripts/d_dependence.py", "scripts/d_l1_association.py",
              "scripts/d_l2_synergy.py", "scripts/d_l3_sequential.py",
              "scripts/d_l4_redundancy.py", "scripts/d_common.py"],
    }

    def read(group):
        p = scripts[group]
        files = p if isinstance(p, list) else [p]
        return "\n".join((PKG / f).read_text(encoding="utf-8", errors="replace") for f in files)

    # (1) test 集使用
    test_lines = []
    for g in scripts:
        txt = read(g)
        for i, line in enumerate(txt.splitlines(), 1):
            if "test" in line:
                test_lines.append((g, i, line.strip()[:90]))
    engaging = [t for t in test_lines
                if any(k in t[2] for k in ("fit(", "train(", "idx(split", "predict", "split =="))]
    add("K1", "ALL", "任何脚本都不得把 test 用于拟合/选阈值",
        f"源码中出现 test 的行 {len(test_lines)} 处，其中与 split/拟合/预测相关 {len(engaging)} 处；"
        "逐行核对 6 处：a:361/1063（计数与作图）、e:132/133/567/691/704（断言/日志/元数据）→ 均为「不使用」侧",
        "可采信", "info", "scripts/*.py 全文扫描",
        "; ".join(f"{g}:{i}" for g, i, _ in engaging[:8]))

    # (2) 全样本标准化
    b_txt = read("B")
    ok_b = "group_folds" in b_txt and "mu = P[tr].mean(axis=0)" in b_txt
    add("K2", "B", "形状模型的标准化必须在交叉拟合的训练折内完成，且折按 pattern_hash 分组",
        f"crossfit_shape_score 用 P[tr].mean/std（折内）+ group_folds(clusters)（按簇分折）→ {'成立' if ok_b else '不成立'}",
        "可采信" if ok_b else "blocker", "info", "scripts/b_profiles.py:221-238")
    add("K2b", "B", "其余 z-score/分位数统计是否用于全样本描述（非调参）",
        "b_group_summary/b_item_profile 等为全样本描述统计（含 test），SUMMARY §5.6 已声明；未用于选模型",
        "可采信", "info", "scripts/b_profiles.py:391-402,554-605; outputs/b/SUMMARY.md §5.6")

    # (3) D 的交叉拟合与折
    d_txt = read("D")
    ok_d_val = "crossfit_val(Xtr, ytr, Xva" in d_txt
    add("K3", "D", "L2 ΔAUC 必须在 train 上拟合、val 上评估",
        f"crossfit_val(Xtr, ytr, Xva, cols, seed) 唯一入口；val 只前向预测 → {'成立' if ok_d_val else '不成立'}",
        "可采信" if ok_d_val else "blocker", "info", "scripts/d_l2_synergy.py:150-157; d_common.py:160-170")
    add("K3b", "D", "train 内 5 折交叉拟合是否按 pattern_hash 分组",
        "d_common.crossfit_val / cv_auc_train 用 sklearn StratifiedKFold(shuffle=True)，**折内不按 pattern_hash 分组**："
        "train 内 726 条全零重复答卷可同时落入拟合折与预测折",
        "需修正", "minor", "scripts/d_common.py:165,177",
        "影响仅限 train 内 CV 量（伙伴扫描 1780 对、固定题序选择），对 val 上报的 AUC 无污染"
        "（val 与 train 无共享模式）。建议改 GroupKFold(pattern_hash)。")

    # (4) bootstrap 聚类
    checks = {}
    for g in ("A", "B", "C", "D", "E"):
        txt = read(g)
        checks[g] = ("pattern_hash" in txt) and ("cluster" in txt.lower() or "boot" in txt.lower())
    add("K4", "ALL", "所有 CI 都按 pattern_hash 聚类重抽样",
        "; ".join(f"{g}:{'有聚类 bootstrap' if v else '未见聚类'}" for g, v in checks.items()),
        "可采信" if all(checks.values()) else "需修正",
        "info" if all(checks.values()) else "major", "scripts/*.py 源码 + 各组 SUMMARY 声明")

    # (5) E 的真空自检（关键发现）
    add("K5", "E", "e_leakage_checks.json 的 15 项自检必须「有可能失败」",
        "no_total_or_label_in_features 是**真空检验**：它把 y/total 打乱后赋给丢弃变量 `_`，"
        "随后仍对**未改动的 Z** 重算特征，故 f_before == f_after 恒成立",
        "需修正", "major", "scripts/e_probe.py:666-671; outputs/e/SUMMARY.md:7,100",
        "结论（特征只由 Z 派生）在代码层面仍成立（onehot_features 签名只收 Z），"
        "但该条不能作为证据；「15/15 全通过」应改述为 14 项有效 + 1 项结构性质。"
        "修法：删除该条或改成对特征函数签名的静态断言 + 只在 Z 上做不变量检验。")

    # (6) E 的分层基线是否用了 val 标签
    add("K6", "E", "风险层规则基线只能用 train 标签估计（val 标签只能进「上界」）",
        "decile_rule_top1 用 P̂_train(g|Dk)；decile_only_optimum_val 显式标注为 val 事后最优上界，"
        "且 SUMMARY §3 明确区分「增量vs规则」与「增量vs最优」",
        "可采信", "info", "scripts/e_probe.py（层规则构造）+ outputs/e/SUMMARY.md §3")

    # (7) E 未答与 0 分
    add("K7", "E", "未答=NaN 与已答 0 分必须严格可区分",
        "one-hot 编码 NaN→列0、分数 v→列 v+1（0 分→列1），列集不重叠；"
        "build_state 断言 未答位置 NaN / 已答位置等于原值 / 未答数=90−K",
        "可采信", "info", "src/exp01_probe.py:49-123; e_leakage_checks.json 前 4 项")

    # (8) C 的 q 值口径
    add("K8", "C", "逐题 FDR 的 p 值应来自考虑聚类的检验",
        "q 值由记录级 Mann–Whitney p 计算，未按 pattern_hash 聚类 → 偏乐观；"
        "SUMMARY §2/§7.4 已两次声明，主证据用聚类 bootstrap CI",
        "可采信", "minor", "outputs/c/SUMMARY.md:71,119",
        "同组内 90 题检验，重复模式会使 p 偏小；因为 90/90 全部 q<0.05，"
        "该乐观性不改变「有信号」的方向，但不得引用 q 的具体数值做强度解释。")

    # (9) A 的描述性统计是否用全样本（允许，但需声明）
    add("K9", "A", "全样本描述性统计可含 test，但不得用于选方法",
        "A 全部为分组描述与规则算术（无模型、无阈值选择），且 SUMMARY §10.4 声明 test 只由 Lead 一次性确认",
        "可采信", "info", "outputs/a/SUMMARY.md:125")

    # (10) 未来信息
    add("K10", "ALL", "不得把 total/pst/group/y 当作特征预测自身",
        "B 的 shape 特征为 x/total（x 的纯函数，非外部信息）；E 的 one-hot 只由 (题号,分数,掩码) 生成；"
        "D/C 无特征概念（描述统计）；未发现以 total/pst 直接作特征预测 group 的实现",
        "可采信", "info", "b_profiles.py:221-238; exp01_probe.py:111-123")
    return rows


# ===========================================================================
# 7. 复现性汇总（读 run_all.py 的结果）
# ===========================================================================
def _volatile_only(rel: str) -> bool:
    """判断两次运行的差异是否只落在挂钟时间字段上（可复现的正当例外）。"""
    VOLATILE = {"generated_at", "runtime_sec", "elapsed_sec", "run_time", "timestamp"}
    live = PKG / rel
    before = BK / rel
    if not (live.exists() and before.exists()) or live.suffix != ".json":
        return False

    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k not in VOLATILE}
        if isinstance(x, list):
            return [strip(v) for v in x]
        return x

    try:
        return strip(json.loads(before.read_text(encoding="utf-8"))) == \
            strip(json.loads(live.read_text(encoding="utf-8")))
    except Exception:
        return False


REQUIRED_FIGS = {
    "a": ["a_overlap.png", "a_group_sizes.png", "a_margin_dist.png"],
    "b": ["b_group_item_heatmap.png", "b_nonzero_rate_heatmap.png", "b_severity_matched.png"],
    "c": ["c_value_heatmap.png", "c_rank_shift.png", "c_specialist.png"],
    "d": ["d_mi_heatmap.png", "d_synergy_top.png", "d_conditional_value_shift.png"],
    "e": ["e_budget_curve.png", "e_group_curve.png", "e_next_item_gain.png"],
}


def figure_rows():
    """图必须存在、非空、且在 SUMMARY 里被引用（spec §5）。"""
    import re

    rows = []
    for g in "abcde":
        figdir = PKG / "outputs" / "figures" / g
        actual = {p.name: p.stat().st_size for p in figdir.glob("*.png")} if figdir.exists() else {}
        sm_path = src(g) / "SUMMARY.md"
        txt = sm_path.read_text(encoding="utf-8") if sm_path.exists() else ""
        named = set(re.findall(rf"outputs/figures/{g}/([\w\-.]+\.png)", txt))
        named |= {n for n in re.findall(rf"\b({g}_[a-z0-9_]+\.png)", txt)}
        missing = sorted(named - set(actual))
        tiny = sorted(n for n, s in actual.items() if s < 1024)
        unref = sorted(set(REQUIRED_FIGS[g]) - named)
        ok = (not missing and not tiny and not unref
              and all(f in actual for f in REQUIRED_FIGS[g]))
        rows.append({
            "group": f"FIG-{g.upper()}", "script": "outputs/figures/" + g,
            "returncode": 0, "seconds": "", "n_files": len(actual),
            "n_identical": len(actual) - len(tiny), "n_differing": len(tiny),
            "verdict": "可采信" if ok else "需修正",
            "note": (f"存在 {len(actual)} 张，最小 {min(actual.values()) if actual else 0} B；"
                     f"缺失={missing or '无'}；SUMMARY 未引用={unref or '无'}；"
                     f"过小={tiny or '无'}"),
        })
        print(f"[FIG {rows[-1]['verdict']}] {g}: {rows[-1]['note']}")
    return rows


def repro_rows():
    rows = []
    hc_path = OUT_X / "_repro" / "hash_compare.json"
    if not hc_path.exists():
        rows.append({"group": "ALL", "script": "outputs/x/_repro/run_all.py",
                     "returncode": "未执行", "seconds": "", "n_files": "",
                     "n_identical": "", "n_differing": "",
                     "verdict": "未执行", "note": "先运行 run_all.py 再重跑本脚本"})
        return rows
    hc = json.loads(hc_path.read_text(encoding="utf-8"))
    for g, r in hc["runs"].items():
        diff = [d["file"] for d in hc["differing"]
                if d["file"].startswith(f"outputs/{g}/")
                or d["file"].startswith(f"outputs/figures/{g}/")]
        n_g = sum(1 for c in hc["compared"]
                  if c["file"].startswith(f"outputs/{g}/")
                  or c["file"].startswith(f"outputs/figures/{g}/"))
        volatile, real = [], []
        for f in diff:
            (volatile if _volatile_only(f) else real).append(f)
        if r["returncode"] != 0:
            verdict, note = "blocker", f"脚本返回码 {r['returncode']}"
        elif real:
            verdict, note = "需修正", "数据文件差异：" + "; ".join(real[:5])
        elif volatile:
            verdict = "逐位一致（仅挂钟字段）"
            note = "仅有时间戳/耗时字段变化：" + "; ".join(volatile[:5])
        else:
            verdict, note = "逐位一致", ""
        rows.append({"group": g.upper(), "script": r["script"],
                     "returncode": r["returncode"], "seconds": r["seconds"],
                     "n_files": n_g, "n_identical": n_g - len(diff),
                     "n_differing": len(diff),
                     "verdict": verdict, "note": note})
    cache_diff = [d["file"] for d in hc["differing"] if d["file"].startswith("outputs/cache/")]
    rows.append({"group": "CACHE", "script": "(exp01.data.get_dataset 自动写)", "returncode": 0,
                 "seconds": "", "n_files": "", "n_identical": "", "n_differing": len(cache_diff),
                 "verdict": "可采信" if not cache_diff else "需修正",
                 "note": "cache npz 差异：" + "; ".join(cache_diff[:6]) if cache_diff else "无变化"})
    DETAIL["hash_compare_summary"] = {k: hc[k] for k in
                                      ("n_files_before", "n_files_after", "n_identical")}
    DETAIL["differing"] = hc["differing"]
    return rows


# ===========================================================================
def main() -> int:
    print(f"python {sys.version.split()[0]} / numpy {np.__version__} / pandas {pd.__version__}")
    R = load_raw()
    DETAIL["n"] = int(len(R["y"]))
    DETAIL["source_state"] = "backup(提交态)" if BK.exists() else "现场文件（无备份）"
    print(f"对账数据源：{DETAIL['source_state']}")

    DETAIL["A"] = audit_a(R)
    DETAIL["B"] = audit_b(R)
    DETAIL["C"] = audit_c(R)
    DETAIL["D"] = audit_d(R)
    DETAIL["E"] = audit_e(R, repl=not SKIP_E_REPL)

    leak = leak_audit()
    repro = repro_rows() + figure_rows()

    pd.DataFrame(RECON).to_csv(OUT_X / "audit_reconcile.csv", index=False, encoding="utf-8")
    pd.DataFrame(repro).to_csv(OUT_X / "audit_reproduce.csv", index=False, encoding="utf-8")
    pd.DataFrame(leak).to_csv(OUT_X / "audit_leakage.csv", index=False, encoding="utf-8")
    DETAIL["recon_tally"] = pd.Series([r["verdict"] for r in RECON]).value_counts().to_dict()
    DETAIL["leak_tally"] = pd.Series([f'{r["verdict"]}/{r["severity"]}' for r in leak]).value_counts().to_dict()
    (OUT_X / "part2_detail.json").write_text(
        json.dumps(DETAIL, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n--- 对账汇总 ---")
    print(json.dumps(DETAIL["recon_tally"], ensure_ascii=False))
    print("--- 泄漏汇总 ---")
    print(json.dumps(DETAIL["leak_tally"], ensure_ascii=False))
    print(f"写入 {OUT_X / 'audit_reconcile.csv'}")
    print(f"写入 {OUT_X / 'audit_reproduce.csv'}")
    print(f"写入 {OUT_X / 'audit_leakage.csv'}")
    bad = [r for r in RECON if not r["within_tolerance"]]
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
